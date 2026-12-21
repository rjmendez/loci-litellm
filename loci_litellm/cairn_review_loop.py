"""Review-run feedback loop: graded claims -> Loci quarantine (`q__`) -> promotion of the passing ones.

Input is the plan the Slice 0 dry run writes (`{"summary": ..., "calls": [...]}`): one `investigation_start` for a
quarantine investigation, then `investigation_store` calls for claims (model_asserted) and grades
(deterministic_derived, `derived_from` a `<finding id of KEY>` placeholder). This module never launches Cairn.

Rules:
  * the target must be a quarantine id (`q__...`) and the plan's own summary must be ok with no problems;
  * every store carries an idempotency key; a ledger (JSON, saved atomically after each write, with a write-ahead
    `inflight` marker and an optional `find(key)` to adopt a store that landed before a crash) makes a rerun a no-op;
  * a grade's `derived_from` placeholder is replaced with the Loci id of the claim it names, so a grade whose claim
    was not stored is refused, not stored dangling;
  * the ledger keeps a content hash of every store; a plan that changed after it was stored is refused, so promotion
    can only act on what quarantine actually holds;
  * promotion is per CLAIM: a claim moves only when it has at least one grade and every grade is `pass`. The claim
    is stored `model_asserted` in the trusted investigation and one grade is stored `deterministic_derived` citing
    that trusted copy (Loci requires the evidence to live in the same investigation). Every store, in quarantine and
    in trusted, is write-ahead marked; a crash with no `find` to adopt it refuses to continue instead of storing twice;
  * promotion asks `gate(grader_sha256)` about every grade of the claim (cairn_grader_gate): a grade from a grader
    that is not sealed, or has not passed an outside attack round, stays in quarantine. `withdraw` takes back
    promoted claims whose grader no longer qualifies.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Callable, Optional

from loci_litellm.cairn_grader_gate import sha_gate

QUARANTINE_PREFIX = "q__"
_PLACEHOLDER = re.compile(r"^<finding id of (?P<key>.+)>$")

__all__ = ["PlanError", "load_plan", "execute", "promote", "withdraw", "main"]


class PlanError(ValueError):
    """The plan is not safe to execute. A plan that fails check_plan writes nothing; a content change found mid-run
    (a stored key whose content changed) stops the run after the earlier stores have landed."""


def load_plan(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        plan = json.load(fh)
    check_plan(plan)
    return plan


def _is_quarantine(name: str) -> bool:
    return str(name).strip().lower().startswith(QUARANTINE_PREFIX)


def check_plan(plan: Any) -> str:
    """Validate the plan; returns the quarantine investigation id."""
    if not isinstance(plan, dict) or not isinstance(plan.get("calls"), list) or not plan["calls"]:
        raise PlanError("plan has no calls")
    summary = plan.get("summary") or {}
    if summary.get("ok") is not True or summary.get("problems"):
        raise PlanError(f"plan summary is not ok: {summary.get('problems')}")
    for call in plan["calls"]:
        if not isinstance(call, dict) or not isinstance(call.get("args"), dict):
            raise PlanError("every call needs an args object")
    first = plan["calls"][0]
    if first.get("tool") != "investigation_start":
        raise PlanError("first call must be investigation_start")
    inv = first["args"].get("investigation_id", "")
    if not _is_quarantine(inv):
        raise PlanError(f"target {inv!r} is not a quarantine investigation")
    seen = set()
    for call in plan["calls"][1:]:
        if call.get("tool") != "investigation_store":
            raise PlanError(f"unexpected tool {call.get('tool')!r}")
        args = call["args"]
        if args.get("investigation_id") != inv:
            raise PlanError("a call targets a different investigation than the plan's quarantine")
        meta = args.get("metadata")
        key = meta.get("idempotency_key") if isinstance(meta, dict) else None
        if not key:
            raise PlanError("a store has no idempotency_key")
        if key in seen:
            raise PlanError(f"duplicate idempotency key {key}")
        seen.add(key)
        if any(not _PLACEHOLDER.match(str(ref)) for ref in args.get("derived_from") or []):
            raise PlanError(f"{key}: derived_from may only hold <finding id of KEY> placeholders")
        if args.get("evidence_provenance_tier") == "deterministic_derived" and len(args.get("derived_from") or []) != 1:
            raise PlanError(f"{key}: a grade must cite exactly one claim")
    return inv


def _load_ledger(path: str, inv: str) -> dict:
    ledger = {"investigation": inv, "stored": {}, "inflight": {}, "promoted": {}}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            ledger.update(json.load(fh))
        if ledger["investigation"] != inv:
            raise PlanError(f"ledger belongs to {ledger['investigation']!r}, not {inv!r}")
    return ledger


def _save(path: str, ledger: dict) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(ledger, fh, indent=1)
    os.replace(tmp, path)


def _hash(args: dict) -> str:
    return hashlib.sha256(json.dumps(args, sort_keys=True).encode()).hexdigest()


def _recover(ledger: dict, path: str, find: Optional[Callable[[str, str], Any]]) -> list:
    """Settle write-ahead markers: adopt a store that landed, else drop the marker (it is stored again)."""
    adopted = []
    for slot, mark in list(ledger["inflight"].items()):
        if find is None:
            raise PlanError(f"{slot} was in flight when a run died and no find() was given to check whether it landed")
        landed = find(mark["investigation_id"], mark["key"])
        if landed:
            ledger[mark["table"]][mark["key"]] = {"id": str(landed), "hash": mark["hash"]}
            adopted.append(mark["key"])
        del ledger["inflight"][slot]
        _save(path, ledger)
    return adopted


def _store_once(ledger: dict, path: str, table: str, key: str, args: dict, store: Callable[..., Any]) -> str:
    slot = f"{table}:{key}"
    ledger["inflight"][slot] = {"investigation_id": args["investigation_id"], "key": key, "table": table,
                                "hash": _hash(args)}
    _save(path, ledger)
    finding_id = str(store(**args))
    ledger[table][key] = {"id": finding_id, "hash": _hash(args)}
    del ledger["inflight"][slot]
    _save(path, ledger)
    return finding_id


def _placeholder_key(call_args: dict) -> Optional[str]:
    refs = call_args.get("derived_from") or []
    m = _PLACEHOLDER.match(refs[0]) if refs else None
    return m["key"] if m else None


def execute(plan: dict, ledger_path: str, store: Callable[..., Any], *,
            start: Optional[Callable[..., Any]] = None, find: Optional[Callable[[str, str], Any]] = None) -> dict:
    """Run the plan's calls once each. `store(**args)` returns the finding id; `find(investigation_id, key)`
    returns the id of an earlier store with that key, or None."""
    inv = check_plan(plan)
    ledger = _load_ledger(ledger_path, inv)
    out = {"investigation_id": inv, "stored": [], "existing": [], "adopted": _recover(ledger, ledger_path, find),
           "refused": []}
    if start is not None:
        start(**plan["calls"][0]["args"])
    for call in plan["calls"][1:]:
        args = dict(call["args"])
        key = args["metadata"]["idempotency_key"]
        if key in ledger["stored"]:
            if ledger["stored"][key]["hash"] != _hash(args):
                raise PlanError(f"{key} changed since it was stored in quarantine")
            out["existing"].append(key)
            continue
        h = _hash(args)
        refs = []
        for ref in args.get("derived_from") or []:
            parent = ledger["stored"].get(_PLACEHOLDER.match(ref)["key"])
            if parent is not None:
                refs.append(parent["id"])
        if len(refs) != len(args.get("derived_from") or []):
            out["refused"].append({"key": key, "why": "grade names a claim that was not stored"})
            continue
        if refs:
            args["derived_from"] = refs
        ledger["inflight"][f"stored:{key}"] = {"investigation_id": inv, "key": key, "table": "stored", "hash": h}
        _save(ledger_path, ledger)
        finding_id = str(store(**args))
        ledger["stored"][key] = {"id": finding_id, "hash": h}
        del ledger["inflight"][f"stored:{key}"]
        _save(ledger_path, ledger)
        out["stored"].append(key)
    return out


def _grader_sha(grade_args: dict) -> Any:
    receipt = grade_args["metadata"].get("receipt")
    return receipt.get("grader_sha256") if isinstance(receipt, dict) else None


def promote(plan: dict, ledger_path: str, store: Callable[..., Any], trusted_investigation: str, *,
            gate: Callable[[Any], Optional[str]], start: Optional[Callable[..., Any]] = None,
            find: Optional[Callable[[str, str], Any]] = None) -> dict:
    """Copy each claim whose grades ALL passed into `trusted_investigation` with one grade. Needs `execute` first;
    acts only on content the ledger holds a matching hash for. `gate(sha256)` returns why a grader's grades may not
    promote, or None (see cairn_grader_gate.sha_gate); a grade that names no grader does not promote."""
    inv = check_plan(plan)
    if _is_quarantine(trusted_investigation):
        raise PlanError("promotion target must not be a quarantine investigation")
    ledger = _load_ledger(ledger_path, inv)
    out = {"promoted": [], "existing": [], "skipped": [], "adopted": _recover(ledger, ledger_path, find)}
    calls = [c["args"] for c in plan["calls"][1:]]
    grades: dict = {}
    for a in calls:
        if a.get("evidence_provenance_tier") == "deterministic_derived":
            grades.setdefault(_placeholder_key(a), []).append(a)
    started = False
    for claim in calls:
        if claim.get("evidence_provenance_tier") != "model_asserted":
            continue
        ckey = claim["metadata"]["idempotency_key"]
        mine = grades.get(ckey, [])
        pkey = f"promoted:{ckey}"
        if not mine:
            out["skipped"].append({"key": ckey, "why": "no grade"})
            continue
        bad = [a["metadata"].get("result") for a in mine if a["metadata"].get("result") != "pass"]
        if bad:
            out["skipped"].append({"key": ckey, "why": f"grade result {bad[0]!r}"})
            continue
        shut = [why for a in mine if (why := gate(_grader_sha(a)))]
        if shut:
            out["skipped"].append({"key": ckey, "why": f"grader does not qualify: {shut[0]}"})
            continue
        gkey = f"promoted:{mine[0]['metadata']['idempotency_key']}"
        if pkey in ledger["promoted"] and gkey in ledger["promoted"]:
            out["existing"].append(ckey)
            continue
        if not all((ledger["stored"].get(a["metadata"]["idempotency_key"]) or {}).get("hash") == _hash(a)
                   for a in [claim, *mine]):
            out["skipped"].append({"key": ckey, "why": "claim or grade not in quarantine as planned"})
            continue
        if not started and start is not None:
            start(investigation_id=trusted_investigation, title="BMA360 review: graded claims",
                  context="Claims promoted from a quarantine run after every deterministic grade passed.")
            started = True
        meta = {k: v for k, v in claim["metadata"].items() if k != "idempotency_key"}
        meta.update({"promoted_from": f"{inv}:{ledger['stored'][ckey]['id']}", "idempotency_key": pkey})
        cid = ledger["promoted"].get(pkey, {}).get("id") or _store_once(
            ledger, ledger_path, "promoted", pkey,
            {"investigation_id": trusted_investigation, "finding_type": "observed", "text": claim["text"],
             "source": claim["source"], "confidence": "medium", "evidence_provenance_tier": "model_asserted",
             "metadata": meta}, store)
        g = mine[0]
        if gkey not in ledger["promoted"]:
            _store_once(ledger, ledger_path, "promoted", gkey,
                        {"investigation_id": trusted_investigation, "finding_type": "observed", "text": g["text"],
                         "source": g["source"], "confidence": "high",
                         "evidence_provenance_tier": "deterministic_derived", "derived_from": [cid],
                         "metadata": {**g["metadata"], "idempotency_key": gkey}}, store)
        out["promoted"].append(ckey)
    return out


def withdraw(ledger_path: str, resolve: Callable[..., Any], trusted_investigation: str, *, reason: str) -> list:
    """Take back everything this ledger promoted: each finding is resolved `superseded` (Loci keeps the text and
    marks it not to be relied on) and moves to `ledger["withdrawn"]`. The ledger is saved after each one, so a rerun
    goes on where a crash stopped. Returns the finding ids."""
    with open(ledger_path, encoding="utf-8") as fh:
        ledger = json.load(fh)
    done = []
    for key in sorted(ledger.get("promoted") or {}):
        finding_id = ledger["promoted"][key]["id"]
        resolve(investigation_id=trusted_investigation, finding_id=finding_id, resolution="superseded")
        ledger.setdefault("withdrawn", {})[key] = {"id": finding_id, "reason": reason[:300]}
        del ledger["promoted"][key]
        _save(ledger_path, ledger)
        done.append(finding_id)
    return done


def _context(value: Any) -> str:
    """investigation_start wants a string, and the live MCP layer turns a string that is JSON text back into a
    non-string (then refuses it). So any context that parses as JSON goes out as `context: <text>`."""
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True)
    try:
        json.loads(text)
    except ValueError:
        return text
    return f"context: {text}"


def main(argv: Optional[list] = None) -> int:
    import argparse
    from loci_litellm.loci_mcp_transport import LociMcp

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--trusted", help="trusted investigation to promote passing claims into")
    ap.add_argument("--lock", help="graders.lock; required with --trusted: only a qualifying grader promotes")
    ap.add_argument("--url", default="http://127.0.0.1:8000/mcp")
    ns = ap.parse_args(argv)
    if ns.trusted and not ns.lock:
        ap.error("--trusted needs --lock: a claim is promoted only on grades from a sealed, attacked grader")
    gate = sha_gate(ns.lock) if ns.trusted else None
    plan = load_plan(ns.plan)
    client = LociMcp(ns.url)
    result = {"execute": execute(plan, ns.ledger, client.store,
                                 start=lambda **a: client.start(a["investigation_id"], "BMA360 review quarantine",
                                                                _context(a.get("context", ""))),
                                 find=client.find_by_key)}
    if ns.trusted:
        result["promote"] = promote(plan, ns.ledger, client.store, ns.trusted, gate=gate,
                                    start=lambda **a: client.start(a["investigation_id"], a["title"], a["context"]),
                                    find=client.find_by_key)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
