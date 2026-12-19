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
  * promotion copies ONLY claims whose grade result is `pass` into the trusted investigation: the claim is stored
    `model_asserted` there and its grade is stored `deterministic_derived` citing it (Loci requires the evidence
    to live in the same investigation). A failed or unverifiable claim never leaves quarantine.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Optional

QUARANTINE_PREFIX = "q__"
_PLACEHOLDER = re.compile(r"^<finding id of (?P<key>.+)>$")

__all__ = ["PlanError", "load_plan", "execute", "promote", "main"]


class PlanError(ValueError):
    """The plan is not safe to execute; nothing was written."""


def load_plan(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        plan = json.load(fh)
    check_plan(plan)
    return plan


def check_plan(plan: Any) -> str:
    """Validate the plan; returns the quarantine investigation id."""
    if not isinstance(plan, dict) or not isinstance(plan.get("calls"), list) or not plan["calls"]:
        raise PlanError("plan has no calls")
    summary = plan.get("summary") or {}
    if summary.get("ok") is not True or summary.get("problems"):
        raise PlanError(f"plan summary is not ok: {summary.get('problems')}")
    first = plan["calls"][0]
    if first.get("tool") != "investigation_start":
        raise PlanError("first call must be investigation_start")
    inv = first["args"].get("investigation_id", "")
    if not inv.startswith(QUARANTINE_PREFIX):
        raise PlanError(f"target {inv!r} is not a quarantine investigation")
    seen = set()
    for call in plan["calls"][1:]:
        if call.get("tool") != "investigation_store":
            raise PlanError(f"unexpected tool {call.get('tool')!r}")
        args = call["args"]
        if args.get("investigation_id") != inv:
            raise PlanError("a call targets a different investigation than the plan's quarantine")
        key = (args.get("metadata") or {}).get("idempotency_key")
        if not key:
            raise PlanError("a store has no idempotency_key")
        if key in seen:
            raise PlanError(f"duplicate idempotency key {key}")
        seen.add(key)
    return inv


def _load_ledger(path: str) -> dict:
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        data.setdefault("stored", {})
        data.setdefault("inflight", {})
        data.setdefault("promoted", {})
        return data
    return {"stored": {}, "inflight": {}, "promoted": {}}


def _save(path: str, ledger: dict) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(ledger, fh, indent=1)
    os.replace(tmp, path)


def execute(plan: dict, ledger_path: str, store: Callable[..., Any], *,
            start: Optional[Callable[..., Any]] = None, find: Optional[Callable[[str, str], Any]] = None) -> dict:
    """Run the plan's calls once each. `store(**args)` returns the finding id; `find(investigation_id, key)`
    returns the id of an earlier store with that key, or None."""
    inv = check_plan(plan)
    ledger = _load_ledger(ledger_path)
    out = {"investigation_id": inv, "stored": [], "existing": [], "adopted": [], "refused": []}
    for key, mark in list(ledger["inflight"].items()):          # a store that may have landed before a crash
        landed = find(inv, key) if find else None
        if landed:
            ledger["stored"][key] = landed
            out["adopted"].append(key)
        del ledger["inflight"][key]
        _save(ledger_path, ledger)
    if start is not None:
        start(**plan["calls"][0]["args"])
    for call in plan["calls"][1:]:
        args = dict(call["args"])
        key = args["metadata"]["idempotency_key"]
        if key in ledger["stored"]:
            out["existing"].append(key)
            continue
        refs = []
        dangling = False
        for ref in args.get("derived_from") or []:
            m = _PLACEHOLDER.match(ref)
            if not m:
                refs.append(ref)
                continue
            parent = ledger["stored"].get(m["key"])
            if parent is None:
                dangling = True
            else:
                refs.append(parent)
        if dangling:
            out["refused"].append({"key": key, "why": "grade names a claim that was not stored"})
            continue
        if refs:
            args["derived_from"] = refs
        ledger["inflight"][key] = {"source": args.get("source")}
        _save(ledger_path, ledger)
        finding_id = store(**args)
        ledger["stored"][key] = finding_id
        del ledger["inflight"][key]
        _save(ledger_path, ledger)
        out["stored"].append(key)
    return out


def promote(plan: dict, ledger_path: str, store: Callable[..., Any], trusted_investigation: str, *,
            start: Optional[Callable[..., Any]] = None) -> dict:
    """Copy each claim whose grade passed into `trusted_investigation` with its grade. Needs `execute` first."""
    check_plan(plan)
    if trusted_investigation.lower().startswith(QUARANTINE_PREFIX):
        raise PlanError("promotion target must not be a quarantine investigation")
    ledger = _load_ledger(ledger_path)
    calls = plan["calls"][1:]
    claims = {c["args"]["metadata"]["idempotency_key"]: c["args"] for c in calls
              if c["args"].get("evidence_provenance_tier") == "model_asserted"}
    out = {"promoted": [], "existing": [], "skipped": []}
    if start is not None:
        start(investigation_id=trusted_investigation, title="BMA360 review: graded claims",
              context="Claims promoted from a quarantine run after a deterministic grade passed.")
    for call in calls:
        grade = call["args"]
        if grade.get("evidence_provenance_tier") != "deterministic_derived":
            continue
        gkey = grade["metadata"]["idempotency_key"]
        ref = _PLACEHOLDER.match((grade.get("derived_from") or [""])[0])
        claim = claims.get(ref["key"]) if ref else None
        if claim is None or ref["key"] not in ledger["stored"] or gkey not in ledger["stored"]:
            out["skipped"].append({"key": gkey, "why": "claim or grade not in quarantine"})
            continue
        if grade["metadata"].get("result") != "pass":
            out["skipped"].append({"key": gkey, "why": f"grade result {grade['metadata'].get('result')!r}"})
            continue
        if gkey in ledger["promoted"]:
            out["existing"].append(gkey)
            continue
        meta = {k: v for k, v in claim["metadata"].items() if k != "idempotency_key"}
        meta.update({"promoted_from": f"{claim['investigation_id']}:{ledger['stored'][ref['key']]}",
                     "idempotency_key": f"promoted:{ref['key']}"})
        cid = store(investigation_id=trusted_investigation, finding_type="observed", text=claim["text"],
                    source=claim["source"], confidence="medium", evidence_provenance_tier="model_asserted",
                    metadata=meta)
        gid = store(investigation_id=trusted_investigation, finding_type="observed", text=grade["text"],
                    source=grade["source"], confidence="high", evidence_provenance_tier="deterministic_derived",
                    derived_from=[cid], metadata={**grade["metadata"], "idempotency_key": f"promoted:{gkey}"})
        ledger["promoted"][gkey] = {"claim": cid, "grade": gid}
        _save(ledger_path, ledger)
        out["promoted"].append(gkey)
    return out


def main(argv: Optional[list] = None) -> int:
    import argparse
    from loci_litellm.loci_mcp_transport import LociMcp

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--plan", required=True)
    ap.add_argument("--ledger", required=True)
    ap.add_argument("--trusted", help="trusted investigation to promote passing claims into")
    ap.add_argument("--url", default="http://127.0.0.1:8000/mcp")
    ns = ap.parse_args(argv)
    plan = load_plan(ns.plan)
    client = LociMcp(ns.url)
    result = {"execute": execute(plan, ns.ledger, client.store,
                                 start=lambda **a: client.start(a["investigation_id"], "BMA360 review quarantine",
                                                                a.get("context", "")),
                                 find=client.find_by_key)}
    if ns.trusted:
        result["promote"] = promote(plan, ns.ledger, client.store, ns.trusted,
                                    start=lambda **a: client.start(a["investigation_id"], a["title"], a["context"]))
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
