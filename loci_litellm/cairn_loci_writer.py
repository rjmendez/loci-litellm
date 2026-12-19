"""Cairn facts -> Loci findings writer.

Cairn (an external multi-agent runner, run unmodified; none of its code is here) keeps its graph in SQLite. This
module reads a COPY of that file read-only and hands each fact to an injected `store` callable that writes one
Loci finding (`investigation_store`). It never imports Loci, so the caller binds the real transport.

Rules:
  * A Cairn fact is model output: it is always stored `model_asserted`. A grade never upgrades it; a grade is a
    separate finding that cites the fact, with tier `human_authored` or `deterministic_derived`. A
    `tool_verified` grade needs `receipt_ids` from the audit log, else the write is refused.
  * Default deny: a run is written only when its manifest says `{"project": ..., "shareable": true}`. A restricted
    run (data that no shared or hosted Loci may hold) raises `RestrictedRun` before any Loci call (the CLI
    opens the Loci connection only after the manifest, secret and ledger checks pass).
  * Fact text with a secret (loci_litellm.redact.redact_secrets changes it) is refused, not stored redacted.
  * Write-ahead: the ledger records an `inflight` marker BEFORE each store. If a run died or timed out between
    the store and the ledger save, the next run asks Loci (`find(key)`) whether the finding landed and adopts it
    instead of storing it twice. Without a `find` callable the marker is dropped and the fact is stored again.
  * Loci has no idempotency, so a ledger (JSON file, saved atomically after EVERY write) holds one key per stored
    fact: sha256(project, fact, sha256(description), parent finding ids). A rerun stores nothing; a changed
    description or a superseded parent stores a new finding and resolves the old one as superseded. A crash
    between the store and the resolve leaves the resolve in the ledger's `pending_resolve`; the next run retries it.
  * Every string that leaves (text, intent creator/worker/id, run info) is checked for secrets first.
  * Facts go in dependency order (a fact's `derived_from` holds the Loci ids of its source facts).

    python -m loci_litellm.cairn_loci_writer --db cairn.sqlite --project proj_004 --manifest shareable.json \
        --ledger ledger.json --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import time
from urllib.parse import quote
from typing import Any, Callable, Optional

from loci_litellm.redact import redact_secrets

INVESTIGATION_ID = "cairn-trials"
FACT_TIER = "model_asserted"
GRADE_TIERS = ("human_authored", "deterministic_derived", "tool_verified")

__all__ = ["RestrictedRun", "SecretInFact", "fact_key", "load_facts", "retract", "run", "main"]


class RestrictedRun(RuntimeError):
    """The run is not marked shareable; nothing was written."""


class SecretInFact(ValueError):
    """A fact's text matches a secret pattern; nothing was written for it."""


_ALREADY_RESOLVED = re.compile(r"already\s+(been\s+)?(resolved|superseded|retracted)", re.IGNORECASE)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fact_key(project: str, fact: str, description: str, grade_tier: str = "ungraded") -> str:
    return _sha("|".join([project, fact, _sha(description), grade_tier]))[:32]


def load_facts(db_path: str, project: str) -> list:
    """Facts of the project in dependency order: [{id, description, intent, creator, worker, sources}].
    origin and goal are Cairn bookkeeping, not findings, and are left out."""
    conn = sqlite3.connect("file:" + quote(os.path.abspath(db_path).replace("\\", "/")) + "?mode=ro", uri=True)
    try:
        facts = dict(conn.execute("select id, description from facts where project_id=?", (project,)).fetchall())
        intents: dict = {}
        for row in conn.execute(
                "select id, to_fact_id, creator, worker from intents where project_id=? and to_fact_id is not null "
                "order by id", (project,)):
            intents.setdefault(row[1], []).append(row)
        sources: dict = {}
        for iid, fid in conn.execute("select intent_id, fact_id from intent_sources where project_id=?", (project,)):
            sources.setdefault(iid, []).append(fid)
    finally:
        conn.close()
    items = {}
    for fid, description in facts.items():
        if fid in ("origin", "goal"):
            continue
        rows = intents.get(fid, [])
        row = rows[0] if rows else None                   # the lowest intent id names the fact; sources are the union
        iid = row[0] if row else None
        deps = sorted({s for r in rows for s in sources.get(r[0], []) if s not in ("origin", "goal")})
        unknown = [s for s in deps if s not in facts]
        deps = [s for s in deps if s in facts]            # a source fact of another project is not a parent
        items[fid] = {"id": fid, "description": description or "", "intent": iid, "creator": row[2] if row else None,
                      "worker": row[3] if row else None, "sources": deps,
                      "unknown_sources": unknown}
    ordered: list = []
    seen: set = set()
    for root in sorted(items):                                # iterative DFS: a deep chain must not hit the recursion limit
        if root in seen:
            continue
        stack = [(root, iter(items[root]["sources"]))]
        on_path = {root}
        while stack:
            fid, deps = stack[-1]
            for dep in deps:
                if dep in on_path:
                    raise ValueError(f"cycle in Cairn facts at {dep}")
                if dep not in seen and dep in items:
                    stack.append((dep, iter(items[dep]["sources"])))
                    on_path.add(dep)
                    break
            else:
                stack.pop()
                on_path.discard(fid)
                seen.add(fid)
                ordered.append(items[fid])
    return ordered




def _load_json(path: str, default: Any) -> Any:
    try:
        with open(path, encoding="utf-8-sig") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return default


def _load_ledger(path: str) -> dict:
    try:
        data = _load_json(path, None)
    except ValueError as exc:
        raise ValueError(f"ledger {path} is not valid JSON ({exc}); fix or move it, nothing written") from exc
    if data is None:
        data = {}
    if not isinstance(data, dict) or not all(isinstance(data.get(k, {}), dict) for k in ("facts", "grades")) \
            or not isinstance(data.get("pending_resolve", []), list):
        raise ValueError(f"ledger {path} has the wrong shape; fix or move it, nothing written")
    data.setdefault("facts", {})
    data.setdefault("grades", {})
    data.setdefault("pending_resolve", [])
    if not isinstance(data.get("inflight", {}), dict):
        raise ValueError(f"ledger {path} has the wrong shape; fix or move it, nothing written")
    data.setdefault("inflight", {})
    return data


def _save_ledger(path: str, ledger: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(ledger, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def _retire(resolve: Callable[..., Any], finding_id: str) -> None:
    try:
        resolve(investigation_id=INVESTIGATION_ID, finding_id=finding_id, resolution="superseded")
    except Exception as exc:
        if not _ALREADY_RESOLVED.search(str(exc)):              # only Loci's own "already resolved" counts as done
            raise


def retract(ledger_path: str, resolve: Callable[..., Any], *, project: str, reason: str,
            fact_ids: Optional[list] = None, now: Callable[[], float] = time.time) -> dict:
    """Withdraw what this ledger stored: resolve each fact finding and its grade finding as `superseded` (Loci
    marks such findings "do not rely on it" in recall) and move the entries to `ledger["retracted"]` with the
    reason and time. `fact_ids=None` retracts the whole project. Crash-safe: the finding ids go to
    `pending_resolve` and the ledger is saved BEFORE any resolve, so a rerun finishes the job. Loci keeps the
    finding text (it is append-only); this removes it from recall, it does not erase it.
    Returns {"facts": [...], "findings": [...ids...]}."""
    ledger = _load_ledger(ledger_path)
    if ledger.get("project") not in (None, project):
        raise ValueError(f"ledger {ledger_path} belongs to project {ledger['project']!r}, not {project!r}; nothing retracted")
    wanted = sorted(set(ledger["facts"]) | set(ledger["grades"])) if fact_ids is None else \
        sorted(f for f in set(fact_ids) if f in ledger["facts"] or f in ledger["grades"])
    findings: list = []
    retracted = ledger.setdefault("retracted", {})
    for fact_id in wanted:
        ids = [e["finding_id"] for e in (ledger["facts"].pop(fact_id, None), ledger["grades"].pop(fact_id, None)) if e]
        ledger["pending_resolve"].extend(i for i in ids if i not in ledger["pending_resolve"])
        earlier = retracted.get(fact_id, {}).get("findings", [])
        retracted[fact_id] = {"at": now(), "reason": reason[:300], "findings": earlier + [i for i in ids if i not in earlier]}
        findings.extend(ids)
    if wanted:
        _save_ledger(ledger_path, ledger)                       # the plan is on disk before the first resolve
    for finding_id in list(ledger["pending_resolve"]):
        _retire(resolve, finding_id)
        ledger["pending_resolve"].remove(finding_id)
        _save_ledger(ledger_path, ledger)
    return {"facts": wanted, "findings": findings}


def _strings(value: Any):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def _check_grade(fact: str, grade: Any) -> dict:
    if not isinstance(grade, dict):
        raise ValueError(f"grade for {fact!r} must be an object with tier and quality")
    tier = grade.get("tier")
    if tier not in GRADE_TIERS:
        raise ValueError(f"grade tier for {fact!r} must be one of {GRADE_TIERS}, got {tier!r}")
    quality = grade.get("quality")
    if isinstance(quality, bool) or not isinstance(quality, (int, float)) or not math.isfinite(quality) \
            or not 0.0 <= quality <= 1.0:
        raise ValueError(f"grade quality for {fact!r} must be a number in [0, 1], got {str(quality)[:40]!r}")
    receipts = grade.get("receipt_ids")
    if tier == "tool_verified" and not (isinstance(receipts, list) and receipts
                                        and all(isinstance(r, str) and r and r == r.strip() for r in receipts)):
        raise ValueError(f"a tool_verified grade for {fact!r} needs receipt_ids (a list of audit receipt ids)")
    return {"tier": tier, "quality": float(quality), "receipt_ids": receipts if tier == "tool_verified" else None}


def run(
    db_path: str, project: str, manifest_path: str, ledger_path: str, store: Callable[..., Any], *,
    resolve: Optional[Callable[..., Any]] = None, grades: Optional[dict] = None, dry_run: bool = False,
    run_info: Optional[dict] = None, allow: bool = False, find: Optional[Callable[[str], Any]] = None,
    start: Optional[Callable[[], Any]] = None, receipt_ok: Optional[Callable[[str], bool]] = None,
    guard: Optional[Callable[[list], Optional[str]]] = None,
) -> dict:
    """Store the project's facts. `store(**kwargs)` returns the new Loci finding id; `resolve(investigation_id=...,
    finding_id=..., resolution="superseded")` retires an old one and is required when a fact changed since the
    last run. `allow=True` is the caller's own shareable decision (cairn_pipeline's policy); without it the
    manifest must say so. `grades` is {fact: {"tier": ..., "quality": 0..1, "receipt_ids": [...]}}. `find(key)`
    returns the Loci finding id of an earlier store with that idempotency key, or None. `start()` opens the Loci
    investigation and is called only after every local check passed. `receipt_ok(id)` says whether an audit
    receipt exists; a tool_verified grade with an unknown receipt is refused."""
    manifest = _load_json(manifest_path, {}) if manifest_path else {}
    if not allow and not (isinstance(manifest, dict) and manifest.get("project") == project
                          and manifest.get("shareable") is True):
        raise RestrictedRun(f"{project} is not marked shareable in {manifest_path}; nothing written")
    checked = {fact: _check_grade(fact, grade) for fact, grade in (grades or {}).items()}
    if run_info is not None and not isinstance(run_info, dict):
        raise ValueError("run_info must be a JSON object")
    info = dict(run_info or {})
    facts = load_facts(db_path, project)
    if guard is not None and (reason := guard(facts)):          # re-checked on the facts this run is about to write
        raise RestrictedRun(f"{project} is restricted ({reason}); nothing written")
    for text in _strings([project, [f"{k}" for k in checked], [g["receipt_ids"] for g in checked.values()]]):
        if redact_secrets(text) != text:
            raise SecretInFact(f"the project name or a grade of {project} matches a secret pattern; nothing written")
    for fact_id, grade in checked.items():
        if grade["tier"] == "tool_verified" and receipt_ok is None:
            raise ValueError(f"grade of {fact_id!r} is tool_verified but no receipt verifier was given; "
                             "a receipt id is not taken on trust")
        if receipt_ok is not None:
            for receipt in grade["receipt_ids"] or []:
                if not receipt_ok(receipt):
                    raise ValueError(f"grade of {fact_id!r} cites receipt {receipt!r}, which the audit log does not know")
    for fact in facts:                      # refuse before the first write: every string that leaves is checked
        for text in _strings([fact["description"], fact["intent"], fact["creator"], fact["worker"], info]):
            if redact_secrets(text) != text:
                raise SecretInFact(f"fact {fact['id']} of {project} (or its intent or run info) matches a secret "
                                   "pattern; nothing written")
    ledger = _load_ledger(ledger_path)
    if ledger.get("project") not in (None, project):
        raise ValueError(f"ledger {ledger_path} belongs to project {ledger['project']!r}, not {project!r}; "
                         "use one ledger per project, nothing written")
    ledger["project"] = project
    stored = ledger["facts"]                # {fact id: {"key": ..., "finding_id": ...}}
    summary: dict = {"dry_run": dry_run, "project": project, "facts": len(facts), "stored": [], "existing": [],
                     "superseded": [], "grades_stored": [], "grades_unstored": [], "adopted": [], "inflight_dropped": [],
                     "ledger_only_facts": sorted(set(stored) - {f["id"] for f in facts}),
                     "grades_retired": [],
                     "unknown_sources": {f["id"]: f["unknown_sources"] for f in facts if f["unknown_sources"]}}

    def save() -> None:
        if not dry_run:
            _save_ledger(ledger_path, ledger)

    def retire(finding_id: str) -> None:
        _retire(resolve, finding_id)

    if not dry_run and resolve is None and (ledger["pending_resolve"] or any(
            mark.get("prior") for mark in ledger["inflight"].values()) or any(
            stored.get(f["id"]) and stored[f["id"]]["key"] != _key_of(project, f, stored) for f in facts)):
        raise ValueError("a stored fact changed and resolve is None; pass resolve so the old finding is retired")
    if not dry_run and start is not None:
        start()                                                 # only now: every local check has passed
    if not dry_run:
        for finding_id in list(ledger["pending_resolve"]):      # a crash between store and resolve last time
            retire(finding_id)
            ledger["pending_resolve"].remove(finding_id)
            save()
        for slot, mark in sorted(ledger["inflight"].items()):   # a store that may or may not have landed
            landed = find(mark["key"]) if find is not None else None
            if landed and any(landed in entry.get("findings", []) for entry in ledger.get("retracted", {}).values()):
                landed = None              # a finding we retracted is not the store that was in flight: store again
            kind, fact_id = slot.split(":", 1)
            if landed:
                table = ledger["facts"] if kind == "fact" else ledger["grades"]
                if mark.get("prior"):
                    ledger["pending_resolve"].append(mark["prior"])
                table[fact_id] = {"key": mark["key"], "finding_id": landed}
                summary["adopted"].append(slot)
            else:
                summary["inflight_dropped"].append(slot)           # not found in Loci: stored again below
            del ledger["inflight"][slot]
            save()
        for finding_id in list(ledger["pending_resolve"]):
            retire(finding_id)
            ledger["pending_resolve"].remove(finding_id)
            save()
    for fact in facts:
        key = _key_of(project, fact, stored)
        prior = stored.get(fact["id"])
        if prior and prior["key"] == key:
            summary["existing"].append(fact["id"])
            continue
        if dry_run:
            summary["stored"].append(fact["id"])
            if prior:
                summary["superseded"].append(fact["id"])
            stored[fact["id"]] = {"key": key, "finding_id": "(planned)"}     # so children plan too; never saved
            continue
        parents = [stored[s]["finding_id"] for s in fact["sources"] if s in stored]
        ledger["inflight"][f"fact:{fact['id']}"] = {"key": key, "prior": prior["finding_id"] if prior else None}
        save()                                                  # write-ahead: a store that dies midway is findable
        finding_id = store(
            investigation_id=INVESTIGATION_ID, finding_type="inferred", text=fact["description"],
            source=f"cairn:{project}/{fact['id']}", authored_by="cairn-writer",
            evidence_provenance_tier=FACT_TIER, derived_from=parents or None,
            tags=f"cairn,{project},ungraded",
            metadata={"cairn": {"project_id": project, "fact_id": fact["id"], "intent_id": fact["intent"],
                                "intent_creator": fact["creator"], "intent_worker": fact["worker"],
                                "source_fact_ids": fact["sources"], "idempotency_key": key, **info}},
        )
        stored[fact["id"]] = {"key": key, "finding_id": finding_id}
        del ledger["inflight"][f"fact:{fact['id']}"]
        if prior:
            ledger["pending_resolve"].append(prior["finding_id"])
        save()                                                  # the new id is on disk before anything else runs
        if prior:
            retire(prior["finding_id"])
            ledger["pending_resolve"].remove(prior["finding_id"])
            save()
            summary["superseded"].append(fact["id"])
        summary["stored"].append(fact["id"])
    for fact_id in sorted(f for f, g in list(ledger["grades"].items())    # the fact changed; nothing grades the new text
                          if f not in checked and f in stored and g.get("fact_key") not in (None, stored[f]["key"])
                          or f in summary["superseded"] and f not in checked):
        old = ledger["grades"].pop(fact_id, None)
        if dry_run:
            summary["grades_retired"].append(fact_id)
        if old and not dry_run:
            ledger["pending_resolve"].append(old["finding_id"])
            save()
            retire(old["finding_id"])
            ledger["pending_resolve"].remove(old["finding_id"])
            save()
            summary["grades_retired"].append(fact_id)
    for fact_id, grade in sorted(checked.items()):
        if fact_id not in stored:
            summary["grades_unstored"].append(fact_id)
            continue
        gkey = fact_key(project, fact_id, stored[fact_id]["key"],
                        f"{grade['tier']}:{grade['quality']!r}:{','.join(grade['receipt_ids'] or [])}")
        prior_grade = ledger["grades"].get(fact_id)
        if prior_grade and prior_grade["key"] == gkey:
            continue
        if dry_run:
            summary["grades_stored"].append(fact_id)
            continue
        extra = {"receipt_ids": grade["receipt_ids"]} if grade["tier"] == "tool_verified" else {}
        # Loci's store gate reads receipt_ids from the TOP of metadata, so cite them there too
        top = {"receipt_ids": grade["receipt_ids"]} if grade["tier"] == "tool_verified" else {}
        ledger["inflight"][f"grade:{fact_id}"] = {"key": gkey, "prior": prior_grade["finding_id"] if prior_grade else None}
        save()
        grade_id = store(
            investigation_id=INVESTIGATION_ID, finding_type="observed",
            text=f"Grade of Cairn fact {project}/{fact_id}: {grade['quality']}",
            source=f"cairn-grade:{project}/{fact_id}", authored_by="cairn-writer",
            evidence_provenance_tier=grade["tier"], derived_from=[stored[fact_id]["finding_id"]],
            numeric_confidence=grade["quality"], tags=f"cairn,{project},grade",
            metadata={**top, "cairn_grade": {"project_id": project, "fact_id": fact_id, "idempotency_key": gkey, **extra}},
        )
        ledger["grades"][fact_id] = {"key": gkey, "finding_id": grade_id, "fact_key": stored[fact_id]["key"]}
        del ledger["inflight"][f"grade:{fact_id}"]
        if prior_grade:
            ledger["pending_resolve"].append(prior_grade["finding_id"])
        save()
        if prior_grade:
            retire(prior_grade["finding_id"])
            ledger["pending_resolve"].remove(prior_grade["finding_id"])
            save()
        summary["grades_stored"].append(fact_id)
    return summary


def _key_of(project: str, fact: dict, stored: dict) -> str:
    """The idempotency key of a fact: its text plus the Loci ids of its parents, so a superseded parent
    restages the child (whose derived_from would otherwise point at a resolved finding)."""
    parents = ",".join(stored[s]["finding_id"] for s in fact["sources"] if s in stored)
    return fact_key(project, fact["id"], fact["description"], "ungraded" + (f"+{parents}" if parents else ""))


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m loci_litellm.cairn_loci_writer", description=__doc__.split("\n\n")[0])
    parser.add_argument("--db", required=True, help="copy of Cairn's SQLite")
    parser.add_argument("--project", required=True)
    parser.add_argument("--manifest", required=True, help='{"project": ..., "shareable": true}')
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--grades", help='grades json: {"fact": {"tier": ..., "quality": 0..1, "receipt_ids": [...]}}')
    parser.add_argument("--run-info", help='json object added to every fact\'s metadata (worker image, models, ...)')
    parser.add_argument("--loci-url", help="Loci MCP URL to write to (a local server, e.g. http://127.0.0.1:8000/mcp)")
    parser.add_argument("--allow-remote-loci", action="store_true", help="allow a non-local --loci-url")
    parser.add_argument("--dry-run", action="store_true", help="plan only; no Loci call, no ledger write")
    args = parser.parse_args(argv)
    if not args.dry_run and not args.loci_url:
        parser.error("give --loci-url to write, or --dry-run to plan")
    if args.grades:
        with open(args.grades, encoding="utf-8-sig") as handle:     # a missing grades file is an error, not "no grades"
            grades = json.load(handle)
    else:
        grades = {}
    run_info = json.loads(args.run_info) if args.run_info else None
    if run_info is not None and not isinstance(run_info, dict):
        parser.error("--run-info must be a JSON object")
    start = find = receipt_ok = None
    if args.dry_run:
        store, resolve = (lambda **_: None), None
    else:
        from urllib.parse import urlparse
        host = urlparse(args.loci_url).hostname or ""
        if host not in ("127.0.0.1", "localhost", "::1") and not args.allow_remote_loci:
            parser.error(f"--loci-url host {host!r} is not local; pass --allow-remote-loci if that is intended")
        from loci_litellm.loci_mcp_transport import LociMcp
        client = LociMcp(args.loci_url)
        store, resolve, find = client.store, client.resolve, (lambda key: client.find_by_key(INVESTIGATION_ID, key))
        start = lambda: client.start(INVESTIGATION_ID, "Cairn trial facts",
                                     "Facts from Cairn runs, stored model_asserted; grades are separate findings.")
        receipt_ok = lambda receipt: client.receipt_evidence(INVESTIGATION_ID, receipt)
    print(json.dumps(run(args.db, args.project, args.manifest, args.ledger, store, resolve=resolve, grades=grades,
                         dry_run=args.dry_run, run_info=run_info, find=find, start=start, receipt_ok=receipt_ok), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
