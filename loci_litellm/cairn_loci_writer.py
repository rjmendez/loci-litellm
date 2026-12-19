"""Cairn facts -> Loci findings writer.

Cairn (an external multi-agent runner, run unmodified; none of its code is here) keeps its graph in SQLite. This
module reads a COPY of that file read-only and hands each fact to an injected `store` callable that writes one
Loci finding (`investigation_store`). It never imports Loci, so the caller binds the real transport.

Rules:
  * A Cairn fact is model output: it is always stored `model_asserted`. A grade never upgrades it; a grade is a
    separate finding that cites the fact, with tier `human_authored` or `deterministic_derived`. A
    `tool_verified` grade needs `receipt_ids` from the audit log, else the write is refused.
  * Default deny: a run is written only when its manifest says `{"project": ..., "shareable": true}`. A restricted
    run (data that no shared or hosted Loci may hold) raises `RestrictedRun` before any call.
  * Fact text with a secret (loci_litellm.redact.redact_secrets changes it) is refused, not stored redacted.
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
import sqlite3
import sys
from urllib.parse import quote
from typing import Any, Callable, Optional

from loci_litellm.redact import redact_secrets

INVESTIGATION_ID = "cairn-trials"
FACT_TIER = "model_asserted"
GRADE_TIERS = ("human_authored", "deterministic_derived", "tool_verified")

__all__ = ["RestrictedRun", "SecretInFact", "fact_key", "load_facts", "run", "main"]


class RestrictedRun(RuntimeError):
    """The run is not marked shareable; nothing was written."""


class SecretInFact(ValueError):
    """A fact's text matches a secret pattern; nothing was written for it."""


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
        intents = {row[1]: row for row in conn.execute(
            "select id, to_fact_id, creator, worker from intents where project_id=? and to_fact_id is not null",
            (project,))}
        sources: dict = {}
        for iid, fid in conn.execute("select intent_id, fact_id from intent_sources where project_id=?", (project,)):
            sources.setdefault(iid, []).append(fid)
    finally:
        conn.close()
    items = {}
    for fid, description in facts.items():
        if fid in ("origin", "goal"):
            continue
        row = intents.get(fid)
        iid = row[0] if row else None
        deps = [s for s in sources.get(iid, []) if s not in ("origin", "goal")]
        unknown = [s for s in deps if s not in facts]
        deps = [s for s in deps if s in facts]            # a source fact of another project is not a parent
        items[fid] = {"id": fid, "description": description or "", "intent": iid, "creator": row[2] if row else None,
                      "worker": row[3] if row else None, "sources": deps,
                      "unknown_sources": unknown}
    ordered: list = []
    seen: set = set()

    def visit(fid: str, stack: tuple = ()) -> None:
        if fid in seen or fid not in items:
            return
        if fid in stack:
            raise ValueError(f"cycle in Cairn facts at {fid}")
        for dep in items[fid]["sources"]:
            visit(dep, stack + (fid,))
        seen.add(fid)
        ordered.append(items[fid])

    for fid in sorted(items):
        visit(fid)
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
    return data


def _save_ledger(path: str, ledger: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(ledger, handle, sort_keys=True)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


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
                                        and all(isinstance(r, str) and r for r in receipts)):
        raise ValueError(f"a tool_verified grade for {fact!r} needs receipt_ids (a list of audit receipt ids)")
    return {"tier": tier, "quality": float(quality), "receipt_ids": receipts}


def run(
    db_path: str, project: str, manifest_path: str, ledger_path: str, store: Callable[..., Any], *,
    resolve: Optional[Callable[..., Any]] = None, grades: Optional[dict] = None, dry_run: bool = False,
    run_info: Optional[dict] = None, allow: bool = False,
) -> dict:
    """Store the project's facts. `store(**kwargs)` returns the new Loci finding id; `resolve(investigation_id=...,
    finding_id=..., resolution="superseded")` retires an old one and is required when a fact changed since the
    last run. `allow=True` is the caller's own shareable decision (cairn_pipeline's policy); without it the
    manifest must say so. `grades` is {fact: {"tier": ..., "quality": 0..1, "receipt_ids": [...]}}."""
    manifest = _load_json(manifest_path, {}) if manifest_path else {}
    if not allow and not (isinstance(manifest, dict) and manifest.get("project") == project
                          and manifest.get("shareable") is True):
        raise RestrictedRun(f"{project} is not marked shareable in {manifest_path}; nothing written")
    checked = {fact: _check_grade(fact, grade) for fact, grade in (grades or {}).items()}
    info = dict(run_info or {})
    facts = load_facts(db_path, project)
    for fact in facts:                      # refuse before the first write: every string that leaves is checked
        for text in _strings([fact["description"], fact["intent"], fact["creator"], fact["worker"], info]):
            if redact_secrets(text) != text:
                raise SecretInFact(f"fact {fact['id']} of {project} (or its intent or run info) matches a secret "
                                   "pattern; nothing written")
    ledger = _load_ledger(ledger_path)
    stored = ledger["facts"]                # {fact id: {"key": ..., "finding_id": ...}}
    summary: dict = {"dry_run": dry_run, "project": project, "facts": len(facts), "stored": [], "existing": [],
                     "superseded": [], "grades_stored": [], "grades_unstored": [],
                     "unknown_sources": {f["id"]: f["unknown_sources"] for f in facts if f["unknown_sources"]}}

    def save() -> None:
        if not dry_run:
            _save_ledger(ledger_path, ledger)

    def retire(finding_id: str) -> None:
        resolve(investigation_id=INVESTIGATION_ID, finding_id=finding_id, resolution="superseded")

    if not dry_run and resolve is None and (ledger["pending_resolve"] or any(
            stored.get(f["id"]) and stored[f["id"]]["key"] != _key_of(project, f, stored) for f in facts)):
        raise ValueError("a stored fact changed and resolve is None; pass resolve so the old finding is retired")
    if not dry_run:
        for finding_id in list(ledger["pending_resolve"]):      # a crash between store and resolve last time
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
            stored[fact["id"]] = {"key": key, "finding_id": "(planned)"}     # so children plan too; never saved
            continue
        parents = [stored[s]["finding_id"] for s in fact["sources"] if s in stored]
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
        if prior:
            ledger["pending_resolve"].append(prior["finding_id"])
        save()                                                  # the new id is on disk before anything else runs
        if prior:
            retire(prior["finding_id"])
            ledger["pending_resolve"].remove(prior["finding_id"])
            save()
            summary["superseded"].append(fact["id"])
        summary["stored"].append(fact["id"])
    for fact_id, grade in sorted(checked.items()):
        if fact_id not in stored:
            summary["grades_unstored"].append(fact_id)
            continue
        gkey = fact_key(project, fact_id, stored[fact_id]["key"], f"{grade['tier']}:{grade['quality']!r}")
        prior_grade = ledger["grades"].get(fact_id)
        if prior_grade and prior_grade["key"] == gkey:
            continue
        if dry_run:
            summary["grades_stored"].append(fact_id)
            continue
        extra = {"receipt_ids": grade["receipt_ids"]} if grade["tier"] == "tool_verified" else {}
        grade_id = store(
            investigation_id=INVESTIGATION_ID, finding_type="observed",
            text=f"Grade of Cairn fact {project}/{fact_id}: {grade['quality']}",
            source=f"cairn-grade:{project}/{fact_id}", authored_by="cairn-writer",
            evidence_provenance_tier=grade["tier"], derived_from=[stored[fact_id]["finding_id"]],
            numeric_confidence=grade["quality"], tags=f"cairn,{project},grade",
            metadata={"cairn_grade": {"project_id": project, "fact_id": fact_id, "idempotency_key": gkey, **extra}},
        )
        ledger["grades"][fact_id] = {"key": gkey, "finding_id": grade_id}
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
    parser.add_argument("--dry-run", action="store_true", help="plan only; no Loci call, no ledger write")
    args = parser.parse_args(argv)
    if not args.dry_run and not args.loci_url:
        parser.error("give --loci-url to write, or --dry-run to plan")
    grades = _load_json(args.grades, {}) if args.grades else {}
    run_info = json.loads(args.run_info) if args.run_info else None
    if args.dry_run:
        store, resolve = (lambda **_: None), None
    else:
        from loci_litellm.loci_mcp_transport import LociMcp
        client = LociMcp(args.loci_url)
        client.start(INVESTIGATION_ID, "Cairn trial facts", "Facts from Cairn runs, stored model_asserted; grades are separate findings.")
        store, resolve = client.store, client.resolve
    print(json.dumps(run(args.db, args.project, args.manifest, args.ledger, store, resolve=resolve, grades=grades,
                         dry_run=args.dry_run, run_info=run_info), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
