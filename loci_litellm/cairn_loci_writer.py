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
  * Loci has no idempotency, so a ledger (JSON file) holds one key per stored fact:
    sha256(project, fact, sha256(description), grade tier). A rerun stores nothing; a changed description stores
    a new finding and resolves the old one as superseded.
  * Facts go in dependency order (a fact's `derived_from` holds the Loci ids of its source facts).

    python -m loci_litellm.cairn_loci_writer --db cairn.sqlite --project proj_004 --manifest shareable.json \
        --ledger ledger.json --dry-run
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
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
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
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
        items[fid] = {"id": fid, "description": description, "intent": iid, "creator": row[2] if row else None,
                      "worker": row[3] if row else None, "sources": deps}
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


def run(
    db_path: str, project: str, manifest_path: str, ledger_path: str, store: Callable[..., Any], *,
    resolve: Optional[Callable[..., Any]] = None, grades: Optional[dict] = None, dry_run: bool = False,
    run_info: Optional[dict] = None,
) -> dict:
    """Store the project's facts. `store(**kwargs)` returns the new Loci finding id; `resolve(investigation_id=..., finding_id=...,
    resolution="superseded")` retires an old one. `grades` is {fact: {"tier": ..., "quality": 0..1,
    "receipt_ids": [...]}}."""
    manifest = _load_json(manifest_path, {})
    if not (isinstance(manifest, dict) and manifest.get("project") == project and manifest.get("shareable") is True):
        raise RestrictedRun(f"{project} is not marked shareable in {manifest_path}; nothing written")
    grades = grades or {}
    for fact, grade in grades.items():
        tier = grade.get("tier")
        if tier not in GRADE_TIERS:
            raise ValueError(f"grade tier for {fact!r} must be one of {GRADE_TIERS}, got {tier!r}")
        if tier == "tool_verified" and not grade.get("receipt_ids"):
            raise ValueError(f"a tool_verified grade for {fact!r} needs receipt_ids from the audit log")
    facts = load_facts(db_path, project)
    for fact in facts:                      # refuse before the first write, so a run is all or nothing on secrets
        if redact_secrets(fact["description"]) != fact["description"]:
            raise SecretInFact(f"fact {fact['id']} of {project} matches a secret pattern; nothing written")
    ledger = _load_json(ledger_path, {"facts": {}, "grades": {}})
    stored = ledger["facts"]                # {fact id: {"key": ..., "finding_id": ...}}
    summary: dict = {"dry_run": dry_run, "project": project, "facts": len(facts), "stored": [], "existing": [],
                     "superseded": [], "grades_stored": []}
    info = dict(run_info or {})
    for fact in facts:
        key = fact_key(project, fact["id"], fact["description"], "ungraded")
        prior = stored.get(fact["id"])
        if prior and prior["key"] == key:
            summary["existing"].append(fact["id"])
            continue
        if dry_run:
            summary["stored"].append(fact["id"])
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
        if prior and resolve is not None:
            resolve(investigation_id=INVESTIGATION_ID, finding_id=prior["finding_id"], resolution="superseded")
            summary["superseded"].append(fact["id"])
        stored[fact["id"]] = {"key": key, "finding_id": finding_id}
        summary["stored"].append(fact["id"])
    for fact_id, grade in sorted(grades.items()):
        if fact_id not in stored:
            continue
        gkey = fact_key(project, fact_id, stored[fact_id]["key"], grade["tier"] + f":{grade.get('quality')}")
        if ledger["grades"].get(fact_id) == gkey:
            continue
        if dry_run:
            summary["grades_stored"].append(fact_id)
            continue
        extra = {"receipt_ids": grade["receipt_ids"]} if grade["tier"] == "tool_verified" else {}
        store(
            investigation_id=INVESTIGATION_ID, finding_type="observed",
            text=f"Grade of Cairn fact {project}/{fact_id}: {grade.get('quality')}",
            source=f"cairn-grade:{project}/{fact_id}", authored_by="cairn-writer",
            evidence_provenance_tier=grade["tier"], derived_from=[stored[fact_id]["finding_id"]],
            numeric_confidence=grade.get("quality"), tags=f"cairn,{project},grade",
            metadata={"cairn_grade": {"project_id": project, "fact_id": fact_id, "idempotency_key": gkey, **extra}},
        )
        ledger["grades"][fact_id] = gkey
        summary["grades_stored"].append(fact_id)
    if not dry_run:
        with open(ledger_path, "w", encoding="utf-8") as handle:
            json.dump(ledger, handle, sort_keys=True)
    return summary


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m loci_litellm.cairn_loci_writer", description=__doc__.split("\n\n")[0])
    parser.add_argument("--db", required=True, help="copy of Cairn's SQLite")
    parser.add_argument("--project", required=True)
    parser.add_argument("--manifest", required=True, help='{"project": ..., "shareable": true}')
    parser.add_argument("--ledger", required=True)
    parser.add_argument("--dry-run", action="store_true", help="plan only; the only mode this CLI has (no transport bound)")
    args = parser.parse_args(argv)
    if not args.dry_run:
        parser.error("the CLI only plans (--dry-run); bind a store callable and call run() to write")
    print(json.dumps(run(args.db, args.project, args.manifest, args.ledger, store=lambda **_: None, dry_run=True), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
