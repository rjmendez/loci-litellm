"""Offline Cairn labeller: graded Cairn facts become router quality labels.

Cairn (an external multi-agent runner, run unmodified; none of its code is here) keeps its graph in SQLite.
A worker task that concludes an intent produces one fact; every call of that task is one Claude Code session.
Cairn does not grade facts. An operator (a deterministic answer key, or a human check against the code) writes a
grades file, and this labeller turns it into labels the colony router replays (colony_router.LabelFeed).

Inputs, all read-only:
  * a copy of Cairn's SQLite (tables `intents` with to_fact_id, `facts`);
  * `sessions.txt`: one `<claude-code-session-uuid> <intent-id>` line per task, collected from the worker
    container (LiteLLM copies that session into the router row, so rows are keyed by task, not by project);
  * the router's shadow rows (decision and outcome rows);
  * a grades file: {"project": "proj_004", "facts": {"f001": 1.0, "f002": 0.0}}, quality in [0, 1] per fact.

For every graded fact, every (task class, tier, arm) that made at least one successful call in a session of the
intent that produced it gets ONE label with the fact's grade: credit by role, not per call. Reason tasks produce
no fact and get no label. Rows of a client the governor did not verify (`attested_client`) are skipped, because
session ids are caller claims. Attestation proves the caller is some governor-verified client, not that it is
the Cairn worker: a verified client that knows a task's session id can earn labels for it, as with
merge_labeller. All calls of a session count whatever their time. A grade is written once: a changed grade
for an existing label is listed in `labels_regrade_ignored`, never appended; `--include-unattested` is the operator's explicit opt-in and marks each label
`attested: false`. Labels go to `<LOCI_ROUTER_LEARN_DIR>/labels.jsonl` with a deterministic `label_id`, so a
rerun appends nothing it already wrote. `--dry-run` writes nothing.

    python -m loci_litellm.cairn_labeller --db cairn.sqlite --sessions sessions.txt --grades grades.json [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sqlite3
import sys
import time
from typing import Iterable, Optional
from urllib.parse import quote

from loci_litellm.colony_router import DEFAULT_SALT, LABELS_FILE, ROWS_FILE, session_hash
from loci_litellm.fileutil import append_line

__all__ = ["label_id", "load_grades", "load_sessions", "intent_facts", "retract_labels", "run", "main"]


def label_id(project: str, fact: str, task_class: str, tier: str, arm: str) -> str:
    key = "\x00".join(["cairn-label-v1", project, fact, task_class, tier, arm])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def check_grades(project: str, facts: dict) -> tuple:
    """(project, {fact_id: quality}) from an in-memory grades object; same rules as load_grades."""
    if not isinstance(project, str) or not project or not isinstance(facts, dict):
        raise ValueError("grades need a 'project' string and a 'facts' object")
    grades = {}
    for fact, quality in facts.items():
        try:
            good = not isinstance(quality, bool) and isinstance(quality, (int, float)) and \
                math.isfinite(quality) and 0.0 <= quality <= 1.0
        except OverflowError:                              # an integer too large for a float
            good = False
        if not good:
            raise ValueError(f"grade for {fact!r} must be a number in [0, 1], got {str(quality)[:40]!r}")
        grades[str(fact)] = float(quality)
    return project, grades


def load_grades(path: str) -> tuple:
    """(project, {fact_id: quality}). A grade outside [0, 1], or not a number, is an error: a label must not
    be guessed."""
    with open(path, encoding="utf-8-sig") as handle:      # utf-8-sig: PowerShell writes a BOM
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("grades file needs a 'project' string and a 'facts' object")
    return check_grades(data.get("project"), data.get("facts"))


def load_sessions(path: str, salt: str = DEFAULT_SALT, stats: Optional[dict] = None) -> dict:
    """{router session hash: intent id} from sessions.txt; a `reason` task has no intent and is skipped.
    Each id is hashed as written and in lower case (the router hashes the string the client sent). A session that
    appears twice with different intents (compared case-insensitively) is ambiguous: dropped and reported."""
    stats = stats if stats is not None else {}
    stats["sessions_ambiguous"] = []
    with open(path, "rb") as probe:
        head = probe.read(4096)
    if head[:2] in (b"\xff\xfe", b"\xfe\xff") or b"\x00" in head:
        raise ValueError(f"{path} looks like UTF-16 (PowerShell '>' output); write it as UTF-8")
    seen: dict = {}
    raw: dict = {}
    with open(path, encoding="utf-8-sig", errors="replace") as handle:
        for line in handle:
            parts = line.split()
            if len(parts) >= 2 and parts[1] != "reason":
                uuid = parts[0].lower()
                raw.setdefault(uuid, set()).add(parts[0])
                if seen.setdefault(uuid, parts[1]) != parts[1]:
                    stats["sessions_ambiguous"].append(uuid)
    out = {}
    for uuid, intent in seen.items():
        if uuid in stats["sessions_ambiguous"]:
            continue
        for spelling in raw[uuid] | {uuid}:               # the router hashes the id as the client sent it
            out[session_hash(spelling, salt)] = intent
    stats["sessions_loaded"] = len(out)
    return out


def intent_facts(db_path: str, project: str) -> dict:
    """{intent id: fact id it concluded}; open intents (no to_fact_id) and conclusions naming no existing fact
    are left out."""
    conn = sqlite3.connect("file:" + quote(os.path.abspath(db_path).replace("\\", "/")) + "?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "select i.id, i.to_fact_id from intents i join facts f on f.id = i.to_fact_id and f.project_id = i.project_id "
            "where i.project_id=?", (project,)).fetchall()      # a conclusion that names no real fact earns no label
    finally:
        conn.close()
    return {iid: fid for iid, fid in rows if fid}


def _rows(paths: Iterable[str], stats: dict) -> Iterable[dict]:
    for path in paths:
        try:
            handle = open(path, encoding="utf-8", errors="replace")   # a bad byte is an invalid row, not a crash
        except FileNotFoundError:
            stats["rows_files_missing"].append(path)
            continue
        with handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    stats["rows_invalid"] += 1
                    continue
                if isinstance(row, dict):
                    yield row


RETRACTED = ("retracted", False)      # a label_id with a retraction line: it is never written again


def retract_labels(project: str, labels_path: str, reason: str, facts: Optional[Iterable[str]] = None,
                   now: float = 0.0) -> dict:
    """Append a retraction line for every cairn label of `project` (only the given `facts`, or all) that has none.
    The router skips a retracted label when it replays the file and counts one it had already applied
    (`retracted_live`); the evidence leaves the live cells at the next router restart. Returns
    {"retracted": [label ids], "already": n}."""
    wanted = None if facts is None else set(facts)
    labels: dict = {}
    done: set = set()
    try:
        with open(labels_path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(item, dict) or not item.get("label_id"):
                    continue
                if item.get("retract") is True:
                    done.add(item["label_id"])
                elif item.get("kind") == "cairn_label" and item.get("project") == project \
                        and (wanted is None or item.get("fact") in wanted):
                    labels[item["label_id"]] = item.get("fact")
    except FileNotFoundError:
        return {"retracted": [], "already": 0}
    todo = sorted(lid for lid in labels if lid not in done)
    if todo:
        _end_the_partial_line(labels_path)
        stamp = now or time.time()
        for lid in todo:
            append_line(labels_path, json.dumps(
                {"label_id": lid, "retract": True, "kind": "cairn_label_retract", "project": project,
                 "fact": labels[lid], "reason": reason[:300], "ts": stamp}, separators=(",", ":"), sort_keys=True))
    return {"retracted": todo, "already": len(labels) - len(todo)}


def _is_attested(value: object) -> bool:
    """The router writes the client name (a string) or ''/False; the words false/0/no are not a client."""
    if value is True:
        return True
    return isinstance(value, str) and value.strip().lower() not in ("", "false", "0", "no", "none", "null")


def _existing(path: str) -> dict:
    """{label_id: (quality, attested)} of the labels already in the file; unreadable lines are skipped."""
    found: dict = {}
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if isinstance(item, dict) and item.get("label_id"):
                    if item.get("retract") is True:
                        found[item["label_id"]] = RETRACTED
                    elif found.get(item["label_id"]) is not RETRACTED:
                        found[item["label_id"]] = (item.get("quality"), item.get("attested") is True)
    except FileNotFoundError:
        pass
    return found


def _end_the_partial_line(path: str) -> None:
    """A crashed writer can leave a last line with no newline; the next append would glue onto it and both
    labels would be lost. Terminate it first (the half line stays invalid, the new label is whole)."""
    try:
        with open(path, "rb") as handle:
            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                return
            handle.seek(-1, os.SEEK_END)
            if handle.read(1) == b"\n":
                return
    except FileNotFoundError:
        return
    with open(path, "ab") as handle:
        handle.write(b"\n")


def run(
    db_path: str, sessions_path: str, grades_path: str, learn_dir: str, *, dry_run: bool = False,
    include_unattested: bool = False, rows: Optional[list] = None, labels_path: Optional[str] = None,
    salt: str = DEFAULT_SALT, grades: Optional[tuple] = None,
) -> dict:
    """`grades` is an in-memory (project, {fact: quality}) that replaces the grades file."""
    project, grades = grades if grades is not None else load_grades(grades_path)
    sess_stats: dict = {}
    session_intent = load_sessions(sessions_path, salt, sess_stats)
    produced = intent_facts(db_path, project)
    rows = rows or [os.path.join(learn_dir, ROWS_FILE + ".1"), os.path.join(learn_dir, ROWS_FILE)]
    labels_path = labels_path or os.path.join(learn_dir, LABELS_FILE)
    stats: dict = {"rows_read": 0, "rows_invalid": 0, "rows_files_missing": []}
    decisions: dict = {}
    outcomes: list = []
    seen_outcomes: set = set()
    stats["outcomes_duplicate"] = 0
    for row in _rows(rows, stats):
        stats["rows_read"] += 1
        if row.get("kind") == "decision" and row.get("decision_id"):
            decisions[row["decision_id"]] = row
        elif row.get("kind") == "outcome":
            key = (row.get("decision_id"), row.get("call_id"), row.get("ts")) \
                if (row.get("decision_id") or row.get("call_id")) else json.dumps(row, sort_keys=True)
            if key in seen_outcomes:                                      # a row in both .1 and the live file
                stats["outcomes_duplicate"] += 1
                continue
            seen_outcomes.add(key)
            outcomes.append(row)
    summary: dict = {"dry_run": dry_run, "project": project, "graded_facts": len(grades),
                     "calls_joined": 0, "calls_unattested_skipped": 0, "calls_failed": 0,
                     "graded_facts_without_calls": [], "graded_facts_not_in_cairn": sorted(
                         f for f in grades if f not in set(produced.values())),
                     "labels_regrade_ignored": [], "labels_attestation_upgrade_needed": [], "labels_retracted_skipped": 0, "calls_unclassified_skipped": 0,
                     "sessions_loaded": sess_stats["sessions_loaded"], "sessions_ambiguous": sess_stats["sessions_ambiguous"],
                     "sessions_intent_without_fact": sorted({i for i in session_intent.values() if i not in produced}),
                     "sessions_without_calls": 0, "hint": None, "labels_new": 0, "labels_existing": 0, "labels": [], **stats}
    usage: dict = {}   # (fact, task_class, tier, arm) -> [calls, attested]
    matched_sessions: set = set()
    for row in outcomes:
        decision = decisions.get(row.get("decision_id")) or {}
        shash = row.get("session_hash") or decision.get("session_hash") or ""
        intent = session_intent.get(shash)
        if intent:
            matched_sessions.add(shash)
        fact = produced.get(intent) if intent else None
        if fact is None or fact not in grades:
            continue
        attested = _is_attested(row.get("attested_client"))
        if not attested and not include_unattested:
            summary["calls_unattested_skipped"] += 1
            continue
        if not row.get("ok"):
            summary["calls_failed"] += 1
            continue
        arm = row.get("arm")
        if not isinstance(arm, str) or not arm:
            continue
        task_class = row.get("task_class") or decision.get("task_class")
        tier = row.get("tier") or decision.get("tier")
        if not task_class or not tier:                                    # no cell to route by: not a label
            summary["calls_unclassified_skipped"] += 1
            continue
        task_class, tier = str(task_class), str(tier)
        entry = usage.setdefault((fact, task_class, tier, arm), [0, True])
        entry[0] += 1
        entry[1] = entry[1] and attested
        summary["calls_joined"] += 1
    existing = _existing(labels_path)
    for (fact, task_class, tier, arm), (calls, attested) in sorted(usage.items()):
        lid = label_id(project, fact, task_class, tier, arm)
        if existing.get(lid) is RETRACTED:                        # withdrawn: a retracted label stays retracted
            summary["labels_retracted_skipped"] += 1
            continue
        if lid in existing:
            summary["labels_existing"] += 1
            written, was_attested = existing[lid]
            if attested and not was_attested:
                summary["labels_attestation_upgrade_needed"].append(
                    {"fact": fact, "task_class": task_class, "tier": tier, "arm": arm})
            if written != grades[fact]:
                # labels.jsonl is append-only and the router applies every label once: a changed grade is
                # reported, not silently dropped. Re-grading means a new project id in the grades file.
                summary["labels_regrade_ignored"].append(
                    {"fact": fact, "task_class": task_class, "tier": tier, "arm": arm,
                     "written": written, "grade_now": grades[fact]})
            continue
        existing[lid] = (grades[fact], attested)
        summary["labels"].append({
            "label_id": lid, "kind": "cairn_label", "project": project, "fact": fact,
            "task_class": task_class, "tier": tier, "arm": arm, "quality": grades[fact],
            "calls": calls, "attested": attested,
        })
    labelled = {item["fact"] for item in summary["labels"]} | {fact for (fact, *_rest) in usage}
    summary["graded_facts_without_calls"] = sorted(f for f in grades if f not in labelled)
    summary["labels_new"] = len(summary["labels"])
    summary["sessions_without_calls"] = len(set(session_intent) - matched_sessions)
    if outcomes and session_intent and not matched_sessions:
        summary["hint"] = ("no session in sessions.txt matched any outcome row; if the router runs with a non-default "
                           "salt, pass --salt")
    if not dry_run:
        now = time.time()
        if summary["labels"]:
            _end_the_partial_line(labels_path)
        for item in summary["labels"]:
            append_line(labels_path, json.dumps({**item, "ts": now}, separators=(",", ":"), sort_keys=True))
    return summary


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m loci_litellm.cairn_labeller", description=__doc__.split("\n\n")[0])
    parser.add_argument("--db", required=True, help="copy of Cairn's SQLite")
    parser.add_argument("--sessions", required=True, help="sessions.txt: '<claude session uuid> <intent id>' lines")
    parser.add_argument("--grades", required=True, help='grades json: {"project": ..., "facts": {fact: quality}}')
    parser.add_argument("--learn-dir", default=os.environ.get("LOCI_ROUTER_LEARN_DIR", ""))
    parser.add_argument("--rows", action="append", default=None, help="shadow rows file (repeatable)")
    parser.add_argument("--labels", default=None, help="labels file (default <learn-dir>/labels.jsonl)")
    parser.add_argument("--include-unattested", action="store_true", help="also label rows of unverified clients")
    parser.add_argument("--salt", default=DEFAULT_SALT, help="the router's session-hash salt (default the router's default)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.learn_dir and not (args.rows and args.labels):
        parser.error("--learn-dir (or LOCI_ROUTER_LEARN_DIR), or both --rows and --labels, is required")
    summary = run(args.db, args.sessions, args.grades, args.learn_dir, dry_run=args.dry_run,
                  include_unattested=args.include_unattested, rows=args.rows, labels_path=args.labels,
                  salt=args.salt)
    print(json.dumps({k: v for k, v in summary.items() if k != "labels"} | {"labels": summary["labels"]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
