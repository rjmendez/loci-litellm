"""Cairn labeller: graded facts become one router label per (fact, task class, tier, arm) with the fact's grade."""
from __future__ import annotations

import json
import sqlite3

import pytest

from loci_litellm import cairn_labeller as cl
from loci_litellm.colony_router import CellStore, LabelFeed, session_hash

UUID_I001 = "11111111-1111-1111-1111-111111111111"
UUID_I002 = "22222222-2222-2222-2222-222222222222"
UUID_REASON = "33333333-3333-3333-3333-333333333333"


def make_db(path) -> str:
    conn = sqlite3.connect(path)
    conn.execute("create table intents (id text, project_id text, to_fact_id text)")
    conn.executemany("insert into intents values (?,?,?)", [
        ("i001", "proj_x", "f001"), ("i002", "proj_x", "f002"), ("i003", "proj_x", None),
        ("i001", "proj_other", "f001"),
    ])
    conn.commit()
    conn.close()
    return str(path)


def write(path, lines) -> str:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def decision(did, uuid, tc="explore", tier="medium"):
    return json.dumps({"kind": "decision", "decision_id": did, "session_hash": session_hash(uuid),
                       "task_class": tc, "tier": tier})


def outcome(did, arm, ok=True, attested=True):
    return json.dumps({"kind": "outcome", "decision_id": did, "arm": arm, "ok": ok, "attested_client": attested})


@pytest.fixture
def bundle(tmp_path):
    db = make_db(tmp_path / "cairn.sqlite")
    sessions = write(tmp_path / "sessions.txt", [f"{UUID_I001} i001", f"{UUID_I002} i002", f"{UUID_REASON} reason"])
    grades = write(tmp_path / "grades.json", [json.dumps({"project": "proj_x", "facts": {"f001": 1.0, "f002": 0.25}})])
    return tmp_path, db, sessions, grades


def run(bundle, rows, **kw):
    tmp, db, sessions, grades = bundle
    rows_path = write(tmp / "rows.jsonl", rows)
    return cl.run(db, sessions, grades, str(tmp), rows=[rows_path], labels_path=str(tmp / "labels.jsonl"), **kw)


def test_one_label_per_role_with_the_fact_grade(bundle):
    rows = [decision("a", UUID_I001), outcome("a", "arm-a"), decision("b", UUID_I001), outcome("b", "arm-a"),
            decision("c", UUID_I002), outcome("c", "arm-b")]
    summary = run(bundle, rows)
    got = {(x["fact"], x["task_class"], x["tier"], x["arm"]): (x["quality"], x["calls"]) for x in summary["labels"]}
    assert got == {("f001", "explore", "medium", "arm-a"): (1.0, 2), ("f002", "explore", "medium", "arm-b"): (0.25, 1)}
    assert summary["calls_joined"] == 3 and summary["labels_new"] == 2


def test_reason_sessions_get_no_label_and_other_projects_intents_are_ignored(bundle):
    positive = run(bundle, [decision("a", UUID_I001), outcome("a", "arm-a")])
    assert positive["labels_new"] == 1
    negative = run(bundle, [decision("r", UUID_REASON, tc="reason", tier="complex"), outcome("r", "arm-a")])
    assert negative["labels_new"] == 0 and negative["calls_joined"] == 0


def test_unattested_rows_are_skipped_unless_opted_in(bundle):
    rows = [decision("a", UUID_I001), outcome("a", "arm-a", attested=False)]
    skipped = run(bundle, rows)
    assert skipped["labels_new"] == 0 and skipped["calls_unattested_skipped"] == 1
    opted = run(bundle, rows, include_unattested=True)
    assert [(x["arm"], x["attested"]) for x in opted["labels"]] == [("arm-a", False)]


def test_failed_calls_earn_no_label(bundle):
    rows = [decision("a", UUID_I001), outcome("a", "arm-a", ok=False)]
    failed = run(bundle, rows)
    assert failed["labels_new"] == 0 and failed["calls_failed"] == 1
    assert run(bundle, [decision("a", UUID_I001), outcome("a", "arm-a", ok=True)])["labels_new"] == 1


def test_rerun_appends_nothing_new_and_the_router_replays_the_label(bundle):
    tmp = bundle[0]
    rows = [decision("a", UUID_I001), outcome("a", "arm-a")]
    first = run(bundle, rows)
    assert first["labels_new"] == 1 and (tmp / "labels.jsonl").read_text().count("\n") == 1
    second = run(bundle, rows)
    assert second["labels_new"] == 0 and second["labels_existing"] == 1
    assert (tmp / "labels.jsonl").read_text().count("\n") == 1
    feed = LabelFeed(str(tmp / "labels.jsonl"))
    assert feed.poll(CellStore(), now=1.0, force=True) == 1 and feed.applied == 1


def test_dry_run_writes_nothing(bundle):
    tmp = bundle[0]
    summary = run(bundle, [decision("a", UUID_I001), outcome("a", "arm-a")], dry_run=True)
    assert summary["labels_new"] == 1
    assert not (tmp / "labels.jsonl").exists()


def test_a_graded_fact_nobody_called_is_reported(bundle):
    summary = run(bundle, [decision("a", UUID_I001), outcome("a", "arm-a")])
    assert summary["graded_facts_without_calls"] == ["f002"]


@pytest.mark.parametrize("bad", [1.5, -0.1, "high", True, float("nan")])
def test_a_grade_outside_zero_one_is_refused(tmp_path, bad):
    path = tmp_path / "g.json"
    path.write_text(json.dumps({"project": "p", "facts": {"f001": bad}}).replace("NaN", "NaN"), encoding="utf-8")
    with pytest.raises(ValueError, match="must be a number in \\[0, 1\\]"):
        cl.load_grades(str(path))


def test_a_good_grade_loads(tmp_path):
    path = tmp_path / "g.json"
    path.write_text(json.dumps({"project": "p", "facts": {"f001": 0.5, "f002": 1}}), encoding="utf-8")
    assert cl.load_grades(str(path)) == ("p", {"f001": 0.5, "f002": 1.0})
