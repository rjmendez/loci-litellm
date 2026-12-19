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
    conn.execute("create table facts (id text, project_id text, description text)")
    conn.executemany("insert into facts values (?,?,?)", [
        ("f001", "proj_x", "a"), ("f002", "proj_x", "b"), ("f001", "proj_other", "a")])
    conn.executemany("insert into intents values (?,?,?)", [
        ("i001", "proj_x", "f001"), ("i002", "proj_x", "f002"), ("i003", "proj_x", None),
        ("i001", "proj_other", "f001"), ("i009", "proj_x", "f404"),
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


def test_a_partial_last_line_does_not_swallow_the_next_label(bundle):
    tmp = bundle[0]
    (tmp / "labels.jsonl").write_bytes(b'{"label_id":"zz","ar')
    summary = run(bundle, [decision("a", UUID_I001), outcome("a", "arm-a")])
    lines = (tmp / "labels.jsonl").read_text().splitlines()
    assert lines[0] == '{"label_id":"zz","ar'
    assert json.loads(lines[1])["arm"] == "arm-a" and summary["labels_new"] == 1
    assert run(bundle, [decision("a", UUID_I001), outcome("a", "arm-a")])["labels_new"] == 0   # found on rerun


def test_a_complete_last_line_gets_no_blank_line(bundle):
    tmp = bundle[0]
    (tmp / "labels.jsonl").write_text('{"label_id":"zz"}\n', encoding="utf-8")
    run(bundle, [decision("a", UUID_I001), outcome("a", "arm-a")])
    assert len((tmp / "labels.jsonl").read_text().splitlines()) == 2


def test_bad_bytes_in_the_rows_file_count_as_invalid_rows(bundle):
    tmp = bundle[0]
    rows = tmp / "rows.jsonl"
    rows.write_bytes(b"\xff\xfe junk\n" + decision("a", UUID_I001).encode() + b"\n" + outcome("a", "arm-a").encode() + b"\n")
    summary = cl.run(bundle[1], bundle[2], bundle[3], str(tmp), rows=[str(rows)], labels_path=str(tmp / "l.jsonl"))
    assert summary["rows_invalid"] == 1 and summary["labels_new"] == 1


def test_a_bom_in_sessions_does_not_drop_the_first_task(bundle):
    tmp = bundle[0]
    (tmp / "sessions.txt").write_bytes(b"\xef\xbb\xbf" + f"{UUID_I001} i001\n".encode())
    summary = run(bundle, [decision("a", UUID_I001), outcome("a", "arm-a")])
    assert summary["labels_new"] == 1


def test_a_regrade_is_reported_not_silently_dropped(bundle):
    tmp = bundle[0]
    rows = [decision("a", UUID_I001), outcome("a", "arm-a")]
    run(bundle, rows)
    (tmp / "grades.json").write_text(json.dumps({"project": "proj_x", "facts": {"f001": 0.0, "f002": 0.25}}))
    again = run(bundle, rows)
    assert again["labels_new"] == 0
    assert again["labels_regrade_ignored"] == [{"fact": "f001", "task_class": "explore", "tier": "medium",
                                                "arm": "arm-a", "written": 1.0, "grade_now": 0.0}]
    (tmp / "grades.json").write_text(json.dumps({"project": "proj_x", "facts": {"f001": 1.0, "f002": 0.25}}))
    assert run(bundle, rows)["labels_regrade_ignored"] == []                                 # same grade: quiet


def test_a_missing_rows_file_and_a_typo_fact_are_reported(bundle):
    tmp, db, sessions, grades = bundle
    (tmp / "grades.json").write_text(json.dumps({"project": "proj_x", "facts": {"f001": 1.0, "f999": 1.0}}))
    summary = cl.run(db, sessions, grades, str(tmp), rows=[str(tmp / "nope.jsonl")], labels_path=str(tmp / "l.jsonl"))
    assert summary["rows_files_missing"] == [str(tmp / "nope.jsonl")]
    assert summary["graded_facts_not_in_cairn"] == ["f999"]


def test_a_huge_integer_grade_is_a_value_error(tmp_path):
    path = tmp_path / "g.json"
    path.write_text('{"project": "p", "facts": {"f1": ' + "9" * 400 + "}}", encoding="utf-8")
    with pytest.raises(ValueError, match="must be a number in \\[0, 1\\]"):
        cl.load_grades(str(path))


def test_a_non_default_salt_joins_only_with_that_salt_and_the_summary_says_why_it_did_not(bundle):
    tmp, db, sessions, grades = bundle
    rows = [json.dumps({"kind": "decision", "decision_id": "a", "session_hash": session_hash(UUID_I001, "my-salt"),
                        "task_class": "explore", "tier": "medium"}), outcome("a", "arm-a")]
    plain = run(bundle, rows)
    assert plain["calls_joined"] == 0 and "--salt" in plain["hint"]
    salted = run(bundle, rows, salt="my-salt")
    assert salted["calls_joined"] == 1 and salted["hint"] is None and salted["labels_new"] == 1


def test_an_upper_case_session_id_still_joins(bundle):
    tmp, db, sessions, grades = bundle
    lower = "abcdefab-1111-4111-8111-abcdefabcdef"
    (tmp / "sessions.txt").write_text(f"{lower.upper()} i001\n", encoding="utf-8")
    summary = run(bundle, [decision("a", lower), outcome("a", "arm-a")])
    assert summary["calls_joined"] == 1


def test_a_session_with_two_different_intents_is_dropped_and_reported(bundle):
    tmp, db, sessions, grades = bundle
    (tmp / "sessions.txt").write_text(f"{UUID_I001} i001\n{UUID_I001} i002\n{UUID_I002} i002\n", encoding="utf-8")
    summary = run(bundle, [decision("a", UUID_I001), outcome("a", "arm-a"), decision("b", UUID_I002), outcome("b", "arm-b")])
    assert summary["sessions_ambiguous"] == [UUID_I001] and summary["calls_joined"] == 1
    assert [(l["fact"], l["arm"]) for l in summary["labels"]] == [("f002", "arm-b")]


def test_the_same_rows_file_twice_and_a_row_in_two_files_count_once(bundle):
    tmp, db, sessions, grades = bundle
    rows = write(tmp / "rows.jsonl", [decision("a", UUID_I001), outcome("a", "arm-a")])
    summary = cl.run(db, sessions, grades, str(tmp), rows=[rows, rows, str(tmp / "rows.jsonl")],
                     labels_path=str(tmp / "labels.jsonl"))
    assert summary["calls_joined"] == 1 and summary["labels"][0]["calls"] == 1
    rotated = write(tmp / "rows.jsonl.1", [decision("a", UUID_I001), outcome("a", "arm-a")])
    summary = cl.run(db, sessions, grades, str(tmp), rows=[rotated, rows], labels_path=str(tmp / "l2.jsonl"))
    assert summary["calls_joined"] == 1 and summary["outcomes_duplicate"] == 1


def test_an_outcome_with_no_class_or_tier_is_not_a_label(bundle):
    rows = [json.dumps({"kind": "outcome", "decision_id": "zz", "session_hash": session_hash(UUID_I001),
                        "arm": "arm-a", "ok": True, "attested_client": True})]
    summary = run(bundle, rows)
    assert summary["labels_new"] == 0 and summary["calls_unclassified_skipped"] == 1


def test_a_conclusion_that_names_no_real_fact_earns_nothing(bundle):
    tmp, db, sessions, grades = bundle
    (tmp / "sessions.txt").write_text(f"{UUID_I001} i009\n", encoding="utf-8")
    (tmp / "grades.json").write_text(json.dumps({"project": "proj_x", "facts": {"f404": 1.0}}), encoding="utf-8")
    summary = run(bundle, [decision("a", UUID_I001), outcome("a", "arm-a")])
    assert summary["calls_joined"] == 0 and summary["graded_facts_not_in_cairn"] == ["f404"]
    assert summary["sessions_intent_without_fact"] == ["i009"]


def test_a_string_false_is_not_an_attested_client(bundle):
    rows = [decision("a", UUID_I001), outcome("a", "arm-a", attested="false"),
            decision("b", UUID_I002), outcome("b", "arm-b", attested="claude-code")]
    summary = run(bundle, rows)
    assert summary["calls_unattested_skipped"] == 1 and [l["arm"] for l in summary["labels"]] == ["arm-b"]


def test_a_later_attested_run_cannot_upgrade_an_unattested_label_and_says_so(bundle):
    tmp = bundle[0]
    first = run(bundle, [decision("a", UUID_I001), outcome("a", "arm-a", attested=False)], include_unattested=True)
    assert first["labels"][0]["attested"] is False
    second = run(bundle, [decision("a", UUID_I001), outcome("a", "arm-a", attested=True)])
    assert second["labels_new"] == 0 and second["labels_attestation_upgrade_needed"] == [
        {"fact": "f001", "task_class": "explore", "tier": "medium", "arm": "arm-a"}]


def test_the_cli_takes_the_routers_salt(bundle, capsys):
    tmp, db, sessions, grades = bundle
    rows = write(tmp / "rows.jsonl", [json.dumps({"kind": "decision", "decision_id": "a",
                                                  "session_hash": session_hash(UUID_I001, "s2"), "task_class": "explore",
                                                  "tier": "medium"}), outcome("a", "arm-a")])
    assert cl.main(["--db", db, "--sessions", sessions, "--grades", grades, "--rows", rows,
                    "--labels", str(tmp / "l.jsonl"), "--salt", "s2", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["calls_joined"] == 1


def test_a_database_path_with_special_characters_is_read(tmp_path):
    folder = tmp_path / "a#b%c"
    folder.mkdir()
    db = make_db(folder / "cairn.sqlite")
    assert cl.intent_facts(db, "proj_x") == {"i001": "f001", "i002": "f002"}


def test_an_upper_case_session_id_that_the_router_hashed_as_sent_still_joins(bundle):
    tmp = bundle[0]
    upper = "ABCDEFAB-1111-4111-8111-ABCDEFABCDEF"
    (tmp / "sessions.txt").write_text(f"{upper} i001\n", encoding="utf-8")
    summary = run(bundle, [decision("a", upper), outcome("a", "arm-a")])
    assert summary["calls_joined"] == 1


def test_two_real_outcomes_sharing_a_caller_chosen_call_id_both_count(bundle):
    def out(did, call_id, ts):
        return json.dumps({"kind": "outcome", "decision_id": did, "arm": "arm-a", "ok": True, "attested_client": True,
                           "call_id": call_id, "ts": ts})
    rows = [decision("a", UUID_I001), decision("b", UUID_I001), out("a", "same", 1), out("b", "same", 2),
            out("a", "same", 1)]
    summary = run(bundle, rows)
    assert summary["calls_joined"] == 2 and summary["outcomes_duplicate"] == 1


def test_a_utf16_sessions_file_is_an_error_not_silently_empty(bundle):
    tmp = bundle[0]
    (tmp / "sessions.txt").write_bytes(f"{UUID_I001} i001\n".encode("utf-16"))
    with pytest.raises(ValueError, match="UTF-16"):
        run(bundle, [decision("a", UUID_I001), outcome("a", "arm-a")])


def _lines(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def test_retract_labels_tombstones_only_the_named_project_and_facts(bundle):
    tmp = bundle[0]
    run(bundle, [decision("a", UUID_I001), outcome("a", "arm-a"), decision("b", UUID_I002), outcome("b", "arm-a")])
    labels = tmp / "labels.jsonl"
    made = {x["fact"]: x["label_id"] for x in _lines(labels)}
    assert sorted(made) == ["f001", "f002"]
    done = cl.retract_labels("proj_x", str(labels), "fact deleted", facts=["f002"], now=7.0)
    assert done == {"retracted": [made["f002"]], "already": 0}
    tomb = _lines(labels)[-1]
    assert (tomb["label_id"], tomb["retract"], tomb["reason"], tomb["ts"]) == (made["f002"], True, "fact deleted", 7.0)
    assert len(_lines(labels)) == 3                                              # f001 untouched
    other = cl.retract_labels("proj_other", str(labels), "x")
    assert other == {"retracted": [], "already": 0}                              # a different project: nothing


def test_retract_labels_twice_appends_once_and_the_labeller_never_relabels_a_retracted_fact(bundle):
    tmp = bundle[0]
    rows = [decision("a", UUID_I001), outcome("a", "arm-a")]
    run(bundle, rows)
    labels = tmp / "labels.jsonl"
    assert len(cl.retract_labels("proj_x", str(labels), "r")["retracted"]) == 1
    again = cl.retract_labels("proj_x", str(labels), "r")
    assert again == {"retracted": [], "already": 1} and len(_lines(labels)) == 2
    summary = run(bundle, rows)
    assert summary["labels_new"] == 0 and summary["labels_retracted_skipped"] == 1
    assert len(_lines(labels)) == 2
    feed = LabelFeed(str(labels))
    cells = CellStore()
    assert feed.poll(cells, now=1.0, force=True) == 0 and feed.retracted_skipped == 1
