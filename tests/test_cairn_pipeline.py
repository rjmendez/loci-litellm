"""The automatic Cairn pipeline: finished projects the policy opts in reach Loci and the router, projects off the
allowlist and restricted ones never do, and one failure does not stop the others."""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import time

import pytest

from loci_litellm import cairn_pipeline as pl
from loci_litellm.colony_router import session_hash
from tests._cairn_fixtures import seal

UUID_I1 = "11111111-1111-1111-1111-111111111111"


class Loci:
    def __init__(self):
        self.calls, self.resolved, self.fail_on = [], [], None

    def store(self, **kw):
        if self.fail_on and self.fail_on in kw["source"]:
            raise RuntimeError("loci down")
        self.calls.append(kw)
        return f"F{len(self.calls)}"

    def resolve(self, **kw):
        self.resolved.append(kw)


def make_db(path, projects):
    conn = sqlite3.connect(path)
    conn.executescript("""
        create table projects (id text, title text, status text);
        create table facts (id text, project_id text, description text);
        create table intents (id text, project_id text, to_fact_id text, creator text, worker text);
        create table intent_sources (intent_id text, project_id text, fact_id text);
    """)
    for pid, title, status, goal, fact in projects:
        conn.execute("insert into projects values (?,?,?)", (pid, title, status))
        conn.executemany("insert into facts values (?,?,?)", [(pid and "origin", pid, "context"), ("goal", pid, goal), ("f001", pid, fact)])
        conn.execute("insert into intents values ('i001', ?, 'f001', 'worker', 'cc-explore')", (pid,))
        conn.execute("insert into intent_sources values ('i001', ?, 'origin')", (pid,))
    conn.commit()
    conn.close()


@pytest.fixture
def box(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    return tmp_path, work


TEST_IDS = ["p1", "p2", "p3", "p4", "p5", "p6"]


def allowed(policy=None):
    """The test projects opted in; the allowlist itself is tested on its own below."""
    policy = policy if policy is not None else pl.load_policy(None)
    policy["allow_projects"] = list(TEST_IDS)
    return policy


def go(box, loci, policy=None, **kw):
    tmp, work = box
    policy = allowed(policy)
    return pl.run_pipeline(str(work), str(tmp / "learn"), store=loci.store, resolve=loci.resolve, policy=policy, **kw)


def test_a_finished_project_is_written_with_no_manifest_and_an_active_one_waits(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "audit loops", "completed", "find gaps", "gap A"),
                                     ("p2", "still running", "active", "find more", "gap B")])
    loci = Loci()
    summary = go(box, loci)
    assert [c["source"] for c in loci.calls] == ["cairn:p1/f001"]
    assert summary["projects"]["p1"]["result"] == "written" and summary["unfinished"] == ["p2"]
    assert summary["errors"] == []


def test_a_restricted_project_is_never_written_and_the_denial_is_recorded(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p4", "P4: 43,711 findings", "completed", "reason over them", "secret thing"),
                                     ("p5", "marked", "completed", "this run is RESTRICTED", "x"),
                                     ("p6", "open", "completed", "audit public code", "fine")])
    loci = Loci()
    summary = go(box, loci)
    assert [c["source"] for c in loci.calls] == ["cairn:p6/f001"]
    assert summary["projects"]["p4"] == {"result": "denied", "reason": f"matches restricted pattern {pl.DEFAULT_POLICY['restricted_patterns'][0]!r}"}
    assert summary["projects"]["p5"]["result"] == "denied"
    status = json.loads((work / "pipeline_status.json").read_text())
    assert status["projects"]["p4"]["result"] == "denied"                       # not silent


def test_an_unchanged_project_is_not_written_again_and_a_changed_one_supersedes(box):
    tmp, work = box
    db = work / "cairn.sqlite"
    make_db(db, [("p1", "t", "completed", "g", "gap A")])
    loci = Loci()
    go(box, loci)
    assert go(box, loci)["projects"]["p1"] == {"result": "unchanged", "was": "written"}
    assert len(loci.calls) == 1
    conn = sqlite3.connect(db)
    conn.execute("update facts set description='gap A2' where id='f001'")
    conn.commit()
    conn.close()
    go(box, loci)
    assert [c["text"] for c in loci.calls] == ["gap A", "gap A2"]
    assert [r["finding_id"] for r in loci.resolved] == ["F1"]


def sealed(tmp, policy, **change):
    """The policy's grader, run from a locked file that qualifies unless `change` spoils its lock entry."""
    lock, sha = seal(tmp / "g", **change)
    policy["graders"][0].update(lock=lock, sha256=sha, argv=["grade", str(tmp / "g" / "g.py"), "{db}", "{project}"])
    return policy


def label_box(box):
    """One project whose session map leads to one routed call."""
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "shadow row fields", "completed", "name the fields", "ans")])
    (work / "sessions").mkdir()
    (work / "sessions" / "p1.txt").write_text(f"{UUID_I1} i001\n")
    learn = tmp / "learn"
    learn.mkdir()
    (learn / "shadow_rows.jsonl").write_text("\n".join([
        json.dumps({"kind": "decision", "decision_id": "d1", "session_hash": session_hash(UUID_I1), "task_class": "explore", "tier": "medium"}),
        json.dumps({"kind": "outcome", "decision_id": "d1", "arm": "arm-a", "ok": True})]) + "\n")
    return tmp, work, learn


def test_a_grader_grades_the_fact_and_labels_follow_when_the_session_map_exists(box):
    tmp, work, learn = label_box(box)
    asked = []

    def fake_run(argv, **kw):
        asked.append(argv)
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({"facts": {
            "f001": {"tier": "deterministic_derived", "quality": 0.75}}}), stderr="")

    policy = pl.load_policy(None)
    policy["graders"] = [{"name": "key", "match": "shadow row"}]
    summary = go(box, Loci(), policy=sealed(tmp, policy), run_cmd=fake_run)
    entry = summary["projects"]["p1"]
    assert asked == [["grade", str(tmp / "g" / "g.py"), str(work / "cairn.sqlite"), "p1"]]
    assert (entry["grades_stored"], entry["labels_new"], entry["ungraded"]) == (1, 1, [])
    label = json.loads((learn / "labels.jsonl").read_text().splitlines()[0])
    assert (label["arm"], label["quality"], label["attested"]) == ("arm-a", 0.75, False)


@pytest.mark.parametrize("change,why", [
    ({"entry_attack_round": None}, "no outside attack round is recorded in the lock"),
    ({"result": "failed"}, "the outside attack round did not pass with 0 wrong passes"),
    ("no lock", "it names no lock and sha256"),
    ("other file", "its argv does not run the locked file"),
    ("no such sha", "0 lock entries have sha256 000000000000"),
])
def test_grades_of_a_grader_that_does_not_qualify_are_stored_but_make_no_label(box, change, why):
    tmp, work, learn = label_box(box)
    policy = sealed(tmp, _graded_policy(), **(change if isinstance(change, dict) else {}))
    if change == "no lock":
        del policy["graders"][0]["lock"]
    elif change == "other file":
        policy["graders"][0]["argv"] = ["grade", str(tmp / "other" / "g.py")]
    elif change == "no such sha":
        policy["graders"][0]["sha256"] = "0" * 64
    ok = _grader_says({"f001": {"tier": "deterministic_derived", "quality": 1.0}})
    entry = go(box, Loci(), policy=policy, run_cmd=ok)["projects"]["p1"]
    assert (entry["result"], entry["grades_stored"], "labels_new" in entry) == ("written", 1, False)
    assert entry["labels"].startswith(f"not from this grader: key: {why}")
    assert not (learn / "labels.jsonl").exists()


def test_labels_follow_on_the_next_pass_once_the_grader_qualifies(box):
    tmp, work, learn = label_box(box)
    ok = _grader_says({"f001": {"tier": "deterministic_derived", "quality": 1.0}})
    go(box, Loci(), policy=sealed(tmp, _graded_policy(), entry_attack_round=None), run_cmd=ok)
    entry = go(box, Loci(), policy=sealed(tmp, _graded_policy()), run_cmd=ok)["projects"]["p1"]
    assert (entry["labels_new"], entry["facts_stored"]) == (1, 0)


def test_a_failing_grader_leaves_facts_ungraded_and_the_project_is_still_written(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "shadow row fields", "completed", "name the fields", "ans")])

    def broken(argv, **kw):
        return subprocess.CompletedProcess(argv, 3, stdout="", stderr="boom")

    policy = pl.load_policy(None)
    policy["graders"] = [{"name": "key", "match": "shadow row", "argv": ["grade"]}]
    loci = Loci()
    entry = go(box, loci, policy=policy, run_cmd=broken)["projects"]["p1"]
    assert entry["result"] == "written" and entry["ungraded"] == ["f001"]
    assert entry["grader_warnings"] == ["grader key: RuntimeError('grader key exited 3: boom')"]
    assert len(loci.calls) == 1


def test_one_projects_failure_is_recorded_the_other_is_written_and_the_retry_does_not_duplicate(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "a", "completed", "g", "one"), ("p2", "b", "completed", "g", "two")])
    loci = Loci()
    loci.fail_on = "cairn:p1/"
    summary = go(box, loci)
    assert summary["projects"]["p1"]["result"] == "error" and "loci down" in summary["projects"]["p1"]["error"]
    assert summary["projects"]["p2"]["result"] == "written" and len(summary["errors"]) == 1
    loci.fail_on = None
    again = go(box, loci)
    assert again["projects"]["p1"]["result"] == "written" and again["projects"]["p2"]["result"] == "unchanged"
    assert sorted(c["source"] for c in loci.calls) == ["cairn:p1/f001", "cairn:p2/f001"]


def test_loci_unreachable_writes_nothing_and_reports_it(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "a", "completed", "g", "one")])
    loci = Loci()

    def down():
        raise ConnectionError("no route")

    summary = go(box, loci, start=down)
    assert loci.calls == [] and summary["errors"] == ["Loci unreachable: ConnectionError('no route')"]
    assert go(box, loci, start=lambda: None)["projects"]["p1"]["result"] == "written"      # retried next pass


def test_a_held_lock_skips_the_pass_and_a_leftover_lock_file_does_not_block(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "a", "completed", "g", "one")])
    lock = work / "pipeline.lock"
    with pl._Lock(str(lock)):
        with pytest.raises(pl.Locked):
            go(box, Loci())
    loci = Loci()
    go(box, loci)                       # the file from the crashed/finished holder is still there and does not block
    assert lock.exists() and len(loci.calls) == 1
    with pl._Lock(str(lock)):           # and it can be taken again after a pass
        pass


def test_the_collector_runs_first_and_its_failure_or_a_missing_database_is_reported(box):
    tmp, work = box
    ran = []

    def collector(argv, **kw):
        ran.append(argv)
        return subprocess.CompletedProcess(argv, 5, stdout="", stderr="wsl down")

    summary = go(box, Loci(), run_cmd=collector, collect_cmd=["collect"])
    assert ran == [["collect"]] and summary["collected"] is False
    assert summary["errors"] == ["collector exited 5: wsl down", f"no Cairn database at {work / 'cairn.sqlite'}"]


def test_a_policy_with_an_unknown_key_or_a_bad_pattern_is_refused(tmp_path):
    bad = tmp_path / "p.json"
    bad.write_text(json.dumps({"restricted_pattern": []}))
    with pytest.raises(ValueError, match="unknown key"):
        pl.load_policy(str(bad))
    bad.write_text(json.dumps({"restricted_patterns": ["("]}))
    with pytest.raises(Exception, match="missing"):
        pl.load_policy(str(bad))
    good = tmp_path / "g.json"
    good.write_text(json.dumps({"restricted_patterns": ["firmware-x"]}))
    assert pl.load_policy(str(good))["restricted_patterns"] == pl.DEFAULT_POLICY["restricted_patterns"] + ["firmware-x"]
    assert pl.restricted_reason(pl.load_policy(str(good)), "t", "origin firmware-x", "") == "matches restricted pattern 'firmware-x'"


def test_main_returns_one_on_errors_zero_when_clean_and_zero_when_locked(box, monkeypatch, capsys):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "a", "completed", "g", "one")])
    loci = Loci()

    class Fake:
        def __init__(self, url):
            self.store, self.resolve = loci.store, loci.resolve

        def start(self, *a):
            return None

    import loci_litellm.loci_mcp_transport as transport
    monkeypatch.setattr(transport, "LociMcp", Fake)
    (tmp / "policy.json").write_text(json.dumps({"allow_projects": ["p1"]}))
    argv = ["--workdir", str(work), "--learn-dir", str(tmp / "learn"), "--policy", str(tmp / "policy.json")]
    assert pl.main(argv) == 0 and len(loci.calls) == 1
    loci.fail_on = "cairn:"
    conn = sqlite3.connect(work / "cairn.sqlite")
    conn.execute("update facts set description='changed' where id='f001'")
    conn.commit()
    conn.close()
    assert pl.main(argv) == 1
    with pl._Lock(str(work / "pipeline.lock")):
        assert pl.main(argv) == 0 and json.loads(capsys.readouterr().out.splitlines()[-1])["skipped"]


def test_a_policy_change_reprocesses_finished_projects(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "shadow row fields", "completed", "name the fields", "ans")])
    loci = Loci()
    go(box, loci)
    assert len(loci.calls) == 1

    def grader(argv, **kw):
        return subprocess.CompletedProcess(argv, 0, stdout=json.dumps({"facts": {
            "f001": {"tier": "deterministic_derived", "quality": 1.0}}}), stderr="")

    policy = pl.load_policy(None)
    policy["graders"] = [{"name": "key", "match": "shadow row", "argv": ["grade"]}]
    entry = go(box, loci, policy=policy, run_cmd=grader)["projects"]["p1"]
    assert entry["result"] == "written" and entry["grades_stored"] == 1
    assert [c["evidence_provenance_tier"] for c in loci.calls] == ["model_asserted", "deterministic_derived"]


def _graded_policy():
    policy = allowed()
    policy["graders"] = [{"name": "key", "match": "shadow row", "argv": ["grade"]}]
    return policy


def _grader_says(facts):
    return lambda argv, **kw: subprocess.CompletedProcess(argv, 0, stdout=json.dumps({"facts": facts}), stderr="")


def test_a_grader_that_failed_once_is_retried_on_the_next_pass(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "shadow row fields", "completed", "name the fields", "ans")])
    policy = sealed(tmp, _graded_policy())
    go(box, Loci(), policy=policy, run_cmd=lambda argv, **kw: subprocess.CompletedProcess(argv, 3, stdout="", stderr="x"))
    ok = _grader_says({"f001": {"tier": "deterministic_derived", "quality": 1.0}})
    entry = go(box, Loci(), policy=policy, run_cmd=ok)["projects"]["p1"]
    assert (entry["result"], entry["grades_stored"], entry["ungraded"]) == ("written", 1, [])
    again, loci = go(box, Loci(), policy=policy, run_cmd=ok)["projects"]["p1"], Loci()
    assert (again["facts_stored"], again["grades_stored"]) == (0, 0)      # no session map yet: retried, never duplicated


def test_restricted_text_in_a_fact_denies_the_project_and_variant_spellings_match(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "benchmark", "completed", "g", "over 43 711 records"),
                                     ("p2", "benchmark", "completed", "g", "problem-4 answer"),
                                     ("p3", "benchmark", "completed", "g", "ordinary result")])
    loci = Loci()
    summary = go(box, loci)
    assert [summary["projects"][p]["result"] for p in ("p1", "p2", "p3")] == ["denied", "denied", "written"]
    assert [c["source"] for c in loci.calls] == ["cairn:p3/f001"]


def test_a_title_change_reprocesses_and_a_denial_after_a_write_retracts_it(box):
    tmp, work = box
    db = work / "cairn.sqlite"
    make_db(db, [("p1", "benchmark", "completed", "g", "ordinary")])
    loci = Loci()
    assert go(box, loci)["projects"]["p1"]["result"] == "written"
    conn = sqlite3.connect(db)
    conn.execute("update projects set title='[private] benchmark'")
    conn.commit()
    conn.close()
    summary = go(box, loci)
    entry = summary["projects"]["p1"]
    assert entry["result"] == "denied" and summary["errors"] == []
    assert entry["retracted"] == [{"why": "restricted", "facts": ["f001"], "findings": 1, "labels": 0}]
    assert [(r["finding_id"], r["resolution"]) for r in loci.resolved] == [("F1", "superseded")]


def test_a_bad_grader_answer_is_ignored_not_fatal(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "shadow row fields", "completed", "g", "ans")])
    entry = go(box, Loci(), policy=_graded_policy(),
               run_cmd=_grader_says({"f001": {"tier": "human_authored", "quality": 1.0}}))["projects"]["p1"]
    assert entry["result"] == "written" and entry["ungraded"] == ["f001"]
    (work / "pipeline_state.json").unlink()
    entry = go(box, Loci(), policy=_graded_policy(),
               run_cmd=_grader_says({"f001": {"tier": "deterministic_derived", "quality": 2}}))["projects"]["p1"]
    assert entry["result"] == "written" and entry["ungraded"] == ["f001"] and "bad quality" in entry["grader_warnings"][0]


def test_a_permanently_bad_grade_is_not_retried_forever_but_a_failed_grader_is(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "shadow row fields", "completed", "g", "ans")])
    bad = _grader_says({"f001": {"tier": "deterministic_derived", "quality": 2}})
    assert go(box, Loci(), policy=_graded_policy(), run_cmd=bad)["projects"]["p1"]["result"] == "written"
    assert go(box, Loci(), policy=_graded_policy(), run_cmd=bad)["projects"]["p1"] == {"result": "unchanged", "was": "written"}


def test_a_tool_verified_grade_with_no_verifier_configured_is_refused_not_trusted(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "shadow row fields", "completed", "g", "ans")])
    claim = _grader_says({"f001": {"tier": "tool_verified", "quality": 1.0, "receipt_ids": ["invented"]}})
    entry = go(box, Loci(), policy=_graded_policy(), run_cmd=claim)["projects"]["p1"]
    assert entry["result"] == "written" and entry["ungraded"] == ["f001"] and entry["grades_stored"] == 0
    assert entry["grader_warnings"] == ["grader key: tool_verified for f001 needs receipt_ids (non-empty, no surrounding spaces) and a verifier"]


def test_a_store_that_landed_before_a_crash_is_adopted_through_the_pipeline_find(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "audit loops", "completed", "find gaps", "gap A")])
    loci, landed = Loci(), {}
    original = loci.store

    def lands_then_dies(**kw):
        landed[kw["metadata"]["cairn"]["idempotency_key"]] = original(**kw)
        raise RuntimeError("timeout after the write")

    first = pl.run_pipeline(str(work), str(tmp / "learn"), store=lands_then_dies, resolve=loci.resolve,
                            policy=allowed())
    assert first["projects"]["p1"]["result"] == "error"
    again = pl.run_pipeline(str(work), str(tmp / "learn"), store=loci.store, resolve=loci.resolve, find=landed.get,
                            policy=allowed())
    assert again["projects"]["p1"]["result"] == "written" and len(loci.calls) == 1


def test_a_policy_adds_restricted_patterns_and_never_removes_the_built_in_ones(tmp_path):
    f = tmp_path / "p.json"
    f.write_text(json.dumps({"restricted_patterns": ["customerX"]}))
    patterns = pl.load_policy(str(f))["restricted_patterns"]
    assert patterns[:4] == pl.DEFAULT_POLICY["restricted_patterns"] and patterns[4:] == ["customerX"]
    f.write_text(json.dumps({"restricted_patterns": []}))
    assert pl.load_policy(str(f))["restricted_patterns"] == pl.DEFAULT_POLICY["restricted_patterns"]
    f.write_text(json.dumps({"label_unattested": "false"}))
    with pytest.raises(ValueError, match="label_unattested"):
        pl.load_policy(str(f))


def test_a_restricted_fact_that_appears_between_the_check_and_the_write_is_refused(box, monkeypatch):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "audit", "completed", "g", "ordinary")])
    loci = Loci()
    real = pl.cairn_loci_writer.load_facts

    def swapped(db, project):
        facts = real(db, project)
        facts[0]["description"] = "this is the 43,711 findings"
        return facts

    monkeypatch.setattr(pl.cairn_loci_writer, "load_facts", swapped)
    entry = go(box, loci)["projects"]["p1"]
    assert entry["result"] == "error" and "restricted" in entry["error"] and loci.calls == []


def test_a_corrupt_state_file_writes_an_error_status_instead_of_leaving_a_clean_one(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "a", "completed", "g", "x")])
    go(box, Loci())
    (work / "pipeline_state.json").write_text("{not json")
    with pytest.raises(ValueError, match="not valid JSON"):
        go(box, Loci())
    status = json.loads((work / "pipeline_status.json").read_text())
    assert status["errors"] and "cannot read state" in status["errors"][0]


def _tv(receipts):
    return _grader_says({"f001": {"tier": "tool_verified", "quality": 1.0, "receipt_ids": receipts}})


def test_a_tool_verified_grade_is_stored_when_loci_accepts_every_receipt(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "shadow row fields", "completed", "g", "ans")])
    asked, loci = [], Loci()

    def ok(receipt):
        asked.append(receipt)
        return True

    entry = go(box, loci, policy=_graded_policy(), run_cmd=_tv(["r1", "r2"]), receipt_ok=ok)["projects"]["p1"]
    assert entry["grades_stored"] == 1 and entry["ungraded"] == [] and sorted(set(asked)) == ["r1", "r2"]
    grade = [c for c in loci.calls if c["source"].startswith("cairn-grade:")][0]
    assert grade["evidence_provenance_tier"] == "tool_verified" and grade["metadata"]["receipt_ids"] == ["r1", "r2"]


def test_a_tool_verified_grade_with_a_rejected_or_missing_receipt_is_left_ungraded_and_reported(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "shadow row fields", "completed", "g", "ans")])
    entry = go(box, Loci(), policy=_graded_policy(), run_cmd=_tv(["r1", "bad"]),
               receipt_ok=lambda r: r != "bad")["projects"]["p1"]
    assert entry["ungraded"] == ["f001"] and entry["grades_stored"] == 0
    assert entry["grader_warnings"] == ["grader key: f001 cites receipts Loci does not accept: ['bad']"]
    assert entry["result"] == "written"                                  # a rejected receipt is not retried
    (work / "pipeline_state.json").unlink()
    entry = go(box, Loci(), policy=_graded_policy(), run_cmd=_tv([]), receipt_ok=lambda r: True)["projects"]["p1"]
    assert entry["ungraded"] == ["f001"] and "needs receipt_ids" in entry["grader_warnings"][0]


def test_a_receipt_check_that_fails_is_retried_next_pass(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "shadow row fields", "completed", "g", "ans")])

    def down(receipt):
        raise ConnectionError("loci down")

    first = go(box, Loci(), policy=_graded_policy(), run_cmd=_tv(["r1"]), receipt_ok=down)["projects"]["p1"]
    assert first["ungraded"] == ["f001"] and "cannot verify receipts" in first["grader_warnings"][0]
    second = go(box, Loci(), policy=_graded_policy(), run_cmd=_tv(["r1"]), receipt_ok=lambda r: True)["projects"]["p1"]
    assert second["grades_stored"] == 1                                  # it was not marked finished


def test_a_receipt_id_with_surrounding_spaces_is_a_permanent_warning_not_a_retry_loop(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "shadow row fields", "completed", "g", "ans")])
    asked = []
    entry = go(box, Loci(), policy=_graded_policy(), run_cmd=_tv([" rcpt-1"]),
               receipt_ok=lambda r: asked.append(r) or True)["projects"]["p1"]
    assert asked == [] and entry["ungraded"] == ["f001"] and "no surrounding spaces" in entry["grader_warnings"][0]
    assert go(box, Loci(), policy=_graded_policy(), run_cmd=_tv([" rcpt-1"]),
              receipt_ok=lambda r: True)["projects"]["p1"] == {"result": "unchanged", "was": "written"}


# ---- automatic retraction -------------------------------------------------------------------------------

class Clock:
    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t


def _sql(db, *statements):
    conn = sqlite3.connect(db)
    for statement in statements:
        conn.execute(statement)
    conn.commit()
    conn.close()


def _add(db, fact, text="more"):
    _sql(db, f"insert into facts values ('{fact}', 'p1', '{text}')")


def _drop(db, *facts):
    for fact in facts:
        _sql(db, f"delete from facts where id='{fact}'")


def _ledger(work, pid="p1"):
    return json.loads((work / "ledgers" / f"{pid}.json").read_text())


def _finding_of(loci, source):
    return f"F{[c['source'] for c in loci.calls].index(source) + 1}"


def _failed_collect(argv, **kw):
    return subprocess.CompletedProcess(argv, 5, stdout="", stderr="wsl down")


def _two_facts(box, clock):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "audit loops", "completed", "g", "gap A")])
    _add(work / "cairn.sqlite", "f002", "gap B")
    loci = Loci()
    assert go(box, loci, now=clock)["projects"]["p1"]["result"] == "written"
    return work / "cairn.sqlite", loci


def test_a_restricted_project_loses_its_findings_and_labels_automatically(box):
    tmp, work = box
    db = work / "cairn.sqlite"
    make_db(db, [("p1", "shadow row fields", "completed", "name the fields", "ans")])
    (work / "sessions").mkdir()
    (work / "sessions" / "p1.txt").write_text(f"{UUID_I1} i001\n")
    learn = tmp / "learn"
    learn.mkdir()
    (learn / "shadow_rows.jsonl").write_text("\n".join([
        json.dumps({"kind": "decision", "decision_id": "d1", "session_hash": session_hash(UUID_I1), "task_class": "explore", "tier": "medium"}),
        json.dumps({"kind": "outcome", "decision_id": "d1", "arm": "arm-a", "ok": True})]) + "\n")
    loci = Loci()
    policy = sealed(tmp, _graded_policy())
    run_cmd = _grader_says({"f001": {"tier": "deterministic_derived", "quality": 1.0}})
    assert go(box, loci, policy=policy, run_cmd=run_cmd)["projects"]["p1"]["labels_new"] == 1
    _sql(db, "update facts set description='the 43,711 findings' where id='f001'")
    summary = go(box, loci, policy=policy, run_cmd=run_cmd)
    entry = summary["projects"]["p1"]
    assert entry["result"] == "denied" and summary["errors"] == []
    assert entry["retracted"] == [{"why": "restricted", "facts": ["f001"], "findings": 2, "labels": 1}]
    assert sorted(r["finding_id"] for r in loci.resolved) == ["F1", "F2"]
    lines = [json.loads(x) for x in (learn / "labels.jsonl").read_text().splitlines()]
    assert len(lines) == 2 and lines[1]["retract"] is True and lines[1]["label_id"] == lines[0]["label_id"]
    assert _ledger(work)["facts"] == {} and sorted(_ledger(work)["retracted"]) == ["f001"]
    third = go(box, loci, policy=policy, run_cmd=run_cmd)
    assert third["projects"]["p1"]["result"] == "unchanged" and third["errors"] == [] and len(loci.resolved) == 2


def test_a_restricted_project_is_not_retracted_on_an_unhealthy_pass_but_is_on_the_next_healthy_one(box):
    tmp, work = box
    db = work / "cairn.sqlite"
    make_db(db, [("p1", "benchmark", "completed", "g", "ordinary")])
    loci = Loci()
    go(box, loci)
    _sql(db, "update facts set description='the 43,711 findings' where id='f001'")
    bad = go(box, loci, run_cmd=_failed_collect, collect_cmd=["collect"])
    assert loci.resolved == [] and bad["retraction_allowed"] is False
    assert bad["projects"]["p1"]["warning"] == "restricted; retraction waits: the collector did not succeed this pass"
    assert "p1: denied after earlier write; retraction waits: the collector did not succeed this pass" in bad["errors"]
    assert json.loads((work / "pipeline_state.json").read_text())["projects"]["p1"]["retract_pending"] is True
    good = go(box, loci)
    assert good["projects"]["p1"]["retracted"][0]["findings"] == 1
    assert [r["finding_id"] for r in loci.resolved] == ["F1"]
    assert "retract_pending" not in json.loads((work / "pipeline_state.json").read_text())["projects"]["p1"]


def test_a_deleted_fact_is_retracted_only_after_two_healthy_passes_half_an_hour_apart(box):
    clock = Clock(0.0)
    db, loci = _two_facts(box, clock)
    tmp, work = box
    _drop(db, "f002")
    stored = _finding_of(loci, "cairn:p1/f002")
    clock.t = 100.0
    first = go(box, loci, now=clock)
    assert loci.resolved == [] and "retracted" not in first["projects"]["p1"]
    clock.t = 1000.0
    go(box, loci, now=clock)
    assert loci.resolved == []                                                 # only 900 s since it was first missed
    clock.t = 1900.0
    last = go(box, loci, now=clock)
    assert [(r["finding_id"], r["resolution"]) for r in loci.resolved] == [(stored, "superseded")]
    assert last["projects"]["p1"]["retracted"] == [{"why": "fact deleted", "facts": ["f002"], "findings": 1, "labels": 0}]
    assert list(_ledger(work)["facts"]) == ["f001"]                            # the other fact stays stored
    assert "absent" not in json.loads((work / "pipeline_state.json").read_text())["projects"]["p1"]
    clock.t = 5000.0
    go(box, loci, now=clock)
    assert len(loci.resolved) == 1                                             # and it is not retracted twice


def test_a_fact_that_comes_back_resets_the_wait(box):
    clock = Clock(0.0)
    db, loci = _two_facts(box, clock)
    _add(db, "f003", "gap C")
    _add(db, "f004", "gap D")
    go(box, loci, now=clock)
    _drop(db, "f002")
    clock.t = 100.0
    go(box, loci, now=clock)
    _add(db, "f002", "gap B")
    _drop(db, "f003")                                   # another fact is missing, so the project keeps a pending wait
    clock.t = 1000.0
    go(box, loci, now=clock)
    _drop(db, "f002")
    clock.t = 1500.0
    go(box, loci, now=clock)
    clock.t = 2000.0
    go(box, loci, now=clock)
    assert loci.resolved == []                          # f002: 500 s since its second miss, not 1900
    clock.t = 2900.0
    go(box, loci, now=clock)
    assert [r["finding_id"] for r in loci.resolved] == [_finding_of(loci, "cairn:p1/f003")]   # f003 waited 1900 s, f002 only 1400 s

def test_a_failed_collection_never_counts_as_a_deletion_and_never_clears_the_wait(box):
    clock = Clock(0.0)
    db, loci = _two_facts(box, clock)
    _drop(db, "f002")
    for t in (100.0, 1000.0):
        clock.t = t
        go(box, loci, now=clock)
    clock.t = 2000.0
    bad = go(box, loci, now=clock, run_cmd=_failed_collect, collect_cmd=["collect"])
    assert loci.resolved == [] and bad["retraction_allowed"] is False
    assert bad["retraction_blocked_because"] == "the collector did not succeed this pass"
    clock.t = 2100.0
    go(box, loci, now=clock)
    assert [r["finding_id"] for r in loci.resolved] == [_finding_of(loci, "cairn:p1/f002")]   # the first miss still counted


def test_an_empty_or_projectless_database_retracts_nothing_and_reports_the_missing_project(box):
    clock = Clock(0.0)
    db, loci = _two_facts(box, clock)
    tmp, work = box
    db.unlink()
    make_db(db, [])
    clock.t = 100.0
    go(box, loci, now=clock)
    clock.t = 5000.0
    summary = go(box, loci, now=clock)
    assert loci.resolved == [] and summary["retraction_blocked_because"] == "no projects in the database"
    assert summary["projects_missing"] == ["p1"]
    assert sorted(_ledger(work)["facts"]) == ["f001", "f002"]


def test_a_project_that_vanishes_is_reported_not_retracted_even_when_the_rest_is_healthy(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "a", "completed", "g", "x"), ("p2", "b", "completed", "g", "y")])
    loci = Loci()
    clock = Clock(0.0)
    go(box, loci, now=clock)
    _sql(work / "cairn.sqlite", "delete from projects where id='p2'", "delete from facts where project_id='p2'")
    for t in (100.0, 5000.0):
        clock.t = t
        summary = go(box, loci, now=clock)
    assert summary["retraction_allowed"] is True and summary["projects_missing"] == ["p2"]
    assert loci.resolved == [] and list(_ledger(work, "p2")["facts"]) == ["f001"]


def test_most_of_a_projects_facts_vanishing_at_once_is_blocked_as_a_bad_read(box):
    clock = Clock(0.0)
    db, loci = _two_facts(box, clock)
    tmp, work = box
    _add(db, "f003", "gap C")
    go(box, loci, now=clock)
    _drop(db, "f002", "f003")
    for t in (100.0, 5000.0):
        clock.t = t
        summary = go(box, loci, now=clock)
    assert loci.resolved == [] and summary["retract_blocked"] == {"p1": ["f002", "f003"]}
    assert summary["errors"] == ["p1: 2 of 3 stored facts vanished at once; not retracting (looks like a bad read, check Cairn)"]


def test_a_project_left_with_no_facts_besides_origin_and_goal_is_not_trusted(box):
    clock = Clock(0.0)
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "a", "completed", "g", "x")])
    loci = Loci()
    go(box, loci, now=clock)
    _drop(work / "cairn.sqlite", "f001")
    for t in (100.0, 5000.0):
        clock.t = t
        summary = go(box, loci, now=clock)
    assert loci.resolved == [] and summary["retract_blocked"] == {"p1": ["f001"]}


class FlakyResolve(Loci):
    def __init__(self):
        super().__init__()
        self.down = True

    def resolve(self, **kw):
        if self.down:
            raise RuntimeError("loci timeout")
        super().resolve(**kw)


def test_a_retraction_that_loci_refused_is_finished_on_a_later_healthy_pass(box):
    clock = Clock(0.0)
    db, loci = _two_facts(box, clock)
    tmp, work = box
    flaky = FlakyResolve()
    flaky.calls = loci.calls
    _drop(db, "f002")
    stored = _finding_of(loci, "cairn:p1/f002")
    for t in (100.0, 1000.0, 2000.0):
        clock.t = t
        summary = go(box, flaky, now=clock)
    assert summary["projects"]["p1"]["result"] == "error" and flaky.resolved == []
    assert _ledger(work)["pending_resolve"] == [stored]
    flaky.down = False
    clock.t = 2100.0
    go(box, flaky, now=clock)
    assert [r["finding_id"] for r in flaky.resolved] == [stored] and _ledger(work)["pending_resolve"] == []


def test_a_project_that_turns_restricted_while_reopened_is_still_retracted(box):
    tmp, work = box
    db = work / "cairn.sqlite"
    make_db(db, [("p1", "benchmark", "completed", "g", "ordinary")])
    loci = Loci()
    go(box, loci)
    _sql(db, "update projects set status='active', title='[private] benchmark'")
    summary = go(box, loci)
    assert summary["unfinished"] == ["p1"] and summary["errors"] == []
    assert [r["finding_id"] for r in loci.resolved] == ["F1"]
    assert summary["projects"]["p1"]["retracted"] == [{"why": "restricted", "facts": ["f001"], "findings": 1, "labels": 0}]


def test_a_reopened_project_that_is_not_restricted_keeps_its_findings(box):
    tmp, work = box
    db = work / "cairn.sqlite"
    make_db(db, [("p1", "benchmark", "completed", "g", "ordinary")])
    loci = Loci()
    go(box, loci)
    _sql(db, "update projects set status='active'")
    summary = go(box, loci)
    assert summary["unfinished"] == ["p1"] and loci.resolved == [] and summary["errors"] == []


def test_a_restricted_project_missing_from_the_database_is_an_error_not_a_retraction(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "a", "completed", "g", "x"), ("p2", "b", "completed", "g", "y")])
    loci = Loci()
    go(box, loci)
    _sql(work / "cairn.sqlite", "delete from projects where id='p2'", "delete from facts where project_id='p2'")
    summary = go(box, loci)
    assert loci.resolved == [] and summary["errors"] == ["p2: in the ledgers but not in the database; nothing retracted"]


def test_loci_being_down_is_reported_as_that_not_as_missing_projects(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "a", "completed", "g", "x")])
    go(box, Loci())

    def down():
        raise RuntimeError("refused")

    summary = go(box, Loci(), start=down)
    assert summary["retraction_blocked_because"] == "Loci unreachable" and "projects_missing" not in summary


def test_a_failed_retraction_of_a_restricted_open_project_is_finished_later(box):
    tmp, work = box
    db = work / "cairn.sqlite"
    make_db(db, [("p1", "benchmark", "completed", "g", "ordinary")])
    flaky = FlakyResolve()
    flaky.down = False
    go(box, flaky)
    flaky.down = True
    _sql(db, "update projects set status='active', title='[private] benchmark'")
    first = go(box, flaky)
    assert first["errors"] == ["p1: retraction failed: RuntimeError: loci timeout"] and _ledger(work)["pending_resolve"] == ["F1"]
    flaky.down = False
    go(box, flaky)
    assert [r["finding_id"] for r in flaky.resolved] == ["F1"] and _ledger(work)["pending_resolve"] == []


def test_an_open_projects_work_in_progress_text_alone_does_not_retract(box):
    tmp, work = box
    db = work / "cairn.sqlite"
    make_db(db, [("p1", "benchmark", "completed", "g", "ordinary")])
    loci = Loci()
    go(box, loci)
    _sql(db, "update projects set status='active'", "update facts set description='access is restricted by CORS' where id='f001'")
    summary = go(box, loci)
    assert loci.resolved == [] and summary["errors"] == []


def test_one_corrupt_ledger_does_not_stop_the_other_projects(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "a", "completed", "g", "x"), ("p2", "b", "completed", "g", "y")])
    go(box, Loci())
    _sql(work / "cairn.sqlite", "update projects set status='active' where id='p1'", "update facts set description='z' where project_id='p2'")
    (work / "ledgers" / "p1.json").write_text("{broken")
    loci = Loci()
    summary = go(box, loci)
    assert summary["projects"]["p2"]["result"] == "written" and len(summary["errors"]) == 1
    assert summary["errors"][0].startswith("p1: ledger check failed: ValueError")


def test_with_no_allowlist_nothing_is_written_and_each_denial_is_recorded(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "audit loops", "completed", "find gaps", "gap A"),
                                     ("p2", "other", "completed", "find more", "gap B")])
    loci = Loci()
    summary = pl.run_pipeline(str(work), str(tmp / "learn"), store=loci.store, resolve=loci.resolve)
    assert loci.calls == []
    assert summary["projects"] == {
        "p1": {"result": "denied", "reason": "not on the opt-in allowlist (allow_projects)"},
        "p2": {"result": "denied", "reason": "not on the opt-in allowlist (allow_projects)"}}
    assert summary["errors"] == []


def test_only_the_allowlisted_project_is_written(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "audit loops", "completed", "find gaps", "gap A"),
                                     ("p2", "other", "completed", "find more", "gap B")])
    loci = Loci()
    policy = pl.load_policy(None)
    policy["allow_projects"] = ["p2"]
    summary = pl.run_pipeline(str(work), str(tmp / "learn"), store=loci.store, resolve=loci.resolve, policy=policy)
    assert [c["source"] for c in loci.calls] == ["cairn:p2/f001"]
    assert summary["projects"]["p1"] == {"result": "denied", "reason": "not on the opt-in allowlist (allow_projects)"}
    assert summary["projects"]["p2"]["result"] == "written"


def test_a_restricted_pattern_still_denies_an_allowlisted_project(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p4", "problem 4 review", "completed", "g", "x")])
    loci = Loci()
    summary = go(box, loci)
    assert loci.calls == []
    assert summary["projects"]["p4"]["reason"] == "matches restricted pattern " + repr(r"problem[\s_\-#]*(4|four)\b")


def test_a_project_taken_off_the_allowlist_is_retracted(box):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "audit loops", "completed", "find gaps", "gap A")])
    loci = Loci()
    assert go(box, loci)["projects"]["p1"]["result"] == "written"
    policy = pl.load_policy(None)
    policy["allow_projects"] = ["p9"]
    summary = pl.run_pipeline(str(work), str(tmp / "learn"), store=loci.store, resolve=loci.resolve, policy=policy)
    entry = summary["projects"]["p1"]
    assert entry["result"] == "denied" and entry["retracted"][0]["why"] == "restricted"
    assert [r["finding_id"] for r in loci.resolved] == ["F1"]


def test_an_allowlist_entry_must_be_an_exact_id(tmp_path):
    f = tmp_path / "p.json"
    for bad in (["proj_011 "], [""], "proj_011", [11]):
        f.write_text(json.dumps({"allow_projects": bad}))
        with pytest.raises(ValueError, match="allow_projects must be a list of exact Cairn project ids"):
            pl.load_policy(str(f))
    f.write_text(json.dumps({"allow_projects": ["proj_011", "proj_013"]}))
    assert pl.load_policy(str(f))["allow_projects"] == ["proj_011", "proj_013"]


def test_an_open_project_taken_off_the_allowlist_is_retracted(box):
    tmp, work = box
    db = work / "cairn.sqlite"
    make_db(db, [("p1", "benchmark", "completed", "g", "ordinary")])
    loci = Loci()
    assert go(box, loci)["projects"]["p1"]["result"] == "written"
    _sql(db, "update projects set status='active'")
    policy = pl.load_policy(None)
    policy["allow_projects"] = ["p9"]
    summary = pl.run_pipeline(str(work), str(tmp / "learn"), store=loci.store, resolve=loci.resolve, policy=policy)
    assert summary["unfinished"] == ["p1"] and summary["errors"] == []
    assert [r["finding_id"] for r in loci.resolved] == ["F1"]
    assert summary["projects"]["p1"]["retracted"] == [{"why": "restricted", "facts": ["f001"], "findings": 1, "labels": 0}]


def test_an_open_allowlisted_project_keeps_its_findings(box):  # positive twin
    tmp, work = box
    db = work / "cairn.sqlite"
    make_db(db, [("p1", "benchmark", "completed", "g", "ordinary")])
    loci = Loci()
    go(box, loci)
    _sql(db, "update projects set status='active'")
    summary = go(box, loci)
    assert summary["unfinished"] == ["p1"] and loci.resolved == []


def test_a_project_dropped_from_the_allowlist_between_the_check_and_the_write_is_refused(box, monkeypatch):
    tmp, work = box
    make_db(work / "cairn.sqlite", [("p1", "audit", "completed", "g", "ordinary")])
    loci = Loci()
    policy = allowed()
    real = pl.cairn_loci_writer.load_facts

    def dropped(db, project):
        policy["allow_projects"] = []      # the allowlist changes after the first check passed
        return real(db, project)

    monkeypatch.setattr(pl.cairn_loci_writer, "load_facts", dropped)
    entry = pl.run_pipeline(str(work), str(tmp / "learn"), store=loci.store, resolve=loci.resolve,
                            policy=policy)["projects"]["p1"]
    assert loci.calls == []
    assert (entry["result"], entry["error"]) == ("error", "RestrictedRun: p1 is restricted (not on the opt-in allowlist (allow_projects)); nothing written")
