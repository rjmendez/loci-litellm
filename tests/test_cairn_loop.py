"""One pass of the Cairn loop: grade, gate, label, promote, take back."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from loci_litellm import cairn_loop as loop
from loci_litellm import cairn_pipeline
from loci_litellm.cairn_claims import typed_claims
from loci_litellm.cairn_grader_gate import GateError, load_grader
from loci_litellm.colony_router import session_hash
from tests._cairn_fixtures import GRADER, Loci, claim, lines, loop_policy, make_db, seal, sha

UUID = "11111111-1111-1111-1111-111111111111"
A, B, C, D = claim("A", "1"), claim("B", "0"), claim("C", "maybe"), claim("D", "1", line=40)


class Box:
    def __init__(self, tmp):
        self.tmp, self.work, self.out, self.learn = tmp, tmp / "work", tmp / "out", tmp / "learn"
        (self.work / "sessions").mkdir(parents=True)
        self.learn.mkdir()
        (self.work / "sessions" / "p1.txt").write_text(f"{UUID} i001\n")
        (self.learn / "shadow_rows.jsonl").write_text("\n".join([
            json.dumps({"kind": "decision", "decision_id": "d1", "session_hash": session_hash(UUID), "task_class": "explore", "tier": "medium"}),
            json.dumps({"kind": "outcome", "decision_id": "d1", "arm": "arm-a", "ok": True})]) + "\n")
        self.policy = cairn_pipeline.load_policy(None)
        self.policy["allow_projects"] = ["p1"]
        self.ran = []

    def db(self, projects=None):
        make_db(self.work / "cairn.sqlite", projects or {"p1": {
            "facts": {"f001": lines(A, B, C), "f002": lines(A, D)},
            "intents": [{"id": "i001", "to": "f001"}, {"id": "i002", "to": "f002", "concluded": "2026-01-01T00:20:00Z"}]}})

    def run_cmd(self, argv, **kw):
        self.ran.append(argv)
        return subprocess.run(argv, **kw)

    def go(self, sealed, **kw):
        kw.setdefault("run_cmd", self.run_cmd)
        return loop.run_loop(str(self.work / "cairn.sqlite"), str(self.out), self.policy, loop_policy(*sealed),
                             learn_dir=str(self.learn), now=lambda: 5.0, **kw)

    def labels(self):
        path = self.learn / "labels.jsonl"
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []

    def files(self):
        return sorted(p.relative_to(self.tmp).as_posix() for p in self.tmp.rglob("*") if p.is_file())


@pytest.fixture
def box(tmp_path):
    return Box(tmp_path)


def test_a_qualifying_grader_labels_and_promotes(box):
    box.db()
    loci = Loci()
    sealed = seal(box.tmp / "g")
    done = box.go(sealed, write_labels=True, loci=loci.calls())
    assert done["errors"] == []
    p1 = done["projects"]["p1"]
    assert (p1["typed_claims"], p1["claims_repeated"], p1["grades"]) == (4, 1, {"pass": 2, "fail": 1, "unverifiable": 1})
    assert p1["labels"] == {"written": True, "new": 1, "existing": 0, "regrade_ignored": 0, "retracted_skipped": 0}
    assert p1["promotion"] == {"written": True, "quarantined": 7, "promoted": 2, "existing": 0, "skipped": 2, "older_withdrawn": 0}
    # f001 stated A (pass), B (fail) and C (unverifiable): one of two decided claims passed
    assert [(x["project"], x["fact"], x["arm"], x["quality"], x["attested"]) for x in box.labels()] == \
        [("p1", "f001", "arm-a", 0.5, False)]
    trusted = [f for f in loci.findings if f["investigation_id"] == "cairn-verified"]
    assert [(f["text"], f["evidence_provenance_tier"]) for f in trusted] == [
        ("A = 1 at a.c:10-10", "model_asserted"), ("grade pass: value 1 (A at a.c:10-10)", "deterministic_derived"),
        ("D = 1 at a.c:40-40", "model_asserted"), ("grade pass: value 1 (D at a.c:40-40)", "deterministic_derived")]
    assert trusted[1]["derived_from"] == [trusted[0]["id"]]
    assert trusted[1]["metadata"]["receipt"]["grader_sha256"] == sealed[1]


@pytest.mark.parametrize("change", [{"entry_attack_round": None}, {"result": "failed"}, {"by": "builder"}])
def test_a_grader_that_does_not_qualify_is_recorded_and_feeds_nothing(box, change):
    box.db()
    loci = Loci()
    done = box.go(seal(box.tmp / "g", **change), write_labels=True, loci=loci.calls())
    p1 = done["projects"]["p1"]
    assert p1["grades"] == {"pass": 2, "fail": 1, "unverifiable": 1} and done["errors"] == []
    assert p1["feedback"].startswith("recorded only: ") and "labels" not in p1 and "promotion" not in p1
    assert (loci.findings, loci.started, box.labels()) == ([], [], [])
    record = json.loads(next((box.out / "grades" / "p1").iterdir()).read_text())
    assert [(c["claim"]["symbol"], c["fact"], c["result"]) for c in record["claims"]] == [
        ("A", "f001", "pass"), ("B", "f001", "fail"), ("C", "f001", "unverifiable"), ("D", "f002", "pass")]


def test_without_the_flags_only_own_files_are_written(box):
    box.db()
    sealed = seal(box.tmp / "g")
    before = box.files()
    done = box.go(sealed)
    assert done["projects"]["p1"]["labels"] == {"written": False, "new": 1, "existing": 0, "regrade_ignored": 0, "retracted_skipped": 0}
    assert done["projects"]["p1"]["promotion"] == {"written": False, "would_promote": 2}
    new = [f for f in box.files() if f not in before]
    assert [f for f in new if not f.startswith("out/")] == []
    assert sorted(f for f in new if "/grades/" not in f) == ["out/loop_state.json", "out/loop_status.json", "out/next_work.json",
                                                             "out/next_work.md", "out/scorecard.json", "out/scorecard_costs.json"]


def test_a_second_pass_neither_grades_nor_writes_again(box):
    box.db()
    loci, sealed = Loci(), seal(box.tmp / "g")
    box.go(sealed, write_labels=True, loci=loci.calls())
    n = len(loci.findings)
    p1 = box.go(sealed, write_labels=True, loci=loci.calls())["projects"]["p1"]
    assert (len(box.ran), len(loci.findings), n, len(box.labels()), loci.resolved) == (1, 11, 11, 1, [])
    assert p1["promotion"] == {"written": True, "quarantined": 0, "promoted": 0, "existing": 2, "skipped": 2, "older_withdrawn": 0}


def test_denied_and_unfinished_projects_are_never_graded(box):
    facts = {"f001": lines(A)}
    intents = [{"id": "i001", "to": "f001"}]
    box.db({"p1": {"facts": facts, "intents": intents}, "p2": {"facts": facts, "intents": intents},
            "p3": {"facts": {"f001": lines(A) + "\nthe 43,711 findings"}, "intents": intents},
            "p4": {"facts": facts, "intents": intents, "status": "active"}})
    box.policy["allow_projects"] = ["p1", "p3", "p4"]
    done = box.go(seal(box.tmp / "g"))
    assert done["denied"] == {"p2": "not on the opt-in allowlist (allow_projects)",
                              "p3": r"matches restricted pattern '43[\\s,._]?711'"}
    assert done["unfinished"] == ["p4"] and list(done["projects"]) == ["p1"]
    assert len(box.ran) == 1 and [p.name for p in (box.out / "grades").iterdir()] == ["p1"]
    assert [r["project"] for r in json.loads((box.out / "scorecard.json").read_text())["projects"]] == ["p1"]


@pytest.mark.parametrize("project,why", [
    ({"facts": {"f001": "all prose"}}, "none: no typed claims (its facts are prose)"),
    ({"title": "Research", "facts": {"f001": lines(A)}}, "none: the loop policy names no kind for this question"),
])
def test_what_cannot_be_graded_says_why(box, project, why):
    box.db({"p1": project})
    done = box.go(seal(box.tmp / "g"))
    assert (done["projects"]["p1"]["grades"], done["errors"], box.ran) == (why, [], [])


def test_a_grader_for_another_kind_is_not_run(box):
    box.db()
    done = box.go(seal(box.tmp / "g", entry_claim_kinds=["Q2"]))
    assert (done["projects"]["p1"]["grades"], box.ran) == ("none: g.py does not grade kind Q1", [])


def test_an_edited_grader_grades_nothing_and_the_scorecard_still_comes(box):
    box.db()
    sealed = seal(box.tmp / "g")
    (box.tmp / "g" / "g.py").write_text(GRADER + "#\n")
    done = box.go(sealed)
    assert done["errors"] == ["no grading: g.py does not have the sha256 its lock entry states"]
    assert (done["projects"]["p1"]["grades"], box.ran) == ("none: no usable grader", [])
    assert json.loads((box.out / "scorecard.json").read_text())["projects"][0]["typed_claims"] == 4


def test_revoking_the_grader_takes_labels_and_claims_back(box):
    box.db()
    loci = Loci()
    box.go(seal(box.tmp / "g"), write_labels=True, loci=loci.calls())
    revoked = seal(box.tmp / "g", result="failed")
    waiting = box.go(revoked)["projects"]["p1"]["taken_back"]              # no flag: nothing may be written yet
    assert waiting == {"why": "the lock no longer records a passed attack round", "waiting": ["labels", "promoted"]}
    assert (len(box.labels()), loci.resolved) == (1, [])
    done = box.go(revoked, write_labels=True, loci=loci.calls())["projects"]["p1"]
    assert done["taken_back"] == {"why": "the lock no longer records a passed attack round", "labels": 1, "findings": 4, "waiting": []}
    assert [(x.get("retract"), x["fact"]) for x in box.labels()] == [(None, "f001"), (True, "f001")]
    trusted = [f["id"] for f in loci.findings if f["investigation_id"] == "cairn-verified"]
    assert sorted(r["finding_id"] for r in loci.resolved) == sorted(trusted) and len(trusted) == 4
    assert {(r["investigation_id"], r["resolution"]) for r in loci.resolved} == {("cairn-verified", "superseded")}
    again = box.go(revoked, write_labels=True, loci=loci.calls())["projects"]["p1"]
    assert "taken_back" not in again and len(loci.resolved) == 4 and len(box.labels()) == 2


def test_a_missing_attack_report_stops_new_feedback_but_takes_nothing_back(box):
    box.db()
    loci, sealed = Loci(), seal(box.tmp / "g")
    box.go(sealed, write_labels=True, loci=loci.calls())
    (box.tmp / "g" / "attack.md").unlink()
    p1 = box.go(sealed, write_labels=True, loci=loci.calls())["projects"]["p1"]
    assert p1["feedback"] == "recorded only: the attack report is missing or its sha256 differs"
    assert "taken_back" not in p1 and (loci.resolved, len(box.labels())) == ([], 1)


def test_a_project_taken_off_the_allowlist_loses_its_labels_and_claims(box):
    box.db()
    loci, sealed = Loci(), seal(box.tmp / "g")
    box.go(sealed, write_labels=True, loci=loci.calls())
    box.policy["allow_projects"] = []
    done = box.go(sealed, write_labels=True, loci=loci.calls())
    assert done["projects"]["p1"]["taken_back"] == {
        "why": "no longer approved: not on the opt-in allowlist (allow_projects)", "labels": 1, "findings": 4, "waiting": []}
    assert list(done["denied"]) == ["p1"]


def test_grading_again_with_a_new_grader_replaces_the_promoted_copies(box):
    box.db()
    loci = Loci()
    box.go(seal(box.tmp / "g"), loci=loci.calls())
    old = [f["id"] for f in loci.findings if f["investigation_id"] == "cairn-verified"]
    done = box.go(seal(box.tmp / "g2", code=GRADER + "# v2\n"), loci=loci.calls())
    assert done["projects"]["p1"]["promotion"]["promoted"] == 2
    assert done["projects"]["p1"]["promotion"]["older_withdrawn"] == 4
    assert sorted(r["finding_id"] for r in loci.resolved) == sorted(old)


def test_a_secret_in_a_claim_stops_every_write_of_that_project(box):
    box.db({"p1": {"facts": {"f001": lines(A, claim("KEY", "sk-" + "a" * 24))}, "intents": [{"id": "i001", "to": "f001"}]}})
    loci = Loci()
    done = box.go(seal(box.tmp / "g"), loci=loci.calls())
    assert done["errors"] == ["p1: ValueError: a claim of p1 matches a secret pattern; none of its claims may leave"]
    assert (loci.findings, loci.started) == ([], [])


# --- the grader's answer is checked --------------------------------------------------------------

def _swap(old, new):
    assert old in GRADER
    return GRADER.replace(old, new)


@pytest.mark.parametrize("code,why", [
    (_swap('"snapshot_tree": snap', '"snapshot_tree": "b"'), "the receipt does not match on snapshot_tree"),
    (_swap("hashlib.sha256(raw).hexdigest()", '"0"'), "the receipt does not match on claims_sha256"),
    (_swap('"grader_sha256": me', '"grader_sha256": "0"'), "the receipt does not match on grader_sha256"),
    (_swap("for r in rows) + json", "for r in rows[1:]) + json"), "did not give exactly one result per claim"),
    (_swap('"unverifiable")}', '"unverifiable")}; counts["pass"] += 1'), "the receipt counts do not match its rows"),
    (_swap('.get(v, "unverifiable")', '.get(v, "ok")'), "did not give exactly one result per claim"),
    ("import sys; sys.exit('boom')", "exited 1: boom"),
    ("pass", "left no readable result file"),
])
def test_a_grader_answer_that_does_not_add_up_is_refused(box, code, why):
    box.db()
    loci = Loci()
    done = box.go(seal(box.tmp / "g", code=code), write_labels=True, loci=loci.calls())
    assert len(done["errors"]) == 1 and why in done["errors"][0] and done["errors"][0].startswith("p1: GradeError: ")
    assert (loci.findings, box.labels(), (box.out / "grades").exists()) == ([], [], False)


def test_the_file_that_runs_is_the_file_that_was_checked(box):
    lock, digest = seal(box.tmp / "g")
    grader = load_grader(lock, digest)
    claims = [{"fact": "f001", "id": "x", "claim": A}]
    ran = []

    def spy(argv, **kw):
        ran.append(sha(open(argv[2], "rb").read()))
        return subprocess.run(argv, **kw)
    assert [r["result"] for r in loop.grade(grader, claims, "a" * 40, loop_policy(lock, digest), spy)["results"]] == ["pass"]
    assert ran == [digest]
    (box.tmp / "g" / "g.py").write_text("swapped after the check")
    with pytest.raises(GateError, match="g.py changed after it was checked"):
        loop.grade(grader, claims, "a" * 40, loop_policy(lock, digest), spy)
    assert ran == [digest]


def test_windows_paths_are_translated_only_for_wsl(box):
    assert loop._wsl(r"C:\Users\x\g.py") == "/mnt/c/Users/x/g.py"
    assert loop._wsl("/tmp/g.py") == "/tmp/g.py"
    grader, ran = load_grader(*seal(box.tmp / "g")), []

    def refuse(argv, **kw):
        ran.append(argv)
        return subprocess.CompletedProcess(argv, 5, stdout="no such distribution", stderr="")
    for wsl in (True, False):
        policy = loop_policy("l", "0", wsl_paths=wsl, grader_argv=["{grader}", "{snapshot}", "{claims}", "{out}"])
        with pytest.raises(loop.GradeError, match="g.py exited 5: no such distribution"):
            loop.grade(grader, [{"fact": "f001", "id": "x", "claim": A}], "/snap", policy, refuse)
    (there, here) = ran
    assert (there[1], here[1]) == ("/snap", "/snap")
    assert [loop._wsl(p).rsplit("/", 1)[-1] for p in here] == ["g.py", "snap", "claims.jsonl", "grades.jsonl"]
    assert all("\\" not in p for p in there) and [loop._wsl(p) == p for p in here] == [os.sep == "/", True, os.sep == "/", os.sep == "/"]


# --- claims, quality, policy ---------------------------------------------------------------------

def test_a_repeated_claim_belongs_to_the_fact_concluded_first():
    project = {"facts": {"origin": lines(D), "f001": lines(A), "f002": lines({**A, "quote": "other"}, B)},
               "intents": [{"id": "i1", "to": "f001", "concluded": "2"}, {"id": "i2", "to": "f002", "concluded": "1"}]}
    claims, repeated = typed_claims(project)
    assert [(c["fact"], c["claim"]["symbol"]) for c in claims] == [("f002", "A"), ("f002", "B")]
    assert repeated == 1


def test_a_fact_with_only_unverifiable_claims_has_no_quality():
    rows = [("f1", "unverifiable"), ("f2", "pass"), ("f2", "fail"), ("f2", "pass"), ("f3", "fail"), ("f3", "unverifiable")]
    assert loop.fact_quality({"claims": [{"fact": f, "result": r} for f, r in rows]}) == {"f2": 0.6667, "f3": 0.0}


@pytest.mark.parametrize("change,why", [
    ({"surprise": 1}, "only the keys"), ({"grader_argv": ["python", "{grader}"]}, "grader_argv must hold"),
    ({"kinds": [{"name": "Q1", "match": "x"}]}, "every kind needs name, match and snapshot"),
    ({"compare": {"min_projects": 1}}, "min_projects must be at least 2"),
])
def test_a_bad_loop_policy_is_refused_and_the_good_one_loads(tmp_path, change, why):
    good = loop_policy("l", "0" * 64)
    path = tmp_path / "p.json"
    path.write_text(json.dumps(good))
    assert loop.load_loop_policy(str(path)) == good
    path.write_text(json.dumps({**good, **change}))
    with pytest.raises(ValueError, match=why):
        loop.load_loop_policy(str(path))


def test_the_command_line_writes_only_with_its_flags(box, monkeypatch, capsys):
    import loci_litellm.loci_mcp_transport as tr
    box.db()
    lock, digest = seal(box.tmp / "g")
    loci = Loci()

    class Client:
        def __init__(self, url):
            self.store, self.resolve, self.start, self.find_by_key = loci.store, loci.resolve, loci.start, loci.find

        def call(self, tool, **kw):
            assert tool == "investigation_load"
            return {"manifest": {"acl": []}, "recent_findings": []}
    monkeypatch.setattr(tr, "LociMcp", Client)
    (box.tmp / "pol.json").write_text(json.dumps({"allow_projects": ["p1"]}))
    (box.tmp / "loop.json").write_text(json.dumps(loop_policy(lock, digest)))
    base = ["--workdir", str(box.work), "--policy", str(box.tmp / "pol.json"), "--loop-policy", str(box.tmp / "loop.json"),
            "--out", str(box.out), "--learn-dir", str(box.learn), "--loci-url", "http://127.0.0.1:1/mcp"]
    assert loop.main(base) == 0
    assert (loci.findings, box.labels()) == ([], [])
    assert loop.main([*base, "--write-labels", "--promote"]) == 0
    assert (len(loci.findings), len(box.labels())) == (11, 1)
    capsys.readouterr()
    with cairn_pipeline._Lock(str(box.work / "pipeline.lock")):            # the pipeline is writing labels right now
        assert loop.main([*base, "--write-labels"]) == 0
    assert "pipeline.lock" in json.loads(capsys.readouterr().out)["skipped"]
    for bad in (["--loci-url", "http://10.0.0.1:8000/mcp"],):
        with pytest.raises(SystemExit):
            loop.main([*base, *bad])
    assert "must be a server on this machine" in capsys.readouterr().err


def test_python_is_the_interpreter_used_here():
    assert loop_policy("l", "0")["grader_argv"][0] == sys.executable
