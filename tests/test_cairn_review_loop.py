"""Review loop: a graded plan is stored in quarantine once, and only passing claims are promoted."""
from __future__ import annotations

import copy
import json

import pytest

from loci_litellm import cairn_review_loop as loop
from tests._cairn_fixtures import seal

INV = "q__bma360-review__s0"
SHA = "5" * 64


def gate(sha):
    """Only the grader of these plans qualifies; the real gate is tested in test_cairn_grader_gate."""
    return None if sha == SHA else f"not {sha}"


def claim(n, text):
    key = f"run:{n}:abc{n}"
    return key, {"tool": "investigation_store", "args": {
        "investigation_id": INV, "finding_type": "observed", "source": "cairn-review:run", "text": text,
        "evidence_provenance_tier": "model_asserted",
        "metadata": {"idempotency_key": key, "run_id": "run", "engine_claim_n": n}}}


def grade(ckey, result, sha=SHA):
    return {"tool": "investigation_store", "args": {
        "investigation_id": INV, "finding_type": "observed", "source": "grader:grade_q1_v2.py",
        "text": f"grade {result} (claim {ckey})", "evidence_provenance_tier": "deterministic_derived",
        "derived_from": [f"<finding id of {ckey}>"],
        "metadata": {"idempotency_key": f"{ckey}:g", "result": result, "receipt": {"grader_sha256": sha}}}}


def make_plan(extra=(), sha=SHA):
    k0, c0 = claim(0, "A is 1")
    k1, c1 = claim(1, "B is 2")
    _, c2 = claim(2, "C is 3")
    calls = [{"tool": "investigation_start", "args": {"investigation_id": INV, "context": "{}"}},
             c0, grade(k0, "pass", sha), c1, grade(k1, "fail", sha), c2, *extra]
    return {"summary": {"ok": True, "problems": []}, "calls": calls}


def second_grade(ckey, result, tag):
    g = grade(ckey, result)
    g["args"]["metadata"]["idempotency_key"] = f"{ckey}:{tag}"
    return g


class Recorder:
    """Ids are unique per store (investigation + counter), so a finding cited across investigations shows."""

    def __init__(self, fail_on=None):
        self.stores, self.starts, self.fail_on = [], [], fail_on

    def store(self, **kw):
        if self.fail_on and self.fail_on(kw):
            self.fail_on = None
            raise RuntimeError("loci down")
        self.stores.append(kw)
        return f"{kw['investigation_id']}#{len(self.stores)}"

    def start(self, **kw):
        self.starts.append(kw)

    def texts(self, inv=None):
        return [s["text"] for s in self.stores if inv is None or s["investigation_id"] == inv]


TRUSTED = "bma360-review-verified"
ALL_KEYS = ["run:0:abc0", "run:0:abc0:g", "run:1:abc1", "run:1:abc1:g", "run:2:abc2"]


def test_execute_stores_claims_then_grades_citing_real_ids(tmp_path):
    rec, led = Recorder(), str(tmp_path / "l.json")
    out = loop.execute(make_plan(), led, rec.store, start=rec.start)
    assert rec.texts() == ["A is 1", "grade pass (claim run:0:abc0)", "B is 2", "grade fail (claim run:1:abc1)", "C is 3"]
    assert rec.stores[1]["derived_from"] == [f"{INV}#1"]
    assert rec.stores[3]["derived_from"] == [f"{INV}#3"]
    assert (out["stored"], out["existing"], out["refused"]) == (ALL_KEYS, [], [])
    assert rec.starts == [{"investigation_id": INV, "context": "{}"}]


def test_rerun_stores_nothing(tmp_path):
    rec, led = Recorder(), str(tmp_path / "l.json")
    loop.execute(make_plan(), led, rec.store)
    out = loop.execute(make_plan(), led, rec.store)
    assert len(rec.stores) == 5
    assert (out["stored"], out["existing"]) == ([], ALL_KEYS)


def test_changed_content_under_a_stored_key_is_refused(tmp_path):
    rec, led = Recorder(), str(tmp_path / "l.json")
    loop.execute(make_plan(), led, rec.store)
    plan = make_plan()
    plan["calls"][4]["args"]["metadata"]["result"] = "pass"      # fail -> pass after the fact
    with pytest.raises(loop.PlanError, match="run:1:abc1:g changed since it was stored"):
        loop.execute(plan, led, rec.store)


def test_ledger_of_another_investigation_is_refused(tmp_path):
    led = tmp_path / "l.json"
    led.write_text(json.dumps({"investigation": "q__other", "stored": {}, "inflight": {}, "promoted": {}}))
    with pytest.raises(loop.PlanError, match="ledger belongs to 'q__other'"):
        loop.execute(make_plan(), str(led), Recorder().store)


def crashed_ledger(tmp_path):
    rec, led = Recorder(fail_on=lambda kw: kw["text"] == "B is 2"), str(tmp_path / "l.json")
    with pytest.raises(RuntimeError, match="loci down"):
        loop.execute(make_plan(), led, rec.store)
    return led


def test_crash_then_find_adopts_the_store_that_landed(tmp_path):
    led = crashed_ledger(tmp_path)
    rec = Recorder()
    out = loop.execute(make_plan(), led, rec.store, find=lambda inv, key: "LANDED" if key == "run:1:abc1" else None)
    assert out["adopted"] == ["run:1:abc1"]
    assert rec.texts() == ["grade fail (claim run:1:abc1)", "C is 3"]
    assert rec.stores[0]["derived_from"] == ["LANDED"]


def test_crash_then_find_none_stores_it_again(tmp_path):
    led = crashed_ledger(tmp_path)
    rec = Recorder()
    out = loop.execute(make_plan(), led, rec.store, find=lambda inv, key: None)
    assert out["adopted"] == [] and rec.texts() == ["B is 2", "grade fail (claim run:1:abc1)", "C is 3"]


def test_crash_without_find_refuses_instead_of_storing_twice(tmp_path):
    led = crashed_ledger(tmp_path)
    rec = Recorder()
    with pytest.raises(loop.PlanError, match="stored:run:1:abc1 was in flight"):
        loop.execute(make_plan(), led, rec.store)
    assert rec.stores == []


def test_grade_with_unstored_claim_is_refused(tmp_path):
    plan = make_plan()
    del plan["calls"][1]                       # drop claim 0, keep its grade
    rec = Recorder()
    out = loop.execute(plan, str(tmp_path / "l.json"), rec.store)
    assert out["refused"] == [{"key": "run:0:abc0:g", "why": "grade names a claim that was not stored"}]
    assert "grade pass (claim run:0:abc0)" not in rec.texts()


@pytest.mark.parametrize("mutate,match", [
    (lambda p: p["calls"][0]["args"].update(investigation_id="trusted"), "not a quarantine"),
    (lambda p: p["summary"].update(ok=False, problems=["x"]), "not ok"),
    (lambda p: p["calls"][1]["args"].update(investigation_id="q__other"), "different investigation"),
    (lambda p: p["calls"][1]["args"]["metadata"].pop("idempotency_key"), "no idempotency_key"),
    (lambda p: p["calls"].append(copy.deepcopy(p["calls"][1])), "duplicate idempotency key"),
    (lambda p: p["calls"][1].update(tool="memory_promote"), "unexpected tool"),
    (lambda p: p["calls"][2]["args"].update(derived_from=["some-trusted-finding"]), "only hold <finding id of KEY>"),
    (lambda p: p["calls"][1].pop("args"), "every call needs an args object"),
    (lambda p: p["calls"][2]["args"].update(derived_from=["<finding id of run:0:abc0>", "<finding id of run:1:abc1>"]),
     "a grade must cite exactly one claim"),
    (lambda p: p["calls"][2]["args"].pop("derived_from"), "a grade must cite exactly one claim"),
])
def test_bad_plan_is_refused_before_any_write(tmp_path, mutate, match):
    plan = make_plan()
    mutate(plan)
    rec = Recorder()
    with pytest.raises(loop.PlanError, match=match):
        loop.execute(plan, str(tmp_path / "l.json"), rec.store, start=rec.start)
    assert rec.stores == [] and rec.starts == []


def executed(tmp_path, plan=None):
    rec, led = Recorder(), str(tmp_path / "l.json")
    loop.execute(plan or make_plan(), led, rec.store)
    rec.stores.clear()
    return rec, led


def test_promote_copies_only_passing_claim_with_its_grade(tmp_path):
    rec, led = executed(tmp_path)
    out = loop.promote(make_plan(), led, rec.store, TRUSTED, gate=gate, start=rec.start)
    assert out["promoted"] == ["run:0:abc0"]
    assert out["skipped"] == [{"key": "run:1:abc1", "why": "grade result 'fail'"},
                              {"key": "run:2:abc2", "why": "no grade"}]
    claim_w, grade_w = rec.stores
    assert (claim_w["investigation_id"], claim_w["text"], claim_w["evidence_provenance_tier"]) == \
        (TRUSTED, "A is 1", "model_asserted")
    assert claim_w["metadata"]["promoted_from"] == f"{INV}:{INV}#1"
    # the grade cites the TRUSTED copy, never the quarantine finding
    assert (grade_w["investigation_id"], grade_w["evidence_provenance_tier"], grade_w["derived_from"]) == \
        (TRUSTED, "deterministic_derived", [f"{TRUSTED}#1"])
    assert [s["investigation_id"] for s in rec.starts] == [TRUSTED]


def test_unverifiable_and_missing_results_do_not_promote(tmp_path):
    for result in ("unverifiable", None):
        plan = make_plan()
        plan["calls"][2]["args"]["metadata"]["result"] = result
        rec, led = executed(tmp_path, plan)
        out = loop.promote(plan, led, rec.store, TRUSTED, gate=gate)
        assert (rec.stores, out["promoted"]) == ([], [])
        assert out["skipped"][0] == {"key": "run:0:abc0", "why": f"grade result {result!r}"}
        (tmp_path / "l.json").unlink()


@pytest.mark.parametrize("sha", ["6" * 64, None])
def test_a_grade_from_a_grader_that_does_not_qualify_does_not_promote(tmp_path, sha):
    plan = make_plan([second_grade("run:0:abc0", "pass", "g2")])          # one good grade does not excuse the other
    plan["calls"][-1]["args"]["metadata"]["receipt"] = {"grader_sha256": sha} if sha else "none"
    rec, led = executed(tmp_path, plan)
    out = loop.promote(plan, led, rec.store, TRUSTED, gate=gate, start=rec.start)
    assert (rec.stores, rec.starts, out["promoted"]) == ([], [], [])
    assert out["skipped"][0] == {"key": "run:0:abc0", "why": f"grader does not qualify: not {sha}"}


def test_withdraw_resolves_every_promoted_finding_once_and_survives_a_crash(tmp_path):
    rec, led = executed(tmp_path)
    loop.promote(make_plan(), led, rec.store, TRUSTED, gate=gate)
    calls, down = [], [True]

    def resolve(**kw):
        calls.append(kw)
        if len(calls) == 2 and down.pop():
            raise RuntimeError("loci down")
    with pytest.raises(RuntimeError, match="loci down"):
        loop.withdraw(led, resolve, TRUSTED, reason="revoked")
    first, second = calls[0]["finding_id"], calls[1]["finding_id"]
    assert sorted([first, second]) == [f"{TRUSTED}#1", f"{TRUSTED}#2"]
    assert loop.withdraw(led, resolve, TRUSTED, reason="revoked") == [second]
    assert calls[2] == {"investigation_id": TRUSTED, "finding_id": second, "resolution": "superseded"}
    assert loop.withdraw(led, resolve, TRUSTED, reason="revoked") == [] and len(calls) == 3
    kept = json.loads(open(led, encoding="utf-8").read())
    assert kept["promoted"] == {} and {w["reason"] for w in kept["withdrawn"].values()} == {"revoked"}


def test_promote_twice_is_a_noop(tmp_path):
    rec, led = executed(tmp_path)
    loop.promote(make_plan(), led, rec.store, TRUSTED, gate=gate)
    n = len(rec.stores)
    out = loop.promote(make_plan(), led, rec.store, TRUSTED, gate=gate)
    assert (len(rec.stores), out["existing"], out["promoted"]) == (n, ["run:0:abc0"], [])


def test_two_passing_grades_promote_the_claim_once(tmp_path):
    plan = make_plan([second_grade("run:0:abc0", "pass", "g2")])
    rec, led = executed(tmp_path, plan)
    out = loop.promote(plan, led, rec.store, TRUSTED, gate=gate)
    assert out["promoted"] == ["run:0:abc0"]
    assert rec.texts(TRUSTED).count("A is 1") == 1


def test_one_failing_grade_keeps_the_claim_in_quarantine(tmp_path):
    plan = make_plan([second_grade("run:0:abc0", "fail", "g2")])
    rec, led = executed(tmp_path, plan)
    out = loop.promote(plan, led, rec.store, TRUSTED, gate=gate)
    assert (rec.stores, out["promoted"]) == ([], [])
    assert out["skipped"][0] == {"key": "run:0:abc0", "why": "grade result 'fail'"}


def test_promote_refuses_a_plan_changed_after_quarantine(tmp_path):
    plan = make_plan()
    rec, led = executed(tmp_path, plan)
    tampered = make_plan()
    tampered["calls"][4]["args"]["metadata"]["result"] = "pass"      # failed claim 1 flipped to pass
    out = loop.promote(tampered, led, rec.store, TRUSTED, gate=gate)
    assert out["promoted"] == ["run:0:abc0"]
    assert {"key": "run:1:abc1", "why": "claim or grade not in quarantine as planned"} in out["skipped"]
    assert "B is 2" not in rec.texts()


def test_promote_crash_between_claim_and_grade_does_not_duplicate(tmp_path):
    rec, led = executed(tmp_path)
    rec.fail_on = lambda kw: kw["evidence_provenance_tier"] == "deterministic_derived"
    with pytest.raises(RuntimeError, match="loci down"):
        loop.promote(make_plan(), led, rec.store, TRUSTED, gate=gate)
    out = loop.promote(make_plan(), led, rec.store, TRUSTED, gate=gate, find=lambda inv, key: None)
    assert out["promoted"] == ["run:0:abc0"]
    assert rec.texts(TRUSTED) == ["A is 1", "grade pass (claim run:0:abc0)"]


def test_promote_crash_without_find_refuses(tmp_path):
    rec, led = executed(tmp_path)
    rec.fail_on = lambda kw: kw["evidence_provenance_tier"] == "deterministic_derived"
    with pytest.raises(RuntimeError, match="loci down"):
        loop.promote(make_plan(), led, rec.store, TRUSTED, gate=gate)
    with pytest.raises(loop.PlanError, match="was in flight"):
        loop.promote(make_plan(), led, rec.store, TRUSTED, gate=gate)


def test_promote_before_execute_promotes_nothing(tmp_path):
    rec = Recorder()
    out = loop.promote(make_plan(), str(tmp_path / "l.json"), rec.store, TRUSTED, gate=gate, start=rec.start)
    assert (rec.stores, rec.starts, out["promoted"]) == ([], [], [])
    assert out["skipped"][0] == {"key": "run:0:abc0", "why": "claim or grade not in quarantine as planned"}


@pytest.mark.parametrize("target", ["Q__x", " q__x"])
def test_promote_into_quarantine_is_refused(tmp_path, target):
    with pytest.raises(loop.PlanError, match="must not be a quarantine"):
        loop.promote(make_plan(), str(tmp_path / "l.json"), Recorder().store, target, gate=gate)


def test_main_runs_plan_and_promotes_via_the_transport(tmp_path, monkeypatch, capsys):
    class Client:
        calls = []
        contexts = []

        def __init__(self, url):
            self.n = 0

        def start(self, inv, title, context=""):
            Client.calls.append(("start", inv))
            Client.contexts.append(context)

        def store(self, **kw):
            self.n += 1
            Client.calls.append(("store", kw["investigation_id"], kw["text"]))
            return f"id{self.n}"

        def find_by_key(self, inv, key):
            return None

    import loci_litellm.loci_mcp_transport as tr
    monkeypatch.setattr(tr, "LociMcp", Client)
    plan_f = tmp_path / "plan.json"
    lock, sha = seal(tmp_path / "g")
    plan = make_plan(sha=sha)
    plan["calls"][0]["args"]["context"] = {"kind": "agent_run_quarantine", "run_id": "run"}
    plan_f.write_text(json.dumps(plan))
    argv = ["--plan", str(plan_f), "--ledger", str(tmp_path / "l.json"), "--trusted", TRUSTED]
    with pytest.raises(SystemExit):
        loop.main(argv)
    assert Client.calls == [] and "--trusted needs --lock" in capsys.readouterr().err
    assert loop.main([*argv, "--lock", lock]) == 0
    assert [c for c in Client.calls if c[0] == "store" and c[1] == TRUSTED] == [
        ("store", TRUSTED, "A is 1"), ("store", TRUSTED, "grade pass (claim run:0:abc0)")]
    assert Client.calls[0] == ("start", INV)
    assert Client.contexts[0] == 'context: {"kind": "agent_run_quarantine", "run_id": "run"}'   # bare JSON text is re-parsed by the live MCP layer


def test_main_prefixes_json_looking_string_context(tmp_path, monkeypatch):
    contexts = []

    class Client:
        def __init__(self, url):
            pass

        def start(self, inv, title, context=""):
            contexts.append(context)

        def store(self, **kw):
            return "id"

        def find_by_key(self, inv, key):
            return None

    import loci_litellm.loci_mcp_transport as tr
    monkeypatch.setattr(tr, "LociMcp", Client)
    plan_f = tmp_path / "plan.json"
    plan_f.write_text(json.dumps(make_plan()))            # make_plan's context is the string "{}"
    assert loop.main(["--plan", str(plan_f), "--ledger", str(tmp_path / "l.json")]) == 0
    assert contexts == ["context: {}"]                    # JSON-looking text is prefixed so the server keeps it a string


def test_context_plain_text_is_unchanged():
    assert loop._context("plain note") == "plain note"


@pytest.mark.parametrize("value,expected", [
    ({"b": 1, "a": 2}, 'context: {"a": 2, "b": 1}'),
    (["a", 1], 'context: ["a", 1]'),
    (" {}", "context:  {}"),
    ("123", "context: 123"),
    (None, "context: null"),
    ("not json {", "not json {"),
])
def test_context_json_text_is_prefixed_and_other_text_is_not(value, expected):
    assert loop._context(value) == expected


def test_find_by_key_sees_a_top_level_idempotency_key(monkeypatch):
    from loci_litellm.loci_mcp_transport import LociMcp
    client = LociMcp("http://127.0.0.1:1/mcp")
    findings = [{"id": "X1", "metadata": {"idempotency_key": "other"}},
                {"id": "X2", "metadata": {"idempotency_key": "run:0:abc0"}}]
    monkeypatch.setattr(client, "call", lambda tool, **kw: {"recent_findings": findings})
    assert client.find_by_key(INV, "run:0:abc0") == "X2"
    assert client.find_by_key(INV, "missing") is None
