"""Review loop: a graded plan is stored in quarantine once, and only passing claims are promoted."""
from __future__ import annotations

import copy
import json

import pytest

from loci_litellm import cairn_review_loop as loop

INV = "q__bma360-review__s0"


def claim(n, text):
    key = f"run:{n}:abc{n}"
    return key, {"tool": "investigation_store", "args": {
        "investigation_id": INV, "finding_type": "observed", "source": "cairn-review:run", "text": text,
        "evidence_provenance_tier": "model_asserted",
        "metadata": {"idempotency_key": key, "run_id": "run", "engine_claim_n": n}}}


def grade(ckey, result):
    return {"tool": "investigation_store", "args": {
        "investigation_id": INV, "finding_type": "observed", "source": "grader:grade_q1_v2.py",
        "text": f"grade {result} (claim {ckey})", "evidence_provenance_tier": "deterministic_derived",
        "derived_from": [f"<finding id of {ckey}>"],
        "metadata": {"idempotency_key": f"{ckey}:g", "result": result}}}


def make_plan():
    k0, c0 = claim(0, "A is 1")
    k1, c1 = claim(1, "B is 2")
    _, c2 = claim(2, "C is 3")
    calls = [{"tool": "investigation_start", "args": {"investigation_id": INV, "context": "{}"}},
             c0, grade(k0, "pass"), c1, grade(k1, "fail"), c2]
    return {"summary": {"ok": True, "problems": []}, "calls": calls}


class Recorder:
    def __init__(self):
        self.stores, self.starts = [], []

    def store(self, **kw):
        self.stores.append(kw)
        return f"F{len(self.stores)}"

    def start(self, **kw):
        self.starts.append(kw)


def test_execute_stores_claims_then_grades_citing_real_ids(tmp_path):
    rec, led = Recorder(), str(tmp_path / "l.json")
    out = loop.execute(make_plan(), led, rec.store, start=rec.start)
    assert [s["text"] for s in rec.stores] == ["A is 1", "grade pass (claim run:0:abc0)", "B is 2",
                                              "grade fail (claim run:1:abc1)", "C is 3"]
    assert rec.stores[1]["derived_from"] == ["F1"]
    assert rec.stores[3]["derived_from"] == ["F3"]
    assert len(out["stored"]) == 5 and out["existing"] == [] and out["refused"] == []
    assert rec.starts == [{"investigation_id": INV, "context": "{}"}]


def test_rerun_stores_nothing(tmp_path):
    rec, led = Recorder(), str(tmp_path / "l.json")
    loop.execute(make_plan(), led, rec.store)
    out = loop.execute(make_plan(), led, rec.store)
    assert len(rec.stores) == 5
    assert out["stored"] == [] and len(out["existing"]) == 5


def test_inflight_marker_adopts_landed_store(tmp_path):
    led = tmp_path / "l.json"
    led.write_text(json.dumps({"stored": {}, "inflight": {"run:0:abc0": {}}, "promoted": {}}))
    rec = Recorder()
    out = loop.execute(make_plan(), str(led), rec.store, find=lambda inv, key: "LANDED" if key == "run:0:abc0" else None)
    assert out["adopted"] == ["run:0:abc0"]
    assert "A is 1" not in [s["text"] for s in rec.stores]
    assert next(s for s in rec.stores if s["text"].startswith("grade pass"))["derived_from"] == ["LANDED"]


def test_inflight_marker_not_found_stores_again(tmp_path):
    led = tmp_path / "l.json"
    led.write_text(json.dumps({"stored": {}, "inflight": {"run:0:abc0": {}}, "promoted": {}}))
    rec = Recorder()
    out = loop.execute(make_plan(), str(led), rec.store, find=lambda inv, key: None)
    assert out["adopted"] == [] and rec.stores[0]["text"] == "A is 1"


def test_grade_with_unstored_claim_is_refused(tmp_path):
    plan = make_plan()
    del plan["calls"][1]                       # drop claim 0, keep its grade
    rec = Recorder()
    out = loop.execute(plan, str(tmp_path / "l.json"), rec.store)
    assert out["refused"] == [{"key": "run:0:abc0:g", "why": "grade names a claim that was not stored"}]
    assert "grade pass (claim run:0:abc0)" not in [s["text"] for s in rec.stores]


@pytest.mark.parametrize("mutate,match", [
    (lambda p: p["calls"][0]["args"].update(investigation_id="trusted"), "not a quarantine"),
    (lambda p: p["summary"].update(ok=False, problems=["x"]), "not ok"),
    (lambda p: p["calls"][1]["args"].update(investigation_id="q__other"), "different investigation"),
    (lambda p: p["calls"][1]["args"]["metadata"].pop("idempotency_key"), "no idempotency_key"),
    (lambda p: p["calls"].append(copy.deepcopy(p["calls"][1])), "duplicate idempotency key"),
    (lambda p: p["calls"][1].update(tool="memory_promote"), "unexpected tool"),
])
def test_bad_plan_is_refused_before_any_write(tmp_path, mutate, match):
    plan = make_plan()
    mutate(plan)
    rec = Recorder()
    with pytest.raises(loop.PlanError, match=match):
        loop.execute(plan, str(tmp_path / "l.json"), rec.store, start=rec.start)
    assert rec.stores == [] and rec.starts == []


def test_promote_copies_only_passing_claim_with_its_grade(tmp_path):
    rec, led = Recorder(), str(tmp_path / "l.json")
    loop.execute(make_plan(), led, rec.store)
    rec.stores.clear()
    out = loop.promote(make_plan(), led, rec.store, "bma360-review-verified", start=rec.start)
    assert out["promoted"] == ["run:0:abc0:g"]
    assert out["skipped"] == [{"key": "run:1:abc1:g", "why": "grade result 'fail'"}]
    claim_w, grade_w = rec.stores
    assert (claim_w["investigation_id"], claim_w["text"], claim_w["evidence_provenance_tier"]) == \
        ("bma360-review-verified", "A is 1", "model_asserted")
    assert claim_w["metadata"]["promoted_from"] == f"{INV}:F1"
    assert (grade_w["evidence_provenance_tier"], grade_w["derived_from"]) == ("deterministic_derived", ["F1"])
    assert rec.starts[0]["investigation_id"] == "bma360-review-verified"


def test_promote_twice_is_a_noop(tmp_path):
    rec, led = Recorder(), str(tmp_path / "l.json")
    loop.execute(make_plan(), led, rec.store)
    loop.promote(make_plan(), led, rec.store, "trusted")
    n = len(rec.stores)
    out = loop.promote(make_plan(), led, rec.store, "trusted")
    assert len(rec.stores) == n and out["existing"] == ["run:0:abc0:g"] and out["promoted"] == []


def test_promote_before_execute_promotes_nothing(tmp_path):
    rec = Recorder()
    out = loop.promote(make_plan(), str(tmp_path / "l.json"), rec.store, "trusted")
    assert rec.stores == [] and out["promoted"] == []
    assert out["skipped"][0]["why"] == "claim or grade not in quarantine"


def test_promote_into_quarantine_is_refused(tmp_path):
    with pytest.raises(loop.PlanError, match="must not be a quarantine"):
        loop.promote(make_plan(), str(tmp_path / "l.json"), Recorder().store, "Q__x")
