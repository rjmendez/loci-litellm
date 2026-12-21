"""Only a sealed grader that passed an outside attack round may promote claims or make labels."""
from __future__ import annotations

import json

import pytest

from loci_litellm import cairn_grader_gate as gate
from tests._cairn_fixtures import GRADER, TREE, seal, sha


def test_a_sealed_and_attacked_grader_qualifies(tmp_path):
    lock, digest = seal(tmp_path / "g")
    got = gate.load_grader(lock, digest)
    assert (got.name, got.sha256, got.claim_kinds, got.snapshot_tree, got.why_not, got.qualifies) == \
        ("g.py", sha(GRADER), ("Q1",), TREE, None, True)
    assert gate.sha_gate(lock)(digest) is None
    assert gate.revoked(lock, digest) is None


@pytest.mark.parametrize("change,why", [
    ({"entry_validated": None}, "not sealed: validated.true_pass must be a full score such as 54/54"),
    ({"entry_validated": {"true_pass": "54/54", "planted_false_fail": "47/48"}},
     "not sealed: validated.planted_false_fail must be a full score such as 54/54"),
    ({"entry_validated": {"true_pass": "0/0", "planted_false_fail": "48/48"}},
     "not sealed: validated.true_pass must be a full score such as 54/54"),
    ({"entry_attack_round": None}, "no outside attack round is recorded in the lock"),
    ({"result": "failed"}, "the outside attack round did not pass with 0 wrong passes"),
    ({"wrong_passes": 1}, "the outside attack round did not pass with 0 wrong passes"),
    ({"wrong_passes": False}, "the outside attack round did not pass with 0 wrong passes"),
    ({"grader_sha256": "0" * 64}, "the attack round was run on a different file"),
    ({"by": "Builder "}, "the attack round must name an attacker other than the author"),
    ({"author": None}, "the attack round must name an attacker other than the author"),
    ({"report": "../attack.md"}, "the attack round names no report file beside the lock"),
    ({"report": "none.md"}, "the attack report is missing or its sha256 differs"),
    ({"report_sha256": "0" * 64}, "the attack report is missing or its sha256 differs"),
])
def test_anything_short_of_that_is_recorded_only(tmp_path, change, why):
    lock, digest = seal(tmp_path / "g", **change)
    got = gate.load_grader(lock, digest)
    assert (got.why_not, got.qualifies) == (why, False)
    assert gate.sha_gate(lock)(digest) == why


def test_a_known_wrong_pass_beats_a_perfect_lock_entry(tmp_path, monkeypatch):
    lock, digest = seal(tmp_path / "g")
    monkeypatch.setitem(gate.KNOWN_WRONG_PASSES, digest, "passes a wrong value")
    assert gate.load_grader(lock, digest).why_not == "known wrong passes: passes a wrong value"
    assert gate.revoked(lock, digest) == "known wrong passes: passes a wrong value"


def test_grader_v3_is_on_the_list():
    assert gate.KNOWN_WRONG_PASSES["7069f88b7ea9a5711bee9ba8558966d9f036e887c8053f3de10a9df3dc2f1da7"] == \
        "v3 has wrong passes found by later attack rounds"


def test_the_grader_is_named_by_its_full_sha_and_the_file_must_still_have_it(tmp_path):
    lock, digest = seal(tmp_path / "g")
    for bad in (digest[:12], digest.upper(), None, "g.py"):
        with pytest.raises(gate.GateError, match="full lower-case sha256"):
            gate.load_grader(lock, bad)
    with pytest.raises(gate.GateError, match="0 lock entries have sha256 000000000000"):
        gate.load_grader(lock, "0" * 64)
    (tmp_path / "g" / "g.py").write_text(GRADER + "# edited\n")
    with pytest.raises(gate.GateError, match="g.py does not have the sha256 its lock entry states"):
        gate.load_grader(lock, digest)
    assert gate.sha_gate(lock)(digest) == "g.py does not have the sha256 its lock entry states"


def test_two_entries_with_one_sha_are_refused(tmp_path):
    lock, digest = seal(tmp_path / "g")
    data = json.loads((tmp_path / "g" / "graders.lock").read_text())
    data["graders"]["copy.py"] = data["graders"]["g.py"]
    (tmp_path / "g" / "graders.lock").write_text(json.dumps(data))
    with pytest.raises(gate.GateError, match="2 lock entries"):
        gate.load_grader(lock, digest)


def test_an_unreadable_lock_is_an_error_not_a_verdict(tmp_path):
    bad = tmp_path / "graders.lock"
    bad.write_text("{")
    for call in (lambda: gate.sha_gate(str(bad)), lambda: gate.revoked(str(bad), "0" * 64)):
        with pytest.raises(gate.GateError, match="cannot read the grader lock"):
            call()


def test_revoked_needs_an_explicit_statement(tmp_path):
    lock, digest = seal(tmp_path / "g")
    (tmp_path / "g" / "attack.md").unlink()                      # it stops qualifying, but nothing says it is wrong
    assert gate.sha_gate(lock)(digest) == "the attack report is missing or its sha256 differs"
    assert gate.revoked(lock, digest) is None
    assert gate.revoked(lock, "0" * 64) is None                  # an entry that is gone says nothing either
    for change in ({"result": "failed"}, {"wrong_passes": 1}, {"entry_attack_round": None}):
        lock, digest = seal(tmp_path / "g", **change)
        assert gate.revoked(lock, digest) == "the lock no longer records a passed attack round"
