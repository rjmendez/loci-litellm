"""The scorecard counts; it never averages ratios, guesses a cost, or compares unlike runs."""
from __future__ import annotations

import hashlib
import json

import pytest

from loci_litellm import cairn_loop, cairn_scorecard as sc
from tests._cairn_fixtures import claim, lines, loop_policy, make_db

UUID = "11111111-1111-1111-1111-111111111111"
A, B, C = claim("A", "1"), claim("B", "0"), claim("C", "maybe")


def record(*results):
    return {"grader": {"sha256": "g" * 64}, "claims": [{"result": r} for r in results]}


def one(tmp_path, project, rec=None, **kw):
    make_db(tmp_path / "db", {"p1": project})
    projects = cairn_loop.read_projects(str(tmp_path / "db"))
    policy = loop_policy("l", "0", **kw.pop("policy", {}))
    return sc.build(projects, {"p1": rec} if rec else {}, {"p1": "Q1"}, policy, workdir=str(tmp_path),
                    out=str(tmp_path / "out"), **kw)["projects"][0]


def ledger(tmp_path, *rows):
    path = tmp_path / "ledger.jsonl"
    path.write_text("not json\n" + "".join(json.dumps(r) + "\n" for r in rows))
    return (str(path), str(tmp_path / "rotated.jsonl"))


SID = hashlib.sha256(UUID.encode()).hexdigest()[:12]


def test_shares_and_measures_are_exact(tmp_path):
    row = one(tmp_path, {"facts": {"f001": lines(A, B), "f002": lines(A, C)}, "intents": [
        {"id": "i1", "to": "f001"}, {"id": "i2", "to": "f002"}, {"id": "i3"}]}, record("pass", "fail", "unverifiable", "pass"))
    assert row["grades"] == {"pass": 2, "fail": 1, "unverifiable": 1}
    assert row["shares"] == {"pass": 0.5, "fail": 0.25, "unverifiable": 0.25}
    assert row["m"] == {"claims_fail": [1, 4], "claims_unverifiable": [1, 4], "claims_scratch_only": None, "claims_repeated": [1, 4],
                        "intents_repeated": [0, 3], "intents_open": [1, 3], "calls_failed": None, "usd_per_pass": None}
    assert row["values"]["claims_repeated"] == 0.25 and row["values"]["claims_scratch_only"] is None
    assert row["configuration"] == "workers:cc-explore"


def test_claims_left_only_in_scratch_are_counted(tmp_path):
    (tmp_path / "scratch").mkdir()
    (tmp_path / "scratch" / "p1.jsonl").write_text("\n".join(json.dumps(c) for c in (A, B, C, C)))
    row = one(tmp_path, {"facts": {"f001": lines(A, claim("Z", "9"))}})
    assert (row["m"]["claims_scratch_only"], row["values"]["claims_scratch_only"]) == ([2, 4], 0.5)


def test_cost_through_the_session_map_is_complete_only_when_every_task_has_rows(tmp_path):
    (tmp_path / "sessions").mkdir()
    (tmp_path / "sessions" / "p1.txt").write_text(f"{UUID} i1\n")
    rows = ledger(tmp_path, {"session_id": SID, "cost_usd": 0.5, "ok": True}, {"session_id": SID, "cost_usd": 0.25, "ok": False},
                  {"session_id": "other", "cost_usd": 9, "ok": True})
    whole = {"facts": {"f001": lines(A)}, "intents": [{"id": "i1", "to": "f001"}, {"id": "i9", "to": "f001", "creator": "Human"}]}
    row = one(tmp_path, whole, record("pass", "pass", "pass"), cost_ledgers=rows)
    assert row["cost"] == {"usd": 0.75, "calls": 2, "failed": 1, "complete": True, "by": "sessions"}
    assert (row["m"]["usd_per_pass"], row["values"]["usd_per_pass"], row["m"]["calls_failed"]) == ([0.75, 3], 0.25, [1, 2])
    (tmp_path / "db").unlink()
    part = {"facts": {"f001": lines(A)}, "intents": [{"id": "i1", "to": "f001"}, {"id": "i2", "to": "f001"}]}
    row = one(tmp_path, part, record("pass"), cost_ledgers=rows)
    assert (row["cost"]["usd"], row["cost"]["complete"], row["m"]["usd_per_pass"]) == (0.75, False, None)


def test_cost_through_a_key_alias_and_no_pass(tmp_path):
    rows = ledger(tmp_path, {"key_alias": "k1", "cost_usd": 2, "ok": True}, {"key_alias": "k2", "cost_usd": 7, "ok": True})
    row = one(tmp_path, {"facts": {"f001": lines(B)}}, record("fail"), cost_ledgers=rows, policy={"cost_key_aliases": {"p1": "k1"}})
    assert row["cost"] == {"usd": 2, "calls": 1, "failed": 0, "complete": True, "by": "key_alias"}
    assert (row["m"]["usd_per_pass"], row["values"]["usd_per_pass"]) == ([2, 0], None)       # no pass: no price per pass


def test_no_ledger_row_is_an_unknown_cost_not_zero(tmp_path):
    row = one(tmp_path, {"facts": {"f001": lines(A)}}, record("pass"), cost_ledgers=ledger(tmp_path))
    assert (row["cost"]["usd"], row["m"]["usd_per_pass"]) == (None, None)


def test_a_cost_survives_the_ledger_rotating(tmp_path):
    alias = {"cost_key_aliases": {"p1": "k1"}}
    rows = [{"key_alias": "k1", "cost_usd": 1, "ok": True}] * 3
    assert one(tmp_path, {}, cost_ledgers=ledger(tmp_path, *rows), policy=alias)["cost"]["usd"] == 3
    (tmp_path / "db").unlink()
    assert one(tmp_path, {}, cost_ledgers=ledger(tmp_path, rows[0]), policy=alias)["cost"]["usd"] == 3
    (tmp_path / "db").unlink()
    assert one(tmp_path, {}, cost_ledgers=ledger(tmp_path, *rows, rows[0]), policy=alias)["cost"]["usd"] == 4


def intent(iid, to, text, created, concluded, sources=("f000",), creator="cc-reason"):
    return {"id": iid, "to": to, "text": text, "created": created, "concluded": concluded, "sources": list(sources), "creator": creator}


@pytest.mark.parametrize("change,expected", [
    ({}, ["i2"]),                                                   # same file, same base fact, after i1 ended
    ({"text": "Re\u2011verify it"}, ["i2"]),                        # says so, with a typographic hyphen
    ({"text": "read other.c"}, []),
    ({"text": "read a.c and other.c"}, []),
    ({"created": "1"}, []),                                         # started while i1 was still running
    ({"sources": ["f777"]}, []),
    ({"sources": ["origin"]}, []),
    ({"sources": ["f001"]}, ["i2"]),                                # builds on what i1 produced
    ({"creator": "Human"}, []),
])
def test_repeated_work(change, expected):
    second = {**intent("i2", "f002", "read a.c", "3", "4"), **change}
    assert sc.repeats([intent("i1", "f001", "map a.c and b.c", "0", "2"), second]) == expected


def test_a_retry_of_an_intent_that_gave_nothing_is_not_a_repeat():
    first, second = intent("i1", None, "map a.c", "0", None), intent("i2", "f002", "read a.c", "3", "4")
    assert sc.repeats([first, second]) == []
    assert sc.repeats([{**first, "concluded": "2"}, second]) == []          # ended, but with no fact
    assert sc.repeats([{**first, "to": "f001", "concluded": "2"}, second]) == ["i2"]


# --- comparison ----------------------------------------------------------------------------------

RULE = {"min_projects": 5, "min_samples": 20, "alpha": 0.05}


def rows(config, n, fail, of=10, kind="Q1", created="1"):
    empty = {m: None for m in sc.MEASURES}
    return [{"kind": kind, "configuration": config, "created": created, "m": {**empty, "claims_fail": [fail, of]}} for _ in range(n)]


def verdict(data, qualifies=True, measure="claims_fail"):
    got = sc.compare(data, RULE, qualifies)
    return [(c["kind"], c["old"], c["new"], c["measures"][measure]["verdict"]) for c in got]


def test_a_real_drop_in_failures_is_better_and_the_reverse_is_worse():
    z, a = rows("z-old", 5, 8), rows("a-new", 5, 1, created="2")
    got = sc.compare([*a, *z], RULE, True)[0]
    assert (got["old"], got["new"], got["projects"]) == ("z-old", "a-new", [5, 5])        # by first project, not by name
    assert got["measures"]["claims_fail"] == {"verdict": "better", "projects": [5, 5], "samples": [50, 50], "old": 0.8, "new": 0.1,
                                              "p": 0.00794}
    assert verdict([*rows("x", 5, 1), *rows("y", 5, 8, created="2")]) == [("Q1", "x", "y", "worse")]


@pytest.mark.parametrize("data,expected", [
    ([*rows("x", 5, 8), *rows("y", 5, 8, created="2")], "no_difference_shown"),
    ([*rows("x", 4, 8), *rows("y", 5, 1, created="2")], "not_enough_data"),
    ([*rows("x", 5, 3, of=3), *rows("y", 5, 0, of=3, created="2")], "not_enough_data"),        # 15 claims a side
])
def test_too_little_data_or_no_effect_is_said_so(data, expected):
    assert verdict(data) == [("Q1", "x", "y", expected)]


def test_unlike_questions_are_never_compared():
    assert verdict([*rows("x", 5, 8), *rows("y", 5, 1, kind="Q2", created="2")]) == []
    assert verdict([*rows("x", 5, 8, kind=None), *rows("y", 5, 1, kind=None, created="2")]) == []


def test_grades_of_a_grader_that_does_not_qualify_are_not_compared():
    data = [*rows("x", 5, 8), *rows("y", 5, 1, created="2")]
    for r in data:
        r["m"]["intents_open"] = r["m"]["claims_fail"]
    assert verdict(data, qualifies=False) == [("Q1", "x", "y", "grader_does_not_qualify")]
    assert verdict(data, qualifies=False, measure="intents_open") == [("Q1", "x", "y", "better")]


def test_configurations_are_pooled_not_averaged(tmp_path):
    make_db(tmp_path / "db", {"p1": {"intents": [{"id": "i1"}]},
                              "p2": {"status": "stopped", "facts": {"f1": "x"}, "intents": [{"id": f"i{n}", "to": "f1"} for n in range(3)]}})
    card = sc.build(cairn_loop.read_projects(str(tmp_path / "db")), {}, {}, loop_policy("l", "0", configurations={"p1": "c", "p2": "c"}),
                    workdir=str(tmp_path), out=str(tmp_path / "out"))
    group = card["configurations"]["unnamed kind / c"]
    assert (group["projects"], group["stopped"], group["measures"]["intents_open"]) == (2, 1, {"part": 1, "of": 4, "value": 0.25})
    assert card["comparisons"] == "not enough data: no named kind of question was run in two configurations"
