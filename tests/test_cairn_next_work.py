"""The next-work draft: open work only, with known facts, and nothing launched."""
from __future__ import annotations

import pytest

from loci_litellm import cairn_loop, cairn_next_work as nw
from loci_litellm.cairn_pipeline import load_policy, restricted_reason
from tests._cairn_fixtures import claim, lines, loop_policy, make_db


def projects(tmp_path, spec):
    make_db(tmp_path / "db", spec)
    return cairn_loop.read_projects(str(tmp_path / "db"))


def rec(*rows):
    return {"claims": [{"fact": "f001", "id": f"c{n}", "claim": c, "result": r, "reason": "a computed value"}
                       for n, (c, r) in enumerate(rows)]}


def draft(tmp_path, spec, records=None, kinds=None, **kw):
    return nw.build(projects(tmp_path, spec), records or {}, kinds or {}, loop_policy("l", "0"), **kw)


GAP = {"facts": {"f001": "the ring has 3 buffers"}, "intents": [
    {"id": "i001", "to": "f001"}, {"id": "i002", "text": "find the fourth buffer", "sources": ["origin", "f001"]}]}


def test_an_open_intent_becomes_an_item_with_its_facts(tmp_path):
    got = draft(tmp_path, {"proj_1": GAP}, kinds={"proj_1": None})
    assert got["created_in_cairn"] is False and got["left_out"] == []
    item = got["items"][0]
    assert (len(got["items"]), item["source"], item["ref"], item["ask"], item["why"]) == \
        (1, "gap", "proj_1/i002", "find the fourth buffer", "completed project left this intent open")
    assert item["known"] == [{"from": "proj_1/f001", "text": "the ring has 3 buffers"}] and item["origin"] == "the workspace"
    text = nw.render(got)
    assert "Nothing here has been created or started." in text and "> known, proj_1/f001: the ring has 3 buffers" in text
    assert f"Form: {nw.CLAIM_FORM}" in text


@pytest.mark.parametrize("goal,created,left", [
    ("Finish proj_1 intent i002", "2026-02-01", [{"ref": "proj_1/i002", "reason": "followed_up", "detail": "proj_2"}]),
    ("Finish proj_1 intent i001", "2026-02-01", []),              # another intent
    ("Finish proj_11 intent i002", "2026-02-01", []),             # another project
    ("Finish proj_1 intent i002", "2025-02-01", []),              # an earlier project cannot follow up
])
def test_a_gap_a_later_project_took_up_is_left_out(tmp_path, goal, created, left):
    got = draft(tmp_path, {"proj_1": GAP, "proj_2": {"goal": goal, "created": created}})
    assert got["left_out"] == left
    assert [i["ref"] for i in got["items"]] == ([] if left else ["proj_1/i002"])


A, OTHER = claim("A", "x << 2"), claim("OTHER", "7")
DONE = {"facts": {"f001": lines(A)}, "intents": [{"id": "i001", "to": "f001"}]}
LATER = {**DONE, "created": "2026-02-01"}


def test_an_unverifiable_claim_asks_for_one_typed_claim(tmp_path):
    got = draft(tmp_path, {"proj_1": DONE}, {"proj_1": rec((A, "unverifiable"), (OTHER, "pass"), (claim("F", "0"), "fail"))},
                {"proj_1": "Q1"}, qualifies=True)
    assert [(i["source"], i["ref"], i["title"], i["ask"], i["why"]) for i in got["items"]] == [
        ("typed_claim", "proj_1/f001/c0", "Settle A in a.c",
         "State the value of A in a.c (earlier cited line 10) as one typed claim.", "unverifiable: a computed value")]
    assert got["items"][0]["known"] == [{"from": "proj_1/f001", "text": "passed: OTHER = 7 at a.c:10"}]


def test_passes_of_an_unqualified_grader_are_neither_known_facts_nor_answers(tmp_path):
    records = {"proj_1": rec((A, "unverifiable")), "proj_2": rec((claim("A", "4"), "pass"))}
    spec = {"proj_1": DONE, "proj_2": LATER}
    got = draft(tmp_path, spec, records, qualifies=False)
    assert ([i["ref"] for i in got["items"]], got["items"][0]["known"]) == (["proj_1/f001/c0"], [])
    (tmp_path / "db").unlink()
    got = draft(tmp_path, spec, records, qualifies=True)
    assert (got["items"], got["left_out"]) == ([], [{"ref": "proj_1/f001/c0", "reason": "answered", "detail": "proj_2"}])


def test_an_earlier_pass_does_not_answer_a_later_doubt(tmp_path):
    got = draft(tmp_path, {"proj_1": DONE, "proj_2": LATER}, {"proj_1": rec((A, "pass")), "proj_2": rec((A, "unverifiable"))}, qualifies=True)
    assert [i["ref"] for i in got["items"]] == ["proj_2/f001/c0"]


def test_a_question_that_failed_twice_is_held(tmp_path):
    got = draft(tmp_path, {"proj_1": DONE, "proj_2": LATER}, {"proj_1": rec((A, "unverifiable")), "proj_2": rec((A, "unverifiable"))})
    assert got["items"] == []
    assert got["left_out"] == [{"ref": "proj_2/f001/c0", "reason": "held", "detail": "unverifiable in 2 projects; needs a new question"}]


@pytest.mark.parametrize("change,kind,why", [
    ({"status": "stopped"}, None, "it was stopped before its goal was reached"),
    ({"facts": {"f001": "prose"}}, "Q1", "it finished without one typed claim, so nothing in it could be graded"),
    ({"facts": {"f001": "prose"}}, None, None),
    ({}, "Q1", None),
])
def test_a_failed_project_is_proposed_again(tmp_path, change, kind, why):
    got = draft(tmp_path, {"proj_1": {**DONE, "title": "Q1 numbers", **change}}, kinds={"proj_1": kind})
    assert [(i["source"], i["title"], i["ask"], i["why"]) for i in got["items"]] == (
        [("failed_project", "Run again: Q1 numbers", "check the numbers", why)] if why else [])


def test_restricted_text_never_reaches_the_draft(tmp_path):
    spec = {"proj_1": {**GAP, "facts": {"f001": "from the 43,711 findings"}}}
    rule = load_policy(None)
    got = draft(tmp_path, spec, denied=lambda t: restricted_reason(rule, "", "", "", t))
    assert got["items"] == [] and [(x["ref"], x["reason"]) for x in got["left_out"]] == [("proj_1/i002", "restricted")]
    assert "43,711" not in nw.render(got).replace("43[", "")


def test_loci_gaps_are_the_open_ones(tmp_path):
    found = [{"id": "g1", "record_type": "gap", "resolution": "open",
              # the form the live server returns
              "text": '<untrusted_memory_content origin="loci_memory" investigation_id="inv" finding_id="g1" kind="gap" source="s">\n'
                      "no base station check\n</untrusted_memory_content>"},
             {"id": "g2", "record_type": "gap", "text": "done", "resolution": "fixed"},
             {"id": "g3", "record_type": "gap", "text": "wrong", "retracted": True},
             {"id": "g4", "record_type": "observed", "text": "a fact"}]
    gaps = nw.open_gaps({"manifest": {"acl": []}, "recent_findings": found})
    assert gaps == [{"id": "g1", "text": "no base station check"}]
    got = draft(tmp_path, {"proj_1": DONE}, gaps=[{**gaps[0], "investigation": "inv"}])
    assert [(i["ref"], i["ask"], i["origin"]) for i in got["items"]] == [("inv/g1", "no base station check", "")]
    assert "NEEDS AN ORIGIN" in nw.render(got)


@pytest.mark.parametrize("manifest", [None, {}, {"acl": ["someone"]}, {"acl": [], "restricted": True}])
def test_gaps_of_a_restricted_investigation_are_refused(manifest):
    with pytest.raises(ValueError, match="restricted or has an access list"):
        nw.open_gaps({"manifest": manifest, "recent_findings": [{"id": "g1", "record_type": "gap", "text": "x"}]})


def test_text_is_one_redacted_bounded_line():
    assert nw.clean("a\u200b\nb  c\x07", 100) == "a b c"
    assert nw.clean("token sk-" + "\u200b" + "a" * 24, 100) == "token [REDACTED:api-key]"
    assert nw.clean("x" * 50, 20) == "x" * 14 + " [cut]"
