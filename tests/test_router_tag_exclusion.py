"""Colony router: a request's `!tag` exclusions (the capability gate's, read from the field LiteLLM's tag filter
reads) keep the arms carrying that tag out of the safe set, and LiteLLM's own tag rejection of a call is not
evidence against any arm."""
from __future__ import annotations

import random
from datetime import datetime

import pytest
from litellm.types.router import RouterErrors

from loci_litellm import client_keys
from loci_litellm.colony_router import (
    CellStore, ColonyRouter, LociColonyRouter, RouteRequest, request_from_data, session_bucket,
)

TASK, TIER = "explore", "medium"
# sessions outside the 10% control slice (control always takes the incumbent)
SESSIONS = [s for s in (f"s-{i}" for i in range(80)) if session_bucket(s) >= 0.10][:50]


def deployment(arm_id: str, price: float, tags: list | None) -> dict:
    params: dict = {"model": f"prov-{arm_id}/{arm_id}-impl"}
    if tags is not None:
        params["tags"] = tags
    info = {"id": arm_id, "input_cost_per_token": price, "output_cost_per_token": price}
    return {"model_name": "medium-tier", "litellm_params": params, "model_info": info}


# A tool-capable local model, a local model without tool support (tagged by capability), a hosted one.
MODEL_LIST = [
    deployment("local-tools", 0.0, ["local"]),
    deployment("local-no-tools", 0.0, ["local", "no-tools"]),
    deployment("hosted", 0.000001, None),
]


def make_router(**kw) -> ColonyRouter:
    defaults = dict(arms_fn=lambda: MODEL_LIST, rng=random.Random(1), thompson_rng=random.Random(2),
                    thompson_rate=0.0, clock=lambda: 1000.0, cells=CellStore(min_n=1))
    defaults.update(kw)
    router = ColonyRouter(**defaults)
    # proven cells: the non-tool local model is the best on quality, the tool-capable one next, hosted last
    for arm, quality in (("local-no-tools", 1.0), ("local-tools", 0.9), ("hosted", 0.5)):
        for _ in range(5):
            router.cells.observe(arm, TASK, TIER, quality)
    return router


def tool_request(session: str, exclude: tuple = ("no-tools",)) -> RouteRequest:
    return RouteRequest(requested="medium-tier", session_id=session, task_class=TASK, tier=TIER, has_tools=True,
                        exclude_tags=exclude)


def test_a_tool_call_picks_the_tool_capable_local_arm_and_never_the_non_tool_one() -> None:
    router = make_router()
    rows = [router.decide(tool_request(s)).to_row() for s in SESSIONS]
    assert len(rows) == 50
    assert {r["chosen_arm"] for r in rows} == {"local-tools"}
    assert {tuple(r["safe_arms"]) for r in rows} == {("hosted", "local-tools")}
    assert {tuple(r["excluded"].items()) for r in rows} == {(("local-no-tools", "tag_excluded"),)}
    assert router.stats()["tag_excluded_all"] == 0


def test_without_the_exclusion_the_non_tool_local_arm_is_still_picked() -> None:
    router = make_router()
    row = router.decide(tool_request(SESSIONS[0], exclude=())).to_row()
    assert row["chosen_arm"] == "local-no-tools"
    assert row["safe_arms"] == ["hosted", "local-no-tools", "local-tools"]
    assert row["excluded"] == {}


def test_a_call_without_tools_is_unchanged() -> None:
    router = make_router()
    plain = RouteRequest(requested="medium-tier", session_id=SESSIONS[0], task_class=TASK, tier=TIER)
    row = router.decide(plain).to_row()
    assert (row["chosen_arm"], row["excluded"], row["flags"]["tools"]) == ("local-no-tools", {}, False)


def test_an_exclusion_that_would_empty_the_safe_set_is_ignored_and_counted() -> None:
    # only the two local arms exist and the request excludes `local`: the exclusion is dropped, not the request
    everything = make_router(arms_fn=lambda: MODEL_LIST[:2])
    row = everything.decide(tool_request(SESSIONS[0], exclude=("local",))).to_row()
    assert (row["chosen_arm"], row["safe_arms"], row["excluded"]) == (
        "local-no-tools", ["local-no-tools", "local-tools"], {})
    assert everything.stats()["tag_excluded_all"] == 1


def test_an_untagged_arm_is_never_excluded_by_a_tag() -> None:
    router = make_router()
    row = router.decide(tool_request(SESSIONS[0], exclude=("local",))).to_row()
    assert (row["chosen_arm"], row["safe_arms"]) == ("hosted", ["hosted"])
    assert row["excluded"] == {"local-no-tools": "tag_excluded", "local-tools": "tag_excluded"}


# --- reading the exclusions from the request ------------------------------------------------------

def test_exclusions_are_read_from_litellm_metadata_on_a_messages_route() -> None:
    data = {"model": "medium-tier", "metadata": {"user_id": "u", "tags": ["!local"]},
            "litellm_metadata": {"user_api_key_request_route": "/v1/messages", "tags": ["team-a", "!no-tools", "!"]}}
    assert request_from_data(data).exclude_tags == ("no-tools",)


def test_exclusions_are_read_from_metadata_on_a_chat_route() -> None:
    data = {"model": "medium-tier", "metadata": {"user_api_key_request_route": "/chat/completions",
                                                  "tags": ["!no-tools", "team-a"]}}
    assert request_from_data(data).exclude_tags == ("no-tools",)


@pytest.mark.asyncio
async def test_the_callback_honours_the_gates_exclusion(monkeypatch: pytest.MonkeyPatch) -> None:
    from loci_litellm.capability_gate import LociCapabilityGate

    monkeypatch.setenv("LOCI_ROUTER_SHADOW", "1")
    monkeypatch.setenv("LOCI_GATE_TOOLS_EXCLUDE_TAGS", "no-tools")
    tool = {"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}
    data = {"model": "medium-tier", "tools": [tool], "messages": [{"role": "user", "content": "q"}],
            "metadata": {"user_id": "u"},
            "litellm_metadata": {"user_api_key_request_route": "/v1/messages", "session_id": SESSIONS[1],
                                 "task_class": TASK, "tier": TIER}}
    cb = LociColonyRouter(make_router())
    await LociCapabilityGate().async_pre_call_hook(None, None, data, "anthropic_messages")
    await cb.async_pre_call_hook(None, None, data, "anthropic_messages")
    row = cb.router.recorder.rows()[-1]
    assert (row["chosen_arm"], row["excluded"]) == ("local-tools", {"local-no-tools": "tag_excluded"})


# --- LiteLLM's tag rejection is not the arm's failure ---------------------------------------------

def _tag_rejection() -> ValueError:
    # exactly as litellm a7ecea6c tag_based_routing._resolve_or_fail_open raises it
    return ValueError(f"{RouterErrors.no_deployments_with_tag_routing.value}. Passed model=loci-local and tags=['!local']")


def _failure(call_id: str, exc: BaseException) -> dict:
    params = {"metadata": {"user_api_key_request_route": "/chat/completions", "model_group": "medium-tier"},
              "model_info": {"id": "local-tools"}}
    return {"litellm_call_id": call_id, "exception": exc, "litellm_params": params}


@pytest.fixture
def _shadow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCI_ROUTER_SHADOW", "1")
    monkeypatch.setattr(client_keys, "_ATTESTED", client_keys._ATTESTED.__class__())


@pytest.mark.asyncio
async def test_a_tag_rejection_deposits_no_alarm_and_no_label(_shadow) -> None:
    router = make_router()
    cb = LociColonyRouter(router)
    before = router.cells.posterior("local-tools", "unclassified", "-")
    await cb.async_log_failure_event(_failure("t1", _tag_rejection()), None, datetime.now(), datetime.now())
    assert router.board.values("local-tools", 1000.0)["alarm"] == 0.0
    assert router.cells.posterior("local-tools", "unclassified", "-") == before == (1.0, 1.0)
    assert router.cells.n("local-tools", "unclassified", "-") == 0
    stats = router.stats()
    assert (stats["tag_rejections"], stats["outcomes"]) == (1, 0)
    assert [r for r in router.recorder.rows() if r["kind"] == "outcome"] == []


@pytest.mark.asyncio
async def test_another_value_error_on_the_same_fixture_is_still_the_arms_failure(_shadow) -> None:
    router = make_router()
    cb = LociColonyRouter(router)
    await cb.async_log_failure_event(_failure("t2", ValueError("upstream said no")), None, datetime.now(),
                                     datetime.now())
    assert router.cells.posterior("local-tools", "unclassified", "-") == (1.0, 2.0)
    stats = router.stats()
    assert (stats["tag_rejections"], stats["outcomes"]) == (0, 1)
