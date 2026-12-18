"""Colony router outcome path: caller attribution for the failure quorum, and the per-call quality label
that feeds the cell posteriors (CellStore.observe) from the production callback."""
from __future__ import annotations

import random
from datetime import datetime
from types import SimpleNamespace as NS

import pytest

from loci_litellm import colony_router as cr
from loci_litellm.colony_router import CellStore, ColonyRouter, LociColonyRouter, RouteRequest, caller_of, outcome_quality
from loci_litellm.governor import GovernorRejection
from loci_litellm.caller_policy import PolicyRejection


def deployment(name: str, provider: str) -> dict:
    info = {"input_cost_per_token": 0.000001, "output_cost_per_token": 0.000002}
    return {"model_name": name, "litellm_params": {"model": f"{provider}/{name}-impl"}, "model_info": info}


MODEL_LIST = [deployment("arm-a", "prov-a"), deployment("arm-b", "prov-b"), deployment("arm-c", "prov-c")]


class Clock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def make_router(clock: Clock, **kw) -> ColonyRouter:
    defaults = dict(arms_fn=lambda: MODEL_LIST, rng=random.Random(1), thompson_rng=random.Random(2),
                    thompson_rate=0.0, clock=clock, cells=CellStore(min_n=1))
    defaults.update(kw)
    return ColonyRouter(**defaults)


def callback(clock: Clock) -> LociColonyRouter:
    return LociColonyRouter(make_router(clock))


class Http503(Exception):
    status_code = 503


def failure_kwargs(call_id: str, group: str = "arm-a", meta: dict | None = None, headers: dict | None = None,
                   exc: BaseException | None = None) -> dict:
    params: dict = {"metadata": {"model_group": group, **(meta or {})}}
    if headers is not None:
        params["proxy_server_request"] = {"headers": headers}
    return {"litellm_call_id": call_id, "exception": exc if exc is not None else Http503("upstream 503"),
            "litellm_params": params}


def excluded(router: ColonyRouter) -> dict:
    return router.decide(RouteRequest(requested="arm-b", session_id="s-probe")).to_row()["excluded"]


def response(content="an answer", finish="stop", tool_calls=None) -> NS:
    return NS(choices=[NS(message=NS(content=content, tool_calls=tool_calls), finish_reason=finish)])


def tool_call(arguments: str) -> NS:
    return NS(id="t1", type="function", function=NS(name="lookup", arguments=arguments))


@pytest.fixture(autouse=True)
def _shadow_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCI_ROUTER_SHADOW", "1")


# --- caller resolution --------------------------------------------------------------------------

@pytest.mark.parametrize("metadata, headers, expected", [
    ({"loci_client": "hermes", "caller": "c-meta"}, {"x-loci-client": "c-head", "user-agent": "ua/1"}, "hermes"),
    ({"loci_client": "anonymous", "caller": "c-meta"}, {"x-loci-client": "c-head"}, "c-meta"),
    ({"loci_client": "anonymous"}, {"x-loci-client": "c-head", "user-agent": "ua/1"}, "c-head"),
    ({"user_api_key_alias": "team-x", "user_api_key_hash": "f" * 64}, {"user-agent": "ua/1"}, "key:team-x"),
    ({"user_api_key_hash": "0123456789abcdef" * 4}, {"user-agent": "ua/1"}, "keyhash:0123456789ab"),
    ({"loci_client": "anonymous"}, {"user-agent": "Python-urllib/3.14"}, "ua:Python-urllib/3.14"),
    ({"loci_client": "anonymous"}, {}, "anon"),
    ({}, {}, "anon"),
])
def test_the_caller_is_the_most_specific_identity_the_request_carries(metadata, headers, expected) -> None:
    assert caller_of(metadata, headers) == expected


def test_distinct_clients_resolve_to_distinct_callers_and_one_client_to_one() -> None:
    loci = caller_of({"loci_client": "anonymous"}, {"user-agent": "Python-urllib/3.14"})
    hermes = caller_of({"loci_client": "hermes"}, {"user-agent": "OpenAI/Python 2.54.0"})
    loci_again = caller_of({"loci_client": "anonymous"}, {"user-agent": "Python-urllib/3.14"})

    assert (loci, hermes, loci_again) == ("ua:Python-urllib/3.14", "hermes", "ua:Python-urllib/3.14")


# --- failure quorum through the production callback ---------------------------------------------

@pytest.mark.asyncio
async def test_transient_failures_from_two_distinct_callers_mark_the_arm_unhealthy() -> None:
    clock = Clock()
    cb = callback(clock)
    for i, client in enumerate(("hermes", "anonymous", "hermes")):
        ua = "OpenAI/Python 2.54.0" if client == "hermes" else "Python-urllib/3.14"
        kw = failure_kwargs(f"f{i}", meta={"loci_client": client}, headers={"user-agent": ua})
        await cb.async_log_failure_event(kw, None, datetime.now(), datetime.now())
        clock.now += 10.0

    assert excluded(cb.router) == {"arm-a": "unhealthy"}


@pytest.mark.asyncio
async def test_the_same_callers_transient_failures_never_mark_the_arm_unhealthy() -> None:
    clock = Clock()
    cb = callback(clock)
    for i in range(5):
        kw = failure_kwargs(f"f{i}", meta={"loci_client": "hermes"}, headers={"user-agent": "OpenAI/Python 2.54.0"})
        await cb.async_log_failure_event(kw, None, datetime.now(), datetime.now())
        clock.now += 10.0

    assert excluded(cb.router) == {}
    # the five failures were all seen (0.18 per failure, 10 s apart, 180 s half-life); one caller is no quorum
    assert cb.router.board.values("arm-a", clock.now)["alarm"] == 0.802998


@pytest.mark.asyncio
async def test_an_outcome_without_caller_details_uses_the_caller_recorded_at_decision_time() -> None:
    clock = Clock()
    cb = callback(clock)
    for i, client in enumerate(("c-one", "c-two", "c-one")):
        data = {"model": "arm-a", "litellm_call_id": f"d{i}", "messages": [{"role": "user", "content": "q"}],
                "metadata": {"session_id": f"s{i}"}, "proxy_server_request": {"headers": {"x-loci-client": client}}}
        await cb.async_pre_call_hook(None, None, data, "acompletion")
        await cb.async_log_failure_event(failure_kwargs(f"d{i}"), None, datetime.now(), datetime.now())
        clock.now += 10.0

    assert excluded(cb.router) == {"arm-a": "unhealthy"}


def test_observe_result_without_a_caller_falls_back_to_the_pending_decisions_caller() -> None:
    clock = Clock()
    router = make_router(clock)
    for i, client in enumerate(("c-one", "c-two", "c-one")):
        router.decide(RouteRequest(requested="arm-a", session_id=f"s{i}", caller=client, call_id=f"d{i}"))
        router.observe_result("arm-a", False, call_id=f"d{i}", status=503)

    assert excluded(router) == {"arm-a": "unhealthy"}


def test_observe_result_without_a_caller_or_a_pending_decision_is_anonymous() -> None:
    clock = Clock()
    router = make_router(clock)
    for i in range(3):
        router.observe_result("arm-a", False, call_id=f"never-{i}", status=503)

    assert excluded(router) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("rejection", [
    GovernorRejection(503, "stopped", "stop file present"),
    PolicyRejection(503, "policy_error", "the request policy could not be evaluated"),
])
async def test_a_local_proxy_rejection_is_not_provider_evidence(rejection) -> None:
    clock = Clock()
    cb = callback(clock)
    for i, client in enumerate(("hermes", "c-two", "c-three")):
        kw = failure_kwargs(f"r{i}", meta={"loci_client": client}, exc=rejection)
        await cb.async_log_failure_event(kw, None, datetime.now(), datetime.now())

    assert excluded(cb.router) == {}
    assert cb.router.board.values("arm-a", clock.now)["alarm"] == 0.0
    assert cb.router.stats()["local_rejections"] == 3
    assert cb.router.cells.n("arm-a", "unclassified", "-") == 0


# --- quality label ------------------------------------------------------------------------------

class Http401(Exception):
    status_code = 401


@pytest.mark.parametrize("ok, resp, exc, expected", [
    (True, response("fine"), None, 1.0),
    (True, response(""), None, 0.0),
    (True, response("   "), None, 0.0),
    (True, response(None, finish="tool_calls", tool_calls=[tool_call('{"q": 1}')]), None, 1.0),
    (True, response(None, finish="tool_calls", tool_calls=[tool_call('{"q": ')]), None, 0.0),
    (True, response("half an ans", finish="length"), None, cr.LENGTH_QUALITY),
    (True, {"choices": [{"message": {"content": "dict shaped"}, "finish_reason": "stop"}]}, None, 1.0),
    (True, NS(data=[NS(embedding=[0.1])]), None, None),
    (True, None, None, None),
    (False, None, Http503("down"), 0.0),
    (False, None, TimeoutError("timed out"), 0.0),
    (False, None, Http401("bad key"), None),
])
def test_outcome_quality_is_deterministic(ok, resp, exc, expected) -> None:
    assert outcome_quality(ok, resp, exc=exc) == expected


def test_length_quality_is_low() -> None:
    assert cr.LENGTH_QUALITY == 0.2


def success_kwargs(call_id: str, group: str = "arm-b", meta: dict | None = None) -> dict:
    return {"litellm_call_id": call_id, "litellm_params": {"metadata": {"model_group": group, **(meta or {})}}}


@pytest.mark.asyncio
async def test_a_good_outcome_raises_the_cell_mean_above_the_prior_and_a_bad_one_lowers_it() -> None:
    clock = Clock()
    cb = callback(clock)
    cells = cb.router.cells
    assert cells.mean("arm-b", "unclassified", "-") == 0.5

    await cb.async_log_success_event(success_kwargs("g1"), response("good"), datetime.now(), datetime.now())
    assert cells.posterior("arm-b", "unclassified", "-") == (2.0, 1.0)
    assert cells.mean("arm-b", "unclassified", "-") == 2.0 / 3.0

    await cb.async_log_success_event(success_kwargs("g2", group="arm-c"), response(""), datetime.now(), datetime.now())
    assert cells.posterior("arm-c", "unclassified", "-") == (1.0, 2.0)
    assert cells.mean("arm-c", "unclassified", "-") == 1.0 / 3.0

    await cb.async_log_failure_event(failure_kwargs("g3", group="arm-b"), None, datetime.now(), datetime.now())
    alpha, beta = cells.posterior("arm-b", "unclassified", "-")
    assert (alpha, beta) == (1.0 + 1.0 * 0.995, 2.0)   # discounted toward the prior, then a zero label
    assert cells.n("arm-b", "unclassified", "-") == 2
    assert cb.router.recorder.rows()[-1]["quality"] == 0.0


@pytest.mark.asyncio
async def test_the_cell_is_the_decisions_task_class_and_tier() -> None:
    clock = Clock()
    cb = callback(clock)
    data = {"model": "arm-b", "litellm_call_id": "t1", "messages": [{"role": "user", "content": "q"}],
            "metadata": {"session_id": "s1", "task_class": "summarize", "tier": "t2"}}
    await cb.async_pre_call_hook(None, None, data, "acompletion")

    await cb.async_log_success_event(success_kwargs("t1"), response("ok"), datetime.now(), datetime.now())

    assert cb.router.cells.posterior("arm-b", "summarize", "t2") == (2.0, 1.0)
    assert cb.router.cells.n("arm-b", "unclassified", "-") == 0


@pytest.mark.asyncio
async def test_an_unmatched_outcome_takes_its_cell_from_the_call_metadata() -> None:
    clock = Clock()
    cb = callback(clock)

    meta = {"task_class": "code", "tier": "t1"}
    await cb.async_log_success_event(success_kwargs("u1", meta=meta), response("ok"), datetime.now(), datetime.now())

    assert cb.router.cells.posterior("arm-b", "code", "t1") == (2.0, 1.0)


@pytest.mark.asyncio
async def test_an_explicit_label_overrides_the_heuristic() -> None:
    clock = Clock()
    cb = callback(clock)

    await cb.async_log_success_event(success_kwargs("l1", meta={"loci_quality": 0.25}), response("looks fine"),
                                     datetime.now(), datetime.now())

    assert cb.router.cells.posterior("arm-b", "unclassified", "-") == (1.25, 1.75)
    assert cb.router.stats()["quality_labels"] == 1
    assert cb.router.recorder.rows()[-1]["quality"] == 0.25


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["0.9", 1.5, -0.1, True, float("nan"), float("inf"), [1.0]])
async def test_a_malformed_label_is_ignored_and_counted(bad) -> None:
    clock = Clock()
    cb = callback(clock)

    await cb.async_log_success_event(success_kwargs("m1", meta={"loci_quality": bad}), response(""),
                                     datetime.now(), datetime.now())

    assert cb.router.cells.posterior("arm-b", "unclassified", "-") == (1.0, 2.0)   # the heuristic's 0.0 label
    assert cb.router.stats()["quality_label_invalid"] == 1
    assert cb.router.stats()["quality_labels"] == 0


@pytest.mark.asyncio
async def test_a_call_without_a_label_is_counted_and_moves_no_cell() -> None:
    clock = Clock()
    cb = callback(clock)

    await cb.async_log_failure_event(failure_kwargs("p1", group="arm-b", exc=Http401("bad key")), None,
                                     datetime.now(), datetime.now())

    assert cb.router.cells.n("arm-b", "unclassified", "-") == 0
    assert cb.router.stats()["quality_unlabelled"] == 1
    assert cb.router.recorder.rows()[-1]["quality"] is None


@pytest.mark.asyncio
async def test_labelling_never_changes_the_routed_request() -> None:
    clock = Clock()
    cb = callback(clock)
    data = {"model": "arm-b", "litellm_call_id": "n1", "messages": [{"role": "user", "content": "q"}],
            "metadata": {"session_id": "s1"}}
    await cb.async_pre_call_hook(None, None, data, "acompletion")
    await cb.async_log_success_event(success_kwargs("n1"), response("ok"), datetime.now(), datetime.now())

    assert data["model"] == "arm-b"
    assert "loci_router" not in data["metadata"]
