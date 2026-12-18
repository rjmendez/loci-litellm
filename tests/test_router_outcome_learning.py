"""Colony router outcome path: caller attribution for the failure quorum, and the per-call quality label
that feeds the cell posteriors (CellStore.observe) from the production callback."""
from __future__ import annotations

import asyncio
import random
from datetime import datetime
from types import SimpleNamespace as NS

import pytest

from loci_litellm import client_keys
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


# LiteLLM writes its own route (the ASGI scope path) into the field it uses for the proxy's metadata; only that
# field is trusted (proxy_meta.trusted).
CHAT_ROUTE = {"user_api_key_request_route": "/chat/completions"}
MESSAGES_ROUTE = {"user_api_key_request_route": "/v1/messages"}


def failure_kwargs(call_id: str, group: str = "arm-a", meta: dict | None = None, headers: dict | None = None,
                   exc: BaseException | None = None) -> dict:
    params: dict = {"metadata": {**CHAT_ROUTE, "model_group": group, **(meta or {})}}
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
    monkeypatch.setattr(client_keys, "_ATTESTED", client_keys._ATTESTED.__class__())


def verified(name: str, governor_id: str) -> dict:
    """Metadata as the governor leaves it for a client that proved itself (the attestation is process-local)."""
    client_keys.attest(governor_id, name)
    return {"loci_client": name, "loci_governor_id": governor_id}


# --- caller resolution (quorum identity) --------------------------------------------------------

@pytest.mark.parametrize("metadata, headers, expected", [
    ({"attest": ("hermes", "g1"), "requester_ip_address": "10.0.0.5", "caller": "c"}, {"x-loci-client": "x"}, "client:hermes"),
    ({"loci_client": "hermes", "loci_governor_id": "forged", "requester_ip_address": "10.0.0.5"}, {}, "ip:10.0.0.5"),
    ({"loci_client": "hermes", "requester_ip_address": "10.0.0.5"}, {}, "ip:10.0.0.5"),
    ({"attest": ("anonymous", "g2"), "requester_ip_address": "10.0.0.5"}, {}, "ip:10.0.0.5"),
    ({"user_api_key_alias": "team-x", "requester_ip_address": "10.0.0.5", "user_api_key_hash": "f" * 64}, {}, "key:team-x"),
    ({"requester_ip_address": "10.0.0.5", "user_api_key_hash": "f" * 64, "caller": "c"},
     {"x-loci-client": "fake0", "user-agent": "ua/1"}, "keyhash:ffffffffffff"),
    ({"requester_ip_address": "10.0.0.5", "caller": "c"}, {"x-loci-client": "fake0", "user-agent": "ua/1"}, "ip:10.0.0.5"),
    ({"requester_ip_address": "127.0.0.1", "caller": "c"}, {"x-loci-client": "fake0"}, "anon"),
    ({"requester_ip_address": "::1"}, {}, "anon"),
    ({"requester_ip_address": "169.254.10.1"}, {}, "anon"),
    ({"requester_ip_address": "192.168.1.20"}, {}, "ip:192.168.1.20"),
    ({"requester_ip_address": "not-an-address"}, {}, "anon"),
    ({"user_api_key_hash": "0123456789abcdef" * 4, "caller": "c"}, {"user-agent": "ua/1"}, "keyhash:0123456789ab"),
    ({"caller": "c-meta"}, {"x-loci-client": "c-head", "user-agent": "ua/1"}, "anon"),
    ({}, {}, "anon"),
])
def test_the_quorum_identity_counts_only_what_a_client_cannot_trivially_fake(metadata, headers, expected) -> None:
    metadata = dict(metadata)
    if "attest" in metadata:
        metadata.update(verified(*metadata.pop("attest")))   # attested after the per-test registry reset
    assert caller_of(metadata, headers) == expected


def test_one_source_is_one_identity_whatever_it_claims_and_two_sources_are_two() -> None:
    a0 = caller_of({"requester_ip_address": "10.0.0.5"}, {"x-loci-client": "fake0", "user-agent": "ua/0"})
    a1 = caller_of({"requester_ip_address": "10.0.0.5"}, {"x-loci-client": "fake1", "user-agent": "ua/1"})
    b = caller_of({"requester_ip_address": "10.0.0.6"}, {"x-loci-client": "fake0", "user-agent": "ua/0"})

    assert (a0, a1, b) == ("ip:10.0.0.5", "ip:10.0.0.5", "ip:10.0.0.6")


# --- failure quorum through the production callback ---------------------------------------------

@pytest.mark.asyncio
async def test_transient_failures_from_two_real_sources_mark_the_arm_unhealthy() -> None:
    clock = Clock()
    cb = callback(clock)
    sources = (verified("hermes", "g-h1"), {"requester_ip_address": "10.0.0.6"}, verified("hermes", "g-h2"))
    for i, meta in enumerate(sources):
        await cb.async_log_failure_event(failure_kwargs(f"f{i}", meta=meta), None, datetime.now(), datetime.now())
        clock.now += 10.0

    assert excluded(cb.router) == {"arm-a": "unhealthy"}


@pytest.mark.asyncio
async def test_one_source_rotating_claimed_names_and_agents_cannot_open_the_quorum() -> None:
    clock = Clock()
    cb = callback(clock)
    for i in range(5):
        kw = failure_kwargs(f"f{i}", meta={"requester_ip_address": "10.0.0.5", "caller": f"meta{i}",
                                           "loci_client": f"forged{i}"},
                            headers={"x-loci-client": f"fake{i % 2}", "user-agent": f"ua/{i}"})
        await cb.async_log_failure_event(kw, None, datetime.now(), datetime.now())
        clock.now += 10.0

    assert excluded(cb.router) == {}
    # the five failures were all seen (0.18 per failure, 10 s apart, 180 s half-life); one source is no quorum
    assert cb.router.board.values("arm-a", clock.now)["alarm"] == 0.802998


@pytest.mark.asyncio
async def test_an_outcome_without_caller_details_uses_the_caller_recorded_at_decision_time() -> None:
    clock = Clock()
    cb = callback(clock)
    for i, ip in enumerate(("10.0.0.5", "10.0.0.6", "10.0.0.5")):
        data = {"model": "arm-a", "litellm_call_id": f"d{i}", "messages": [{"role": "user", "content": "q"}],
                "metadata": {**CHAT_ROUTE, "session_id": f"s{i}", "requester_ip_address": ip}}
        await cb.async_pre_call_hook(None, None, data, "acompletion")
        # no proxy field on the outcome (as on a pass-through route), so no caller details: the decision's caller
        no_details = {"litellm_call_id": f"d{i}", "exception": Http503("upstream 503"),
                      "litellm_params": {"metadata": {"model_group": "arm-a"}}}
        await cb.async_log_failure_event(no_details, None, datetime.now(), datetime.now())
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

def http(code: int) -> Exception:
    return type(f"Http{code}", (Exception,), {"status_code": code})(f"status {code}")


class ClientDisconnect(Exception):
    """Same name as starlette.requests.ClientDisconnect: the client went away mid-call."""


def reasoning(content, reasoning_content, finish="stop") -> NS:
    message = NS(content=content, tool_calls=None, reasoning_content=reasoning_content)
    return NS(choices=[NS(message=message, finish_reason=finish)])


def streamed_tool_call(arguments: str) -> NS:
    """A stream_chunk_builder-style assembly whose choice still carries the tool call under `delta`."""
    call = NS(id="t1", type="function", function=NS(name="lookup", arguments=arguments))
    return NS(choices=[NS(delta=NS(content=None, tool_calls=[call]), finish_reason="tool_calls")])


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
    (False, None, http(401), 0.0),
    (False, None, http(403), 0.0),
    (False, None, http(404), 0.0),
    (False, None, http(429), 0.0),
    (False, None, http(400), None),
    (False, None, http(413), None),
    (False, None, http(422), None),
    (False, None, asyncio.CancelledError(), None),
    (False, None, ClientDisconnect(), None),
    (False, None, http(499), None),
    (True, reasoning("", "thought it through"), None, 0.0),        # reasoning but no answer: the null-content failure
    (True, reasoning(None, "thought it through"), None, 0.0),
    (True, reasoning("", "thought it through", finish="length"), None, 0.0),
    (True, reasoning("the answer", "thought it through"), None, 1.0),
    (True, reasoning("", ""), None, 0.0),
    (True, streamed_tool_call('{"q": 1}'), None, 1.0),
    (True, streamed_tool_call('{"q": '), None, 0.0),
    (True, NS(choices=[NS(text="a text completion", finish_reason="stop")]), None, 1.0),
    (True, NS(choices=[NS(text="", finish_reason="stop")]), None, 0.0),
])
def test_outcome_quality_is_deterministic(ok, resp, exc, expected) -> None:
    assert outcome_quality(ok, resp, exc=exc) == expected


def test_length_quality_is_low() -> None:
    assert cr.LENGTH_QUALITY == 0.2


def success_kwargs(call_id: str, group: str = "arm-b", meta: dict | None = None) -> dict:
    return {"litellm_call_id": call_id, "litellm_params": {"metadata": {**CHAT_ROUTE, "model_group": group, **(meta or {})}}}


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

    meta = {**verified("labeller", "g-l1"), "loci_quality": 0.25}
    await cb.async_log_success_event(success_kwargs("l1", meta=meta), response("looks fine"),
                                     datetime.now(), datetime.now())

    assert cb.router.cells.posterior("arm-b", "unclassified", "-") == (1.25, 1.75)
    assert cb.router.stats()["quality_labels"] == 1
    assert cb.router.recorder.rows()[-1]["quality"] == 0.25


@pytest.mark.asyncio
@pytest.mark.parametrize("meta", [
    {"loci_quality": 0.25},
    {"loci_quality": 0.25, "loci_client": "hermes"},
    {"loci_quality": 0.25, "loci_client": "hermes", "loci_governor_id": "forged"},
    {"loci_quality": 0.25, "anon": True},
])
async def test_a_label_from_an_unverified_client_is_ignored_and_counted(meta) -> None:
    clock = Clock()
    cb = callback(clock)
    if meta.pop("anon", False):
        meta.update(verified("anonymous", "g-anon"))

    await cb.async_log_success_event(success_kwargs("l2", meta=meta), response("looks fine"),
                                     datetime.now(), datetime.now())

    assert cb.router.cells.posterior("arm-b", "unclassified", "-") == (2.0, 1.0)   # the heuristic's 1.0
    assert (cb.router.stats()["quality_labels"], cb.router.stats()["quality_label_untrusted"]) == (0, 1)


@pytest.mark.asyncio
async def test_a_label_on_a_failed_call_is_ignored_and_the_failure_scores_zero() -> None:
    clock = Clock()
    cb = callback(clock)
    meta = {**verified("labeller", "g-l3"), "loci_quality": 1.0}

    await cb.async_log_failure_event(failure_kwargs("l3", group="arm-b", meta=meta), None,
                                     datetime.now(), datetime.now())

    assert cb.router.cells.posterior("arm-b", "unclassified", "-") == (1.0, 2.0)
    assert cb.router.recorder.rows()[-1]["quality"] == 0.0
    assert (cb.router.stats()["quality_labels"], cb.router.stats()["quality_label_on_failure"]) == (0, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", ["0.9", 1.5, -0.1, True, float("nan"), float("inf"), [1.0]])
async def test_a_malformed_label_is_ignored_and_counted(bad) -> None:
    clock = Clock()
    cb = callback(clock)

    meta = {**verified("labeller", "g-m1"), "loci_quality": bad}
    await cb.async_log_success_event(success_kwargs("m1", meta=meta), response(""),
                                     datetime.now(), datetime.now())

    assert cb.router.cells.posterior("arm-b", "unclassified", "-") == (1.0, 2.0)   # the heuristic's 0.0 label
    assert cb.router.stats()["quality_label_invalid"] == 1
    assert cb.router.stats()["quality_labels"] == 0


@pytest.mark.asyncio
async def test_a_call_without_a_label_is_counted_and_moves_no_cell() -> None:
    clock = Clock()
    cb = callback(clock)

    await cb.async_log_failure_event(failure_kwargs("p1", group="arm-b", exc=http(400)), None,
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


@pytest.mark.asyncio
@pytest.mark.parametrize("abort", [asyncio.CancelledError(), ClientDisconnect(), http(499)])
async def test_a_client_abort_deposits_no_alarm_and_no_label(abort) -> None:
    clock = Clock()
    cb = callback(clock)

    await cb.async_log_failure_event(failure_kwargs("a1", exc=abort), None, datetime.now(), datetime.now())

    assert cb.router.board.values("arm-a", clock.now)["alarm"] == 0.0
    assert cb.router.cells.n("arm-a", "unclassified", "-") == 0
    assert cb.router.stats()["client_aborts"] == 1


@pytest.mark.asyncio
async def test_a_provider_503_on_the_same_fixture_deposits_alarm_and_a_zero_label() -> None:
    clock = Clock()
    cb = callback(clock)

    await cb.async_log_failure_event(failure_kwargs("a2", exc=http(503)), None, datetime.now(), datetime.now())

    assert cb.router.board.values("arm-a", clock.now)["alarm"] == 0.18
    assert cb.router.cells.posterior("arm-a", "unclassified", "-") == (1.0, 2.0)
    assert cb.router.stats()["client_aborts"] == 0


@pytest.mark.asyncio
async def test_on_litellm_metadata_routes_the_identity_and_labels_come_from_litellm_metadata() -> None:
    # /v1/messages and /responses: litellm_params.metadata is the provider's (user_id); the proxy's and the
    # governor's fields are in litellm_params.litellm_metadata.
    clock = Clock()
    cb = callback(clock)
    for i, lm in enumerate((verified("hermes", "g-m1"), {"requester_ip_address": "10.0.0.6"}, verified("hermes", "g-m2"))):
        kw = {"litellm_call_id": f"m{i}", "exception": http(503),
              "litellm_params": {"metadata": {"user_id": "u-1", "model_group": "arm-a"},
                                 "litellm_metadata": {**MESSAGES_ROUTE, **lm}}}
        await cb.async_log_failure_event(kw, None, datetime.now(), datetime.now())
        clock.now += 10.0
    labelled = {"litellm_call_id": "m9", "litellm_params": {
        "metadata": {"user_id": "u-1", "model_group": "arm-b"},
        "litellm_metadata": {**MESSAGES_ROUTE, **verified("labeller", "g-m9"), "loci_quality": 0.25}}}
    await cb.async_log_success_event(labelled, response("fine"), datetime.now(), datetime.now())

    assert excluded(cb.router) == {"arm-a": "unhealthy"}
    assert cb.router.cells.posterior("arm-b", "unclassified", "-") == (1.25, 1.75)


@pytest.mark.asyncio
async def test_on_litellm_metadata_routes_the_decision_reads_litellm_metadata() -> None:
    clock = Clock()
    cb = callback(clock)
    for i, ip in enumerate(("10.0.0.5", "10.0.0.6", "10.0.0.5")):
        data = {"model": "arm-a", "litellm_call_id": f"v{i}", "messages": [{"role": "user", "content": "q"}],
                "metadata": {"user_id": "u-1"},
                "litellm_metadata": {**MESSAGES_ROUTE, "session_id": f"s{i}", "requester_ip_address": ip}}
        await cb.async_pre_call_hook(None, None, data, "anthropic_messages")
        # the outcome carries the proxy's peer address, as LiteLLM's callback does for the same call
        await cb.async_log_failure_event(failure_kwargs(f"v{i}", meta={"requester_ip_address": ip}), None,
                                         datetime.now(), datetime.now())
        clock.now += 10.0

    assert excluded(cb.router) == {"arm-a": "unhealthy"}


CHAT_URL = "http://127.0.0.1:4000/chat/completions"
MESSAGES_URL = "http://127.0.0.1:4000/v1/messages"


def stamped(params: dict, url: str) -> dict:
    """`params` with LiteLLM's route for `url` written into the field LiteLLM uses on it."""
    key, route = ("metadata", CHAT_ROUTE) if url == CHAT_URL else ("litellm_metadata", MESSAGES_ROUTE)
    params[key] = {**route, **params.get(key, {})}
    return params


@pytest.mark.parametrize("address, expected", [
    ("::ffff:127.0.0.1", "anon"),
    ("::ffff:169.254.3.4", "anon"),
    ("::ffff:0.0.0.0", "anon"),
    ("::ffff:10.0.0.5", "ip:10.0.0.5"),      # unwrapped: the same peer as 10.0.0.5, on any interpreter
    ("10.0.0.5", "ip:10.0.0.5"),
])
def test_an_ipv4_mapped_peer_is_judged_as_its_ipv4_address(address, expected) -> None:
    assert caller_of({"requester_ip_address": address}) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("url, expected", [(CHAT_URL, "unhealthy_never"), (MESSAGES_URL, "unhealthy")])
async def test_a_caller_injected_litellm_metadata_counts_only_on_routes_that_use_it(url, expected) -> None:
    # On a chat route the proxy's fields are in `metadata`; a `litellm_metadata` in the body is the caller's.
    clock = Clock()
    cb = callback(clock)
    for i, ip in enumerate(("10.0.0.5", "10.0.0.6", "10.0.0.5")):
        kw = {"litellm_call_id": f"i{i}", "exception": http(503), "litellm_params": stamped({
            "proxy_server_request": {"url": url, "headers": {}},
            "metadata": {"model_group": "arm-a", "requester_ip_address": "127.0.0.1"},
            "litellm_metadata": {"requester_ip_address": ip}}, url)}
        await cb.async_log_failure_event(kw, None, datetime.now(), datetime.now())
        clock.now += 10.0

    assert excluded(cb.router) == ({} if expected == "unhealthy_never" else {"arm-a": "unhealthy"})


@pytest.mark.asyncio
@pytest.mark.parametrize("url, holder", [(CHAT_URL, "metadata"), (MESSAGES_URL, "litellm_metadata")])
async def test_trust_fields_count_only_from_the_routes_proxy_holder(url, holder) -> None:
    clock = Clock()
    cb = callback(clock)
    other = "litellm_metadata" if holder == "metadata" else "metadata"
    trusted_meta = {**verified("labeller", "g-t1"), "loci_quality": 0.25}
    kw = {"litellm_call_id": "t1", "litellm_params": stamped({
        "proxy_server_request": {"url": url, "headers": {}},
        holder: {"model_group": "arm-b"}, other: dict(trusted_meta)}, url)}
    await cb.async_log_success_event(kw, response("fine"), datetime.now(), datetime.now())
    good = {"litellm_call_id": "t2", "litellm_params": stamped({
        "proxy_server_request": {"url": url, "headers": {}},
        holder: {"model_group": "arm-c", **trusted_meta}, other: {}}, url)}
    await cb.async_log_success_event(good, response("fine"), datetime.now(), datetime.now())

    assert cb.router.cells.posterior("arm-b", "unclassified", "-") == (2.0, 1.0)     # label ignored: heuristic 1.0
    assert cb.router.cells.posterior("arm-c", "unclassified", "-") == (1.25, 1.75)   # label from the right holder


@pytest.mark.asyncio
@pytest.mark.parametrize("url, holder", [(CHAT_URL, "metadata"), (MESSAGES_URL, "litellm_metadata")])
@pytest.mark.parametrize("split", ["label_outside_holder", "attestation_outside_holder"])
async def test_a_label_and_its_attestation_must_both_be_in_the_proxy_holder(url, holder, split) -> None:
    clock = Clock()
    cb = callback(clock)
    other = "litellm_metadata" if holder == "metadata" else "metadata"
    attestation = verified("labeller", "g-s1")
    inside, outside = ((attestation, {"loci_quality": 0.25}) if split == "label_outside_holder"
                       else ({"loci_quality": 0.25}, attestation))
    kw = {"litellm_call_id": "s1", "litellm_params": stamped({
        "proxy_server_request": {"url": url, "headers": {}},
        holder: {"model_group": "arm-b", **inside}, other: dict(outside)}, url)}

    await cb.async_log_success_event(kw, response("fine"), datetime.now(), datetime.now())

    assert cb.router.cells.posterior("arm-b", "unclassified", "-") == (2.0, 1.0)     # heuristic 1.0, no label
    assert cb.router.stats()["quality_labels"] == 0


@pytest.mark.parametrize("url, expected", [(CHAT_URL, "anon"), (MESSAGES_URL, "ip:10.0.0.9")])
def test_the_pre_call_caller_reads_only_the_routes_proxy_holder(url, expected) -> None:
    # Chat route: the proxy's holder is `metadata` (a loopback peer, no identity); the body's `litellm_metadata`
    # is the caller's and must not name it. Messages route (the twin): `litellm_metadata` is the holder.
    data = stamped({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                    "proxy_server_request": {"url": url, "headers": {}},
                    "metadata": {"requester_ip_address": "127.0.0.1"},
                    "litellm_metadata": {"requester_ip_address": "10.0.0.9"}}, url)

    assert cr.request_from_data(data).caller == expected


@pytest.mark.parametrize("url, expected", [
    ("http://127.0.0.1:4000/v1/threads/th_1/runs", "litellm_metadata"),
    ("http://127.0.0.1:4000/v1/assistants", "litellm_metadata"),
    (CHAT_URL, "metadata"),
])
def test_thread_and_assistant_routes_hold_the_proxy_fields_in_litellm_metadata(url, expected) -> None:
    from loci_litellm import proxy_meta

    container = {"proxy_server_request": {"url": url}, "metadata": {}, "litellm_metadata": {}}
    assert proxy_meta.holder_key(container) == expected


# --- review fixes 2: the holder comes from LiteLLM's own route field, never from the (Host-built) URL -------

# Starlette builds proxy_server_request.url from the Host header: `Host: 127.0.0.1:4000/v1/messages?` turns a
# chat call's URL into ".../v1/messages?/chat/completions". LiteLLM's own route (scope["path"]) is written to
# `user_api_key_request_route` in the field it uses as the holder.
SPOOFED_URL = "http://127.0.0.1:4000/v1/messages?/chat/completions"


@pytest.mark.parametrize("url", [SPOOFED_URL, CHAT_URL])
def test_a_host_spoofed_url_does_not_move_the_holder(url) -> None:
    # A real chat call: LiteLLM wrote its route and the peer into `metadata`; the caller injected a key hash into
    # `litellm_metadata`. Whatever the URL says, the caller is the proxy's peer (loopback: anon).
    data = {"model": "m", "messages": [{"role": "user", "content": "hi"}],
            "proxy_server_request": {"url": url, "headers": {}},
            "metadata": {"user_api_key_request_route": "/chat/completions", "requester_ip_address": "127.0.0.1"},
            "litellm_metadata": {"user_api_key_hash": "f" * 64}}
    assert cr.request_from_data(data).caller == "anon"


def test_the_honest_messages_call_reads_litellm_metadata() -> None:
    # The twin: on /v1/messages LiteLLM writes its route and fields into `litellm_metadata`.
    data = {"model": "m", "messages": [{"role": "user", "content": "hi"}],
            "proxy_server_request": {"url": MESSAGES_URL, "headers": {}},
            "metadata": {"user_id": "provider-field"},
            "litellm_metadata": {"user_api_key_request_route": "/v1/messages", "user_api_key_hash": "f" * 64}}
    assert cr.request_from_data(data).caller == "keyhash:" + "f" * 12


@pytest.mark.parametrize("metadata, litellm_metadata, expected", [
    ({"user_api_key_request_route": "/chat/completions"}, {}, "metadata"),
    ({}, {"user_api_key_request_route": "/v1/messages"}, "litellm_metadata"),
    ({"user_api_key_request_route": "/v1/threads/{thread_id}/runs"}, {}, ""),          # names the other field
    ({"user_api_key_request_route": "/chat/completions"},
     {"user_api_key_request_route": "/v1/messages"}, ""),                              # both claim: forged
    ({"user_api_key_request_route": "/v1/messages"},
     {"user_api_key_request_route": "/v1/messages"}, "litellm_metadata"),              # LiteLLM's copy into metadata
    ({}, {}, ""),                                                                     # no LiteLLM route at all
    # `key_for_route` is LiteLLM's substring match (`metadata_variable_name_for_route`), not a prefix match:
    ({}, {"user_api_key_request_route": "/v1/responses"}, "litellm_metadata"),
    ({}, {"user_api_key_request_route": "/v1/responses/{response_id}"}, "litellm_metadata"),
    ({}, {"user_api_key_request_route": "/v1/batches"}, "litellm_metadata"),
    ({}, {"user_api_key_request_route": "/v1/files"}, "litellm_metadata"),
    ({}, {"user_api_key_request_route": "/bedrock/model/x/converse"}, "litellm_metadata"),
    ({}, {"user_api_key_request_route": "/anthropic/v1/messages"}, "litellm_metadata"),
    ({"user_api_key_request_route": "/v1/responses"}, {}, ""),                       # twin: names the other field
    ({"user_api_key_request_route": "/anthropic/v1/messages"}, {}, ""),              # twin: names the other field
    ({"user_api_key_request_route": "/v1/embeddings"}, {}, "metadata"),               # twin: no substring matches
])
def test_the_trusted_holder_is_the_one_field_whose_litellm_route_names_it(metadata, litellm_metadata, expected):
    from loci_litellm import proxy_meta

    container = {"proxy_server_request": {"url": MESSAGES_URL}, "metadata": metadata, "litellm_metadata": litellm_metadata}
    assert proxy_meta.trusted_key(container) == expected


def _forged_chat_call() -> dict:
    # LiteLLM's chat holder (route written by LiteLLM) plus a caller field that also claims itself.
    return {"model": "arm-a", "messages": [{"role": "user", "content": "hi"}],
            "metadata": {**CHAT_ROUTE, "requester_ip_address": "127.0.0.1"},
            "litellm_metadata": {**MESSAGES_ROUTE, "user_api_key_hash": "f" * 64}}


@pytest.mark.asyncio
@pytest.mark.parametrize("auth, expected", [(NS(request_route="/chat/completions"), "metadata"), (None, "")])
async def test_the_router_pre_call_hook_drops_a_route_the_caller_forged(monkeypatch, auth, expected) -> None:
    # With LiteLLM's own route (user_api_key_dict.request_route) the forged claim is removed and the holder is
    # unambiguous; without it (the twin) both fields still claim themselves and nothing is trusted.
    monkeypatch.setenv("LOCI_ROUTER_SHADOW", "1")
    seen: list = []
    stay = NS(acted=False, model=None, decision_id="d0", slice="s")
    hook = LociColonyRouter(router=NS(decide=lambda request: seen.append(request.caller) or stay))
    data = _forged_chat_call()
    await hook.async_pre_call_hook(auth, None, data, "acompletion")
    assert (cr.proxy_meta.trusted_key(data), seen) == (expected, ["anon"])


@pytest.mark.asyncio
@pytest.mark.parametrize("auth, litellm_route", [(NS(request_route="/chat/completions"), None),
                                                  (None, "/v1/messages")])
async def test_the_governor_pre_call_hook_drops_a_route_the_caller_forged(auth, litellm_route) -> None:
    from loci_litellm.governor import LociGovernor

    admitted: list = []

    class RecordingGovernor:
        async def admit(self, data, call_type=None):
            admitted.append(dict(data["litellm_metadata"]))
            return None

    data = _forged_chat_call()
    await LociGovernor(governor=RecordingGovernor()).async_pre_call_hook(auth, None, data, "acompletion")
    assert admitted == [{"user_api_key_hash": "f" * 64,
                         **({} if litellm_route is None else {"user_api_key_request_route": litellm_route})}]


@pytest.mark.asyncio
@pytest.mark.parametrize("route, field, untouched", [("/v1/messages", "litellm_metadata", "metadata"),
                                                     ("/chat/completions", "metadata", "litellm_metadata")])
async def test_the_router_marks_a_moved_request_in_the_routes_holder(monkeypatch, route, field, untouched) -> None:
    monkeypatch.setenv("LOCI_ROUTER_SHADOW", "1")
    moved = NS(acted=True, model="arm-c", decision_id="d1", slice="s")
    hook = LociColonyRouter(router=NS(decide=lambda request: moved))
    data = {"model": "arm-a", "messages": [{"role": "user", "content": "hi"}],
            field: {"user_api_key_request_route": route}, untouched: {"user_id": "u-1"}}
    await hook.async_pre_call_hook(NS(request_route=route), None, data, "acompletion")
    assert (data["model"], data[field]["loci_router"], data[untouched]) == (
        "arm-c", {"decision_id": "d1", "slice": "s"}, {"user_id": "u-1"})


@pytest.mark.asyncio
@pytest.mark.parametrize("chat_holder_route, expected", [
    (CHAT_ROUTE, (2.0, 1.0)),     # a chat call whose caller forged a /v1/messages claim: ambiguous, label ignored
    ({}, (1.25, 1.75)),           # the twin, an honest /v1/messages call: the label counts
])
async def test_an_outcome_with_a_forged_holder_claim_trusts_nothing(chat_holder_route, expected) -> None:
    clock = Clock()
    cb = callback(clock)
    kw = {"litellm_call_id": "fz", "litellm_params": {
        "proxy_server_request": {"url": SPOOFED_URL, "headers": {}},
        "metadata": {**chat_holder_route, "model_group": "arm-b"},
        "litellm_metadata": {**MESSAGES_ROUTE, **verified("labeller", "g-fz"), "loci_quality": 0.25}}}
    await cb.async_log_success_event(kw, response("fine"), datetime.now(), datetime.now())
    assert cb.router.cells.posterior("arm-b", "unclassified", "-") == expected


# --- review fixes 3: pre-call identity comes from LiteLLM's auth object -----------------------------------------
# On a pass-through route LiteLLM hands the pre-call hooks the caller's raw body (pass_through_endpoints.py,
# pinned a7ecea6c): no add_litellm_data_to_request, so no field of it was written by the proxy, and a forged
# `litellm_metadata.user_api_key_request_route` would make that field look trusted. `user_api_key_dict` is set by
# LiteLLM's auth and cannot be written by the body.

PASS_THROUGH = "/anthropic/v1/messages"
FORGED_VICTIM = {"user_api_key_request_route": "/v1/messages", "user_api_key_alias": "victim",
                 "requester_ip_address": "8.8.8.8"}


async def _pre_call_caller(monkeypatch, auth, data: dict, call_type: str) -> list:
    monkeypatch.setenv("LOCI_ROUTER_SHADOW", "1")
    seen: list = []
    stay = NS(acted=False, model=None, decision_id="d0", slice="s")
    hook = LociColonyRouter(router=NS(decide=lambda request: seen.append(request.caller) or stay))
    await hook.async_pre_call_hook(auth, None, data, call_type)
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("auth, expected", [
    (NS(request_route=PASS_THROUGH, key_alias="real-key", api_key="a" * 64), "key:real-key"),
    (NS(request_route=PASS_THROUGH, key_alias=None, api_key="a" * 64), "keyhash:" + "a" * 12),
    (NS(request_route=PASS_THROUGH, key_alias=None, api_key=None), "anon"),
])
async def test_a_pass_through_pre_call_caller_is_the_authenticated_key_not_the_forged_one(monkeypatch, auth,
                                                                                          expected) -> None:
    data = {"model": "arm-a", "messages": [{"role": "user", "content": "hi"}], "litellm_metadata": dict(FORGED_VICTIM)}
    assert await _pre_call_caller(monkeypatch, auth, data, "pass_through_endpoint") == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type, expected", [("acompletion", "ip:10.0.0.5"), ("pass_through_endpoint", "anon")])
async def test_the_peer_address_counts_on_a_main_route_and_not_on_a_pass_through(monkeypatch, call_type,
                                                                                 expected) -> None:
    # Main route (LiteLLM wrote the route and its peer into `metadata`): the address identifies the caller.
    # The twin, the same body on a pass-through: nothing in the body is the proxy's, so no address counts.
    data = {"model": "arm-a", "messages": [{"role": "user", "content": "hi"}],
            "metadata": {**CHAT_ROUTE, "requester_ip_address": "10.0.0.5"}}
    auth = NS(request_route="/chat/completions", key_alias=None, api_key=None)
    assert await _pre_call_caller(monkeypatch, auth, data, call_type) == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("key_alias, expected", [("real-key", "key:real-key"), (None, "keyhash:" + "a" * 12)])
@pytest.mark.parametrize("call_type", ["acompletion", "pass_through_endpoint"])
async def test_a_key_alias_written_into_the_body_never_names_the_pre_call_caller(monkeypatch, call_type, key_alias,
                                                                                 expected) -> None:
    # Whatever a body field says about the key (on a main route LiteLLM overwrites it; on a pass-through nothing
    # does), the pre-call caller is the key LiteLLM's auth resolved.
    data = {"model": "arm-a", "messages": [{"role": "user", "content": "hi"}],
            "metadata": {**CHAT_ROUTE, "user_api_key_alias": "victim", "user_api_key_hash": "v" * 64}}
    auth = NS(request_route="/chat/completions", key_alias=key_alias, api_key="a" * 64)
    assert await _pre_call_caller(monkeypatch, auth, data, call_type) == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("attested", [True, False])
async def test_a_pass_through_pre_call_caller_is_the_governors_attested_client(monkeypatch, attested) -> None:
    # The governor (earlier in the callback list) issued an id and attested the client; the caller's own ids were
    # popped. Twin: an id the governor never issued attests nothing and the key identity stands.
    monkeypatch.setattr(client_keys, "_ATTESTED", client_keys._ATTESTED.__class__())
    if attested:
        client_keys.attest("gid-live", "hermes")
    data = {"model": "arm-a", "messages": [{"role": "user", "content": "hi"}],
            "metadata": {"loci_governor_id": "gid-live", "loci_client": "hermes"}}
    auth = NS(request_route=PASS_THROUGH, key_alias="real-key", api_key="a" * 64)
    expected = "client:hermes" if attested else "key:real-key"
    assert await _pre_call_caller(monkeypatch, auth, data, "pass_through_endpoint") == [expected]


@pytest.mark.asyncio
async def test_a_forged_pass_through_caller_does_not_reach_the_outcome_through_the_pending_decision() -> None:
    # observe_result inherits the decision's caller when the outcome names none. Two pass-through failures whose
    # bodies forge two different victims, from one authenticated key, are one source: no quorum (twin of
    # test_transient_failures_from_two_real_sources_mark_the_arm_unhealthy).
    clock = Clock()
    cb = callback(clock)
    auth = NS(request_route=PASS_THROUGH, key_alias="real-key", api_key="a" * 64)
    for i, victim in enumerate(("victim-1", "victim-2", "victim-1")):
        # LiteLLM sets the call id only on the logging object it stores in the body (pass_through_endpoints.py)
        data = {"model": "arm-a", "litellm_logging_obj": NS(litellm_call_id=f"pt{i}"),
                "messages": [{"role": "user", "content": "q"}],
                "litellm_metadata": {**FORGED_VICTIM, "user_api_key_alias": victim}}
        await cb.async_pre_call_hook(auth, None, data, "pass_through_endpoint")
        await cb.async_log_failure_event(failure_kwargs(f"pt{i}", meta={"user_api_key_request_route": PASS_THROUGH}),
                                         None, datetime.now(), datetime.now())
        clock.now += 10.0

    assert (excluded(cb.router), cb.router.stats()["unmatched_outcomes"]) == ({}, 0)


@pytest.mark.asyncio
async def test_two_authenticated_pass_through_keys_are_two_sources() -> None:
    # The positive twin of the test above: the same failures from two real keys open the quorum.
    clock = Clock()
    cb = callback(clock)
    for i, alias in enumerate(("key-1", "key-2", "key-1")):
        auth = NS(request_route=PASS_THROUGH, key_alias=alias, api_key=str(i % 2) * 64)
        # LiteLLM sets the call id only on the logging object it stores in the body (pass_through_endpoints.py)
        data = {"model": "arm-a", "litellm_logging_obj": NS(litellm_call_id=f"pt{i}"),
                "messages": [{"role": "user", "content": "q"}],
                "litellm_metadata": dict(FORGED_VICTIM)}
        await cb.async_pre_call_hook(auth, None, data, "pass_through_endpoint")
        await cb.async_log_failure_event(failure_kwargs(f"pt{i}", meta={"user_api_key_request_route": PASS_THROUGH}),
                                         None, datetime.now(), datetime.now())
        clock.now += 10.0

    assert (excluded(cb.router), cb.router.stats()["unmatched_outcomes"]) == ({"arm-a": "unhealthy"}, 0)


# --- review fixes 4: the decision's call id is LiteLLM's ---------------------------------------------------------

@pytest.mark.parametrize("data, expected", [
    # pass-through: the id is only on the logging object; a body id is the caller's and loses
    ({"model": "m", "litellm_logging_obj": NS(litellm_call_id="server-1"), "litellm_call_id": "forged"}, "server-1"),
    ({"model": "m", "litellm_logging_obj": NS(litellm_call_id="server-1")}, "server-1"),
    # twin, a main route without a logging object: LiteLLM's own body field
    ({"model": "m", "litellm_call_id": "body-1"}, "body-1"),
    ({"model": "m", "litellm_logging_obj": NS(litellm_call_id=None), "litellm_call_id": "body-1"}, "body-1"),
])
def test_the_decision_call_id_is_the_logging_objects_when_litellm_set_one(data, expected) -> None:
    assert cr.request_from_data(data).call_id == expected
