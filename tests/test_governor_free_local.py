"""Free local calls are not refused by the spend lines; anything that can spend still is."""
from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace
from decimal import Decimal as D

import pytest

from loci_litellm.colony_router import LociColonyRouter
from loci_litellm.governor import Arm, Catalog, Request, Snapshot, _litellm_catalog, decide

from tests._governor_fixtures import RecordingStore, body, caps, catalog, make_governor

FREE = Arm("arm-free", "free", D("0"), D("0"), supports_tools=True, max_input_tokens=200_000, local=True)
OVER = Snapshot(day_total=D("500"), rolling_24h=D("500"), hour=D("500"))
LINES = caps(day_soft=D("30"), day_hard=D("50"), rolling_24h=D("50"), hour_downgrade=D("5"), hour_reject=D("10"),
             interactive_stop=D("75"))


@pytest.mark.parametrize("interactive", [False, True])
def test_a_free_local_call_is_allowed_over_every_spend_line(interactive: bool) -> None:
    req = Request(model="free", prompt_tokens=1000, max_tokens=10, has_tools=True, interactive=interactive)
    out = decide(req, OVER, LINES, catalog(FREE))
    assert (out.action, out.status, out.target_model, out.reservation) == ("allow", 200, "free", D("0"))


@pytest.mark.parametrize("arm", [
    Arm("arm-paid", "free", D("2"), D("0"), supports_tools=True, max_input_tokens=200_000, local=True),
    Arm("arm-cloud0", "free", D("0"), D("0"), supports_tools=True, max_input_tokens=200_000, local=False),
], ids=["local-but-priced", "free-but-cloud"])
def test_only_free_and_local_together_are_exempt(arm: Arm) -> None:
    req = Request(model="free", prompt_tokens=1000, max_tokens=10, has_tools=True, interactive=False)
    out = decide(req, OVER, LINES, catalog(arm))
    assert (out.action, out.code, out.status) == ("reject", "budget_day", 429)


def test_a_free_local_alias_with_a_cloud_arm_in_its_chain_is_not_exempt() -> None:
    cloud = Arm("arm-cloud", "free", D("2"), D("0"), supports_tools=True, max_input_tokens=200_000, local=False)
    req = Request(model="free", prompt_tokens=1000, max_tokens=10, has_tools=True, interactive=False)
    out = decide(req, OVER, LINES, catalog(FREE, cloud))
    assert (out.action, out.code) == ("reject", "budget_day")


def _refused(cat, **extra):
    req = Request(model="free", prompt_tokens=1000, max_tokens=10, has_tools=True, interactive=False, **extra)
    out = decide(req, OVER, LINES, cat)
    return out.action, out.code


def test_a_request_with_its_own_fallbacks_is_not_exempt() -> None:
    assert _refused(catalog(FREE), own_routing=True) == ("reject", "budget_day")


@pytest.mark.parametrize("kwargs", [
    {"other_fallbacks": ({"free": ["paid"]},)},
    {"other_fallbacks": ({"*": ["paid"]},)},
    {"fallbacks": {"*": ["paid"]}},
    {"fallbacks": {"free": ["openai/*"]}},
], ids=["context-window", "default-context", "default", "no-such-group"])
def test_every_kind_of_fallback_counts(kwargs) -> None:
    paid = Arm("arm-paid", "paid", D("2"), D("2"), supports_tools=True, local=False)
    assert _refused(catalog(FREE, paid, **kwargs)) == ("reject", "budget_day")


@pytest.mark.parametrize("model,base,in_price,exempt", [
    ("ollama/qwen3:4b", "http://127.0.0.1:11440", 0, True),
    ("ollama/gpt-oss:120b-cloud", "http://127.0.0.1:11440", 0, False),
    ("ollama/qwen3:4b", "https://ollama.com", 0, False),
    ("ollama/qwen3:4b", "http://127.0.0.1:11440", 1e-6, False),
])
def test_the_exemption_reads_the_deployment(monkeypatch, model, base, in_price, exempt) -> None:
    monkeypatch.setenv("LOCI_LOCAL_PROVIDERS", "ollama")
    cat = Catalog.from_model_list([{"model_name": "free", "litellm_params": {"model": model, "api_base": base},
                                    "model_info": {"input_cost_per_token": in_price, "output_cost_per_token": 0}}])
    assert cat.only_free_local("free") is exempt


def test_the_hook_marks_a_request_that_carries_routing_of_its_own(tmp_path) -> None:
    cat = catalog(FREE)
    gov = make_governor(tmp_path, RecordingStore(snap=OVER), LINES, cat=cat)
    assert gov.process(body(model="free", tools=True)) is None
    assert gov.process(body(model="free", tools=True, fallbacks=["paid"])).code == "budget_day"


@pytest.mark.parametrize("metadata,expected", [({"loci_explore_allowed": False}, "free"), ({}, "paid")],
                         ids=["governor-pinned", "not-pinned"])
def test_the_canary_does_not_move_a_request_the_governor_pinned(monkeypatch, metadata, expected) -> None:
    monkeypatch.setenv("LOCI_ROUTER_SHADOW", "1")
    moved = SimpleNamespace(acted=True, model="paid", decision_id="d1", slice="s")
    hook = LociColonyRouter(router=SimpleNamespace(decide=lambda request: moved))
    data = {"model": "free", "messages": [{"role": "user", "content": "hi"}], "metadata": dict(metadata)}
    asyncio.run(hook.async_pre_call_hook(None, None, data, "acompletion"))
    assert data["model"] == expected


def _deployment(name, model="ollama/qwen3:4b", price=0, **params):
    return {"model_name": name, "litellm_params": {"model": model, "api_base": "http://127.0.0.1:11440", **params},
            "model_info": {"input_cost_per_token": price, "output_cost_per_token": price}}


@pytest.mark.parametrize("params,router,module,exempt", [
    ({}, {}, None, True),
    ({"fallbacks": ["paid"]}, {}, None, False),
    ({"silent_model": "paid"}, {}, None, False),
    ({}, {"fallbacks": [{"openai/free": ["paid"]}]}, None, False),
    ({}, {"model_group_alias": {"free": "paid"}}, None, False),
    ({}, {"context_window_fallbacks": [{"free": ["paid"]}]}, None, False),
    ({}, {}, ["gpt-4o"], False),
], ids=["plain", "deployment-fallbacks", "silent-model", "prefixed-key", "alias", "context", "module-wide"])
def test_the_live_router_settings_decide_the_exemption(monkeypatch, params, router, module, exempt) -> None:
    monkeypatch.setenv("LOCI_LOCAL_PROVIDERS", "ollama")
    live = SimpleNamespace(model_list=[_deployment("free", **params), _deployment("paid", "openai/x", 1e-6)],
                           num_retries=0, **router)
    monkeypatch.setitem(sys.modules, "litellm.proxy.proxy_server", SimpleNamespace(llm_router=live))
    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace(model_fallbacks=module))
    assert _litellm_catalog().only_free_local("free") is exempt
