"""`model_info.loci_router_arm: false` keeps an alias out of every Governor downgrade (G1/G2 spend lines, G3 prompt
budget, G4 high-cost share), while a caller that names the alias is still governed as usual.

The opted-out entry below has the exact shape of the CLI-bridge entries in the live proxy config: loopback api_base,
price 0, no max_input_tokens, no supports_function_calling. Without the opt-out that shape is the cheapest adequate
arm for every tool-free request of any size, so the Governor would move paid traffic onto a CLI.
"""
from __future__ import annotations

from decimal import Decimal as D
from typing import Any

import pytest

from loci_litellm.governor import Catalog, Request, Snapshot, cheapest_adequate, decide

from tests._governor_fixtures import caps


def _paid(name: str, per_token: float) -> dict[str, Any]:
    return {"model_name": name,
            "litellm_params": {"model": f"anthropic/{name}", "api_key": "os.environ/X"},
            "model_info": {"id": f"id-{name}", "input_cost_per_token": per_token, "output_cost_per_token": per_token,
                           "supports_function_calling": True, "max_input_tokens": 200_000}}


def _cli(opt_out: Any) -> dict[str, Any]:
    info: dict[str, Any] = {"id": "cli-bridge-codex", "input_cost_per_token": 0, "output_cost_per_token": 0}
    if opt_out is not None:
        info["loci_router_arm"] = opt_out
    return {"model_name": "cli-codex",
            "litellm_params": {"model": "openai/cli-codex", "api_base": "http://127.0.0.1:4020/v1",
                               "api_key": "os.environ/CLI_BRIDGE_API_KEY", "timeout": 600,
                               "tags": ["no-tools", "cli-bridge"]},
            "model_info": info}


def _catalog(opt_out: Any, *paid: dict[str, Any]) -> Catalog:
    entries = list(paid) or [_paid("premium", 0.00002), _paid("cheap", 0.000002)]
    return Catalog.from_model_list(entries + [_cli(opt_out)])


OVER_SOFT = Snapshot(hour=D("6"))                       # over hour_downgrade=5, under every hard line
LINES = caps(hour_downgrade=D("5"))


def _tool_free(model: str = "premium", tokens: int = 1000) -> Request:
    return Request(model=model, prompt_tokens=tokens, max_tokens=100, has_tools=False, interactive=False)


@pytest.mark.parametrize("value, routable", [(False, False), (None, True), (True, True), ("false", True), (0, True)],
                         ids=["false", "absent", "true", "string-false", "zero"])
def test_only_a_literal_false_opts_an_entry_out(value: Any, routable: bool) -> None:
    arm = _catalog(value).groups()["cli-codex"][0]
    assert (arm.arm_id, arm.routable, arm.local, arm.price_in, arm.price_out, arm.max_input_tokens) == \
        ("cli-bridge-codex", routable, True, D("0"), D("0"), None)


def test_an_opted_out_alias_is_never_the_cheapest_adequate_candidate() -> None:
    cand = cheapest_adequate(_catalog(False), _tool_free(tokens=150_000), LINES)
    assert (cand.model_name, cand.arm_id, cand.reservation) == ("cheap", "id-cheap", D("0.900600"))   # (150000 + 100) x $2/M x (1 + 2 retries)


def test_without_the_opt_out_the_cli_shape_wins_every_tool_free_request() -> None:
    cand = cheapest_adequate(_catalog(None), _tool_free(tokens=150_000), LINES)
    assert (cand.model_name, cand.arm_id, cand.reservation) == ("cli-codex", "cli-bridge-codex", D("0"))


@pytest.mark.parametrize("opt_out, target, arm", [(False, "cheap", "id-cheap"), (None, "cli-codex", "cli-bridge-codex")],
                         ids=["opted-out", "routable-twin"])
def test_the_soft_spend_line_downgrade_skips_an_opted_out_alias(opt_out: Any, target: str, arm: str) -> None:
    out = decide(_tool_free(), OVER_SOFT, LINES, _catalog(opt_out))
    assert (out.action, out.code, out.target_model, out.target_arm) == ("downgrade", "budget_hour_downgrade", target, arm)


@pytest.mark.parametrize("opt_out, action, target", [(False, "reject", "premium"), (None, "downgrade", "cli-codex")],
                         ids=["opted-out", "routable-twin"])
def test_the_hard_line_rejects_rather_than_moving_onto_an_opted_out_alias(opt_out: Any, action: str, target: str) -> None:
    only_premium = _catalog(opt_out, _paid("premium", 0.00002))
    # premium reserves (1000 + 100) x $20/M x 3 = 0.066: 49.99 + 0.066 is over the $50 day line, 49.99 + 0 is not
    out = decide(_tool_free(), Snapshot(day_total=D("49.99"), rolling_24h=D("49.99")), caps(day_hard=D("50")), only_premium)
    assert (out.action, out.code, out.target_model) == (action, "budget_day", target)


@pytest.mark.parametrize("opt_out, action, target, notes", [
    (False, "allow", "premium", ("high_cost_no_alternative",)),
    (None, "downgrade", "cli-codex", ()),
], ids=["opted-out", "routable-twin"])
def test_the_high_cost_step_never_moves_onto_an_opted_out_alias(opt_out: Any, action: str, target: str,
                                                                 notes: tuple) -> None:
    only_premium = _catalog(opt_out, _paid("premium", 0.00002))
    out = decide(_tool_free(), Snapshot(hc_calls_hour=50), caps(), only_premium)
    assert (out.action, out.target_model, out.notes) == (action, target, notes)


@pytest.mark.parametrize("opt_out, action, status, target", [
    (False, "reject", 413, "premium"),
    (None, "downgrade", 200, "cli-codex"),
], ids=["opted-out", "routable-twin"])
def test_the_prompt_budget_never_moves_onto_an_opted_out_alias(opt_out: Any, action: str, status: int,
                                                               target: str) -> None:
    only_premium = _catalog(opt_out, _paid("premium", 0.00002))
    out = decide(_tool_free(tokens=50_000), Snapshot(), caps(prompt_tokens_max=40_000), only_premium)
    assert (out.action, out.status, out.target_model) == (action, status, target)


def test_a_caller_that_names_the_opted_out_alias_is_still_served_as_free_local() -> None:
    out = decide(_tool_free(model="cli-codex"), Snapshot(day_total=D("500"), hour=D("500")),
                 caps(day_hard=D("50"), hour_reject=D("10")), _catalog(False))
    assert (out.action, out.status, out.target_model, out.target_arm, out.reservation, out.notes) == \
        ("allow", 200, "cli-codex", "cli-bridge-codex", D("0"), ("free_local",))
