"""Free local calls are not refused by the spend lines; anything that can spend still is."""
from __future__ import annotations

from decimal import Decimal as D

import pytest

from loci_litellm.governor import Arm, Request, Snapshot, decide

from tests._governor_fixtures import caps, catalog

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
