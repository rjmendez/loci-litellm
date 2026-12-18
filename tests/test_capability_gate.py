"""Capability gate: tags requests that need a capability so the router can skip unsuitable deployments."""
from __future__ import annotations

import pytest

from loci_litellm.capability_gate import LociCapabilityGate, needs_images, needs_tools

TOOL = {"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}
IMAGE_MESSAGE = {"role": "user", "content": [{"type": "text", "text": "what is this"},
                                             {"type": "image_url", "image_url": {"url": "https://x.test/a.png"}}]}


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("LOCI_CAPABILITY_GATE_DISABLED", "LOCI_GATE_TOOLS_EXCLUDE_TAGS", "LOCI_GATE_IMAGES_EXCLUDE_TAGS"):
        monkeypatch.delenv(name, raising=False)


async def _run(data: dict) -> dict:
    await LociCapabilityGate().async_pre_call_hook(None, None, data, "acompletion")
    return data


def test_tool_definitions_and_tool_turns_are_detected() -> None:
    assert needs_tools({"tools": [TOOL], "messages": []})
    assert needs_tools({"functions": [{"name": "f"}]})
    assert needs_tools({"messages": [{"role": "tool", "content": "x"}]})
    assert needs_tools({"messages": [{"role": "assistant", "tool_calls": [{"id": "1"}]}]})
    assert not needs_tools({"messages": [{"role": "user", "content": "hi"}]})
    assert not needs_tools({"tools": [], "messages": []})


def test_image_parts_are_detected() -> None:
    assert needs_images({"messages": [IMAGE_MESSAGE]})
    assert not needs_images({"messages": [{"role": "user", "content": "hi"}]})
    assert not needs_images({"messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}]})


@pytest.mark.asyncio
async def test_nothing_is_tagged_until_tags_are_configured() -> None:
    data = await _run({"tools": [TOOL], "messages": [IMAGE_MESSAGE]})
    assert "metadata" not in data


@pytest.mark.asyncio
async def test_a_tool_request_gets_the_configured_exclusion_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCI_GATE_TOOLS_EXCLUDE_TAGS", "local, small")
    data = await _run({"model": "g", "tools": [TOOL], "messages": [{"role": "user", "content": "hi"}]})
    assert data["metadata"]["tags"] == ["!local", "!small"]
    assert data["metadata"]["loci_capability_gate"] == "tools"


@pytest.mark.asyncio
async def test_each_capability_uses_its_own_tags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCI_GATE_TOOLS_EXCLUDE_TAGS", "no-tools")
    monkeypatch.setenv("LOCI_GATE_IMAGES_EXCLUDE_TAGS", "text-only")
    data = await _run({"messages": [IMAGE_MESSAGE]})
    assert data["metadata"]["tags"] == ["!text-only"]
    both = await _run({"tools": [TOOL], "messages": [IMAGE_MESSAGE]})
    assert both["metadata"]["tags"] == ["!no-tools", "!text-only"]
    assert both["metadata"]["loci_capability_gate"] == "tools,images"


@pytest.mark.asyncio
async def test_existing_tags_are_kept_and_not_duplicated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCI_GATE_TOOLS_EXCLUDE_TAGS", "local")
    data = await _run({"tools": [TOOL], "metadata": {"tags": ["team-a", "!local"]}})
    assert data["metadata"]["tags"] == ["team-a", "!local"]


@pytest.mark.asyncio
async def test_a_plain_request_is_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCI_GATE_TOOLS_EXCLUDE_TAGS", "local")
    data = await _run({"model": "g", "messages": [{"role": "user", "content": "hi"}]})
    assert "metadata" not in data


@pytest.mark.asyncio
async def test_the_off_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCI_GATE_TOOLS_EXCLUDE_TAGS", "local")
    monkeypatch.setenv("LOCI_CAPABILITY_GATE_DISABLED", "1")
    assert "metadata" not in await _run({"tools": [TOOL]})


# --- the field LiteLLM's tag filter reads ---------------------------------------------------------
# On /v1/messages (and /responses, batches, files) LiteLLM keeps the proxy's metadata in `litellm_metadata` and
# its tag filter reads that field (litellm a7ecea6c: Router._get_metadata_variable_name_from_kwargs, then
# tag_based_routing.get_deployments_for_tag); `metadata` there is the provider's request field.

MESSAGES_BODY_META = {"user_id": "u-1"}


@pytest.mark.asyncio
async def test_on_a_messages_route_the_exclusion_lands_in_litellm_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCI_GATE_TOOLS_EXCLUDE_TAGS", "no-tools")
    data = await _run({"model": "medium-tier", "tools": [TOOL], "metadata": dict(MESSAGES_BODY_META),
                       "litellm_metadata": {"user_api_key_request_route": "/v1/messages", "tags": ["team-a"]}})
    assert data["litellm_metadata"]["tags"] == ["team-a", "!no-tools"]
    assert data["litellm_metadata"]["loci_capability_gate"] == "tools"
    assert data["metadata"] == {"user_id": "u-1"}


@pytest.mark.asyncio
async def test_on_a_chat_route_the_exclusion_lands_in_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCI_GATE_TOOLS_EXCLUDE_TAGS", "no-tools")
    data = await _run({"model": "medium-tier", "tools": [TOOL],
                       "metadata": {"user_api_key_request_route": "/chat/completions"}})
    assert data["metadata"]["tags"] == ["!no-tools"]
    assert "litellm_metadata" not in data


def _litellm_router(**settings):
    from litellm import Router

    def dep(dep_id: str, tags: list | None) -> dict:
        params: dict = {"model": f"openai/{dep_id}", "api_key": "test-not-a-key", "api_base": "http://127.0.0.1:9"}
        if tags is not None:
            params["tags"] = tags
        return {"model_name": "medium-tier", "litellm_params": params, "model_info": {"id": dep_id}}

    deployments = [dep("local-tools", ["local"]), dep("local-no-tools", ["local", "no-tools"]), dep("hosted", None)]
    return Router(model_list=deployments, enable_tag_filtering=True, **settings), deployments


async def _litellm_pool(data: dict) -> list:
    from litellm.router_strategy.tag_based_routing import get_deployments_for_tag

    router, deployments = _litellm_router()
    pool = await get_deployments_for_tag(
        llm_router_instance=router, model="medium-tier", request_kwargs=data, healthy_deployments=deployments,
        metadata_variable_name=router._get_metadata_variable_name_from_kwargs(data),
    )
    return sorted(d["model_info"]["id"] for d in pool)


@pytest.mark.asyncio
async def test_litellm_keeps_a_tool_call_on_messages_off_only_the_non_tool_local_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOCI_GATE_TOOLS_EXCLUDE_TAGS", "no-tools")
    data = await _run({"model": "medium-tier", "tools": [TOOL], "metadata": dict(MESSAGES_BODY_META),
                       "litellm_metadata": {"user_api_key_request_route": "/v1/messages"}})
    assert await _litellm_pool(data) == ["hosted", "local-tools"]


@pytest.mark.asyncio
async def test_litellm_offers_every_deployment_to_a_plain_call_on_messages(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCI_GATE_TOOLS_EXCLUDE_TAGS", "no-tools")
    data = await _run({"model": "medium-tier", "messages": [{"role": "user", "content": "hi"}],
                       "metadata": dict(MESSAGES_BODY_META),
                       "litellm_metadata": {"user_api_key_request_route": "/v1/messages"}})
    assert await _litellm_pool(data) == ["hosted", "local-no-tools", "local-tools"]
