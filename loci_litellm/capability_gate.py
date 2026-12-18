"""Capability gate: keep requests that need a capability off deployments that lack it.

A request that carries tool definitions or tool turns gets a `!<tag>` request tag for each tag in
LOCI_GATE_TOOLS_EXCLUDE_TAGS; a request with image content parts gets one for each tag in
LOCI_GATE_IMAGES_EXCLUDE_TAGS; a request that asks for reasoning (`reasoning_effort` or the Responses API's
`reasoning.effort` set to minimal/low/medium/high/xhigh/max, `thinking` that is not disabled or a zero budget,
or Ollama's `think`) gets one for each tag in LOCI_GATE_REASONING_EXCLUDE_TAGS
(all comma-separated). Tag a deployment by what it measurably lacks (`no-tools`, `no-thinking`, `text-only`),
so a request reaches every deployment that can serve it, instead of dropping the parameter or failing over. With router tag filtering on and the unsuitable
deployments tagged, the router then skips those deployments.

No tags are configured by default, so the gate does nothing until you decide which deployments lack which
capability. It needs `router_settings.enable_tag_filtering: true` and matching `tags:` on the deployments.
Tag only the deployments that LACK the capability (e.g. `no-tools` on a model whose Ollama `/api/show`
capabilities omit "tools"), not a whole class such as `local`: a tool-capable local model must stay eligible.
The tags go into the field LiteLLM's tag filter reads (`tag_field`): `litellm_metadata` on /v1/messages,
/responses, batches and files, else `metadata`.
LOCI_CAPABILITY_GATE_DISABLED=1 turns it off. Fail-open: an error is logged at WARNING and the request
proceeds unchanged. It never changes the model or the request body.
"""
from __future__ import annotations

import logging
import os
from typing import Any

from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import get_metadata_variable_name_from_kwargs

logger = logging.getLogger("loci_litellm.capability_gate")

_IMAGE_PART_TYPES = frozenset({"image_url", "input_image", "image"})


def _tags(env: str) -> list[str]:
    return [t.strip() for t in os.environ.get(env, "").split(",") if t.strip()]


def tag_field(data: dict) -> str:
    """The request field LiteLLM's tag filter reads the request tags from: `litellm_metadata` when the request
    has one (/v1/messages, /responses, batches, files, where `metadata` is the provider's field), else
    `metadata` (LiteLLM's own `get_metadata_variable_name_from_kwargs`, used by the router's tag filter)."""
    return get_metadata_variable_name_from_kwargs(data)


def request_tags(data: Any) -> list[str]:
    """The request's routing tags, from the field LiteLLM's tag filter reads."""
    if not isinstance(data, dict):
        return []
    holder = data.get(tag_field(data))
    tags = holder.get("tags") if isinstance(holder, dict) else None
    return [t for t in tags if isinstance(t, str)] if isinstance(tags, list) else []


def _disabled() -> bool:
    return os.environ.get("LOCI_CAPABILITY_GATE_DISABLED", "").strip().lower() in ("1", "true", "yes", "on")


def needs_tools(data: dict) -> bool:
    if data.get("tools") or data.get("functions"):
        return True
    for message in data.get("messages") or []:
        if isinstance(message, dict) and (message.get("role") in ("tool", "function") or message.get("tool_calls")):
            return True
    return False


def needs_images(data: dict) -> bool:
    for message in data.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") in _IMAGE_PART_TYPES for part in content
        ):
            return True
    return False


_REASONING_EFFORTS = frozenset({"minimal", "low", "medium", "high", "xhigh", "max"})


def _effort_requested(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() in _REASONING_EFFORTS


def needs_reasoning(data: dict) -> bool:
    """True when the request asks for reasoning: a `reasoning_effort` (string, or {"effort": ...}) or the OpenAI
    Responses API's `reasoning: {"effort": ...}` set to one of minimal/low/medium/high/xhigh/max, `thinking` that
    is neither disabled nor a zero token budget, or Ollama's `think`. Any other effort ("none", "disable") is not."""
    effort = data.get("reasoning_effort")
    if _effort_requested(effort) or (isinstance(effort, dict) and _effort_requested(effort.get("effort"))):
        return True
    reasoning = data.get("reasoning")
    if isinstance(reasoning, dict) and _effort_requested(reasoning.get("effort")):
        return True
    thinking = data.get("thinking")
    if isinstance(thinking, dict) and str(thinking.get("type", "")).lower() not in ("", "disabled"):
        budget = thinking.get("budget_tokens")
        return not (isinstance(budget, int) and not isinstance(budget, bool) and budget == 0)
    if thinking is True:
        return True
    think = data.get("think")
    return think is True or (isinstance(think, str) and think.strip().lower() in ("low", "medium", "high"))


_RULES = (
    ("tools", "LOCI_GATE_TOOLS_EXCLUDE_TAGS", needs_tools),
    ("images", "LOCI_GATE_IMAGES_EXCLUDE_TAGS", needs_images),
    ("reasoning", "LOCI_GATE_REASONING_EXCLUDE_TAGS", needs_reasoning),
)


class LociCapabilityGate(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict: Any, cache: Any, data: dict, call_type: Any) -> Any:
        if _disabled() or not isinstance(data, dict):
            return None
        try:
            exclude: list[str] = []
            triggered: list[str] = []
            for capability, env, detect in _RULES:
                tags = _tags(env)
                if tags and detect(data):
                    triggered.append(capability)
                    exclude.extend(f"!{t}" for t in tags)
            if not triggered:
                return None
            key = tag_field(data)
            metadata = data.get(key)
            metadata = metadata if isinstance(metadata, dict) else {}
            tags = request_tags(data)
            tags.extend(t for t in dict.fromkeys(exclude) if t not in tags)
            metadata["tags"] = tags
            metadata["loci_capability_gate"] = ",".join(triggered)
            data[key] = metadata
        except Exception as exc:
            logger.warning("loci capability gate: fail-open: %r", exc)
        return None


loci_capability_gate = LociCapabilityGate()
