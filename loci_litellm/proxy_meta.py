"""Which request field holds the proxy's own metadata for a call.

LiteLLM writes its per-call metadata (key alias/hash, requester_ip_address, ...) into `metadata` on most routes,
but into `litellm_metadata` on routes where `metadata` is a provider request field (/v1/messages, /responses,
batches, files, bedrock, threads, assistants: `LITELLM_METADATA_ROUTES` and `metadata_variable_name_for_route`
in litellm/proxy/litellm_pre_call_utils.py). The governor writes its fields to the same holder. The other field
belongs to the caller: anything trust-bearing (who the caller is, the governor's call id) is read only from the
holder the route names. When the request carries no URL (direct library use, tests), `litellm_metadata` is the
holder when it is present.
"""
from __future__ import annotations

from typing import Any, Mapping
from urllib.parse import urlparse

LITELLM_METADATA_ROUTES = ("batches", "bedrock", "/v1/messages", "responses", "files")


def _url(container: Mapping) -> str:
    request = container.get("proxy_server_request")
    url = request.get("url") if isinstance(request, Mapping) else None
    return str(url) if url else ""


def holder_key(container: Any) -> str:
    """"litellm_metadata" or "metadata": the field of `container` (a request body or a callback's
    litellm_params) that the proxy and the governor write their per-call fields to."""
    if not isinstance(container, Mapping):
        return "metadata"
    url = _url(container)
    if url:
        route = urlparse(url).path or url
        if "thread" in route or "assistant" in route:
            return "litellm_metadata"
        return "litellm_metadata" if any(r in route for r in LITELLM_METADATA_ROUTES) else "metadata"
    return "litellm_metadata" if isinstance(container.get("litellm_metadata"), Mapping) else "metadata"


def holder(container: Any) -> Mapping:
    """The proxy's metadata for the call, or an empty mapping."""
    if not isinstance(container, Mapping):
        return {}
    value = container.get(holder_key(container))
    return value if isinstance(value, Mapping) else {}
