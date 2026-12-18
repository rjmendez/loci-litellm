"""Which request field holds the proxy's own metadata for a call.

LiteLLM writes its per-call metadata (key alias/hash, requester_ip_address, ...) into `metadata` on most routes,
but into `litellm_metadata` on routes where `metadata` is a provider request field (/v1/messages, /responses,
batches, files, bedrock, threads, assistants: `LITELLM_METADATA_ROUTES` and `metadata_variable_name_for_route`
in litellm/proxy/litellm_pre_call_utils.py). The other field belongs to the caller.

Trust (who the caller is, the governor's attestation, explicit labels) is read only from `trusted`: the one
field whose `user_api_key_request_route` names that same field. On the main routes LiteLLM writes that route
itself into the field it uses (`add_litellm_data_to_request`), overwriting whatever the body held: it is
`user_api_key_dict.request_route`, LiteLLM's normalised route (`normalize_request_route(get_request_route(...))`,
path parameters collapsed, e.g. /v1/responses/{response_id}), not the raw scope path. It does NOT do so on a
pass-through route (/anthropic/..., /bedrock/..., /openai/...): the pre-call hooks get the caller's raw body
there, so any route in it is the caller's; pre-call identity comes from `user_api_key_dict` instead
(`colony_router.pre_call_caller`). The request URL is never trusted for this: Starlette builds `proxy_server_request.url` from the caller's Host header
(`Host: 127.0.0.1:4000/v1/messages?` makes a chat call's URL look like /v1/messages). No such field, or both
fields claiming themselves (one is forged), gives an empty mapping: no identity, no attestation, no label.

`holder_key` / `holder` are where the governor keeps its own per-call bookkeeping: the trusted field when there
is one, else the URL's route, else `litellm_metadata` when present. They never decide trust.
`pin` (pre-call, with LiteLLM's authoritative route from `user_api_key_dict.request_route`) drops a route the
caller wrote into the other field, so a forged claim cannot make the call ambiguous downstream.
"""
from __future__ import annotations

from typing import Any, Mapping, MutableMapping, Optional
from urllib.parse import urlparse

LITELLM_METADATA_ROUTES = ("batches", "bedrock", "/v1/messages", "responses", "files")
ROUTE_FIELD = "user_api_key_request_route"
_FIELDS = ("metadata", "litellm_metadata")


def key_for_route(route: str) -> str:
    """LiteLLM's `metadata_variable_name_for_route`: the field the proxy uses on `route`."""
    if "thread" in route or "assistant" in route:
        return "litellm_metadata"
    return "litellm_metadata" if any(r in route for r in LITELLM_METADATA_ROUTES) else "metadata"


def _other(key: str) -> str:
    return "metadata" if key == "litellm_metadata" else "litellm_metadata"


def trusted_key(container: Any) -> str:
    """The one field of `container` (a request body or a callback's litellm_params) whose LiteLLM-written
    route names that field; "" when none does or both do."""
    if not isinstance(container, Mapping):
        return ""
    claims = []
    for key in _FIELDS:
        field = container.get(key)
        route = field.get(ROUTE_FIELD) if isinstance(field, Mapping) else None
        if isinstance(route, str) and route and key_for_route(route) == key:
            claims.append(key)
    return claims[0] if len(claims) == 1 else ""


def trusted(container: Any) -> Mapping:
    """The proxy's own metadata for the call, or an empty mapping when it cannot be told apart."""
    key = trusted_key(container)
    value = container.get(key) if key else None
    return value if isinstance(value, Mapping) else {}


def _url(container: Mapping) -> str:
    request = container.get("proxy_server_request")
    url = request.get("url") if isinstance(request, Mapping) else None
    return str(url) if url else ""


def holder_key(container: Any) -> str:
    """"litellm_metadata" or "metadata": where the governor writes and reads back its own per-call fields."""
    if not isinstance(container, Mapping):
        return "metadata"
    key = trusted_key(container)
    if key:
        return key
    url = _url(container)
    if url:
        return key_for_route(urlparse(url).path or url)
    return "litellm_metadata" if isinstance(container.get("litellm_metadata"), Mapping) else "metadata"


def holder(container: Any) -> Mapping:
    """The governor's bookkeeping field for the call, or an empty mapping. Not a source of trust: see `trusted`."""
    if not isinstance(container, Mapping):
        return {}
    value = container.get(holder_key(container))
    return value if isinstance(value, Mapping) else {}


def pin(data: Any, route: Optional[str]) -> None:
    """With LiteLLM's authoritative route for the call, remove a route the caller wrote into the other field."""
    if not isinstance(data, MutableMapping) or not isinstance(route, str) or not route:
        return
    other = data.get(_other(key_for_route(route)))
    if isinstance(other, MutableMapping):
        other.pop(ROUTE_FIELD, None)
