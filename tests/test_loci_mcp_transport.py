"""Loci MCP transport: handshake, tool calls, SSE or JSON replies, and loud failures."""
from __future__ import annotations

import json

import httpx
import pytest

from loci_litellm.loci_mcp_transport import LociError, LociMcp


def make(handler):
    log = []

    def wrapped(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        log.append((body, dict(request.headers)))
        return handler(body, request)

    return LociMcp("http://loci.test/mcp", client=httpx.Client(transport=httpx.MockTransport(wrapped))), log


def tool_text(data: dict, is_error: bool = False) -> dict:
    return {"content": [{"type": "text", "text": json.dumps(data)}], "isError": is_error}


def rpc(body: dict, result: dict, **headers) -> httpx.Response:
    return httpx.Response(200, json={"jsonrpc": "2.0", "id": body.get("id"), "result": result}, headers=headers)


def server(store_reply=None, as_sse=False):
    def handler(body, request):
        method = body.get("method")
        if method == "initialize":
            return rpc(body, {"protocolVersion": "2025-03-26"}, **{"mcp-session-id": "S1"})
        if method == "notifications/initialized":
            return httpx.Response(202)
        name = body["params"]["name"]
        reply = {"investigation_store": store_reply or {"stored": True, "finding_id": "FID1"},
                 "finding_resolve": {"resolved": True}, "investigation_start": {"started": True}}[name]
        result = tool_text(reply)
        if as_sse:
            data = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": result})
            return httpx.Response(200, text=f"event: message\ndata: {data}\n\n", headers={"content-type": "text/event-stream"})
        return rpc(body, result)
    return handler


def test_store_returns_the_finding_id_after_the_handshake_and_carries_the_session():
    client, log = make(server())
    assert client.store(investigation_id="i", finding_type="inferred", text="t", source="s", tags=None) == "FID1"
    methods = [b.get("method") for b, _ in log]
    assert methods == ["initialize", "notifications/initialized", "tools/call"]
    call, headers = log[2]
    assert call["params"] == {"name": "investigation_store",
                              "arguments": {"investigation_id": "i", "finding_type": "inferred", "text": "t", "source": "s"}}
    assert headers["mcp-session-id"] == "S1"
    client.store(investigation_id="i", finding_type="inferred", text="t2", source="s")
    assert [b.get("method") for b, _ in log].count("initialize") == 1       # one handshake per client


def test_an_sse_reply_is_read():
    client, _ = make(server(as_sse=True))
    assert client.store(investigation_id="i", finding_type="inferred", text="t", source="s") == "FID1"


def test_resolve_and_start_succeed():
    client, _ = make(server())
    client.resolve(investigation_id="i", finding_id="F", resolution="superseded")
    assert client.start("i", "title")["started"] is True


@pytest.mark.parametrize("reply, match", [
    ({"error": "investigation not found"}, "investigation_store failed: investigation not found"),
    ({"stored": False, "finding_id": "x"}, "did not confirm"),
    ({"stored": True}, "did not confirm"),
])
def test_a_store_that_is_not_confirmed_raises(reply, match):
    client, _ = make(server(store_reply=reply))
    with pytest.raises(LociError, match=match):
        client.store(investigation_id="i", finding_type="inferred", text="t", source="s")


def test_a_tool_error_http_error_and_jsonrpc_error_raise():
    def tool_error(body, request):
        if body.get("method") == "initialize":
            return rpc(body, {}, **{"mcp-session-id": "S"})
        if body.get("method") == "notifications/initialized":
            return httpx.Response(202)
        return rpc(body, tool_text({"x": 1}, is_error=True))
    client, _ = make(tool_error)
    with pytest.raises(LociError, match="investigation_store failed"):
        client.store(investigation_id="i", finding_type="inferred", text="t", source="s")

    client, _ = make(lambda body, request: httpx.Response(500, text="boom"))
    with pytest.raises(LociError, match="HTTP 500"):
        client.store(investigation_id="i", finding_type="inferred", text="t", source="s")

    client, _ = make(lambda body, request: httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "error": {"code": -1}}))
    with pytest.raises(LociError, match="initialize failed"):
        client.store(investigation_id="i", finding_type="inferred", text="t", source="s")


def test_an_unknown_store_argument_is_refused_not_dropped():
    client, log = make(server())
    with pytest.raises(LociError, match=r"no argument\(s\) \['bogus'\]"):
        client.store(investigation_id="i", finding_type="inferred", text="t", source="s", bogus=1)
    assert log == []
