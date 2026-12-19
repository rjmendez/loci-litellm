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


def test_an_sse_stream_with_a_trailing_notification_still_returns_our_reply():
    def handler(body, request):
        if body.get("method") == "initialize":
            return rpc(body, {}, **{"mcp-session-id": "S1"})
        if body.get("method") == "notifications/initialized":
            return httpx.Response(202)
        result = tool_text({"stored": True, "finding_id": "FID9"})
        reply = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": result})
        note = json.dumps({"jsonrpc": "2.0", "method": "notifications/message", "params": {"data": "log"}})
        return httpx.Response(200, text=f"data: {reply}\n\ndata: {note}\n\n", headers={"content-type": "text/event-stream"})

    client, _ = make(handler)
    assert client.store(investigation_id="i", finding_type="inferred", text="t", source="s") == "FID9"


def test_a_multi_line_sse_event_is_joined():
    def handler(body, request):
        if body.get("method") == "initialize":
            return rpc(body, {}, **{"mcp-session-id": "S1"})
        if body.get("method") == "notifications/initialized":
            return httpx.Response(202)
        text = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": tool_text({"started": True})}, indent=1)
        lines = "".join(f"data: {line}\n" for line in text.splitlines())
        return httpx.Response(200, text=lines + "\n", headers={"content-type": "text/event-stream"})

    client, _ = make(handler)
    assert client.start("i", "t") == {"started": True}


def test_a_failed_initialized_notification_is_redone_and_a_lost_session_is_reopened():
    state = {"fail_once": True, "inits": 0, "expire": False}

    def handler(body, request):
        method = body.get("method")
        if method == "initialize":
            state["inits"] += 1
            return rpc(body, {}, **{"mcp-session-id": f"S{state['inits']}"})
        if method == "notifications/initialized":
            if state["fail_once"]:
                state["fail_once"] = False
                return httpx.Response(500, text="boom")
            return httpx.Response(202)
        if state["expire"] and request.headers.get("mcp-session-id") == "S2":
            state["expire"] = False
            return httpx.Response(404, text="unknown session")
        return rpc(body, tool_text({"started": True}))

    client, log = make(handler)
    with pytest.raises(LociError, match="HTTP 500"):
        client.start("i", "t")
    assert client.start("i", "t") == {"started": True}
    assert state["inits"] == 2 and [b.get("method") for b, _ in log if b.get("method") == "notifications/initialized"] == [
        "notifications/initialized", "notifications/initialized"]
    state["expire"] = True
    assert client.start("i", "t") == {"started": True} and state["inits"] == 3


def test_find_by_key_returns_the_finding_id_for_a_fact_or_a_grade_key_and_none_otherwise():
    findings = [{"id": "A", "metadata": {"cairn": {"idempotency_key": "k1"}}},
                {"id": "B", "metadata": {"cairn_grade": {"idempotency_key": "k2"}}},
                {"id": "C", "metadata": None}]

    def handler(body, request):
        if body.get("method") == "initialize":
            return rpc(body, {}, **{"mcp-session-id": "S1"})
        if body.get("method") == "notifications/initialized":
            return httpx.Response(202)
        assert body["params"]["name"] == "investigation_load" and body["params"]["arguments"]["last_n_findings"] == 5000
        return rpc(body, tool_text({"recent_findings": findings}))

    client, _ = make(handler)
    assert (client.find_by_key("i", "k1"), client.find_by_key("i", "k2"), client.find_by_key("i", "zz")) == ("A", "B", None)


def _lookup_server(receipts):
    def handler(body, request):
        if body.get("method") == "initialize":
            return rpc(body, {}, **{"mcp-session-id": "S1"})
        if body.get("method") == "notifications/initialized":
            return httpx.Response(202)
        assert body["params"]["name"] == "audit_receipt_lookup"
        args = body["params"]["arguments"]
        assert json.loads(args["receipt_ids"]) == ["r1"] and args["investigation_id"] == "cairn-trials"
        return rpc(body, tool_text({"receipts": receipts}))
    return handler


def test_receipt_evidence_is_true_only_for_a_receipt_loci_accepts_as_evidence():
    client, _ = make(_lookup_server({"r1": {"recorded": True, "evidence": True}}))
    assert client.receipt_evidence("cairn-trials", "r1") is True
    client, _ = make(_lookup_server({"r1": {"recorded": True, "evidence": False}}))
    assert client.receipt_evidence("cairn-trials", "r1") is False
    client, _ = make(_lookup_server({"r1": {"recorded": False, "evidence": False}}))
    assert client.receipt_evidence("cairn-trials", "r1") is False


def test_receipt_evidence_raises_when_loci_gives_no_answer_for_the_id_or_has_no_such_tool():
    client, _ = make(_lookup_server({}))
    with pytest.raises(LociError, match="gave no answer for r1"):
        client.receipt_evidence("cairn-trials", "r1")

    def old_loci(body, request):
        if body.get("method") == "initialize":
            return rpc(body, {}, **{"mcp-session-id": "S1"})
        if body.get("method") == "notifications/initialized":
            return httpx.Response(202)
        return rpc(body, tool_text({"error": "Unknown tool: audit_receipt_lookup"}))

    client, _ = make(old_loci)
    with pytest.raises(LociError, match="Unknown tool"):
        client.receipt_evidence("cairn-trials", "r1")
