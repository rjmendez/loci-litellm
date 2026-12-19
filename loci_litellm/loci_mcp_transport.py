"""Minimal MCP client for a Loci server (streamable HTTP, JSON-RPC), so a script can call Loci tools.

It speaks the protocol directly with httpx (already a dependency): `initialize`, `notifications/initialized`,
then `tools/call`. A reply may be plain JSON or one SSE `data:` event. A tool's text result is JSON; a result
with `error`, a JSON-RPC error or an HTTP failure raises `LociError`, so a caller never mistakes a failed write
for a stored finding. Local servers only: pass the URL explicitly (default http://127.0.0.1:8000/mcp).

    client = LociMcp("http://127.0.0.1:8000/mcp")
    client.start("cairn-trials", "Cairn trial facts", "context")
    finding_id = client.store(investigation_id="cairn-trials", finding_type="inferred", text=..., source=...)
    client.resolve(investigation_id="cairn-trials", finding_id=finding_id, resolution="superseded")
"""
from __future__ import annotations

import json
from typing import Any, Optional

import httpx

PROTOCOL = "2025-03-26"
TIMEOUT_S = 60.0
_STORE_FIELDS = frozenset({
    "investigation_id", "finding_type", "text", "source", "confidence", "tags", "derived_from",
    "numeric_confidence", "authored_by", "evidence_provenance_tier", "metadata", "tier", "resolution"})

__all__ = ["LociError", "LociMcp"]


class LociError(RuntimeError):
    """A Loci call failed; nothing is known to be stored."""


class _SessionLost(LociError):
    """The server forgot our MCP session (HTTP 404)."""


def _payload(response: httpx.Response, want_id: Any = None) -> dict:
    text = response.text
    if "text/event-stream" in response.headers.get("content-type", ""):
        events, current = [], []
        for line in text.splitlines() + [""]:               # an event is its data: lines up to a blank line
            if line.startswith("data:"):
                current.append(line[5:].strip())
            elif not line.strip() and current:
                events.append("\n".join(current))
                current = []
        parsed = []
        for event in events:
            try:
                item = json.loads(event)
            except ValueError:
                continue
            if isinstance(item, dict):
                parsed.append(item)
        answers = [e for e in parsed if want_id is not None and e.get("id") == want_id]
        chosen = answers[-1] if answers else (parsed[-1] if parsed and want_id is None else None)
        if chosen is None:
            raise LociError(f"Loci's event stream held no reply to request {want_id}: {text[:200]!r}")
        return chosen
    try:
        body = json.loads(text)
    except ValueError as exc:
        raise LociError(f"Loci answered something that is not JSON: {text[:200]!r}") from exc
    if not isinstance(body, dict):
        raise LociError(f"Loci answered a non-object: {text[:200]!r}")
    return body


class LociMcp:
    def __init__(self, url: str = "http://127.0.0.1:8000/mcp", *, client: Optional[httpx.Client] = None) -> None:
        self.url = url
        self._client = client or httpx.Client(timeout=TIMEOUT_S)
        self._session: Optional[str] = None
        self._id = 0
        self._initialised = False

    def _post(self, body: dict) -> httpx.Response:
        headers = {"content-type": "application/json", "accept": "application/json, text/event-stream"}
        if self._session:
            headers["mcp-session-id"] = self._session
        try:
            response = self._client.post(self.url, json=body, headers=headers)
        except httpx.HTTPError as exc:
            raise LociError(f"Loci unreachable at {self.url}: {exc!r}") from exc
        if response.status_code == 404 and self._session:       # the server dropped our session: start over once
            self._session, self._initialised = None, False
            raise _SessionLost()
        if response.status_code >= 400:
            raise LociError(f"Loci answered HTTP {response.status_code}: {response.text[:200]!r}")
        return response

    def _rpc(self, method: str, params: dict) -> dict:
        self._id += 1
        response = self._post({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params})
        if method == "initialize":
            self._session = response.headers.get("mcp-session-id") or self._session
        body = _payload(response, self._id)
        if "error" in body:
            raise LociError(f"Loci {method} failed: {body['error']}")
        return body.get("result") or {}

    def _ensure(self) -> None:
        if self._initialised:
            return
        self._session = None
        self._rpc("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                 "clientInfo": {"name": "loci-litellm-cairn", "version": "1"}})
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self._initialised = True               # only after BOTH steps succeeded; a failed one is redone next call

    def call(self, tool: str, **arguments: Any) -> dict:
        self._ensure()
        try:
            result = self._rpc("tools/call", {"name": tool, "arguments": arguments})
        except _SessionLost:
            self._ensure()
            result = self._rpc("tools/call", {"name": tool, "arguments": arguments})
        text = "".join(part.get("text", "") for part in result.get("content", []) if isinstance(part, dict))
        if result.get("isError"):
            raise LociError(f"Loci {tool} failed: {text[:300]}")
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise LociError(f"Loci {tool} returned non-JSON text: {text[:200]!r}") from exc
        if not isinstance(data, dict):
            raise LociError(f"Loci {tool} returned a non-object: {text[:200]!r}")
        if data.get("error"):
            raise LociError(f"Loci {tool} failed: {data['error']}")
        return data

    def start(self, investigation_id: str, title: str, context: str = "") -> dict:
        return self.call("investigation_start", investigation_id=investigation_id, title=title, context=context)

    def store(self, **kwargs: Any) -> str:
        """investigation_store; returns the new finding id. Unknown arguments are refused, not dropped."""
        unknown = set(kwargs) - _STORE_FIELDS
        if unknown:
            raise LociError(f"investigation_store has no argument(s) {sorted(unknown)}")
        data = self.call("investigation_store", **{k: v for k, v in kwargs.items() if v is not None})
        if not data.get("stored") or not data.get("finding_id"):
            raise LociError(f"investigation_store did not confirm the write: {json.dumps(data)[:200]}")
        return str(data["finding_id"])

    def receipt_evidence(self, investigation_id: str, receipt_id: str) -> bool:
        """True when Loci's audit log recorded `receipt_id` and a tool_verified finding may cite it
        (audit_receipt_lookup). A Loci without that tool, or any failure, raises: a receipt is never assumed good."""
        data = self.call("audit_receipt_lookup", receipt_ids=json.dumps([receipt_id]), investigation_id=investigation_id)
        entry = (data.get("receipts") or {}).get(receipt_id)
        if not isinstance(entry, dict):
            raise LociError(f"audit_receipt_lookup gave no answer for {receipt_id}: {json.dumps(data)[:200]}")
        return entry.get("evidence") is True

    def find_by_key(self, investigation_id: str, key: str) -> Optional[str]:
        """The id of the finding whose metadata idempotency_key is `key`, else None (looks at the last 5000)."""
        data = self.call("investigation_load", investigation_id=investigation_id, last_n_findings=5000)
        for finding in data.get("recent_findings") or []:
            meta = finding.get("metadata") or {}
            if meta.get("idempotency_key") == key:
                return str(finding["id"])
            for block in ("cairn", "cairn_grade"):
                if isinstance(meta.get(block), dict) and meta[block].get("idempotency_key") == key:
                    return str(finding["id"])
        return None

    def resolve(self, **kwargs: Any) -> None:
        data = self.call("finding_resolve", **kwargs)
        if not data.get("resolved"):
            raise LociError(f"finding_resolve did not confirm: {json.dumps(data)[:200]}")
