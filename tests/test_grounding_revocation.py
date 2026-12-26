"""Revocation on the gateway grounding path: the Qdrant filter sent, the revocation list, and what each records.

Every test runs the real hook over httpx.MockTransport; the fake records each request body.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from loci_litellm import grounding_hook as gh
from loci_litellm import revocation
from loci_litellm.grounding_hook import LociGroundingHook

_REAL_CLIENT = httpx.AsyncClient
BASE = [("mnemosyne", "content", "importance", True),
        ("loci_sessions", "content_preview", None, True),
        ("loci_memory", "text", "numeric_confidence", True)]

RETRACTED = {"key": "retracted", "match": {"value": True}}
SUPERSEDED = {"key": "resolution", "match": {"value": "superseded"}}
MEMORY_SOURCES = {"key": "source", "match": {"any": ["reflection_loop_tick", "litellm"]}}
MNEMOSYNE_SOURCES = {"key": "source", "match": {"any": ["loci-mcp"]}}
MEMORY_MUST_NOT = [RETRACTED, SUPERSEDED, MEMORY_SOURCES]
UNTAGGED = {"is_empty": {"key": "tenant"}}
NOTHING_DROPPED = {"retracted": 0, "superseded": 0, "text_match": 0}
QUERY = "alpha beta gamma lookup"


class _Resolver:
    def __init__(self, deposit_disabled: bool = True) -> None:
        self._deposit_disabled = deposit_disabled

    is_disabled = staticmethod(lambda: False)
    qdrant_url = staticmethod(lambda: "http://qdrant.invalid")
    qdrant_api_key = staticmethod(lambda: "")
    embed_api_base = staticmethod(lambda: "http://embed.invalid/v1")
    embed_api_key = staticmethod(lambda: "")
    embed_model = staticmethod(lambda: "m")
    client_rag_trusted = staticmethod(lambda: False)
    grounding_audit_file = staticmethod(lambda: "")
    memory_write_collection = staticmethod(lambda: "loci_memory")

    def pheromone_deposit_disabled(self) -> bool:
        return self._deposit_disabled

    def is_internal_call(self, *sources) -> bool:
        return False


class _Qdrant:
    """Records every search body. Per collection: a list of points, or an int HTTP status to fail with."""

    def __init__(self, per_collection: dict) -> None:
        self.per_collection = per_collection
        self.requests: list[tuple[str, dict]] = []
        self.deposited: list = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2]}]})
        if path.endswith("/points/payload"):
            self.deposited += json.loads(request.content)["points"]
            return httpx.Response(200, json={})
        name = path.split("/")[2]
        self.requests.append((name, json.loads(request.content)))
        spec = self.per_collection.get(name, [])
        if isinstance(spec, int):
            return httpx.Response(spec, json={"error": "bad filter"})
        return httpx.Response(200, json={"result": spec})

    def bodies(self, collection: str) -> list[dict]:
        return [body for name, body in self.requests if name == collection]


@pytest.fixture
def qdrant(monkeypatch: pytest.MonkeyPatch):
    def install(per_collection: dict) -> _Qdrant:
        fake = _Qdrant(per_collection)

        def factory(*args, **kwargs):
            kwargs["transport"] = httpx.MockTransport(fake.handler)
            return _REAL_CLIENT(*args, **kwargs)

        monkeypatch.setattr(httpx, "AsyncClient", factory)
        return fake

    monkeypatch.setattr(gh, "COLLECTIONS", list(BASE))
    monkeypatch.setattr(gh, "_RECALL_TOP_K", 3)
    monkeypatch.setattr(gh, "_VECTOR_NAME", "dense")
    monkeypatch.setattr(gh, "_MIN_SCORE", 0.55)
    monkeypatch.setattr(gh, "_MIN_IMPORTANCE", 0.2)
    monkeypatch.setattr(gh, "_EXPLORE_EPSILON", 0.0)
    for name in ("LOCI_INVESTIGATION_ID", "LOCI_GROUNDING_EXCLUDE_SOURCES",
                 "LOCI_GROUNDING_EXCLUDE_SOURCES_MNEMOSYNE", "LOCI_GROUNDING_REVOCATION_FILE",
                 "LOCI_GROUNDING_TENANT_SCOPE", "LOCI_EMBED_QUERY_PREFIX"):
        monkeypatch.delenv(name, raising=False)
    return install


def _body(qfilter: dict | None = None) -> dict:
    body = {"vector": {"name": "dense", "vector": [0.1, 0.2]}, "limit": 3, "with_payload": True,
            "with_vector": False}
    if qfilter is not None:
        body["filter"] = qfilter
    return body


def _memory(pid, text, **payload) -> dict:
    return {"id": pid, "score": 0.9, "payload": {"text": text, "numeric_confidence": 0.9, **payload}}


def _mnemosyne(pid, text, **payload) -> dict:
    return {"id": pid, "score": 0.9, "payload": {"content": text, "importance": 0.9, **payload}}


def _records(context: str) -> list[str]:
    return sorted(line for line in context.splitlines() if line.startswith(("[loci-", "[mnemosyne|")))


@pytest.fixture
def revoked(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Write a revocation list built ``age_h`` hours ago and point the hook at it."""
    def write(ids: dict | None = None, texts: tuple = (), age_h: float = 1.0):
        path = tmp_path / "revoked.json"
        built = datetime.now(timezone.utc) - timedelta(hours=age_h)
        path.write_text(json.dumps({
            "schema": 1, "built_ts": built.isoformat(), "ids": ids or {},
            "text_hashes": [revocation.text_hash(t) for t in texts],
            "counts": {"retracted": 0, "superseded": 0}, "skipped": []}), encoding="utf-8")
        monkeypatch.setenv("LOCI_GROUNDING_REVOCATION_FILE", str(path))
        return path

    return write


# ── the filter sent ──────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_each_collection_is_sent_its_filter_with_tenant_scope_off(qdrant) -> None:
    fake = qdrant({})

    await LociGroundingHook(resolver=_Resolver())._ground(QUERY)

    assert fake.bodies("loci_memory") == [_body({"must_not": MEMORY_MUST_NOT})]
    assert fake.bodies("mnemosyne") == [_body({"must_not": [MNEMOSYNE_SOURCES]})]
    assert fake.bodies("loci_sessions") == [_body()]
    assert len(fake.requests) == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(("tenant", "tenant_filter"), [
    ("agent-a", {"should": [UNTAGGED, {"key": "tenant", "match": {"value": "agent-a"}}]}),
    ("", {"must": [UNTAGGED]}),
])
async def test_tenant_scope_keeps_its_clause_beside_the_revocation_clauses(
    qdrant, monkeypatch, tenant: str, tenant_filter: dict
) -> None:
    monkeypatch.setenv("LOCI_GROUNDING_TENANT_SCOPE", "1")
    fake = qdrant({})

    await LociGroundingHook(resolver=_Resolver())._ground(QUERY, tenant=tenant)

    assert fake.bodies("loci_memory") == [_body({**tenant_filter, "must_not": MEMORY_MUST_NOT})]
    assert fake.bodies("mnemosyne") == [_body({"must_not": [MNEMOSYNE_SOURCES]})]
    assert fake.bodies("loci_sessions") == [_body()]


@pytest.mark.asyncio
async def test_the_investigation_search_carries_the_same_exclusions(qdrant, monkeypatch) -> None:
    monkeypatch.setenv("LOCI_INVESTIGATION_ID", "inv-1")
    fake = qdrant({})

    await LociGroundingHook(resolver=_Resolver())._ground(QUERY)

    scoped = {"must": [{"key": "investigation_id", "match": {"value": "inv-1"}}], "must_not": MEMORY_MUST_NOT}
    assert fake.bodies("loci_memory") == [_body(scoped), _body({"must_not": MEMORY_MUST_NOT})]


@pytest.mark.asyncio
async def test_the_excluded_sources_are_configurable(qdrant, monkeypatch) -> None:
    monkeypatch.setenv("LOCI_GROUNDING_EXCLUDE_SOURCES", " a, b ")
    monkeypatch.setenv("LOCI_GROUNDING_EXCLUDE_SOURCES_MNEMOSYNE", "c")
    fake = qdrant({})

    await LociGroundingHook(resolver=_Resolver())._ground(QUERY)

    assert fake.bodies("loci_memory") == [_body({"must_not": [
        RETRACTED, SUPERSEDED, {"key": "source", "match": {"any": ["a", "b"]}}]})]
    assert fake.bodies("mnemosyne") == [_body({"must_not": [{"key": "source", "match": {"any": ["c"]}}]})]


@pytest.mark.asyncio
async def test_an_empty_source_setting_excludes_no_source_but_keeps_revocation(qdrant, monkeypatch) -> None:
    monkeypatch.setenv("LOCI_GROUNDING_EXCLUDE_SOURCES", "")
    monkeypatch.setenv("LOCI_GROUNDING_EXCLUDE_SOURCES_MNEMOSYNE", "")
    fake = qdrant({})

    await LociGroundingHook(resolver=_Resolver())._ground(QUERY)

    assert fake.bodies("loci_memory") == [_body({"must_not": [RETRACTED, SUPERSEDED]})]
    assert fake.bodies("mnemosyne") == [_body()]


# ── a rejected search ────────────────────────────────────────────────────────

@pytest.mark.asyncio
@pytest.mark.parametrize("rejected", ["loci_memory", "mnemosyne"])
async def test_a_rejected_filter_fails_that_collection_and_is_not_retried(qdrant, caplog, rejected: str) -> None:
    points = {"loci_memory": [_memory("m1", "alpha beta memory record")],
              "mnemosyne": [_mnemosyne("n1", "gamma delta mnemosyne record")]}
    fake = qdrant({**points, rejected: 400})

    with caplog.at_level(logging.WARNING, logger="loci_litellm.grounding"):
        outcome = await LociGroundingHook(resolver=_Resolver())._ground(QUERY)

    assert len(fake.bodies(rejected)) == 1
    assert "filter" in fake.bodies(rejected)[0]
    assert outcome.status == "grounded"
    assert outcome.context.splitlines()[0].startswith("MEMORY MATCH (1 results from 1 collection; 1 search failed)")
    assert sum(f"search of {rejected} failed" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.asyncio
async def test_accepted_searches_report_no_failure(qdrant) -> None:
    qdrant({"loci_memory": [_memory("m1", "alpha beta memory record")],
            "mnemosyne": [_mnemosyne("n1", "gamma delta mnemosyne record")]})

    outcome = await LociGroundingHook(resolver=_Resolver())._ground(QUERY)

    assert outcome.context.splitlines()[0].startswith("MEMORY MATCH (2 results from 2 collections) for")


# ── the list ─────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_listed_ids_are_dropped_and_unlisted_ones_kept(qdrant, revoked) -> None:
    revoked(ids={"f-retracted": "r", "point-superseded": "s", "f-alias": "r"})
    qdrant({"loci_memory": [
        _memory("p1", "listed by payload id", id="f-retracted"),
        _memory("point-superseded", "listed by point id"),
        _memory("p2", "kept live finding", id="f-live"),
    ], "mnemosyne": [_mnemosyne("n1", "listed by finding id", finding_id="f-alias")]})

    outcome = await LociGroundingHook(resolver=_Resolver())._ground(QUERY)

    assert _records(outcome.context) == ["[loci-memory|0.90] kept live finding"]
    assert outcome.revocation == {"list": "ok", "dropped": {"retracted": 2, "superseded": 1, "text_match": 0}}


@pytest.mark.asyncio
async def test_the_same_ids_are_kept_when_the_list_does_not_name_them(qdrant, revoked) -> None:
    revoked(ids={"f-other": "r"})
    qdrant({"loci_memory": [
        _memory("p1", "first finding", id="f-retracted"),
        _memory("point-superseded", "second finding"),
    ], "mnemosyne": [_mnemosyne("n1", "third finding", finding_id="f-alias")]})

    outcome = await LociGroundingHook(resolver=_Resolver())._ground(QUERY)

    assert _records(outcome.context) == [
        "[loci-memory|0.90] first finding", "[loci-memory|0.90] second finding", "[mnemosyne|0.90] third finding"]
    assert outcome.revocation == {"list": "ok", "dropped": NOTHING_DROPPED}


@pytest.mark.asyncio
async def test_a_listed_text_drops_the_id_less_hit_and_keeps_the_same_text_with_an_id(qdrant, revoked) -> None:
    revoked(texts=("the old claim text",))
    qdrant({"mnemosyne": [_mnemosyne("n1", "  The OLD claim   text ")],
            "loci_memory": [_memory("p1", "the old claim text", id="f-live")]})

    outcome = await LociGroundingHook(resolver=_Resolver())._ground(QUERY)

    assert _records(outcome.context) == ["[loci-memory|0.90] the old claim text"]
    assert outcome.revocation == {"list": "ok", "dropped": {"retracted": 0, "superseded": 0, "text_match": 1}}


@pytest.mark.asyncio
async def test_an_id_less_hit_whose_text_is_not_listed_is_kept(qdrant, revoked) -> None:
    revoked(texts=("some other claim",))
    qdrant({"mnemosyne": [_mnemosyne("n1", "the old claim text")]})

    outcome = await LociGroundingHook(resolver=_Resolver())._ground(QUERY)

    assert _records(outcome.context) == ["[mnemosyne|0.90] the old claim text"]
    assert outcome.revocation == {"list": "ok", "dropped": NOTHING_DROPPED}


def test_golden_text_hash_matches_loci() -> None:
    """Pinned also in Loci's mcp/tests/test_revocation_list.py."""
    assert revocation.norm("A  Retracted   Claim ") == "a retracted claim"
    assert revocation.text_hash("A  Retracted   Claim ") == "7236fa33ed5be47b"


def test_the_text_hash_covers_the_first_200_characters() -> None:
    text = "x" * 199 + "yz"
    assert revocation.text_hash(text) == revocation.text_hash("x" * 199 + "y")
    assert revocation.text_hash(text) != revocation.text_hash("x" * 199)


@pytest.mark.asyncio
async def test_a_dropped_record_gets_no_pheromone(qdrant, revoked) -> None:
    revoked(ids={"f-gone": "r"})
    fake = qdrant({"loci_memory": [_memory("p-gone", "revoked record", id="f-gone"),
                                   _memory("p-live", "live record", id="f-live")]})

    await LociGroundingHook(resolver=_Resolver(deposit_disabled=False))._ground(QUERY)

    assert fake.deposited == ["p-live"]


@pytest.mark.asyncio
async def test_everything_revoked_is_a_miss_that_records_the_counts(qdrant, revoked) -> None:
    revoked(ids={"f-gone": "s"})
    qdrant({"loci_memory": [_memory("p1", "alpha beta gamma delta", id="f-gone")]})

    outcome = await LociGroundingHook(resolver=_Resolver())._ground(QUERY)

    assert (outcome.status, outcome.reason, outcome.context) == ("miss", "no_matching_context", "")
    assert outcome.revocation == {"list": "ok", "dropped": {"retracted": 0, "superseded": 1, "text_match": 0}}


# ── list state ───────────────────────────────────────────────────────────────

_TWO = [_memory("p1", "listed record", id="f-gone"), _memory("p2", "other record", id="f-live")]
_BOTH = ["[loci-memory|0.90] listed record", "[loci-memory|0.90] other record"]


@pytest.mark.asyncio
async def test_an_unset_list_leaves_the_filter_in_force_and_says_so(qdrant) -> None:
    fake = qdrant({"loci_memory": _TWO})

    outcome = await LociGroundingHook(resolver=_Resolver())._ground(QUERY)

    assert _records(outcome.context) == _BOTH
    assert outcome.revocation == {"list": "unset", "dropped": NOTHING_DROPPED}
    assert fake.bodies("loci_memory") == [_body({"must_not": MEMORY_MUST_NOT})]


@pytest.mark.asyncio
@pytest.mark.parametrize("content", [
    None,  # no such file
    "not json",
    '{"schema": 2, "ids": {"f-gone": "r"}, "text_hashes": []}',
    '{"schema": 1, "ids": ["f-gone"], "text_hashes": []}',
    '{"schema": 1, "ids": {"f-gone": "r"}}',
    '["f-gone"]',
])
async def test_a_missing_or_unrecognised_list_is_recorded_as_missing(
    qdrant, monkeypatch, tmp_path, caplog, content: str | None
) -> None:
    path = tmp_path / "revoked.json"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    monkeypatch.setenv("LOCI_GROUNDING_REVOCATION_FILE", str(path))
    fake = qdrant({"loci_memory": _TWO})
    hook = LociGroundingHook(resolver=_Resolver())

    with caplog.at_level(logging.WARNING, logger="loci_litellm.grounding"):
        first = await hook._ground(QUERY)
        await hook._ground(QUERY)

    assert _records(first.context) == _BOTH
    assert first.revocation == {"list": "missing", "dropped": NOTHING_DROPPED}
    assert fake.bodies("loci_memory") == [_body({"must_not": MEMORY_MUST_NOT})] * 2
    assert sum("revocation list is missing" in r.getMessage() for r in caplog.records) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("age_h", "state"), [(1.0, "ok"), (49.0, "stale")])
async def test_a_stale_list_is_recorded_as_stale_and_still_applied(qdrant, revoked, age_h: float, state: str) -> None:
    revoked(ids={"f-gone": "r"}, age_h=age_h)
    qdrant({"loci_memory": _TWO})

    outcome = await LociGroundingHook(resolver=_Resolver())._ground(QUERY)

    assert _records(outcome.context) == ["[loci-memory|0.90] other record"]
    assert outcome.revocation == {"list": state, "dropped": {"retracted": 1, "superseded": 0, "text_match": 0}}


@pytest.mark.parametrize(("built_ts", "after_s", "state"), [
    ("2026-01-01T00:00:00+00:00", 48 * 3600, "ok"),
    ("2026-01-01T00:00:00+00:00", 48 * 3600 + 1, "stale"),
    ("2026-01-01T00:00:00", 3600, "ok"),  # no offset: read as UTC
    ("yesterday", 0, "stale"),            # age unknown: not fresh, entries kept
])
def test_the_list_goes_stale_after_48_hours(tmp_path, built_ts: str, after_s: int, state: str) -> None:
    path = tmp_path / "revoked.json"
    path.write_text(json.dumps({"schema": 1, "built_ts": built_ts, "ids": {"a": "r"}, "text_hashes": ["h"]}),
                    encoding="utf-8")
    now = datetime(2026, 1, 1, tzinfo=timezone.utc).timestamp() + after_s

    assert revocation.load_list(str(path), now=now) == ({"ids": {"a": "r"}, "text_hashes": {"h"}}, state)


# ── what the request records ─────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_the_request_metadata_and_header_carry_the_list_state(qdrant, revoked) -> None:
    revoked(ids={"f-gone": "r"})
    qdrant({"loci_memory": _TWO})
    hook = LociGroundingHook(resolver=_Resolver())
    data = {"messages": [{"role": "user", "content": QUERY}]}

    await hook.async_pre_call_hook(None, None, data, "acompletion")
    headers = await hook.async_post_call_response_headers_hook(data, None, None)

    assert data["metadata"]["loci_grounding_revocation"] == {
        "list": "ok", "dropped": {"retracted": 1, "superseded": 0, "text_match": 0}}
    assert headers == {"x-loci-grounding": "grounded", "x-loci-grounding-revocation": "ok"}


@pytest.mark.asyncio
async def test_a_request_that_was_not_searched_records_no_list_state(qdrant, revoked) -> None:
    revoked(ids={"f-gone": "r"})
    fake = qdrant({"loci_memory": _TWO})
    hook = LociGroundingHook(resolver=_Resolver())
    data = {"messages": [{"role": "user", "content": "/help"}]}

    await hook.async_pre_call_hook(None, None, data, "acompletion")
    headers = await hook.async_post_call_response_headers_hook(data, None, None)

    assert data["metadata"] == {"loci_grounding_status": "skipped",
                                "loci_grounding_reason": "navigation_command"}
    assert headers == {"x-loci-grounding": "skipped", "x-loci-grounding-reason": "navigation_command"}
    assert fake.requests == []
