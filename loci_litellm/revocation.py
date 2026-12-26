"""Revocation rules for the grounding hook: what a retracted or superseded record looks like.

Two layers:

1. A Qdrant ``must_not`` filter, from the flags in a point's payload.
2. A revocation list file (LOCI_GROUNDING_REVOCATION_FILE), written by Loci from its append-only logs. It does not
   depend on a payload being right.

The list is ``{"schema": 1, "built_ts": <iso>, "ids": {<finding id>: "r"|"s"}, "text_hashes": [...],
"counts": {...}, "skipped": [...]}``. :func:`norm` and :func:`text_hash` repeat Loci's ``mcp/revocation_list.py``;
both test suites pin the same golden vector.
"""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

SCHEMA = 1
STALE_AFTER_S = 48 * 3600
TEXT_HASH_CHARS = 200

DEFAULT_EXCLUDE_SOURCES = "reflection_loop_tick,litellm"
DEFAULT_EXCLUDE_SOURCES_MNEMOSYNE = "loci-mcp"

# Hits from these carry no finding id (the point id is the store's own), so only their text can be matched.
_IDLESS_COLLECTIONS = frozenset({"mnemosyne"})


def norm(s: str) -> str:
    """Lowercase, stripped, whitespace collapsed."""
    return " ".join(s.lower().split())


def text_hash(s: str) -> str:
    return hashlib.sha256(norm(s[:TEXT_HASH_CHARS]).encode("utf-8", "replace")).hexdigest()[:16]


def load_list(path: str, now: Optional[float] = None) -> tuple[dict, str]:
    """``(data, state)`` with state ``ok``, ``stale``, ``missing`` or ``unset`` (no path). Never raises for a bad
    file.

    ``data`` is ``{"ids": {id: "r"|"s"}, "text_hashes": set}``. A stale list keeps its entries: an old revocation
    is still a revocation. An unreadable or unrecognised file is ``missing`` with empty data.
    """
    empty: dict = {"ids": {}, "text_hashes": set()}
    if not path:
        return empty, "unset"
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw["schema"] != SCHEMA or not isinstance(raw["ids"], dict) or not isinstance(raw["text_hashes"], list):
            return empty, "missing"
        data = {"ids": raw["ids"], "text_hashes": set(raw["text_hashes"])}
    except (OSError, ValueError, KeyError, TypeError):
        return empty, "missing"
    try:
        built = datetime.fromisoformat(str(raw.get("built_ts", "")))
        if built.tzinfo is None:
            built = built.replace(tzinfo=timezone.utc)
        current = datetime.now(timezone.utc).timestamp() if now is None else now
        age = current - built.timestamp()
    except (ValueError, OverflowError, OSError):
        return data, "stale"  # age unknown: do not call it fresh
    return data, ("stale" if age > STALE_AFTER_S else "ok")


# ── Qdrant filter ────────────────────────────────────────────────────────────

def _excluded_sources(env_name: str, default: str) -> list[str]:
    """Read per call. ``"a, b"`` -> ``["a", "b"]``; a set-but-empty value excludes no source."""
    return [s.strip() for s in os.environ.get(env_name, default).split(",") if s.strip()]


def collection_filter(collection: str, base: Optional[dict] = None) -> Optional[dict]:
    """``base`` (the tenant or investigation filter, or None) plus this collection's ``must_not`` clauses.

    ``loci_memory`` drops retracted, superseded and excluded-source points; ``wontfix`` and ``intentional``
    findings stay. ``mnemosyne`` points carry no revocation flags, only a source. Other collections keep ``base``.
    """
    clauses: list[dict] = []
    sources: list[str] = []
    if collection == "loci_memory":
        clauses = [
            {"key": "retracted", "match": {"value": True}},
            {"key": "resolution", "match": {"value": "superseded"}},
        ]
        sources = _excluded_sources("LOCI_GROUNDING_EXCLUDE_SOURCES", DEFAULT_EXCLUDE_SOURCES)
    elif collection == "mnemosyne":
        sources = _excluded_sources("LOCI_GROUNDING_EXCLUDE_SOURCES_MNEMOSYNE", DEFAULT_EXCLUDE_SOURCES_MNEMOSYNE)
    if sources:
        clauses.append({"key": "source", "match": {"any": sources}})
    if not clauses:
        return base
    return {**(base or {}), "must_not": clauses}


# ── List check ───────────────────────────────────────────────────────────────

def drop_revoked(hits: list[dict], data: dict) -> tuple[list[dict], dict[str, int]]:
    """``(kept, dropped counts)`` against a loaded list.

    A hit is dropped when its point id or payload ``id``/``finding_id`` is listed. A hit with no finding id is
    also dropped when its text hash is listed. Text hashes are never applied to a hit that has an id: a live
    finding may repeat a retracted one's words.
    """
    ids, hashes = data["ids"], data["text_hashes"]
    kept: list[dict] = []
    dropped = {"retracted": 0, "superseded": 0, "text_match": 0}
    for hit in hits:
        payload = hit.get("payload") or {}
        finding_ids = [str(v) for v in (payload.get("id"), payload.get("finding_id")) if v]
        point_id = str(hit.get("point_id") or "")
        listed = next((i for i in [*finding_ids, point_id] if i and i in ids), None)
        if listed is not None:
            dropped["superseded" if ids[listed] == "s" else "retracted"] += 1
            continue
        if not finding_ids and (hit.get("collection") in _IDLESS_COLLECTIONS or not point_id):
            if text_hash(str(hit.get("content") or "").strip()) in hashes:
                dropped["text_match"] += 1
                continue
        kept.append(hit)
    return kept, dropped
