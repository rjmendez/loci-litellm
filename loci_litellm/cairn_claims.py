"""Typed claims in Cairn facts: the only thing a grader reads. Prose around them is never parsed."""
from __future__ import annotations

import hashlib
import json

RESULTS = ("pass", "fail", "unverifiable")
TYPED = ("path", "line_start", "line_end", "symbol", "value")

__all__ = ["RESULTS", "TYPED", "claim_id", "claims_in", "typed_claims"]


def claim_id(claim: dict) -> str:
    """The same place, symbol and value is the same claim, whatever else the object says."""
    return hashlib.sha256(json.dumps([claim[k] for k in TYPED], sort_keys=True).encode("utf-8")).hexdigest()[:16]


def claims_in(text: str) -> list:
    """Every line that is a JSON object holding all of TYPED."""
    out = []
    for line in text.splitlines():
        line = line.strip().strip("`").strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if isinstance(item, dict) and all(k in item for k in TYPED):
                out.append(item)
    return out


def typed_claims(project: dict) -> tuple:
    """([{fact, id, claim}], repeats): each claim once, credited to the fact concluded first, and how many further
    statements repeat one of them."""
    rank: dict = {}
    for i in sorted(project["intents"], key=lambda i: (i["concluded"] or "~", i["id"])):
        if i["to"]:
            rank.setdefault(i["to"], len(rank))
    seen, out, repeats = set(), [], 0
    facts = (f for f in project["facts"] if f not in ("origin", "goal"))
    for fact in sorted(facts, key=lambda f: (rank.get(f, len(rank)), f)):
        for claim in claims_in(project["facts"][fact]):
            cid = claim_id(claim)
            if cid in seen:
                repeats += 1
                continue
            seen.add(cid)
            out.append({"fact": fact, "id": cid, "claim": claim})
    return out, repeats
