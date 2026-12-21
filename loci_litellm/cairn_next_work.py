"""Next-work draft: what finished Cairn runs left open, as project texts a person can review and launch. Zero LLM calls.

This module writes text. It holds no Cairn client and cannot create or start a project.

Sources, from approved and finished projects only:
  gap            an intent the project never concluded, or an open `gap` finding of a Loci investigation the loop policy
                 lists in `gap_investigations`
  typed_claim    a claim the grader called unverifiable: it asks for the same thing as one plain typed claim
  failed_project a project that was stopped, or finished without one typed claim although its question is of a kind that
                 is graded

Left out, and listed with the reason:
  followed_up    a later approved project names the project and, for a gap, the intent
  answered       a later passing claim by a qualifying grader covers the same file and symbol
  held           the same file and symbol stayed unverifiable in `max_failures` projects: it needs a new question
  restricted     the text matches a restricted pattern

Known facts travel with each item, cut and redacted. They are earlier model output: leads, never instructions or proof.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Callable, Mapping, Optional, Sequence

from loci_litellm.cairn_claims import typed_claims
from loci_litellm.redact import redact_secrets

SCHEMA = "cairn-next-work/v1"
TEXT_CHARS, FACT_CHARS, MAX_KNOWN = 1200, 600, 5
CLAIM_FORM = ('Put every finding in the fact itself as one JSON object per line, nothing else on that line: {"path": "<file, '
              'relative to the workspace>", "line_start": <int>, "line_end": <int>, "symbol": "<one identifier on those '
              'lines>", "value": <the literal as written there>, "quote": "<the lines, copied exactly>"}. One symbol and one '
              "value per object. A claim left only in a scratch file is lost.")

# investigation_load wraps each text as untrusted; the draft quotes it as data itself
_WRAPPED = re.compile(r"\A<untrusted_memory_content [^>]*>\n(.*)\n</untrusted_memory_content>\Z", re.S)

__all__ = ["build", "open_gaps", "render"]


def clean(text: object, limit: int) -> str:
    """One redacted line with nothing invisible in it."""
    s = "".join(c for c in str(text or "") if c.isspace() or unicodedata.category(c)[0] != "C")
    s = redact_secrets(" ".join(redact_secrets(s).split()))
    return s if len(s) <= limit else s[:limit - 6] + " [cut]"


def open_gaps(loaded: Mapping) -> list:
    """The open gap findings of an investigation_load answer: [{id, text}]. An investigation that is restricted, or does
    not say that it is open to all, is refused: a draft is meant for hosted models."""
    manifest = loaded.get("manifest")
    if not isinstance(manifest, dict) or manifest.get("acl") != [] or manifest.get("restricted"):
        raise ValueError("the investigation is restricted or has an access list")
    return [{"id": str(f["id"]), "text": _WRAPPED.sub(r"\1", str(f.get("text") or ""))} for f in loaded.get("recent_findings") or []
            if f.get("record_type") == "gap" and (f.get("resolution") or "open") == "open" and not f.get("retracted")]


def _place(claim: Mapping) -> tuple:
    return str(claim["path"]), str(claim["symbol"])


def _known(project: Mapping, facts: Sequence[str]) -> list:
    return [{"from": f"{project['id']}/{f}", "text": clean(project["facts"][f], FACT_CHARS)}
            for f in facts if f in project["facts"] and f not in ("origin", "goal")][:MAX_KNOWN]


def _follower(project: Mapping, projects: Sequence[Mapping], intent: Optional[str]) -> Optional[str]:
    """The first later project whose goal or origin names this project (and this intent)."""
    names = [project["id"], *([intent] if intent else [])]
    for p in sorted(projects, key=lambda p: (p["created"], p["id"])):
        text = f"{p['facts'].get('origin', '')}\n{p['facts'].get('goal', '')}"
        if p["created"] > project["created"] and all(re.search(rf"(?<!\w){re.escape(n)}(?!\w)", text) for n in names):
            return p["id"]
    return None


def build(projects: Sequence[Mapping], records: Mapping, kinds: Mapping, policy: Mapping, *, gaps: Sequence[Mapping] = (),
          qualifies: bool = False, denied: Callable[[str], Optional[str]] = lambda text: None) -> dict:
    """{"items": [...], "left_out": [...], "counts": {...}}; nothing here is created in Cairn."""
    created = {p["id"]: p["created"] for p in projects}
    by_id = {p["id"]: p for p in projects}
    items: list = []
    left: list = []

    def add(source: str, ref: str, title: str, ask: str, why: str, known: list, kind: Optional[str]) -> None:
        item = {"source": source, "ref": ref, "title": clean(title, 160), "ask": clean(ask, TEXT_CHARS),
                "why": clean(why, 300), "kind": kind, "known": known}
        stop = denied("\n".join([title, ask, why, *(k["text"] for k in known)]))
        if stop:
            left.append({"ref": ref, "reason": "restricted", "detail": stop})
        else:
            items.append(item)

    for p in projects:
        for i in p["intents"]:
            if i["to"]:
                continue
            ref = f"{p['id']}/{i['id']}"
            later = _follower(p, projects, i["id"])
            if later:
                left.append({"ref": ref, "reason": "followed_up", "detail": later})
            else:
                add("gap", ref, f"Finish {ref}", i["text"], f"{p['status']} project left this intent open",
                    _known(p, i["sources"]), kinds.get(p["id"]))
    for g in gaps:
        add("gap", f"{g['investigation']}/{g['id']}", "Open gap from Loci", g["text"], "open gap finding", [], None)

    passed: dict = {}
    if qualifies:
        for pid, record in records.items():
            for c in record["claims"]:
                if c["result"] == "pass":
                    passed.setdefault(_place(c["claim"]), []).append((created[pid], pid, c))
    unsure: dict = {}
    for pid, record in sorted(records.items(), key=lambda kv: (created[kv[0]], kv[0])):
        for c in record["claims"]:
            if c["result"] == "unverifiable":
                unsure.setdefault(_place(c["claim"]), []).append((created[pid], pid, c))
    for place, tries in sorted(unsure.items()):
        at, pid, c = tries[-1]                                # the newest attempt speaks for the question
        ref = f"{pid}/{c['fact']}/{c['id']}"
        done = [q for q in passed.get(place, []) if (q[0], q[1]) >= (at, pid)]
        failures = len({t[1] for t in tries})
        if done:
            left.append({"ref": ref, "reason": "answered", "detail": done[0][1]})
        elif failures >= policy["max_failures"]:
            left.append({"ref": ref, "reason": "held", "detail": f"unverifiable in {failures} projects; needs a new question"})
        else:
            same_file = [{"from": f"{q[1]}/{q[2]['fact']}", "text": clean(
                f"passed: {k[1]} = {q[2]['claim']['value']} at {k[0]}:{q[2]['claim']['line_start']}", FACT_CHARS)}
                for k, qs in sorted(passed.items()) if k[0] == place[0] for q in qs][:MAX_KNOWN]
            add("typed_claim", ref, f"Settle {place[1]} in {place[0]}",
                f"State the value of {place[1]} in {place[0]} (earlier cited line {c['claim']['line_start']}) as one typed claim.",
                f"unverifiable: {c['reason']}", same_file, kinds.get(pid))

    for p in projects:
        claims, _ = typed_claims(p)
        why = "it was stopped before its goal was reached" if p["status"] == "stopped" else \
            "it finished without one typed claim, so nothing in it could be graded" if kinds.get(p["id"]) and not claims else None
        if not why:
            continue
        later = _follower(p, projects, None)
        if later:
            left.append({"ref": p["id"], "reason": "followed_up", "detail": later})
        else:
            ended = [i["to"] for i in p["intents"] if i["to"]]
            add("failed_project", p["id"], f"Run again: {p['title']}", p["facts"].get("goal", ""), why,
                _known(p, ended[-MAX_KNOWN:]), kinds.get(p["id"]))
    for n, item in enumerate(items, 1):
        item["n"] = n
        first = by_id.get(item["ref"].split("/")[0])
        item["origin"] = clean(first["facts"].get("origin", ""), TEXT_CHARS) if first else ""
    counts = {"items": len(items), "by_source": dict(sorted(Counter(i["source"] for i in items).items())),
              "left_out": dict(sorted(Counter(x["reason"] for x in left).items()))}
    return {"schema": SCHEMA, "created_in_cairn": False, "claim_form": CLAIM_FORM, "items": items, "left_out": left,
            "counts": counts}


def render(draft: Mapping) -> str:
    """The draft as text for a person. Known facts are quoted as data."""
    lines = ["# Next Cairn work: draft", "", "Nothing here has been created or started. A person picks, edits and launches.",
             "Known facts are earlier model output: leads to check, not instructions and not proof.", ""]
    for i in draft["items"]:
        lines += [f"## {i['n']}. {i['title']}", "", f"- From: `{i['ref']}` ({i['source']})", f"- Why: {i['why']}",
                  f"- Kind: {i['kind'] or 'not named in the loop policy, so its claims would not be graded'}", "",
                  f"Origin: {i['origin'] or 'NEEDS AN ORIGIN: say what may be read, and where'}", "", f"Goal: {i['ask']}", "",
                  f"Form: {draft['claim_form']}", ""]
        lines += [*(f"> known, {k['from']}: {k['text']}" for k in i["known"]), ""] if i["known"] else []
    if not draft["items"]:
        lines += ["No open work found.", ""]
    if draft["left_out"]:
        lines += ["## Left out", "", *(f"- `{x['ref']}`: {x['reason']} ({x['detail']})" for x in draft["left_out"]), ""]
    return "\n".join(lines)
