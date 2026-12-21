"""Scorecard: do Cairn runs get better? Counts from Cairn's database, the grade records and the cost ledger. Zero LLM.

Every measure is (part, of) per project, lower is better, and a group is always pooled (sum / sum), never averaged:

  claims_fail           failed claims / typed claims graded
  claims_unverifiable   unverifiable claims / typed claims graded
  claims_scratch_only   typed claims found only in worker scratch files / typed claims in facts or scratch files.
                        Needs <workdir>/scratch/<project>.jsonl; without it the measure is null, not 0
  claims_repeated       statements of a claim an earlier fact already made / statements
  intents_repeated      intents that repeat work / intents (rule below)
  intents_open          intents a finished project never concluded / intents
  calls_failed          failed model calls / model calls
  usd_per_pass          US dollars / passing claims

pass / fail / unverifiable are also given as shares, with the grader's name and whether it qualifies.

Cost. The project's key alias in the loop policy (`cost_key_aliases`) selects its rows in the LiteLLM cost ledger.
Without one, the session map does (one Claude Code session per task). A cost is `complete` only through a key alias, or
when every concluded worker intent has a session with rows; otherwise it is a floor, and no cost per passing claim is
given. The ledger rotates, so a cost once seen is remembered in <out>/scorecard_costs.json and never goes down.

Repeated work. An intent repeats an earlier one when it builds on a fact that one also built on or produced, that one had
concluded with a fact before this was created, and either every file this intent names was named there, or this intent
says so (re-read, re-verify ...). A retry of an intent that produced nothing is not a repeat.

Comparison. Configurations (loop policy `configurations`, else the set of worker names) are compared only within one kind
of question the loop policy names, oldest against newest neighbour, with the same qualifying grader. Under `min_projects`
projects or `min_samples` samples on either side the verdict is `not_enough_data`. Otherwise a permutation test over whole
projects, Holm-corrected across the measures, must reach `alpha`; the rest is `no_difference_shown`.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import random
import re
from typing import Any, Mapping, Optional, Sequence

from loci_litellm.cairn_claims import RESULTS, claim_id, claims_in, typed_claims

SCHEMA = "cairn-scorecard/v1"
MEASURES = ("claims_fail", "claims_unverifiable", "claims_scratch_only", "claims_repeated", "intents_repeated",
            "intents_open", "calls_failed", "usd_per_pass")
GRADED = ("claims_fail", "claims_unverifiable", "usd_per_pass")
MAX_SPLITS = 20000
_HYPHENS = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2212"})
REDO = re.compile(r"(?i)\bre-?(?:read|verif|quot|record|run|check|dispatch|audit|execut|captur|confirm|test|"
                  r"observ|establish|extract|collect)\w*")
SOURCE_FILE = re.compile(r"(?i)([\w-][\w.-]*\.(?:cpp|cc|c|h|py|sv|vhd|v|md|qsf|sdc|sh|ps1|toml|jsonl|json|ya?ml|"
                         r"dtsi?|tcl|go|js|ts|txt|log|binds))(?![\w-])")

__all__ = ["MEASURES", "build", "compare", "permutation_p", "repeats"]


def _files(text: str) -> set:
    return {f.lower() for f in SOURCE_FILE.findall(text)}


def repeats(intents: Sequence[Mapping]) -> list:
    """Ids of the intents that repeat an earlier one; the rule is in the module docstring. The closing intent (to the
    goal) and a person's feedback are neither."""
    out = []
    work = [i for i in intents if i["to"] != "goal" and i["creator"] != "Human"]
    for i in work:
        text, base = i["text"].translate(_HYPHENS), set(i["sources"]) - {"origin", "goal"}
        files, redo = _files(text), bool(REDO.search(text))
        for e in work:
            built_on = base & ((set(e["sources"]) - {"origin", "goal"}) | {e["to"]})
            if e["to"] and e["concluded"] and e["concluded"] <= i["created"] and built_on \
                    and (redo or (files and files <= _files(e["text"].translate(_HYPHENS)))):
                out.append(i["id"])
                break
    return out


# --- cost ---------------------------------------------------------------------------------------

def _ledger_rows(paths: Sequence[str]) -> list:
    rows = []
    for path in paths:
        try:
            handle = open(path, encoding="utf-8", errors="replace")
        except FileNotFoundError:
            continue
        with handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if isinstance(row, dict):
                    rows.append(row)
    return rows


def _sessions(path: str) -> dict:
    """{ledger session id: intent id or 'reason'} from a session map (the ledger keeps 12 hex of the plain sha256)."""
    out = {}
    try:
        with open(path, encoding="utf-8-sig", errors="replace") as handle:
            for parts in (line.split() for line in handle):
                if len(parts) >= 2:
                    out[hashlib.sha256(parts[0].encode("utf-8")).hexdigest()[:12]] = parts[1]
    except FileNotFoundError:
        pass
    return out


def cost_of(project: Mapping, rows: Sequence[Mapping], alias: Optional[str], sessions: Mapping) -> dict:
    """{usd, calls, failed, complete, by}; usd is null when no row of the ledger belongs to the project."""
    if alias:
        mine, by, complete = [r for r in rows if r.get("key_alias") == alias], "key_alias", True
    else:
        mine, by = [r for r in rows if r.get("session_id") in sessions], "sessions"
        paid = {sessions[r["session_id"]] for r in mine}
        need = {i["id"] for i in project["intents"] if i["concluded"] and i["creator"] != "Human"}
        need = {"reason" if i["to"] == "goal" else i["id"] for i in project["intents"] if i["id"] in need}
        complete = bool(need) and need <= paid
    if not mine:
        return {"usd": None, "calls": 0, "failed": 0, "complete": False, "by": None}
    return {"usd": round(sum(r.get("cost_usd") or 0 for r in mine), 6), "calls": len(mine),
            "failed": sum(r.get("ok") is not True for r in mine), "complete": complete, "by": by}


# --- one row per project ------------------------------------------------------------------------

def _configuration(project: Mapping, policy: Mapping) -> str:
    named = policy["configurations"].get(project["id"])
    workers = sorted({i["worker"] for i in project["intents"] if i["worker"] and i["worker"] != "Human"})
    return named or "workers:" + ("+".join(workers) or "none")


def _scratch(path: str, stated: set) -> Optional[list]:
    try:
        with open(path, encoding="utf-8", errors="replace") as handle:
            found = {claim_id(c) for c in claims_in(handle.read())}
    except FileNotFoundError:
        return None
    return [len(found - stated), len(found | stated)]


def row_of(project: Mapping, record: Optional[Mapping], kind: Optional[str], policy: Mapping, cost: Mapping,
           scratch_path: str) -> dict:
    claims, repeated = typed_claims(project)
    results = [c["result"] for c in record["claims"]] if record else []
    counts = {r: results.count(r) for r in RESULTS} if record else None
    intents = project["intents"]
    m: dict = {
        "claims_fail": [counts["fail"], len(results)] if record else None,
        "claims_unverifiable": [counts["unverifiable"], len(results)] if record else None,
        "claims_scratch_only": _scratch(scratch_path, {c["id"] for c in claims}),
        "claims_repeated": [repeated, len(claims) + repeated],
        "intents_repeated": [len(repeats(intents)), len(intents)],
        "intents_open": [sum(not i["to"] for i in intents), len(intents)],
        "calls_failed": [cost["failed"], cost["calls"]] if cost["calls"] else None,
        "usd_per_pass": [cost["usd"], counts["pass"]] if record and cost["complete"] else None}
    return {"project": project["id"], "kind": kind, "configuration": _configuration(project, policy),
            "created": project["created"], "status": project["status"], "typed_claims": len(claims), "grades": counts,
            "shares": {r: round(counts[r] / len(results), 4) for r in RESULTS} if results else None,
            "grader": record["grader"]["sha256"] if record else None, "cost": dict(cost), "m": m,
            "values": {k: _ratio(v) for k, v in m.items()}}


def _ratio(pair: Optional[Sequence]) -> Optional[float]:
    return round(pair[0] / pair[1], 4) if pair and pair[1] else None


# --- comparison ---------------------------------------------------------------------------------

def permutation_p(a: Sequence[Sequence], b: Sequence[Sequence]) -> float:
    """Two-sided p for the difference of the pooled ratios when whole projects swap sides. Exact when small."""
    everyone, k = [*a, *b], len(a)
    bad, of = sum(p[0] for p in everyone), sum(p[1] for p in everyone)

    def gap(idx: Any) -> float:
        x, n = sum(everyone[i][0] for i in idx), sum(everyone[i][1] for i in idx)
        return abs((bad - x) / (of - n) - x / n)
    seen = gap(range(k)) * (1 - 1e-9)            # a split equal to the real one must count despite rounding
    if math.comb(len(everyone), k) <= MAX_SPLITS:
        hits = [gap(c) >= seen for c in itertools.combinations(range(len(everyone)), k)]
        return sum(hits) / len(hits)
    rng = random.Random(0)
    return (1 + sum(gap(rng.sample(range(len(everyone)), k)) >= seen for _ in range(MAX_SPLITS))) / (1 + MAX_SPLITS)


def compare(rows: Sequence[Mapping], rule: Mapping, qualifies: bool) -> list:
    """Each configuration against the one before it (by first project), per named kind of question."""
    out = []
    for kind in sorted({r["kind"] for r in rows if r["kind"]}):
        mine = [r for r in rows if r["kind"] == kind]
        first: dict = {}
        for r in mine:
            first[r["configuration"]] = min(first.get(r["configuration"], r["created"]), r["created"])
        order = sorted(first, key=lambda c: (first[c], c))
        for old, new in zip(order, order[1:]):
            sides = [[r for r in mine if r["configuration"] == c] for c in (old, new)]
            res, tested = {}, []
            for m in MEASURES:
                a, b = ([r["m"][m] for r in s if r["m"][m] and r["m"][m][1]] for s in sides)
                samples = [sum(p[1] for p in s) for s in (a, b)]
                res[m] = {"verdict": "not_enough_data", "projects": [len(a), len(b)], "samples": samples}
                if m in GRADED and not qualifies:
                    res[m]["verdict"] = "grader_does_not_qualify"
                elif min(len(a), len(b)) >= rule["min_projects"] and min(samples) >= rule["min_samples"]:
                    va, vb = (sum(p[0] for p in s) / sum(p[1] for p in s) for s in (a, b))
                    res[m].update(old=round(va, 4), new=round(vb, 4), p=round(permutation_p(a, b), 5),
                                  verdict="no_difference_shown")
                    tested.append((m, vb < va))
            tested.sort(key=lambda t: res[t[0]]["p"])
            for done, (m, better) in enumerate(tested):      # Holm: stop at the first miss
                if res[m]["p"] > rule["alpha"] / (len(tested) - done):
                    break
                res[m]["verdict"] = "better" if better else "worse"
            out.append({"kind": kind, "old": old, "new": new, "projects": [len(s) for s in sides], "measures": res})
    return out


def build(projects: Sequence[Mapping], records: Mapping, kinds: Mapping, policy: Mapping, *, workdir: str, out: str,
          cost_ledgers: Sequence[str] = (), qualifies: bool = False) -> dict:
    """The scorecard of the approved, finished projects."""
    kept_path = os.path.join(out, "scorecard_costs.json")
    try:
        with open(kept_path, encoding="utf-8") as handle:
            kept = json.load(handle)
    except FileNotFoundError:
        kept = {}
    ledger, rows = _ledger_rows(cost_ledgers), []
    for project in projects:
        pid = project["id"]
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", pid)
        cost = cost_of(project, ledger, policy["cost_key_aliases"].get(pid),
                       _sessions(os.path.join(workdir, "sessions", f"{name}.txt")))
        if pid in kept and kept[pid]["calls"] > cost["calls"]:
            cost = kept[pid]                                  # the ledger rotated some rows away
        elif cost["calls"]:
            kept[pid] = cost
        rows.append(row_of(project, records.get(pid), kinds.get(pid), policy, cost,
                           os.path.join(workdir, "scratch", f"{name}.jsonl")))
    os.makedirs(out, exist_ok=True)
    with open(kept_path + ".tmp", "w", encoding="utf-8") as handle:
        json.dump(kept, handle, indent=1, sort_keys=True)
    os.replace(kept_path + ".tmp", kept_path)
    configs = {}
    for key in sorted({(r["kind"] or "", r["configuration"]) for r in rows}):
        group = [r for r in rows if (r["kind"] or "", r["configuration"]) == key]
        pooled = {m: [sum(r["m"][m][n] for r in group if r["m"][m]) for n in (0, 1)] for m in MEASURES}
        configs[f"{key[0] or 'unnamed kind'} / {key[1]}"] = {
            "projects": len(group), "stopped": sum(r["status"] == "stopped" for r in group),
            "measures": {m: {"part": round(p[0], 6), "of": p[1], "value": _ratio(p)} for m, p in pooled.items()}}
    comparisons = compare(rows, policy["compare"], qualifies)
    return {"schema": SCHEMA, "grader_qualifies": qualifies, "projects": rows, "configurations": configs,
            "comparisons": comparisons or "not enough data: no named kind of question was run in two configurations"}
