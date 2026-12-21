"""Shared by the Cairn loop tests: a sealed-and-attacked grader lock, a small real grader, a Cairn database, a Loci that
enforces the live server's provenance rule."""
from __future__ import annotations

import hashlib
import json
import sqlite3
import sys

TREE = "a" * 40
# A real program the loop runs as a subprocess: value "1" passes, "0" fails, anything else is unverifiable.
GRADER = '''import hashlib, json, sys
snap, claims, out = sys.argv[1:4]
raw = open(claims, "rb").read()
rows = []
for n, line in enumerate(raw.decode().splitlines()):
    v = json.loads(line)["value"]
    rows.append({"n": n, "result": {"1": "pass", "0": "fail"}.get(v, "unverifiable"), "reason": "value " + str(v), "span_sha256": "s%d" % n})
counts = {k: sum(r["result"] == k for r in rows) for k in ("pass", "fail", "unverifiable")}
me = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
receipt = {"grader": "g.py", "grader_sha256": me, "claims_sha256": hashlib.sha256(raw).hexdigest(), "snapshot_tree": snap, "counts": counts}
open(out, "w").write("".join(json.dumps(r) + "\\n" for r in rows) + json.dumps({"receipt": receipt}) + "\\n")
'''


def sha(data):
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def seal(folder, code=GRADER, name="g.py", **changes):
    """Write a grader, its attack report and a lock that qualifies it. `changes` replace fields of the attack round or,
    prefixed `entry_`, of the lock entry. Returns (lock path, grader sha256)."""
    folder.mkdir(exist_ok=True)
    (folder / name).write_bytes(code.encode())
    (folder / "attack.md").write_bytes(b"0 wrong passes in 1000 rows")
    entry = {"sha256": sha(code), "claim_kinds": ["Q1"],
             "validated": {"true_pass": "54/54", "planted_false_fail": "48/48"},
             "attack_round": {"result": "passed", "wrong_passes": 0, "grader_sha256": sha(code), "by": "attacker",
                              "author": "builder", "report": "attack.md", "report_sha256": sha("0 wrong passes in 1000 rows")}}
    for key, value in changes.items():
        if key.startswith("entry_"):
            entry[key[6:]] = value
        else:
            entry["attack_round"][key] = value
    lock = folder / "graders.lock"
    lock.write_text(json.dumps({"graders": {name: entry}, "snapshot_tree": TREE}), encoding="utf-8")
    return str(lock), sha(code)


def claim(symbol, value, path="a.c", line=10):
    return {"path": path, "line_start": line, "line_end": line, "symbol": symbol, "value": value, "quote": f"{symbol} = {value}"}


def lines(*claims):
    return "\n".join(["found these:", *(json.dumps(c) for c in claims)])


def make_db(path, projects):
    """projects: {id: {title, status, created, goal, origin, facts: {id: text}, intents: [dict]}}; an intent defaults to
    a concluded cc-explore task."""
    conn = sqlite3.connect(path)
    conn.executescript("""
        create table projects (id text, title text, status text, created_at text);
        create table facts (id text, project_id text, description text);
        create table intents (id text, project_id text, to_fact_id text, description text, creator text, worker text,
                              created_at text, concluded_at text);
        create table intent_sources (intent_id text, project_id text, fact_id text);
    """)
    for pid, p in projects.items():
        conn.execute("insert into projects values (?,?,?,?)", (pid, p.get("title", "Q1 numbers"), p.get("status", "completed"),
                                                                p.get("created", "2026-01-01T00:00:00Z")))
        facts = {"origin": p.get("origin", "the workspace"), "goal": p.get("goal", "check the numbers"), **p.get("facts", {})}
        conn.executemany("insert into facts values (?,?,?)", [(f, pid, t) for f, t in facts.items()])
        for i in p.get("intents", []):
            i = {"to": None, "text": "look", "creator": "cc-reason", "worker": "cc-explore", "created": "2026-01-01T00:00:00Z",
                 "concluded": "2026-01-01T00:10:00Z" if i.get("to") else None, "sources": ["origin"], **i}
            conn.execute("insert into intents values (?,?,?,?,?,?,?,?)", (
                i["id"], pid, i["to"], i["text"], i["creator"], i["worker"], i["created"], i["concluded"]))
            conn.executemany("insert into intent_sources values (?,?,?)", [(i["id"], pid, f) for f in i["sources"]])
    conn.commit()
    conn.close()


def loop_policy(lock, grader_sha, **changes):
    from loci_litellm.cairn_loop import DEFAULTS
    return {**json.loads(json.dumps(DEFAULTS)), "lock": lock, "grader_sha256": grader_sha, "trusted": "cairn-verified",
            "grader_argv": [sys.executable, "-I", "{grader}", "{snapshot}", "{claims}", "{out}"], "grader_timeout": 60,
            "kinds": [{"name": "Q1", "match": r"\bQ1\b", "snapshot": TREE}], **changes}


class Refused(RuntimeError):
    """What LociMcp raises when the server answers {"error": ...}."""


class Loci:
    """Keeps findings per investigation and refuses what mcp/server.py _resolve_write_provenance refuses: a tier above
    model_asserted without parents stored in the SAME investigation (or, for tool_verified, receipts)."""

    def __init__(self):
        self.findings, self.started, self.resolved = [], [], []

    def store(self, **kw):
        tier, inv = kw.get("evidence_provenance_tier"), kw["investigation_id"]
        if inv not in self.started:
            raise Refused(f"Investigation '{inv}' not found.")
        if inv.startswith("q__") and not tier:
            raise Refused("a quarantine investigation refuses untagged writes")
        if tier not in (None, "model_asserted", "deterministic_derived"):
            raise Refused(f"{tier} is not for this caller")
        here = {f["id"] for f in self.findings if f["investigation_id"] == inv}
        if tier == "deterministic_derived" and (not kw.get("derived_from") or not set(kw["derived_from"]) <= here):
            raise Refused("derived_from names no stored finding in this investigation")
        self.findings.append({"id": f"F{len(self.findings) + 1}", **kw})
        return self.findings[-1]["id"]

    def start(self, investigation_id, title, context=""):
        self.started.append(investigation_id)

    def resolve(self, **kw):
        self.resolved.append(kw)

    def find(self, investigation_id, key):
        return next((f["id"] for f in self.findings if f["investigation_id"] == investigation_id
                     and f["metadata"]["idempotency_key"] == key), None)

    def calls(self):
        return {"store": self.store, "resolve": self.resolve, "start": self.start, "find": self.find}
