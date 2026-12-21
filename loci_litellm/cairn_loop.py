"""Close the Cairn loop: grade finished runs, feed the grades back, measure, and draft the next work. Zero LLM calls.

    python -m loci_litellm.cairn_loop --workdir <collected> --policy pipeline_policy.json --loop-policy loop_policy.json \\
        --out <dir> [--learn-dir <router learn dir> --write-labels] [--loci-url http://127.0.0.1:8000/mcp --promote]

Without --write-labels and --promote it writes only its own files under --out: nothing goes to the router or to Loci.

One pass, over the database copy the pipeline's collector leaves in the workdir:
  1. approval is the pipeline's own rule (`allow_projects` and the restricted patterns of pipeline_policy.json). A
     denied project is never graded, measured or quoted; only its id and the reason are listed;
  2. every line of a fact that is a JSON object with path, line_start, line_end, symbol and value is a typed claim.
     Prose is not graded. A claim repeated in a later fact is graded once, for the first fact that states it;
  3. the grader named by `grader_sha256` in the loop policy runs on those claims. The file is read once, checked
     against the lock (cairn_grader_gate) and run from a private copy; its receipt must name the same grader, claims
     and snapshot, and there must be one result per claim. The grades are saved under <out>/grades/<project>/;
  4. only when the grader qualifies: --promote stores claims and grades in a quarantine investigation and copies the
     claims whose grades all pass to `trusted` (cairn_review_loop), and --write-labels turns each fact's share of
     passing claims into router labels (cairn_labeller). Unverifiable claims count for neither side;
  5. when a grader is revoked in the lock, or a project is no longer approved, the labels and promoted claims made
     from its grades are taken back. A taken-back label is never written again (cairn_labeller);
  6. scorecard.json (cairn_scorecard) and next_work.json / next_work.md (cairn_next_work) are written.

Loop policy (JSON; DEFAULTS below fills what is left out):
  {"lock": "...\\\\graders.lock", "grader_sha256": "<64 hex>",
   "grader_argv": ["wsl", "-d", "Debian", "-u", "root", "--", "python3", "-I", "{grader}", "{snapshot}", "{claims}", "{out}"],
   "wsl_paths": true, "grader_timeout": 600,
   "kinds": [{"name": "Q1", "match": "regex over title and goal", "snapshot": "/root/cairn-review/snapshot/fw"}],
   "trusted": "cairn-verified", "configurations": {"proj_020": "typed-claims"}, "cost_key_aliases": {"proj_020": "key alias"},
   "compare": {"min_projects": 5, "min_samples": 20, "alpha": 0.05}, "gap_investigations": [], "max_failures": 2}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Optional
from urllib.parse import quote

from loci_litellm import cairn_labeller, cairn_next_work, cairn_pipeline, cairn_review_loop, cairn_scorecard
from loci_litellm.cairn_claims import RESULTS, typed_claims
from loci_litellm.cairn_grader_gate import GateError, Grader, load_grader, revoked, sha_gate
from loci_litellm.redact import redact_secrets

SCHEMA = "cairn-loop/v1"
DEFAULTS: dict = {
    "lock": None, "grader_sha256": None, "grader_argv": None, "wsl_paths": False, "grader_timeout": 600, "kinds": [],
    "trusted": "cairn-verified", "configurations": {}, "cost_key_aliases": {},
    "compare": {"min_projects": 5, "min_samples": 20, "alpha": 0.05}, "gap_investigations": [], "max_failures": 2}

__all__ = ["GradeError", "load_loop_policy", "read_projects", "grade", "plan_for", "fact_quality", "run_loop", "main"]


class GradeError(RuntimeError):
    """The grader ran but its answer cannot be trusted; nothing is recorded."""


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_loop_policy(path: str) -> dict:
    with open(path, encoding="utf-8-sig") as handle:
        user = json.load(handle)
    if not isinstance(user, dict) or set(user) - set(DEFAULTS):
        raise ValueError(f"loop policy {path}: must be an object with only the keys {sorted(DEFAULTS)}")
    policy = {**json.loads(json.dumps(DEFAULTS)), **user}
    argv = policy["grader_argv"]
    if not isinstance(argv, list) or not {"{grader}", "{snapshot}", "{claims}", "{out}"} <= set(argv):
        raise ValueError(f"loop policy {path}: grader_argv must hold {{grader}}, {{snapshot}}, {{claims}} and {{out}}")
    if not isinstance(policy["kinds"], list) or any(
            not isinstance(k, dict) or not all(k.get(f) for f in ("name", "match", "snapshot")) for k in policy["kinds"]):
        raise ValueError(f"loop policy {path}: every kind needs name, match and snapshot")
    for kind in policy["kinds"]:
        re.compile(kind["match"])
    policy["compare"] = {**DEFAULTS["compare"], **policy["compare"]}
    if policy["compare"]["min_projects"] < 2:
        raise ValueError(f"loop policy {path}: compare.min_projects must be at least 2")
    return policy


def read_projects(db_path: str) -> list:
    """[{id, title, status, created, facts: {id: text}, intents: [...]}] from a copy of Cairn's database."""
    conn = sqlite3.connect("file:" + quote(os.path.abspath(db_path).replace("\\", "/")) + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    try:
        out = []
        for p in conn.execute("select id, title, status, created_at from projects order by id").fetchall():
            facts = {r["id"]: r["description"] or "" for r in conn.execute(
                "select id, description from facts where project_id=? order by id", (p["id"],))}
            sources: dict = {}
            for r in conn.execute("select intent_id, fact_id from intent_sources where project_id=? order by fact_id",
                                  (p["id"],)):
                sources.setdefault(r["intent_id"], []).append(r["fact_id"])
            intents = [{"id": r["id"], "to": r["to_fact_id"], "text": r["description"] or "", "creator": r["creator"],
                        "worker": r["worker"], "created": r["created_at"], "concluded": r["concluded_at"],
                        "sources": sources.get(r["id"], [])}
                       for r in conn.execute("select * from intents where project_id=? order by created_at, id", (p["id"],))]
            out.append({"id": p["id"], "title": p["title"] or "", "status": p["status"], "created": p["created_at"],
                        "facts": facts, "intents": intents})
        return out
    finally:
        conn.close()


def kind_of(project: dict, policy: dict) -> Optional[dict]:
    text = f"{project['title']}\n{project['facts'].get('goal', '')}"
    return next((k for k in policy["kinds"] if re.search(k["match"], text)), None)


# --- grading ------------------------------------------------------------------------------------

def _claims_file(claims: list) -> bytes:
    return "".join(json.dumps(c["claim"], sort_keys=True) + "\n" for c in claims).encode("utf-8")


def _wsl(path: str) -> str:
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", path)
    return f"/mnt/{m[1].lower()}/{m[2]}".replace("\\", "/") if m else path


def grade(grader: Grader, claims: list, snapshot: str, policy: dict, run_cmd: Callable[..., Any] = subprocess.run) -> dict:
    """{"results": [{n, result, reason, span_sha256}], "receipt": ...}: one result per claim, in order."""
    raw = _claims_file(claims)
    with open(grader.path, "rb") as handle:
        code = handle.read()
    if _sha(code) != grader.sha256:
        raise GateError(f"{grader.name} changed after it was checked against the lock")
    with tempfile.TemporaryDirectory(prefix="cairn-grade-") as folder:
        paths = {"grader": os.path.join(folder, grader.name), "claims": os.path.join(folder, "claims.jsonl"),
                 "out": os.path.join(folder, "grades.jsonl")}
        for key, data in (("grader", code), ("claims", raw)):
            with open(paths[key], "wb") as handle:
                handle.write(data)
        fill = {f"{{{k}}}": _wsl(v) if policy["wsl_paths"] else v for k, v in paths.items()} | {"{snapshot}": snapshot}
        done = run_cmd([fill.get(a, a) for a in policy["grader_argv"]], capture_output=True, text=True, encoding="utf-8",
                       timeout=policy["grader_timeout"])
        if done.returncode != 0:
            raise GradeError(f"grader {grader.name} exited {done.returncode}: {(done.stderr or done.stdout or '')[-200:]}")
        try:
            with open(paths["out"], encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
        except (OSError, ValueError) as exc:
            raise GradeError(f"grader {grader.name} left no readable result file") from exc
    receipts = [r["receipt"] for r in rows if isinstance(r, dict) and "receipt" in r]
    results = [r for r in rows if isinstance(r, dict) and "receipt" not in r]
    if len(receipts) != 1 or not isinstance(receipts[0], dict):
        raise GradeError(f"grader {grader.name} gave {len(receipts)} receipts, expected 1")
    receipt = receipts[0]
    want = {"grader_sha256": grader.sha256, "claims_sha256": _sha(raw), "snapshot_tree": grader.snapshot_tree}
    wrong = sorted(k for k, v in want.items() if not v or receipt.get(k) != v)
    if wrong:
        raise GradeError(f"grader {grader.name}: the receipt does not match on {', '.join(wrong)}")
    if [r.get("n") for r in results] != list(range(len(claims))) or any(r.get("result") not in RESULTS for r in results):
        raise GradeError(f"grader {grader.name} did not give exactly one result per claim")
    if receipt.get("counts") != {k: sum(r["result"] == k for r in results) for k in RESULTS}:
        raise GradeError(f"grader {grader.name}: the receipt counts do not match its rows")
    return {"results": [{k: r.get(k) for k in ("n", "result", "reason", "span_sha256")} for r in results],
            "receipt": receipt}


def _record(project: dict, claims: list, kind: dict, grader: Grader, policy: dict, out: str, now: Callable[[], float],
            run_cmd: Callable[..., Any]) -> dict:
    """The saved grades of these claims by this grader; the grader runs only when there are none yet."""
    sha = _sha(_claims_file(claims))
    path = os.path.join(out, "grades", cairn_pipeline._safe(project["id"]), f"{grader.sha256[:16]}-{sha[:16]}.json")
    kept = _read_json(path, None)
    if isinstance(kept, dict) and kept.get("schema") == SCHEMA and kept["grader"]["sha256"] == grader.sha256 \
            and kept["claims_sha256"] == sha and kept["receipt"]["snapshot_tree"] == grader.snapshot_tree \
            and [(c["fact"], c["id"]) for c in kept["claims"]] == [(c["fact"], c["id"]) for c in claims]:
        return kept
    got = grade(grader, claims, kind["snapshot"], policy, run_cmd)
    record = {"schema": SCHEMA, "project": project["id"], "kind": kind["name"], "at": now(), "claims_sha256": sha,
              "grader": {"name": grader.name, "sha256": grader.sha256}, "receipt": got["receipt"],
              "claims": [{**c, **{k: r[k] for k in ("result", "reason", "span_sha256")}}
                         for c, r in zip(claims, got["results"])]}
    _save(path, record)
    return record


# --- feeding grades back ------------------------------------------------------------------------

def fact_quality(record: dict) -> dict:
    """{fact: passing claims / (passing + failing claims)}; a fact with only unverifiable claims gets no quality."""
    tally: dict = {}
    for c in record["claims"]:
        if c["result"] != "unverifiable":
            n = tally.setdefault(c["fact"], [0, 0])
            n[0] += c["result"] == "pass"
            n[1] += 1
    return {f: round(p / n, 4) for f, (p, n) in sorted(tally.items())}


def _strings(value: Any) -> list:
    if isinstance(value, str):
        return [value]
    items = value.values() if isinstance(value, dict) else value if isinstance(value, (list, tuple)) else ()
    return [s for item in items for s in _strings(item)]


def plan_for(record: dict) -> dict:
    """The record as a cairn_review_loop plan. Claims are model_asserted; each grade is deterministic_derived and cites
    its claim, which is what Loci demands of that tier. An unverifiable claim gets no grade."""
    pid, sha = record["project"], record["grader"]["sha256"]
    run = re.sub(r"[^A-Za-z0-9_-]", "_", f"{pid}-{sha[:8]}-{record['claims_sha256'][:8]}")
    inv = f"q__cairn-loop__{run}"
    calls = [{"tool": "investigation_start", "args": {"investigation_id": inv, "context": f"Cairn {run}, quarantined"}}]
    for c in record["claims"]:
        claim, key = c["claim"], f"{run}:{c['id']}"
        value = claim["value"] if isinstance(claim["value"], (str, int, float)) else json.dumps(claim["value"], sort_keys=True)
        place = f"{claim['path']}:{claim['line_start']}-{claim['line_end']}"
        calls.append({"tool": "investigation_store", "args": {
            "investigation_id": inv, "finding_type": "observed", "source": f"cairn:{pid}/{c['fact']}",
            "text": f"{claim['symbol']} = {value} at {place}", "confidence": "low", "tier": "cold",
            "evidence_provenance_tier": "model_asserted",
            "metadata": {"idempotency_key": key, "project": pid, "fact": c["fact"], "claim": claim,
                         "snapshot_tree": record["receipt"]["snapshot_tree"]}}})
        if c["result"] == "unverifiable":
            continue
        calls.append({"tool": "investigation_store", "args": {
            "investigation_id": inv, "finding_type": "observed", "source": f"grader:{record['grader']['name']}",
            "text": f"grade {c['result']}: {c['reason']} ({claim['symbol']} at {place})", "confidence": "high", "tier": "cold",
            "evidence_provenance_tier": "deterministic_derived", "derived_from": [f"<finding id of {key}>"],
            "metadata": {"idempotency_key": f"{key}:grade", "result": c["result"], "span_sha256": c["span_sha256"],
                         "receipt": record["receipt"]}}})
    if any(redact_secrets(text) != text for text in _strings(calls)):
        raise ValueError(f"a claim of {pid} matches a secret pattern; none of its claims may leave")
    return {"summary": {"ok": True, "problems": []}, "calls": calls}


def _read_json(path: str, default: Any) -> Any:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError:
        return default


def _save(path: str, data: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    cairn_pipeline._save_json(path, data)


def _take_back(pid: str, entry: dict, why: str, labels_path: Optional[str], resolve: Optional[Callable[..., Any]]) -> dict:
    """Undo what a project's grades fed. What this pass may not write (no flag given) stays listed for a later one."""
    done: dict = {"why": why}
    if entry.get("labels") and labels_path:
        done["labels"] = len(cairn_labeller.retract_labels(pid, labels_path, why, facts=entry["labels"])["retracted"])
        del entry["labels"]
    for ledger, trusted in list((entry.get("promoted") or {}).items()):
        if resolve and os.path.exists(ledger):
            done["findings"] = done.get("findings", 0) + len(cairn_review_loop.withdraw(ledger, resolve, trusted, reason=why))
            del entry["promoted"][ledger]
    done["waiting"] = sorted(k for k in ("labels", "promoted") if entry.get(k))
    return done


def _label(project: dict, record: dict, entry: dict, save_state: Callable[[], None], policy: dict, db_path: str,
           workdir: str, learn_dir: Optional[str], labels_path: Optional[str]) -> Any:
    """Router labels of a qualifying grader's grades; without --write-labels only the plan."""
    pid, quality = project["id"], fact_quality(record)
    sessions = os.path.join(workdir, "sessions", f"{cairn_pipeline._safe(pid)}.txt")
    if not quality:
        return "none: no claim passed or failed"
    if not learn_dir:
        return "not planned: no --learn-dir"
    if not os.path.exists(sessions):
        return "none: no session map"
    if labels_path:                                      # before the append: a crash must not leave labels nobody lists
        entry.update(grader=record["grader"]["sha256"], labels=sorted(set(entry.get("labels", [])) | set(quality)))
        save_state()
    got = cairn_labeller.run(db_path, sessions, "", learn_dir, dry_run=labels_path is None,
                             include_unattested=bool(policy["label_unattested"]),
                             grades=cairn_labeller.check_grades(pid, quality))
    return {"written": labels_path is not None, "new": got["labels_new"], "existing": got["labels_existing"],
            "regrade_ignored": len(got["labels_regrade_ignored"]), "retracted_skipped": got["labels_retracted_skipped"]}


def _promote(record: dict, entry: dict, save_state: Callable[[], None], loop_policy: dict, out: str, loci: dict) -> dict:
    """Quarantine, then the passing claims to the trusted investigation; an older grading's copies are withdrawn."""
    plan, trusted = plan_for(record), loop_policy["trusted"]
    inv = plan["calls"][0]["args"]["investigation_id"]
    ledger = os.path.join(out, "loci", f"{inv}.json")
    os.makedirs(os.path.dirname(ledger), exist_ok=True)
    entry["grader"] = record["grader"]["sha256"]
    entry.setdefault("promoted", {})[ledger] = trusted
    save_state()

    def start(**a: Any) -> None:
        title = "Cairn loop quarantine" if a["investigation_id"] == inv else "Cairn: claims that passed grading"
        loci["start"](a["investigation_id"], title, a["context"])
    ran = cairn_review_loop.execute(plan, ledger, loci["store"], find=loci["find"], start=start)
    up = cairn_review_loop.promote(plan, ledger, loci["store"], trusted, find=loci["find"], start=start,
                                   gate=sha_gate(loop_policy["lock"]))
    withdrawn = 0
    for old, where in [(p, t) for p, t in entry["promoted"].items() if p != ledger]:
        withdrawn += len(cairn_review_loop.withdraw(old, loci["resolve"], where, reason=f"graded again: {inv}"))
        del entry["promoted"][old]
    return {"written": True, "quarantined": len(ran["stored"]), "promoted": len(up["promoted"]),
            "existing": len(up["existing"]), "skipped": len(up["skipped"]), "older_withdrawn": withdrawn}


# --- one pass -----------------------------------------------------------------------------------

def run_loop(db_path: str, out: str, policy: dict, loop_policy: dict, *, workdir: Optional[str] = None,
             learn_dir: Optional[str] = None, write_labels: bool = False, loci: Optional[dict] = None,
             load_gaps: Optional[Callable[[str], list]] = None, cost_ledgers: tuple = (),
             run_cmd: Callable[..., Any] = subprocess.run, now: Callable[[], float] = time.time) -> dict:
    """One pass; returns the summary, also saved as <out>/loop_status.json. `loci` holds the callables store, resolve,
    start and find and means "promote"; without it nothing is written to Loci."""
    workdir = workdir or os.path.dirname(os.path.abspath(db_path))
    summary: dict = {"at": now(), "grader": None, "projects": {}, "denied": {}, "unfinished": [], "errors": []}
    state_path = os.path.join(out, "loop_state.json")
    state = _read_json(state_path, {"projects": {}})
    labels_path = os.path.join(learn_dir, cairn_labeller.LABELS_FILE) if learn_dir and write_labels else None

    def save_state() -> None:
        _save(state_path, state)

    grader = None
    try:
        grader = load_grader(loop_policy["lock"], loop_policy["grader_sha256"])
        summary["grader"] = {"name": grader.name, "sha256": grader.sha256, "qualifies": grader.qualifies,
                             "why_not": grader.why_not}
    except GateError as exc:
        summary["errors"].append(f"no grading: {exc}")
    approved, records = [], {}
    for project in read_projects(db_path):
        pid, facts = project["id"], project["facts"]
        body = "\n".join([*facts.values(), *(i["text"] for i in project["intents"])])
        denied = cairn_pipeline.restricted_reason(policy, project["title"], facts.get("origin", ""), facts.get("goal", ""),
                                                  body, project_id=pid)
        entry = state["projects"].setdefault(pid, {})
        why = f"no longer approved: {denied}" if denied else None
        try:
            if not why and entry.get("grader"):
                why = revoked(loop_policy["lock"], entry["grader"])
            if why and (entry.get("labels") or entry.get("promoted")):
                taken = _take_back(pid, entry, why, labels_path, loci and loci["resolve"])
                summary["projects"].setdefault(pid, {})["taken_back"] = taken
                save_state()
        except Exception as exc:
            summary["errors"].append(f"{pid}: taking back failed: {type(exc).__name__}: {exc}"[:400])
        if denied:
            summary["denied"][pid] = denied
            continue
        if project["status"] not in cairn_pipeline.FINISHED:
            summary["unfinished"].append(pid)
            continue
        approved.append(project)
        done = summary["projects"].setdefault(pid, {})
        kind = kind_of(project, loop_policy)
        claims, repeats = typed_claims(project)
        done.update(kind=kind["name"] if kind else None, typed_claims=len(claims), claims_repeated=repeats)
        if not claims:
            done["grades"] = "none: no typed claims (its facts are prose)"
        elif kind is None:
            done["grades"] = "none: the loop policy names no kind for this question"
        elif grader is None:
            done["grades"] = "none: no usable grader"
        elif kind["name"] not in grader.claim_kinds:
            done["grades"] = f"none: {grader.name} does not grade kind {kind['name']}"
        else:
            try:
                record = records[pid] = _record(project, claims, kind, grader, loop_policy, out, now, run_cmd)
                done["grades"] = {r: sum(c["result"] == r for c in record["claims"]) for r in RESULTS}
                if not grader.qualifies:
                    done["feedback"] = f"recorded only: {grader.why_not}"
                    continue
                done["labels"] = _label(project, record, entry, save_state, policy, db_path, workdir, learn_dir, labels_path)
                done["promotion"] = _promote(record, entry, save_state, loop_policy, out, loci) if loci else {
                    "written": False, "would_promote": done["grades"]["pass"]}
            except Exception as exc:                     # one project never stops the others
                summary["errors"].append(f"{pid}: {type(exc).__name__}: {exc}"[:400])
    state["projects"] = {p: e for p, e in state["projects"].items() if e}
    save_state()

    qualifies = bool(grader and grader.qualifies)
    kinds = {p["id"]: (kind_of(p, loop_policy) or {}).get("name") for p in approved}
    card = cairn_scorecard.build(approved, records, kinds, loop_policy, workdir=workdir, out=out,
                                 cost_ledgers=cost_ledgers, qualifies=qualifies)
    _save(os.path.join(out, "scorecard.json"), card)
    gaps = []
    for inv in loop_policy["gap_investigations"] if load_gaps else []:
        try:
            gaps += [{**g, "investigation": inv} for g in load_gaps(inv)]
        except Exception as exc:
            summary["errors"].append(f"gaps of {inv}: {type(exc).__name__}: {exc}"[:300])
    draft = cairn_next_work.build(approved, records, kinds, loop_policy, gaps=gaps, qualifies=qualifies,
                                  denied=lambda text: cairn_pipeline.restricted_reason(policy, "", "", "", text))
    _save(os.path.join(out, "next_work.json"), draft)
    with open(os.path.join(out, "next_work.md"), "w", encoding="utf-8", newline="\n") as handle:
        handle.write(cairn_next_work.render(draft))
    summary["next_work"] = draft["counts"]
    _save(os.path.join(out, "loop_status.json"), summary)
    return summary


def main(argv: Optional[list] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m loci_litellm.cairn_loop", description=__doc__.split("\n\n")[0])
    ap.add_argument("--workdir", required=True, help="the pipeline's collected folder (cairn.sqlite, sessions, scratch)")
    ap.add_argument("--policy", required=True, help="pipeline_policy.json: which projects are approved")
    ap.add_argument("--loop-policy", required=True)
    ap.add_argument("--out", required=True, help="where this command keeps its own files")
    ap.add_argument("--learn-dir", help="router learn dir; read for the plan, written only with --write-labels")
    ap.add_argument("--write-labels", action="store_true")
    ap.add_argument("--loci-url", help="Loci MCP URL on this machine; read for gaps, written only with --promote")
    ap.add_argument("--promote", action="store_true")
    ap.add_argument("--cost-ledger", action="append", default=[], help="LiteLLM cost ledger file (repeatable)")
    ns = ap.parse_args(argv)
    if (ns.write_labels and not ns.learn_dir) or (ns.promote and not ns.loci_url):
        ap.error("--write-labels needs --learn-dir, and --promote needs --loci-url")
    kw: dict = {}
    if ns.loci_url:
        from urllib.parse import urlparse
        if (urlparse(ns.loci_url).hostname or "") not in ("127.0.0.1", "localhost", "::1"):
            ap.error("--loci-url must be a server on this machine")
        from loci_litellm.loci_mcp_transport import LociMcp
        client = LociMcp(ns.loci_url)
        kw["load_gaps"] = lambda inv: cairn_next_work.open_gaps(
            client.call("investigation_load", investigation_id=inv, last_n_findings=5000))
        if ns.promote:
            kw["loci"] = {"store": client.store, "resolve": client.resolve, "start": client.start, "find": client.find_by_key}
    policy, loop_policy = cairn_pipeline.load_policy(ns.policy), load_loop_policy(ns.loop_policy)

    def once() -> dict:
        return run_loop(os.path.join(ns.workdir, "cairn.sqlite"), ns.out, policy, loop_policy, workdir=ns.workdir,
                        learn_dir=ns.learn_dir, write_labels=ns.write_labels, cost_ledgers=tuple(ns.cost_ledger), **kw)
    try:
        with cairn_pipeline._Lock(os.path.join(ns.out, "loop.lock")):
            if ns.write_labels:                          # the pipeline appends to the same labels file
                with cairn_pipeline._Lock(os.path.join(ns.workdir, "pipeline.lock")):
                    summary = once()
            else:
                summary = once()
    except cairn_pipeline.Locked as exc:
        print(json.dumps({"skipped": str(exc)}))
        return 0
    print(json.dumps(summary, indent=1))
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
