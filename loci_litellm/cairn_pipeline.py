"""Automatic Cairn -> Loci memory and router-label pipeline. One command, no per-run opt-in.

    python -m loci_litellm.cairn_pipeline --workdir D:\\cairn-collected --learn-dir <router learn dir> \\
        --loci-url http://127.0.0.1:8000/mcp --policy pipeline_policy.json [--collect-cmd ...]

Each pass (run it from a scheduler):
  1. optionally runs the host's collector (`--collect-cmd`), which must leave `<workdir>/cairn.sqlite` (a copy of
     Cairn's database) and `<workdir>/sessions/<project>.txt` ('<claude-code-session-uuid> <intent-id>' lines);
  2. finds Cairn projects that have finished (status completed or stopped) and whose content changed since the
     last pass (a fingerprint over status, facts and the policy file);
  3. applies the policy: a project whose title, origin or goal matches a restricted pattern is NEVER written, and
     the denial is recorded in the status file, not silent. Everything else is written (a fact that matches a
     secret pattern stops that project's write, see cairn_loci_writer);
  4. grades the facts with the policy's graders (deterministic commands). Facts with no grader stay ungraded;
  5. writes the facts to Loci (cairn_loci_writer: model_asserted facts, grades as separate findings, ledger);
  6. turns graded facts into router labels (cairn_labeller) when the session map exists.
A failure in one project is recorded and never stops the others; the next pass retries it. The exit code is 1
when any project failed or Loci was unreachable. State, a log line per pass and the last status are under the
workdir. Only one pass runs at a time (an OS file lock that dies with its holder).

Policy file (JSON, every key optional; `restricted_patterns` ADDS to these built-in patterns, never replaces them):
  {"restricted_patterns": ["43[,.]?711", "problem\\s*4\\b", "\\brestricted\\b", "\\[private\\]"],
   "graders": [{"name": "c-fields", "match": "regex over title+goal", "argv": ["python", "grade.py", "{db}", "{project}"],
                "timeout": 120}],            # stdout: {"facts": {"f001": {"tier": "deterministic_derived", "quality": 1.0}}}
   "label_unattested": true, "run_info": {"cairn_commit": "8e7e0ea"}}
`label_unattested` is true because the session map is collected by the operator from the worker container, not
claimed by a caller; the labels then carry `attested: false`.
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
import time
from typing import Any, Callable, Optional

from loci_litellm import cairn_labeller, cairn_loci_writer
from loci_litellm.cairn_loci_writer import GRADE_TIERS, INVESTIGATION_ID

FINISHED = ("completed", "stopped")
DEFAULT_POLICY: dict = {
    "restricted_patterns": [r"43[\s,._]?711", r"problem[\s_\-#]*(4|four)\b", r"\brestricted\b", r"\[private\]"],
    "graders": [],
    "label_unattested": True,
    "run_info": {},
}

__all__ = ["DEFAULT_POLICY", "Locked", "load_policy", "restricted_reason", "run_pipeline", "main"]


class Locked(RuntimeError):
    """Another pass holds the lock."""


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_policy(path: Optional[str]) -> dict:
    policy = json.loads(json.dumps(DEFAULT_POLICY))
    if path:
        with open(path, encoding="utf-8-sig") as handle:
            user = json.load(handle)
        if not isinstance(user, dict):
            raise ValueError(f"policy {path} must be a JSON object")
        unknown = set(user) - set(policy)
        if unknown:
            raise ValueError(f"policy {path} has unknown key(s) {sorted(unknown)}")
        extra = user.pop("restricted_patterns", None)
        policy.update(user)
        if extra is not None:
            if not isinstance(extra, list) or not all(isinstance(p, str) for p in extra):
                raise ValueError(f"policy {path}: restricted_patterns must be a list of regex strings")
            # a policy ADDS to the built-in patterns; it can never switch them off
            policy["restricted_patterns"] = list(DEFAULT_POLICY["restricted_patterns"]) + [
                p for p in extra if p not in DEFAULT_POLICY["restricted_patterns"]]
        if not isinstance(policy["label_unattested"], bool):
            raise ValueError(f"policy {path}: label_unattested must be true or false")
        if not isinstance(policy["run_info"], dict) or not isinstance(policy["graders"], list):
            raise ValueError(f"policy {path}: run_info must be an object and graders a list")
    for pattern in policy["restricted_patterns"]:
        re.compile(pattern)
    for grader in policy["graders"]:
        if not (isinstance(grader, dict) and grader.get("name") and grader.get("match") and grader.get("argv")):
            raise ValueError("every grader needs name, match and argv")
        re.compile(grader["match"])
    return policy


def restricted_reason(policy: dict, title: str, origin: str, goal: str, other: str = "") -> Optional[str]:
    text = "\n".join([title or "", origin or "", goal or "", other or ""])
    for pattern in policy["restricted_patterns"]:
        if re.search(pattern, text, re.IGNORECASE):
            return f"matches restricted pattern {pattern!r}"
    return None


def _read_projects(db_path: str) -> list:
    conn = sqlite3.connect("file:" + cairn_loci_writer.quote(os.path.abspath(db_path).replace("\\", "/")) + "?mode=ro", uri=True)
    try:
        projects = []
        for pid, title, status in conn.execute("select id, title, status from projects order by id"):
            facts = dict(conn.execute("select id, description from facts where project_id=?", (pid,)).fetchall())
            projects.append({"id": pid, "title": title or "", "status": status, "facts": facts})
        return projects
    finally:
        conn.close()


def _fingerprint(project: dict, policy_hash: str) -> str:
    body = [project["status"], policy_hash, project["title"]] + [f"{fid}:{_sha(desc or '')}" for fid, desc in sorted(project["facts"].items())]
    return _sha("\n".join(body))


def _run_grader(grader: dict, db_path: str, project: str, run_cmd: Callable[..., Any]) -> dict:
    argv = [str(a).replace("{db}", db_path).replace("{project}", project) for a in grader["argv"]]
    done = run_cmd(argv, capture_output=True, text=True, encoding="utf-8", timeout=int(grader.get("timeout", 120)))
    if done.returncode != 0:
        raise RuntimeError(f"grader {grader['name']} exited {done.returncode}: {(done.stderr or '')[:200]}")
    data = json.loads(done.stdout)
    facts = data.get("facts") if isinstance(data, dict) else None
    if not isinstance(facts, dict):
        raise ValueError(f"grader {grader['name']} must print {{\"facts\": {{...}}}}")
    return facts


def _grades_for(project: dict, policy: dict, db_path: str, run_cmd: Callable[..., Any],
                receipt_ok: Optional[Callable[[str], bool]] = None) -> tuple:
    """({fact: {tier, quality}}, [warnings], retry); a failing grader leaves the facts ungraded and says so. `retry`
    is true only when a grader itself failed (it may work next time); a bad answer is deterministic and is not retried."""
    goal = project["facts"].get("goal") or ""
    haystack = f"{project['title']}\n{goal}"
    graded: dict = {}
    warnings = []
    retry = False
    for grader in policy["graders"]:
        if not re.search(grader["match"], haystack, re.IGNORECASE):
            continue
        try:
            result = _run_grader(grader, db_path, project["id"], run_cmd)
        except Exception as exc:                                   # a grader fails open: the facts stay ungraded
            warnings.append(f"grader {grader['name']}: {exc!r}"[:300])
            retry = True
            continue
        for fact, grade in result.items():
            if fact in project["facts"] and fact not in ("origin", "goal") and isinstance(grade, dict) \
                    and grade.get("tier") in ("deterministic_derived", "tool_verified"):
                q = grade.get("quality")
                if isinstance(q, bool) or not isinstance(q, (int, float)) or not 0.0 <= q <= 1.0:
                    warnings.append(f"grader {grader['name']}: bad quality for {fact}")
                    continue
                if grade["tier"] == "tool_verified":
                    receipts = grade.get("receipt_ids")
                    if receipt_ok is None or not (isinstance(receipts, list) and receipts
                                                  and all(isinstance(r, str) and r and r == r.strip() for r in receipts)):
                        warnings.append(f"grader {grader['name']}: tool_verified for {fact} needs receipt_ids (non-empty, no surrounding spaces) and a verifier")
                        continue
                    try:
                        unknown = [r for r in receipts if not receipt_ok(r)]
                    except Exception as exc:                  # Loci down or without the lookup: ask again next pass
                        warnings.append(f"grader {grader['name']}: cannot verify receipts for {fact}: {exc!r}"[:300])
                        retry = True
                        continue
                    if unknown:
                        warnings.append(f"grader {grader['name']}: {fact} cites receipts Loci does not accept: {unknown[:3]}")
                        continue
                graded[fact] = grade
    return graded, warnings, retry


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name).lstrip(".") or "_"


class _Lock:
    """An OS file lock (msvcrt / fcntl) on the lock file: the OS drops it when the holder dies, so there is no
    staleness guess and no takeover race. The file itself is just the lock's name."""

    def __init__(self, path: str, now: Callable[[], float] = time.time) -> None:
        self.path, self._handle = path, None

    def __enter__(self) -> "_Lock":
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        handle = open(self.path, "a+b")
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise Locked(f"another pass holds {self.path}") from exc
        self._handle = handle
        return self

    def __exit__(self, *exc: Any) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            handle.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def _load_state(path: str) -> dict:
    try:
        with open(path, encoding="utf-8-sig") as handle:
            state = json.load(handle)
    except FileNotFoundError:
        return {"projects": {}}
    except ValueError as exc:
        raise ValueError(f"pipeline state {path} is not valid JSON ({exc}); fix or move it") from exc
    if not isinstance(state, dict) or not isinstance(state.get("projects"), dict):
        raise ValueError(f"pipeline state {path} has the wrong shape; fix or move it")
    return state


def _save_json(path: str, data: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, sort_keys=True, indent=1)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def run_pipeline(
    workdir: str, learn_dir: str, *, store: Callable[..., Any], resolve: Callable[..., Any],
    policy: Optional[dict] = None, run_cmd: Callable[..., Any] = subprocess.run,
    collect_cmd: Optional[list] = None, now: Callable[[], float] = time.time, db_path: Optional[str] = None,
    start: Optional[Callable[[], Any]] = None, find: Optional[Callable[[str], Any]] = None,
    receipt_ok: Optional[Callable[[str], bool]] = None,
) -> dict:
    """One pass. `store`/`resolve` are the Loci writers (see loci_mcp_transport); `start()` makes sure the
    investigation exists. Returns the summary, which is also saved as `pipeline_status.json`."""
    policy = policy or load_policy(None)
    policy_hash = _sha(json.dumps(policy, sort_keys=True))
    os.makedirs(workdir, exist_ok=True)
    summary: dict = {"at": now(), "collected": None, "projects": {}, "errors": [], "unfinished": []}
    lock_path = os.path.join(workdir, "pipeline.lock")
    with _Lock(lock_path, now):
        if collect_cmd:
            try:
                done = run_cmd(collect_cmd, capture_output=True, text=True, encoding="utf-8", timeout=900)
                summary["collected"] = done.returncode == 0
                if done.returncode != 0:
                    summary["errors"].append(f"collector exited {done.returncode}: {(done.stderr or '')[:300]}")
            except Exception as exc:
                summary["collected"] = False
                summary["errors"].append(f"collector failed: {exc!r}"[:300])
        db = db_path or os.path.join(workdir, "cairn.sqlite")
        state_path = os.path.join(workdir, "pipeline_state.json")
        try:
            state = _load_state(state_path)
            projects = _read_projects(db) if os.path.exists(db) else None
        except Exception as exc:                       # a bad state file or database must not leave a stale "clean" status
            summary["errors"].append(f"cannot read state or database: {type(exc).__name__}: {exc}"[:400])
            _save_json(os.path.join(workdir, "pipeline_status.json"), summary)
            raise
        if projects is None:
            summary["errors"].append(f"no Cairn database at {db}")
        else:
            if start is not None:
                try:
                    start()
                except Exception as exc:
                    summary["errors"].append(f"Loci unreachable: {exc!r}"[:300])
                    projects = []
            for project in projects:
                pid = project["id"]
                if project["status"] not in FINISHED:
                    summary["unfinished"].append(pid)
                    continue
                fp = _fingerprint(project, policy_hash)
                prior = state["projects"].get(pid) or {}
                if prior.get("fingerprint") == fp and prior.get("result") in ("written", "denied"):
                    summary["projects"][pid] = {"result": "unchanged", "was": prior["result"]}
                    if prior.get("retract_pending"):                    # keep saying it until someone retracts
                        summary["projects"][pid]["warning"] = "restricted now, but findings written earlier remain in Loci"
                        summary["errors"].append(f"{pid}: denied after earlier write; retract findings")
                    continue
                entry: dict = {"result": None}
                summary["projects"][pid] = entry
                try:
                    others = "\n".join(d or "" for f, d in project["facts"].items() if f not in ("origin", "goal"))
                    reason = restricted_reason(policy, project["title"], project["facts"].get("origin", ""),
                                               project["facts"].get("goal", ""), others)
                    if reason:
                        entry.update(result="denied", reason=reason)
                        ledger = os.path.join(workdir, "ledgers", f"{_safe(pid)}.json")
                        if os.path.exists(ledger):
                            entry["warning"] = f"findings written before this denial remain in Loci ({ledger}); retract them"
                            summary["errors"].append(f"{pid}: denied after earlier write; retract findings")
                            entry["retract_pending"] = True
                    else:
                        graded, warnings, retry = _grades_for(project, policy, db, run_cmd, receipt_ok)
                        entry["grader_warnings"] = warnings
                        entry["grader_retry"] = retry
                        sessions = os.path.join(workdir, "sessions", f"{_safe(pid)}.txt")
                        info = {**policy["run_info"], "cairn_project_title": project["title"]}
                        wrote = cairn_loci_writer.run(
                            db, pid, None, os.path.join(workdir, "ledgers", f"{_safe(pid)}.json"), store, resolve=resolve,
                            grades=graded, run_info=info, allow=True, find=find, receipt_ok=receipt_ok,
                            guard=lambda facts, p=project: restricted_reason(
                                policy, p["title"], "", "", "\n".join(f["description"] for f in facts)))
                        entry.update(result="written", facts_stored=len(wrote["stored"]),
                                     facts_existing=len(wrote["existing"]), grades_stored=len(wrote["grades_stored"]),
                                     ungraded=sorted(f for f in project["facts"] if f not in graded
                                                     and f not in ("origin", "goal")))
                        if graded and os.path.exists(sessions):
                            quality = {f: g["quality"] for f, g in graded.items()}
                            labelled = cairn_labeller.run(
                                db, sessions, "", learn_dir, include_unattested=bool(policy["label_unattested"]),
                                grades=cairn_labeller.check_grades(pid, quality))
                            entry["labels_new"] = labelled["labels_new"]
                            entry["labels_regrade_ignored"] = len(labelled["labels_regrade_ignored"])
                            if labelled["labels_regrade_ignored"]:
                                entry["warning"] = "a fact's grade changed after its label was written; the router keeps the old label"
                        elif graded:
                            entry["labels"] = "no session map yet"
                    state["projects"][pid] = {"fingerprint": fp, "result": entry["result"], "at": now()}
                    if entry.get("retract_pending"):
                        state["projects"][pid]["retract_pending"] = True
                    if entry["result"] == "written" and entry.get("grader_warnings") and entry.get("grader_retry"):
                        state["projects"][pid]["result"] = "written_no_grade"   # grader failed: retried next pass
                    if entry["result"] == "written" and entry.get("labels") == "no session map yet":
                        state["projects"][pid]["result"] = "written_no_labels"   # retried next pass
                except Exception as exc:                            # one project never stops the others
                    entry.update(result="error", error=f"{type(exc).__name__}: {exc}"[:400])
                    summary["errors"].append(f"{pid}: {entry['error']}")
                _save_json(state_path, state)
        _save_json(os.path.join(workdir, "pipeline_status.json"), summary)
        with open(os.path.join(workdir, "pipeline_log.jsonl"), "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"at": summary["at"], "errors": len(summary["errors"]),
                                     "results": {k: v.get("result") for k, v in summary["projects"].items()}}) + "\n")
    return summary


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m loci_litellm.cairn_pipeline", description=__doc__.split("\n\n")[0])
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--learn-dir", default=os.environ.get("LOCI_ROUTER_LEARN_DIR", ""))
    parser.add_argument("--loci-url", default="http://127.0.0.1:8000/mcp")
    parser.add_argument("--policy", default=None)
    parser.add_argument("--collect-cmd", nargs=argparse.REMAINDER, help="collector command and arguments (last option)")
    args = parser.parse_args(argv)
    if not args.learn_dir:
        parser.error("--learn-dir (or LOCI_ROUTER_LEARN_DIR) is required")
    from loci_litellm.loci_mcp_transport import LociMcp
    client = LociMcp(args.loci_url)
    try:
        summary = run_pipeline(
            args.workdir, args.learn_dir, store=client.store, resolve=client.resolve, policy=load_policy(args.policy),
            collect_cmd=args.collect_cmd or None,
            find=lambda key: client.find_by_key(INVESTIGATION_ID, key),
            receipt_ok=lambda receipt: client.receipt_evidence(INVESTIGATION_ID, receipt),
            start=lambda: client.start(INVESTIGATION_ID, "Cairn trial facts",
                                       "Facts from Cairn runs, stored model_asserted; grades are separate findings."))
    except Locked as exc:
        print(json.dumps({"skipped": str(exc)}))
        return 0
    print(json.dumps(summary, indent=1, default=str))
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
