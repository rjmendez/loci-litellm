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
workdir. Only one pass runs at a time (a lock file, stale after an hour).

Policy file (JSON, every key optional; these are the defaults):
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
LOCK_STALE_S = 3600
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
        policy.update(user)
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


def _grades_for(project: dict, policy: dict, db_path: str, run_cmd: Callable[..., Any]) -> tuple:
    """({fact: {tier, quality}}, [warnings]); a failing grader leaves the facts ungraded and says so."""
    goal = project["facts"].get("goal") or ""
    haystack = f"{project['title']}\n{goal}"
    graded: dict = {}
    warnings = []
    for grader in policy["graders"]:
        if not re.search(grader["match"], haystack, re.IGNORECASE):
            continue
        try:
            result = _run_grader(grader, db_path, project["id"], run_cmd)
        except Exception as exc:                                   # a grader fails open: the facts stay ungraded
            warnings.append(f"grader {grader['name']}: {exc!r}"[:300])
            continue
        for fact, grade in result.items():
            if fact in project["facts"] and fact not in ("origin", "goal") and isinstance(grade, dict) \
                    and grade.get("tier") in ("deterministic_derived", "tool_verified"):
                q = grade.get("quality")
                if isinstance(q, bool) or not isinstance(q, (int, float)) or not 0.0 <= q <= 1.0:
                    warnings.append(f"grader {grader['name']}: bad quality for {fact}")
                    continue
                if grade["tier"] == "tool_verified" and not (isinstance(grade.get("receipt_ids"), list) and grade["receipt_ids"]):
                    warnings.append(f"grader {grader['name']}: tool_verified for {fact} needs receipt_ids")
                    continue
                graded[fact] = grade
    return graded, warnings


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name).lstrip(".") or "_"


def _touch(path: str) -> None:
    try:
        os.utime(path, None)
    except OSError:
        pass


class _Lock:
    def __init__(self, path: str, now: Callable[[], float]) -> None:
        self.path, self.now = path, now

    def __enter__(self) -> "_Lock":
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                try:
                    age = self.now() - os.path.getmtime(self.path)
                except OSError:
                    continue
                if age < LOCK_STALE_S:
                    raise Locked(f"another pass holds {self.path}")
                grave = f"{self.path}.stale.{os.getpid()}"
                try:
                    os.replace(self.path, grave)                   # atomic: only one taker wins the rename
                    os.remove(grave)
                except OSError:
                    pass
                continue
            with os.fdopen(fd, "w") as handle:
                handle.write(str(os.getpid()))
            return self
        raise Locked(f"could not take {self.path}")

    def __exit__(self, *exc: Any) -> None:
        try:
            with open(self.path) as handle:
                mine = handle.read().strip() == str(os.getpid())
            if mine:
                os.remove(self.path)
        except OSError:
            pass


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
        state = _load_state(state_path)
        if not os.path.exists(db):
            summary["errors"].append(f"no Cairn database at {db}")
        else:
            projects = _read_projects(db)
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
                    else:
                        graded, warnings = _grades_for(project, policy, db, run_cmd)
                        entry["grader_warnings"] = warnings
                        sessions = os.path.join(workdir, "sessions", f"{_safe(pid)}.txt")
                        info = {**policy["run_info"], "cairn_project_title": project["title"]}
                        wrote = cairn_loci_writer.run(
                            db, pid, None, os.path.join(workdir, "ledgers", f"{_safe(pid)}.json"), store, resolve=resolve,
                            grades=graded, run_info=info, allow=True, find=find)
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
                        elif graded:
                            entry["labels"] = "no session map yet"
                    _touch(lock_path)
                    state["projects"][pid] = {"fingerprint": fp, "result": entry["result"], "at": now()}
                    if entry["result"] == "written" and entry.get("grader_warnings"):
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
            start=lambda: client.start(INVESTIGATION_ID, "Cairn trial facts",
                                       "Facts from Cairn runs, stored model_asserted; grades are separate findings."))
    except Locked as exc:
        print(json.dumps({"skipped": str(exc)}))
        return 0
    print(json.dumps(summary, indent=1, default=str))
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
