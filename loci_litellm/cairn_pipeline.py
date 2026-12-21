"""Automatic Cairn -> Loci memory and router-label pipeline. One command; a project reaches Loci only when the policy
opts it in by id (`allow_projects`, default empty: nothing is written).

    python -m loci_litellm.cairn_pipeline --workdir D:\\cairn-collected --learn-dir <router learn dir> \\
        --loci-url http://127.0.0.1:8000/mcp --policy pipeline_policy.json [--collect-cmd ...]

Each pass (run it from a scheduler):
  1. optionally runs the host's collector (`--collect-cmd`), which must leave `<workdir>/cairn.sqlite` (a copy of
     Cairn's database) and `<workdir>/sessions/<project>.txt` ('<claude-code-session-uuid> <intent-id>' lines);
  2. finds Cairn projects that have finished (status completed or stopped) and whose content changed since the
     last pass (a fingerprint over status, facts and the policy file);
  3. applies the policy: a project is written only when its id is in `allow_projects` (opt-in) and its title,
     origin and goal match no restricted pattern; otherwise it is NEVER written, and
     the denial is recorded in the status file, not silent. Everything else is written (a fact that matches a
     secret pattern stops that project's write, see cairn_loci_writer);
  4. grades the facts with the policy's graders (deterministic commands). Facts with no grader stay ungraded;
  5. writes the facts to Loci (cairn_loci_writer: model_asserted facts, grades as separate findings, ledger);
  6. turns graded facts into router labels (cairn_labeller) when the session map exists.
Retraction is automatic and guarded. A project taken off the allowlist after it was written is retracted like one that
turns restricted. A project that turns restricted after it was written has every finding
(facts and grades, resolved `superseded`) and router label (a tombstone line in labels.jsonl) retracted in that pass.
A fact deleted in Cairn is retracted only when the pass was healthy (the collector, if configured, succeeded; the
database passes quick_check and holds projects; Loci answered), the project is present, finished and still has
facts, fewer than half of its stored facts vanished at once, and the fact was absent in two healthy passes at least
RETRACT_DEBOUNCE_S apart (a fact that comes back starts over; an unhealthy pass neither counts nor clears). A whole
project that disappears is reported (`projects_missing`), never retracted. Loci keeps finding text (append-only):
retraction hides it from recall. The router drops a retracted label at its next restart (it replays the file).
A failure in one project is recorded and never stops the others; the next pass retries it. The exit code is 1
when any project failed or Loci was unreachable. State, a log line per pass and the last status are under the
workdir. Only one pass runs at a time (an OS file lock that dies with its holder).

Policy file (JSON, every key optional; `restricted_patterns` ADDS to these built-in patterns, never replaces them):
  {"restricted_patterns": ["43[,.]?711", "problem\\s*4\\b", "\\brestricted\\b", "\\[private\\]"],
   "graders": [{"name": "c-fields", "match": "regex over title+goal", "argv": ["python", "grade.py", "{db}", "{project}"],
                "timeout": 120}],            # stdout: {"facts": {"f001": {"tier": "deterministic_derived", "quality": 1.0}}}
   "allow_projects": ["proj_011"], "label_unattested": true, "run_info": {"cairn_commit": "8e7e0ea"}}
A grader's grades reach Loci as separate findings, but they become router labels only when the grader entry also has
"lock" and "sha256", its argv runs that very file, and cairn_grader_gate says it qualifies (sealed, and an outside
attack round passed). Otherwise the project's entry says `labels: "not from this grader: ..."`.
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
from loci_litellm.cairn_grader_gate import GateError, load_grader
from loci_litellm.cairn_loci_writer import GRADE_TIERS, INVESTIGATION_ID

FINISHED = ("completed", "stopped")
RETRACT_DEBOUNCE_S = 1800        # a fact must be absent in two healthy passes at least this far apart
RETRACT_MASS_LOSS = 0.5          # more than this share of a project's stored facts vanishing at once is a bad read
DEFAULT_POLICY: dict = {
    "restricted_patterns": [r"43[\s,._]?711", r"problem[\s_\-#]*(4|four)\b", r"\brestricted\b", r"\[private\]"],
    "graders": [],
    "allow_projects": [],        # opt-in: only these Cairn project ids are ever written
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
        allow = policy["allow_projects"]
        if not isinstance(allow, list) or not all(isinstance(p, str) and p.strip() == p and p for p in allow):
            raise ValueError(f"policy {path}: allow_projects must be a list of exact Cairn project ids")
        if not isinstance(policy["run_info"], dict) or not isinstance(policy["graders"], list):
            raise ValueError(f"policy {path}: run_info must be an object and graders a list")
    for pattern in policy["restricted_patterns"]:
        re.compile(pattern)
    for grader in policy["graders"]:
        if not (isinstance(grader, dict) and grader.get("name") and grader.get("match") and grader.get("argv")):
            raise ValueError("every grader needs name, match and argv")
        re.compile(grader["match"])
    return policy


def restricted_reason(policy: dict, title: str, origin: str, goal: str, other: str = "",
                      project_id: Optional[str] = None) -> Optional[str]:
    """Why a project must not be written, or None. A restricted pattern wins over the allowlist; `project_id` None
    skips the allowlist (callers that only screen text)."""
    text = "\n".join([title or "", origin or "", goal or "", other or ""])
    for pattern in policy["restricted_patterns"]:
        if re.search(pattern, text, re.IGNORECASE):
            return f"matches restricted pattern {pattern!r}"
    if project_id is not None and project_id not in policy.get("allow_projects", []):
        return "not on the opt-in allowlist (allow_projects)"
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


def _db_unhealthy(db_path: str) -> Optional[str]:
    """None when the collected copy is sound enough to trust an ABSENCE in it: `quick_check` ok and at least one
    project. A reason string otherwise (no retraction is allowed then)."""
    conn = sqlite3.connect("file:" + cairn_loci_writer.quote(os.path.abspath(db_path).replace("\\", "/")) + "?mode=ro", uri=True)
    try:
        check = [row[0] for row in conn.execute("pragma quick_check").fetchall()]
        if check != ["ok"]:
            return f"quick_check: {'; '.join(str(c) for c in check)[:120]}"
        if conn.execute("select count(*) from projects").fetchone()[0] < 1:
            return "no projects in the database"
        return None
    finally:
        conn.close()


def _retract_project(pid: str, ledger: str, resolve: Callable[..., Any], labels: str, reason: str,
                     now: Callable[[], float], facts: Optional[list] = None) -> dict:
    """Router labels first (idempotent tombstones), then the Loci findings: a crash between the two leaves the
    ledger still listing the facts, so the next pass finishes the labels and findings both."""
    gone_labels = cairn_labeller.retract_labels(pid, labels, reason, facts=facts, now=now())
    done = cairn_loci_writer.retract(ledger, resolve, project=pid, reason=reason, fact_ids=facts, now=now)
    return {"facts": done["facts"], "findings": len(done["findings"]), "labels": len(gone_labels["retracted"])}


def _reconcile_deleted(pid: str, project: dict, ledger: str, labels: str, resolve: Callable[..., Any],
                       st: dict, healthy: bool, now: Callable[[], float], summary: dict) -> None:
    """Retract the findings and labels of a fact that is genuinely gone from a finished project. Genuinely gone =
    the collection ran and succeeded, the database passes quick_check, the project is present and finished with
    other facts still in it, fewer than half of its stored facts vanished at once, and the fact was absent in two
    healthy passes at least RETRACT_DEBOUNCE_S apart. A pass that is not healthy neither counts nor clears."""
    if not healthy or not os.path.exists(ledger):
        return
    stored = cairn_loci_writer._load_ledger(ledger)
    if stored["pending_resolve"]:                              # an earlier retraction died between plan and resolve
        cairn_loci_writer.retract(ledger, resolve, project=pid, reason="finishing an earlier retraction",
                                  fact_ids=[], now=now)
    tracked = set(stored["facts"]) | set(stored["grades"])
    absent = st.setdefault("absent", {})
    gone = {f for f in tracked if f not in project["facts"]}
    for fact in list(absent):
        if fact not in gone:
            del absent[fact]                                   # it came back (or was retracted): start over
    if not gone:
        st.pop("absent", None)
        return
    others = [f for f in project["facts"] if f not in ("origin", "goal")]
    if not others or (len(tracked) >= 2 and len(gone) / len(tracked) > RETRACT_MASS_LOSS):
        summary.setdefault("retract_blocked", {})[pid] = sorted(gone)
        summary["errors"].append(f"{pid}: {len(gone)} of {len(tracked)} stored facts vanished at once; "
                                 "not retracting (looks like a bad read, check Cairn)")
        return
    ready = []
    for fact in sorted(gone):
        seen = absent.get(fact)
        if seen is None:
            absent[fact] = {"first": now(), "passes": 1}
        else:
            seen["passes"] = seen.get("passes", 1) + 1
            if seen["passes"] >= 3 and now() - seen["first"] >= RETRACT_DEBOUNCE_S:
                ready.append(fact)
    if ready:
        done = _retract_project(pid, ledger, resolve, labels, "fact deleted in Cairn (absent in two healthy passes)",
                                now, facts=ready)
        for fact in ready:
            absent.pop(fact, None)
        summary["projects"][pid].setdefault("retracted", []).append({"why": "fact deleted", **done})
    if not absent:
        st.pop("absent", None)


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


def _label_block(grader: dict) -> Optional[str]:
    """Why this policy grader's grades may not become router labels, or None."""
    if not grader.get("lock") or not grader.get("sha256"):
        return "it names no lock and sha256"
    try:
        sealed = load_grader(grader["lock"], grader["sha256"])
    except GateError as exc:
        return str(exc)
    here = os.path.normcase(os.path.abspath(sealed.path))
    if here not in {os.path.normcase(os.path.abspath(str(a))) for a in grader["argv"]}:
        return "its argv does not run the locked file"
    return sealed.why_not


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
                graded[fact] = {**grade, "grader": grader["name"]}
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
    blocked: dict = {}
    for grader in policy["graders"]:                 # two graders of one name: one that does not qualify blocks both
        blocked[grader["name"]] = blocked.get(grader["name"]) or _label_block(grader)
    # a grader that starts to qualify changes the hash, so its projects are looked at again and get their labels
    policy_hash = _sha(json.dumps([policy, blocked] if None in blocked.values() else policy, sort_keys=True))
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
            loci_down = False
            if start is not None:
                try:
                    start()
                except Exception as exc:
                    summary["errors"].append(f"Loci unreachable: {exc!r}"[:300])
                    projects = []
                    loci_down = True
            bad = None
            try:
                bad = _db_unhealthy(db)
            except Exception as exc:
                bad = f"{type(exc).__name__}: {exc}"[:120]
            if start is not None and not projects:
                bad = bad or "Loci unreachable"
            if collect_cmd and summary["collected"] is not True:
                bad = bad or "the collector did not succeed this pass"
            if not projects:
                bad = bad or "no projects read"
            healthy = bad is None
            summary["retraction_allowed"] = healthy
            if not healthy:
                summary["retraction_blocked_because"] = bad
            labels_path = os.path.join(learn_dir, "labels.jsonl")
            for gone_project in [] if loci_down else sorted(p for p in (os.path.splitext(n)[0] for n in (
                    os.listdir(os.path.join(workdir, "ledgers")) if os.path.isdir(os.path.join(workdir, "ledgers")) else []))
                    if p not in {_safe(q["id"]) for q in projects}):
                summary.setdefault("projects_missing", []).append(gone_project)    # never retracted: a vanished read
                try:
                    has_facts = cairn_loci_writer._load_ledger(os.path.join(workdir, "ledgers", f"{gone_project}.json"))["facts"]
                except Exception as exc:
                    summary["errors"].append(f"{gone_project}: ledger unreadable: {type(exc).__name__}: {exc}"[:400])
                    continue
                if has_facts:
                    summary["errors"].append(f"{gone_project}: in the ledgers but not in the database; nothing retracted")
            for project in projects:
                pid = project["id"]
                ledger = os.path.join(workdir, "ledgers", f"{_safe(pid)}.json")
                st_open = state["projects"].get(pid)
                if st_open and st_open.get("absent"):
                    for fact in [f for f in st_open["absent"] if f in project["facts"]]:
                        del st_open["absent"][fact]                # seen again, whatever the status: start over
                if project["status"] not in FINISHED:
                    summary["unfinished"].append(pid)
                    try:
                        held = os.path.exists(ledger) and cairn_loci_writer._load_ledger(ledger)
                        # an open project's free-text facts are work in progress: only its title, origin and goal count
                        why = held and (held["facts"] or held["grades"] or held["pending_resolve"]) and restricted_reason(
                            policy, project["title"], project["facts"].get("origin", ""), project["facts"].get("goal", ""),
                            project_id=pid)
                        if why and healthy:
                            try:
                                done = _retract_project(pid, ledger, resolve, labels_path,
                                                        f"project became restricted ({why})"[:300], now)
                                summary["projects"][pid] = {"result": "unfinished", "retracted": [{"why": "restricted", **done}]}
                            except Exception as exc:
                                summary["errors"].append(f"{pid}: retraction failed: {type(exc).__name__}: {exc}"[:400])
                        elif why:
                            summary["errors"].append(f"{pid}: restricted while open; retraction waits: {bad}")
                        elif held and held["pending_resolve"] and healthy:
                            cairn_loci_writer.retract(ledger, resolve, project=pid, reason="finishing an earlier retraction",
                                                      fact_ids=[], now=now)
                    except Exception as exc:
                        summary["errors"].append(f"{pid}: ledger check failed: {type(exc).__name__}: {exc}"[:400])
                    continue
                fp = _fingerprint(project, policy_hash)
                prior = state["projects"].get(pid) or {}
                if prior.get("fingerprint") == fp and prior.get("result") in ("written", "denied"):
                    summary["projects"][pid] = {"result": "unchanged", "was": prior["result"]}
                    ledger = os.path.join(workdir, "ledgers", f"{_safe(pid)}.json")
                    try:
                        if prior.get("retract_pending"):                # denied earlier, retraction not finished
                            if healthy:
                                done = _retract_project(pid, ledger, resolve, labels_path, "project is restricted",
                                                        now)
                                summary["projects"][pid]["retracted"] = [{"why": "restricted", **done}]
                                prior.pop("retract_pending", None)
                            else:
                                summary["projects"][pid]["warning"] = f"restricted; retraction waits: {bad}"
                                summary["errors"].append(f"{pid}: denied after earlier write; retraction waits: {bad}")
                        _reconcile_deleted(pid, project, ledger, labels_path, resolve, prior, healthy, now, summary)
                    except Exception as exc:
                        summary["projects"][pid].update(result="error", error=f"{type(exc).__name__}: {exc}"[:400])
                        summary["errors"].append(f"{pid}: {summary['projects'][pid]['error']}")
                    state["projects"][pid] = prior
                    _save_json(state_path, state)
                    continue
                entry: dict = {"result": None}
                summary["projects"][pid] = entry
                try:
                    others = "\n".join(d or "" for f, d in project["facts"].items() if f not in ("origin", "goal"))
                    reason = restricted_reason(policy, project["title"], project["facts"].get("origin", ""),
                                               project["facts"].get("goal", ""), others, project_id=pid)
                    if reason:
                        entry.update(result="denied", reason=reason)
                        ledger = os.path.join(workdir, "ledgers", f"{_safe(pid)}.json")
                        if os.path.exists(ledger):
                            if healthy:
                                done = _retract_project(pid, ledger, resolve, labels_path,
                                                        f"project became restricted ({reason})"[:300], now)
                                entry["retracted"] = [{"why": "restricted", **done}]
                            else:
                                entry["warning"] = f"restricted; retraction waits: {bad}"
                                summary["errors"].append(f"{pid}: denied after earlier write; retraction waits: {bad}")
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
                                policy, p["title"], "", "", "\n".join(f["description"] for f in facts),
                                project_id=p["id"]))
                        entry.update(result="written", facts_stored=len(wrote["stored"]),
                                     facts_existing=len(wrote["existing"]), grades_stored=len(wrote["grades_stored"]),
                                     ungraded=sorted(f for f in project["facts"] if f not in graded
                                                     and f not in ("origin", "goal")))
                        shut = sorted({f"{g['grader']}: {blocked[g['grader']]}" for g in graded.values()
                                       if blocked[g["grader"]]})
                        quality = {f: g["quality"] for f, g in graded.items() if not blocked[g["grader"]]}
                        if shut:
                            entry["labels"] = "not from this grader: " + "; ".join(shut)
                        if quality and os.path.exists(sessions):
                            labelled = cairn_labeller.run(
                                db, sessions, "", learn_dir, include_unattested=bool(policy["label_unattested"]),
                                grades=cairn_labeller.check_grades(pid, quality))
                            entry["labels_new"] = labelled["labels_new"]
                            entry["labels_regrade_ignored"] = len(labelled["labels_regrade_ignored"])
                            if labelled["labels_regrade_ignored"]:
                                entry["warning"] = "a fact's grade changed after its label was written; the router keeps the old label"
                        elif quality:
                            entry["labels"] = "no session map yet"
                    state["projects"][pid] = {"fingerprint": fp, "result": entry["result"], "at": now()}
                    if prior.get("absent"):
                        state["projects"][pid]["absent"] = prior["absent"]
                    if entry["result"] == "written":
                        _reconcile_deleted(pid, project, os.path.join(workdir, "ledgers", f"{_safe(pid)}.json"),
                                           labels_path, resolve, state["projects"][pid], healthy, now, summary)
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
