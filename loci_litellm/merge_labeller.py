"""Offline merge labeller: the router learns from merged PRs.

A caller that works on a pull request sends `x-loci-session: <owner/repo>@<branch>` and its role as
`x-loci-task-class` (build, review, scan, chat). The colony router records the salted session hash on every
shadow row (raw session ids are never written). This labeller asks GitHub which PRs merged since the last run
(`gh pr list --state merged`, per-repo high-water mark), hashes each PR's `<repo>@<headRefName>` the same way,
and finds the outcome rows of that session (an outcome row without a session hash takes the one of its
decision row). Only rows of a client the proxy's governor verified (`attested_client` on the outcome row; the router
copies the decision's attestation onto it) count: session and task class are caller claims, and an unverified caller must not be able to
earn labels for a branch that is about to merge. For every (session, task class, tier, arm) with at least one
successful attested call made before the merge it emits ONE label with quality 1.0: credit by role, not per call, so an arm used 40 times as a builder
gets one label, the same as an arm used once. Rows without a session are never labelled. A PR closed without
merging gives no label unless `--label-unmerged`, which labels its roles 0.0.

Labels are appended to `<LOCI_ROUTER_LEARN_DIR>/labels.jsonl` with a deterministic `label_id` (sha256 of
source, repo, PR number, session hash, task class, tier and arm), so a rerun, or a run after the state file
was lost, appends nothing it already wrote. The router replays that file at start and tails it while running
(colony_router.LabelFeed). `--dry-run` reads everything and writes nothing.

    python -m loci_litellm.merge_labeller --repo rjmendez/loci --repo rjmendez/loci-litellm [--dry-run]

Repos also come from LOCI_ROUTER_LABEL_REPOS (comma separated); the learn dir from LOCI_ROUTER_LEARN_DIR.
Owner and repo are case-folded (callers send them lower case); the branch is not. A PR from a fork has a head
branch in another repo, so `<repo>@<headRefName>` names a session no caller of this repo used: it never matches.
Only shadow_rows.jsonl and its one rotation (.1) exist; a PR merged before the oldest row read is counted in
`prs_before_oldest_row` (its rows may have rotated away), not labelled.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from typing import Any, Callable, Iterable, Optional

from loci_litellm.colony_router import DEFAULT_SALT, LABELS_FILE, ROWS_FILE, session_hash
from loci_litellm.fileutil import append_line

STATE_FILE = "merge_labeller_state.json"
GH_FIELDS = "number,headRefName,mergedAt,closedAt,mergeCommit"
GH_TIMEOUT_S = 60
DEFAULT_LIMIT = 100

__all__ = ["LABELS_FILE", "STATE_FILE", "GhError", "gh_fetch", "run", "main"]


class GhError(RuntimeError):
    """`gh pr list` failed or answered something that is not a JSON list."""


def gh_fetch(repo: str, state: str, limit: int, runner: Callable[..., Any] = subprocess.run) -> list:
    """PRs of `repo` in `state` (merged | closed), newest first, as `gh pr list --json` returns them."""
    argv = ["gh", "pr", "list", "--repo", repo, "--state", state, "--limit", str(limit), "--json", GH_FIELDS]
    try:
        proc = runner(argv, capture_output=True, text=True, encoding="utf-8", timeout=GH_TIMEOUT_S)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GhError(f"gh pr list --repo {repo} failed: {exc!r}") from exc
    if proc.returncode != 0:
        raise GhError(f"gh pr list --repo {repo} failed ({proc.returncode}): {(proc.stderr or '').strip()[:300]}")
    try:
        prs = json.loads(proc.stdout or "[]")
    except ValueError as exc:
        raise GhError(f"gh pr list --repo {repo} failed: not JSON ({exc})") from exc
    if not isinstance(prs, list):
        raise GhError(f"gh pr list --repo {repo} failed: expected a list, got {type(prs).__name__}")
    return prs


def _epoch(iso: Optional[str]) -> Optional[float]:
    if not iso:
        return None
    try:
        return datetime.fromisoformat(str(iso).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _rows(paths: Iterable[str], stats: dict) -> Iterable[dict]:
    for path in paths:
        try:
            handle = open(path, encoding="utf-8")
        except FileNotFoundError:
            continue
        with handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    stats["rows_invalid"] += 1
                    continue
                if isinstance(row, dict):
                    yield row


def role_usage(paths: Iterable[str], stats: dict) -> dict:
    """{session_hash: {(task_class, tier, arm): [(ts, ok), ...]}} from the outcome rows of every session."""
    decisions: dict = {}
    outcomes: list = []
    for row in _rows(paths, stats):
        stats["rows_read"] += 1
        if isinstance(row.get("ts"), (int, float)):
            oldest = stats.get("rows_oldest_ts")
            stats["rows_oldest_ts"] = row["ts"] if oldest is None else min(oldest, row["ts"])
        kind = row.get("kind")
        if kind == "decision":
            if row.get("decision_id"):
                decisions[row["decision_id"]] = row
            if not row.get("session_hash"):
                stats["rows_without_session"] += 1
        elif kind == "outcome":
            outcomes.append(row)
    usage: dict = {}
    for row in outcomes:
        decision = decisions.get(row.get("decision_id")) or {}
        shash = row.get("session_hash") or decision.get("session_hash") or ""
        if not shash:
            stats["rows_without_session"] += 1
            continue
        if not row.get("attested_client"):   # the router copies the decision's onto the outcome
            stats["rows_unattested"] += 1
            continue
        arm = row.get("arm")
        if not isinstance(arm, str) or not arm:
            continue
        task_class = str(row.get("task_class") or decision.get("task_class") or "unclassified")
        tier = str(row.get("tier") or decision.get("tier") or "-")
        ts = row.get("ts") if isinstance(row.get("ts"), (int, float)) else None
        usage.setdefault(shash, {}).setdefault((task_class, tier, arm), []).append((ts, bool(row.get("ok"))))
    return usage


def label_id(source: str, repo: str, number: Any, shash: str, task_class: str, tier: str, arm: str) -> str:
    key = "\x00".join(["merge-label-v1", source, repo, str(number), shash, task_class, tier, arm])
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def labels_for_pr(repo: str, pr: dict, usage: dict, *, source: str, salt: str) -> list:
    """One label per role of the PR's session: quality 1.0 for a merge, 0.0 for a closed-unmerged PR."""
    branch = pr.get("headRefName")
    if not branch:
        return []
    shash = session_hash(f"{repo.lower()}@{branch}", salt)
    ended_iso = pr.get("mergedAt") if source == "merged" else pr.get("closedAt")
    ended = _epoch(ended_iso)
    commit = pr.get("mergeCommit") if isinstance(pr.get("mergeCommit"), dict) else {}
    out = []
    for (task_class, tier, arm), calls in sorted(usage.get(shash, {}).items()):
        before = [ok for ts, ok in calls if ended is None or ts is None or ts <= ended]
        if not any(before):
            continue
        out.append({
            "label_id": label_id(source, repo, pr.get("number"), shash, task_class, tier, arm),
            "kind": "merge_label", "source": source, "repo": repo.lower(), "pr": pr.get("number"), "branch": branch,
            "ended_at": ended_iso, "merge_commit": commit.get("oid") if source == "merged" else None,
            "session_hash": shash, "task_class": task_class, "tier": tier, "arm": arm,
            "quality": 1.0 if source == "merged" else 0.0, "calls": len(before),
        })
    return out


def _existing_ids(path: str) -> set:
    ids: set = set()
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if isinstance(item, dict) and item.get("label_id"):
                    ids.add(item["label_id"])
    except FileNotFoundError:
        pass
    return ids


def _load_state(path: str) -> dict:
    try:
        with open(path, encoding="utf-8") as handle:
            state = json.load(handle)
    except (FileNotFoundError, ValueError):
        return {"version": 1, "repos": {}}
    if not isinstance(state, dict) or not isinstance(state.get("repos"), dict):
        return {"version": 1, "repos": {}}
    return state


def run(
    repos: list, learn_dir: str, *, fetch: Callable[[str, str, int], list] = gh_fetch, dry_run: bool = False,
    label_unmerged: bool = False, rows: Optional[list] = None, labels_path: Optional[str] = None,
    state_path: Optional[str] = None, limit: int = DEFAULT_LIMIT, salt: str = DEFAULT_SALT,
) -> dict:
    """Label the roles of PRs that ended since the high-water mark. Returns a summary; with dry_run the
    summary holds every label that would have been written, and no file is touched."""
    repos = [str(r).lower() for r in repos]      # one spelling for the fetch, the label ids and the high-water key
    rows = rows or [os.path.join(learn_dir, ROWS_FILE + ".1"), os.path.join(learn_dir, ROWS_FILE)]
    labels_path = labels_path or os.path.join(learn_dir, LABELS_FILE)
    state_path = state_path or os.path.join(learn_dir, STATE_FILE)
    stats = {"rows_read": 0, "rows_invalid": 0, "rows_without_session": 0, "rows_unattested": 0,
             "rows_oldest_ts": None}
    usage = role_usage(rows, stats)
    existing = _existing_ids(labels_path)
    state = _load_state(state_path)
    summary: dict = {"dry_run": dry_run, "repos": list(repos), "prs_merged": 0, "prs_closed_unmerged": 0, "prs_before_oldest_row": 0,
                     "sessions_with_rows": len(usage), "labels_new": 0, "labels_existing": 0, "labels": [],
                     "errors": {}, **stats}
    sources = [("merged", "mergedAt")] + ([("closed", "closedAt")] if label_unmerged else [])
    for repo in repos:
        marks = dict(state["repos"].get(repo) or {})
        try:
            for source, field in sources:
                mark = _epoch(marks.get(source))
                newest = marks.get(source)
                for pr in fetch(repo, source, limit):
                    ended = _epoch(pr.get(field))
                    if ended is None or (source == "closed" and pr.get("mergedAt")):
                        continue
                    if mark is not None and ended <= mark:
                        continue
                    summary["prs_merged" if source == "merged" else "prs_closed_unmerged"] += 1
                    if stats["rows_oldest_ts"] is None or ended < stats["rows_oldest_ts"]:
                        summary["prs_before_oldest_row"] += 1
                        continue
                    if newest is None or ended > (_epoch(newest) or 0):
                        newest = pr.get(field)
                    for item in labels_for_pr(repo, pr, usage, source=source, salt=salt):
                        if item["label_id"] in existing:
                            summary["labels_existing"] += 1
                            continue
                        existing.add(item["label_id"])
                        summary["labels"].append(item)
                if newest:
                    marks[source] = newest
        except GhError as exc:
            summary["errors"][repo] = str(exc)
            continue
        state["repos"][repo] = marks
    summary["labels_new"] = len(summary["labels"])
    if not dry_run:
        now = time.time()
        for item in summary["labels"]:
            append_line(labels_path, json.dumps({**item, "ts": now}, separators=(",", ":"), sort_keys=True))
        os.makedirs(os.path.dirname(state_path) or ".", exist_ok=True)
        tmp = state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(state, handle, sort_keys=True)
        os.replace(tmp, state_path)
    return summary


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m loci_litellm.merge_labeller", description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", action="append", default=[], help="owner/repo (repeatable); else LOCI_ROUTER_LABEL_REPOS")
    parser.add_argument("--learn-dir", default=os.environ.get("LOCI_ROUTER_LEARN_DIR", ""))
    parser.add_argument("--rows", action="append", default=None, help="shadow rows file (repeatable)")
    parser.add_argument("--labels", default=None, help="labels file (default <learn-dir>/labels.jsonl)")
    parser.add_argument("--state", default=None, help="high-water mark file")
    parser.add_argument("--dry-run", action="store_true", help="read everything, write nothing")
    parser.add_argument("--label-unmerged", action="store_true", help="label closed-unmerged PRs with quality 0")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="PRs per repo and state to ask gh for")
    parser.add_argument("--salt", default=DEFAULT_SALT, help="session hash salt (the router's)")
    args = parser.parse_args(argv)
    repos = args.repo or [r.strip() for r in os.environ.get("LOCI_ROUTER_LABEL_REPOS", "").split(",") if r.strip()]
    if not repos:
        print("merge_labeller: no repo (pass --repo or set LOCI_ROUTER_LABEL_REPOS)", file=sys.stderr)
        return 2
    if not args.learn_dir and not (args.rows and args.labels):
        print("merge_labeller: no learn dir (pass --learn-dir or set LOCI_ROUTER_LEARN_DIR)", file=sys.stderr)
        return 2
    summary = run(repos, args.learn_dir, fetch=gh_fetch, dry_run=args.dry_run, label_unmerged=args.label_unmerged,
                  rows=args.rows, labels_path=args.labels, state_path=args.state, limit=args.limit, salt=args.salt)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
