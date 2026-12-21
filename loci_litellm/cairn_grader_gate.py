"""Which grader may be trusted: the one gate in front of claim promotion and router labels.

A grader is chosen by the exact sha256 of its file, looked up in a lock file (`graders.lock`, written when a grader is
sealed). Its grades may always be RECORDED. They may promote a claim or make a router label only when the grader
qualifies, and it qualifies only when all of this holds:

  * the lock has exactly one entry with that sha256, and the file beside the lock still has it;
  * the entry is sealed: `validated` says every true row passed and every planted false row failed ("54/54");
  * the entry records an outside attack round on this very file that found no wrong pass:

        "attack_round": {"result": "passed", "wrong_passes": 0, "grader_sha256": "<the entry's sha256>",
                         "by": "<who attacked>", "author": "<who built the grader>",
                         "report": "attack_v7.md", "report_sha256": "<sha256 of that file, beside the lock>"}

    `by` and `author` must differ: three graders passed their authors' checks and then leaked under outside attack;
  * the sha256 is not in KNOWN_WRONG_PASSES. No lock entry can lift that.

Anything missing, malformed or different means "does not qualify", with the reason in words.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Optional

__all__ = ["GateError", "Grader", "KNOWN_WRONG_PASSES", "load_grader", "revoked", "sha_gate"]

KNOWN_WRONG_PASSES = {
    "4499a9226ca6eb40bf4d058eb1538b525d8b55aa3b8aa7eaa7dc8a758f248e0d": "v1 is superseded (false fails on units and formats)",
    "7604d06365253a224cd4a4bbd63bcbe3e5c7799cfc8f5c2dab604a232a5ef2cf": "v2 passes a value bound to the wrong symbol",
    "7069f88b7ea9a5711bee9ba8558966d9f036e887c8053f3de10a9df3dc2f1da7": "v3 has wrong passes found by later attack rounds",
    "b7634bfc3c6fa0e19035be5024225fb0b4d27e6a7d00fe910dc9154f38485fd1": "v6 failed its attack round (case-folded strings)",
}
_SHA = re.compile(r"[0-9a-f]{64}")
_FULL = re.compile(r"([1-9]\d*)/(\d+)")


class GateError(ValueError):
    """The lock or the grader file cannot be used at all: nothing may be graded with it."""


@dataclass(frozen=True)
class Grader:
    name: str
    path: str
    sha256: str
    claim_kinds: tuple
    snapshot_tree: Optional[str]
    why_not: Optional[str]          # None: qualifies. Otherwise why its grades are recorded only

    @property
    def qualifies(self) -> bool:
        return self.why_not is None


def _file_sha(path: str) -> str:
    try:
        with open(path, "rb") as handle:
            return hashlib.sha256(handle.read()).hexdigest()
    except OSError as exc:
        raise GateError(f"cannot read {path}: {type(exc).__name__}") from exc


def _load_lock(lock_path: str) -> dict:
    try:
        with open(lock_path, encoding="utf-8-sig") as handle:
            lock = json.load(handle)
    except (OSError, ValueError) as exc:
        raise GateError(f"cannot read the grader lock {lock_path}: {type(exc).__name__}") from exc
    if not isinstance(lock, dict) or not isinstance(lock.get("graders"), dict):
        raise GateError(f"the grader lock {lock_path} has no 'graders' object")
    return lock


def _why_not(entry: dict, sha: str, folder: str) -> Optional[str]:
    if sha in KNOWN_WRONG_PASSES:
        return f"known wrong passes: {KNOWN_WRONG_PASSES[sha]}"
    sealed = entry.get("validated")
    for key in ("true_pass", "planted_false_fail"):
        m = _FULL.fullmatch(str(sealed.get(key))) if isinstance(sealed, dict) else None
        if not m or m[1] != m[2]:
            return f"not sealed: validated.{key} must be a full score such as 54/54"
    attack = entry.get("attack_round")
    if not isinstance(attack, dict):
        return "no outside attack round is recorded in the lock"
    if attack.get("result") != "passed" or type(attack.get("wrong_passes")) is not int or attack["wrong_passes"] != 0:
        return "the outside attack round did not pass with 0 wrong passes"
    if attack.get("grader_sha256") != sha:
        return "the attack round was run on a different file"
    by, author = (attack.get(k).strip().lower() if isinstance(attack.get(k), str) else "" for k in ("by", "author"))
    if not by or not author or by == author:
        return "the attack round must name an attacker other than the author"
    report = attack.get("report")
    if not isinstance(report, str) or not report or os.path.basename(report) != report:
        return "the attack round names no report file beside the lock"
    try:
        same = _file_sha(os.path.join(folder, report)) == attack.get("report_sha256")
    except GateError:
        same = False
    return None if same else "the attack report is missing or its sha256 differs"


def load_grader(lock_path: str, sha256: str) -> Grader:
    """The grader with this exact sha256. Raises GateError when there is none, or its file changed."""
    if not isinstance(sha256, str) or not _SHA.fullmatch(sha256):
        raise GateError("the grader must be named by its full lower-case sha256")
    lock = _load_lock(lock_path)
    names = [n for n, e in lock["graders"].items() if isinstance(e, dict) and e.get("sha256") == sha256]
    if len(names) != 1:
        raise GateError(f"{len(names)} lock entries have sha256 {sha256[:12]}, expected 1")
    name, folder = names[0], os.path.dirname(os.path.abspath(lock_path))
    if os.path.basename(name) != name:
        raise GateError(f"lock entry {name!r} is not a plain file name")
    path = os.path.join(folder, name)
    if _file_sha(path) != sha256:
        raise GateError(f"{name} does not have the sha256 its lock entry states")
    entry = lock["graders"][name]
    return Grader(name, path, sha256, tuple(entry.get("claim_kinds") or ()), lock.get("snapshot_tree"),
                  _why_not(entry, sha256, folder))


def revoked(lock_path: str, sha256: str) -> Optional[str]:
    """Why grades this grader already earned must be taken back, or None. Only an explicit statement counts: a known
    wrong pass, or a lock entry whose attack round is not `passed` or lists wrong passes. A missing file, report or entry is not one,
    because taking a router label back cannot be undone."""
    lock = _load_lock(lock_path)
    if sha256 in KNOWN_WRONG_PASSES:
        return f"known wrong passes: {KNOWN_WRONG_PASSES[sha256]}"
    for entry in lock["graders"].values():
        if isinstance(entry, dict) and entry.get("sha256") == sha256:
            attack = entry.get("attack_round")
            if not isinstance(attack, dict) or attack.get("result") != "passed" or attack.get("wrong_passes"):
                return "the lock no longer records a passed attack round"
    return None


def sha_gate(lock_path: str) -> Callable[[Any], Optional[str]]:
    """A function: grader sha256 -> why its grades may not promote or label, or None when they may.
    An unreadable lock raises GateError here, so a broken lock never reads as a verdict on a grader."""
    _load_lock(lock_path)

    def gate(sha256: Any) -> Optional[str]:
        try:
            return load_grader(lock_path, sha256).why_not
        except GateError as exc:
            return str(exc)
    return gate
