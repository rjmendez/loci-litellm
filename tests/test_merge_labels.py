"""The router learns from merges: shadow rows carry the session, the offline labeller turns a merged PR's
session into one quality label per (session, task class, arm, tier), and the router replays and ingests
those labels into the same cells as the per-call quality."""
from __future__ import annotations

import asyncio
import json
import os
import random
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pytest

from loci_litellm import client_keys
from loci_litellm import colony_router as cr
from loci_litellm import merge_labeller as ml
from loci_litellm.colony_router import CellStore, ColonyRouter, LabelFeed, LociColonyRouter, RouteRequest, ShadowRecorder


@pytest.fixture(autouse=True)
def _fresh_attestations(monkeypatch) -> None:
    """Each test attests into its own record: no governor ids leak between tests."""
    monkeypatch.setattr(client_keys, "_ATTESTED", OrderedDict())


# LiteLLM writes its own route (the ASGI scope path) into the field it uses for the proxy's metadata; only that
# field is trusted (proxy_meta.trusted).
CHAT_ROUTE = {"user_api_key_request_route": "/chat/completions"}
MESSAGES_ROUTE = {"user_api_key_request_route": "/v1/messages"}


def deployment(name: str, provider: str) -> dict:
    info = {"input_cost_per_token": 0.000001, "output_cost_per_token": 0.000002}
    return {"model_name": name, "litellm_params": {"model": f"{provider}/{name}-impl"}, "model_info": info}


MODEL_LIST = [deployment("arm-a", "prov-a"), deployment("arm-b", "prov-b"), deployment("arm-c", "prov-c")]
REPO = "rjmendez/loci"
MERGED_BRANCH = "feat/merged-work"
UNMERGED_BRANCH = "feat/abandoned-work"
MERGED_SESSION = f"{REPO}@{MERGED_BRANCH}"
UNMERGED_SESSION = f"{REPO}@{UNMERGED_BRANCH}"
MERGED_AT = "2026-12-17T12:00:00Z"
MERGED_TS = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc).timestamp()
CLOSED_AT = "2026-12-17T13:00:00Z"
T0 = MERGED_TS - 3600.0


class Clock:
    def __init__(self, now: float = T0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def make_router(clock: Clock, rows_path: Path | None = None, **kw) -> ColonyRouter:
    defaults = dict(arms_fn=lambda: MODEL_LIST, rng=random.Random(1), thompson_rng=random.Random(2),
                    thompson_rate=0.0, clock=clock, cells=CellStore(min_n=1),
                    recorder=ShadowRecorder(path=str(rows_path) if rows_path else None))
    defaults.update(kw)
    return ColonyRouter(**defaults)


_CALLS = iter(range(1, 1_000_000))


def call(router: ColonyRouter, session: str, task_class: str, arm: str, ok: bool = True, tier: str = "-",
         attested: str = "loci-mcp") -> None:
    """One real decision + outcome through the router (the rows the labeller reads are the router's own).
    `attested` is the client the governor verified for the call ("" = none)."""
    call_id = f"call-{next(_CALLS)}"
    router.decide(RouteRequest(requested=arm, session_id=session, task_class=task_class, tier=tier, call_id=call_id,
                               attested=attested))
    router.observe_result(arm, ok, call_id=call_id, quality=1.0 if ok else 0.0)


@pytest.fixture
def learn(tmp_path: Path) -> Path:
    """Shadow rows from the real router: the merged session used 2 roles x 3 arms (arm-a 4 times as a builder),
    the abandoned session 1 role x 2 arms, and sessionless traffic used every arm in the scan role."""
    learn_dir = tmp_path / "learn"
    clock = Clock()
    router = make_router(clock, learn_dir / cr.ROWS_FILE)
    for task_class in ("build", "review"):
        for arm in ("arm-a", "arm-b", "arm-c"):
            for _ in range(4 if (task_class, arm) == ("build", "arm-a") else 1):
                call(router, MERGED_SESSION, task_class, arm)
                clock.now += 1.0
    for arm in ("arm-a", "arm-b"):
        call(router, UNMERGED_SESSION, "build", arm)
    for arm in ("arm-a", "arm-b", "arm-c"):
        call(router, "", "scan", arm)
    router.recorder.flush()
    return learn_dir


class FakeGh:
    """Recording stand-in for the `gh pr list` dependency (not the unit under test)."""

    def __init__(self, merged: list, closed: list | None = None) -> None:
        self.merged = merged
        self.closed = closed if closed is not None else list(merged)
        self.calls: list = []

    def __call__(self, repo: str, state: str, limit: int) -> list:
        self.calls.append((repo, state, limit))
        return [dict(p) for p in (self.merged if state == "merged" else self.closed)]


MERGED_PR = {"number": 41, "headRefName": MERGED_BRANCH, "mergedAt": MERGED_AT, "closedAt": MERGED_AT,
             "mergeCommit": {"oid": "a" * 40}}
UNMERGED_PR = {"number": 42, "headRefName": UNMERGED_BRANCH, "mergedAt": None, "closedAt": CLOSED_AT,
               "mergeCommit": None}


def gh() -> FakeGh:
    return FakeGh([MERGED_PR], [MERGED_PR, UNMERGED_PR])


def read_labels(learn_dir: Path) -> list:
    path = learn_dir / ml.LABELS_FILE
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def roles(labels: list) -> set:
    return {(l["session_hash"], l["task_class"], l["arm"], l["tier"], l["quality"], l["pr"]) for l in labels}


MERGED_HASH = cr.session_hash(MERGED_SESSION)
UNMERGED_HASH = cr.session_hash(UNMERGED_SESSION)
SIX = {(MERGED_HASH, tc, arm, "-", 1.0, 41) for tc in ("build", "review") for arm in ("arm-a", "arm-b", "arm-c")}


# --- (a) rows carry the session -----------------------------------------------------------------

def test_decision_and_outcome_rows_carry_session_hash_call_id_task_class_tier_and_arm() -> None:
    router = make_router(Clock())
    router.decide(RouteRequest(requested="arm-b", session_id=MERGED_SESSION, task_class="review", tier="t2",
                               call_id="c-1"))
    router.observe_result("arm-b", True, call_id="c-1", quality=1.0)
    decision, outcome = router.recorder.rows()
    assert (decision["kind"], decision["session_hash"], decision["call_id"], decision["task_class"], decision["tier"]) \
        == ("decision", MERGED_HASH, "c-1", "review", "t2")
    assert {k: outcome[k] for k in ("kind", "session_hash", "call_id", "task_class", "tier", "arm")} == {
        "kind": "outcome", "session_hash": MERGED_HASH, "call_id": "c-1", "task_class": "review", "tier": "t2",
        "arm": "arm-b"}


def test_a_call_without_a_session_records_an_empty_session_hash() -> None:
    router = make_router(Clock())
    router.decide(RouteRequest(requested="arm-b", task_class="review", call_id="c-2"))
    router.observe_result("arm-b", True, call_id="c-2", quality=1.0)
    assert [r["session_hash"] for r in router.recorder.rows()] == ["", ""]


def _success_kwargs(call_id: str, headers: dict | None) -> dict:
    params: dict = {"metadata": {"model_group": "arm-a"}}
    if headers is not None:
        params["proxy_server_request"] = {"headers": headers}
    return {"litellm_call_id": call_id, "litellm_params": params}


def test_an_outcome_with_no_pending_decision_takes_the_session_from_the_x_loci_session_header(monkeypatch) -> None:
    monkeypatch.setenv("LOCI_ROUTER_SHADOW", "1")
    callback = LociColonyRouter(make_router(Clock()))
    reply = type("R", (), {"choices": [type("C", (), {"message": type("M", (), {"content": "ok", "tool_calls": None})(),
                                                        "finish_reason": "stop"})()]})()
    asyncio.run(callback.async_log_success_event(
        _success_kwargs("orphan-1", {"X-Loci-Session": MERGED_SESSION, "x-loci-task-class": "build"}), reply, None, None))
    asyncio.run(callback.async_log_success_event(_success_kwargs("orphan-2", {}), reply, None, None))
    rows = callback.router.recorder.rows()
    assert [(r["call_id"], r["session_hash"], r["task_class"]) for r in rows] == [
        ("orphan-1", MERGED_HASH, "build"), ("orphan-2", "", "unclassified")]


# --- (b) the merge labeller ---------------------------------------------------------------------

def test_a_merged_session_with_two_roles_and_three_arms_gets_exactly_six_labels(learn: Path) -> None:
    fake = gh()
    summary = ml.run([REPO], str(learn), fetch=fake)
    labels = read_labels(learn)
    assert roles(labels) == SIX
    assert len(labels) == 6 and summary["labels_new"] == 6
    assert len({l["label_id"] for l in labels}) == 6
    assert {(l["repo"], l["merge_commit"], l["source"]) for l in labels} == {(REPO, "a" * 40, "merged")}
    assert fake.calls == [(REPO, "merged", 100)]


def test_an_arm_used_many_times_in_one_role_is_credited_once(learn: Path) -> None:
    ml.run([REPO], str(learn), fetch=gh())
    build_a = [l for l in read_labels(learn) if (l["task_class"], l["arm"]) == ("build", "arm-a")]
    assert [(l["calls"], l["quality"]) for l in build_a] == [(4, 1.0)]


def test_a_rerun_adds_no_labels_even_without_the_high_water_mark(learn: Path) -> None:
    ml.run([REPO], str(learn), fetch=gh())
    first = (learn / ml.LABELS_FILE).read_bytes()
    again = ml.run([REPO], str(learn), fetch=gh())
    assert (again["labels_new"], again["prs_merged"]) == (0, 0)       # the high-water mark skipped the PR
    (learn / ml.STATE_FILE).unlink()
    without_state = ml.run([REPO], str(learn), fetch=gh())
    assert (without_state["labels_new"], without_state["labels_existing"], without_state["prs_merged"]) == (0, 6, 1)
    assert (learn / ml.LABELS_FILE).read_bytes() == first


def test_label_ids_are_deterministic_across_learn_dirs(learn: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (other / cr.ROWS_FILE).write_bytes((learn / cr.ROWS_FILE).read_bytes())
    ml.run([REPO], str(learn), fetch=gh())
    ml.run([REPO], str(other), fetch=gh())
    assert sorted(l["label_id"] for l in read_labels(learn)) == sorted(l["label_id"] for l in read_labels(other))


def test_a_closed_unmerged_pr_gives_no_label_by_default(learn: Path) -> None:
    fake = gh()
    ml.run([REPO], str(learn), fetch=fake)
    assert UNMERGED_HASH not in {l["session_hash"] for l in read_labels(learn)}
    assert [c[1] for c in fake.calls] == ["merged"]


def test_with_label_unmerged_a_closed_unmerged_pr_gives_quality_zero_for_its_roles(learn: Path) -> None:
    fake = gh()
    summary = ml.run([REPO], str(learn), fetch=fake, label_unmerged=True)
    labels = read_labels(learn)
    assert roles(labels) == SIX | {(UNMERGED_HASH, "build", arm, "-", 0.0, 42) for arm in ("arm-a", "arm-b")}
    assert {l["source"] for l in labels if l["pr"] == 42} == {"closed"}
    assert (summary["labels_new"], summary["prs_closed_unmerged"]) == (8, 1)
    assert [c[1] for c in fake.calls] == ["merged", "closed"]


def test_rows_without_a_session_are_never_labelled(learn: Path) -> None:
    ml.run([REPO], str(learn), fetch=gh(), label_unmerged=True)
    assert "scan" not in {l["task_class"] for l in read_labels(learn)}
    assert ml.run([REPO], str(learn), fetch=gh())["rows_without_session"] == 6   # 3 decisions + 3 outcomes


def test_the_same_scan_traffic_is_labelled_once_it_carries_the_merged_session(learn: Path) -> None:
    clock = Clock(T0 + 100)
    router = make_router(clock, learn / cr.ROWS_FILE)
    call(router, MERGED_SESSION, "scan", "arm-c")
    router.recorder.flush()
    ml.run([REPO], str(learn), fetch=gh())
    assert (MERGED_HASH, "scan", "arm-c", "-", 1.0, 41) in roles(read_labels(learn))


def test_an_arm_whose_every_call_in_the_role_failed_is_not_credited(tmp_path: Path) -> None:
    learn = tmp_path / "learn"
    router = make_router(Clock(), learn / cr.ROWS_FILE)
    call(router, MERGED_SESSION, "build", "arm-a", ok=False)
    call(router, MERGED_SESSION, "build", "arm-b", ok=False)
    call(router, MERGED_SESSION, "build", "arm-b", ok=True)
    router.recorder.flush()
    ml.run([REPO], str(learn), fetch=gh())
    assert roles(read_labels(learn)) == {(MERGED_HASH, "build", "arm-b", "-", 1.0, 41)}


def test_calls_after_the_merge_are_not_credited_to_it(tmp_path: Path) -> None:
    learn = tmp_path / "learn"
    clock = Clock(MERGED_TS + 60)
    router = make_router(clock, learn / cr.ROWS_FILE)
    call(router, MERGED_SESSION, "build", "arm-a")
    clock.now = MERGED_TS - 60
    call(router, MERGED_SESSION, "build", "arm-b")
    router.recorder.flush()
    ml.run([REPO], str(learn), fetch=gh())
    assert roles(read_labels(learn)) == {(MERGED_HASH, "build", "arm-b", "-", 1.0, 41)}


def test_dry_run_writes_nothing_and_reports_the_labels_it_would_write(learn: Path) -> None:
    before = sorted(p.name for p in learn.iterdir())
    summary = ml.run([REPO], str(learn), fetch=gh(), dry_run=True)
    assert sorted(p.name for p in learn.iterdir()) == before == [cr.ROWS_FILE]
    assert roles(summary["labels"]) == SIX
    assert (summary["labels_new"], summary["dry_run"]) == (6, True)


def test_a_real_run_writes_the_labels_and_the_high_water_mark(learn: Path) -> None:
    ml.run([REPO], str(learn), fetch=gh())
    assert sorted(p.name for p in learn.iterdir()) == sorted([cr.ROWS_FILE, ml.LABELS_FILE, ml.STATE_FILE])
    state = json.loads((learn / ml.STATE_FILE).read_text(encoding="utf-8"))
    assert state == {"version": 1, "repos": {REPO: {"merged": MERGED_AT}}}


def test_the_rotated_rows_file_is_read_too(learn: Path) -> None:
    (learn / cr.ROWS_FILE).rename(learn / (cr.ROWS_FILE + ".1"))
    ml.run([REPO], str(learn), fetch=gh())
    assert roles(read_labels(learn)) == SIX


def test_gh_fetch_runs_gh_pr_list_with_the_fields_the_labeller_needs() -> None:
    seen: list = []

    def runner(argv, **kw):
        seen.append((argv, kw.get("timeout")))
        return type("P", (), {"returncode": 0, "stdout": json.dumps([MERGED_PR]), "stderr": ""})()

    assert ml.gh_fetch(REPO, "merged", 50, runner=runner) == [MERGED_PR]
    assert seen == [(["gh", "pr", "list", "--repo", REPO, "--state", "merged", "--limit", "50", "--json",
                      "number,headRefName,mergedAt,closedAt,mergeCommit"], 60)]


def test_gh_fetch_raises_when_gh_fails() -> None:
    def runner(argv, **kw):
        return type("P", (), {"returncode": 1, "stdout": "", "stderr": "HTTP 404"})()

    with pytest.raises(ml.GhError, match="gh pr list .* failed .*HTTP 404"):
        ml.gh_fetch(REPO, "merged", 50, runner=runner)


def test_a_repo_whose_gh_call_fails_is_reported_and_the_others_still_label(learn: Path) -> None:
    def fetch(repo, state, limit):
        if repo == "rjmendez/broken":
            raise ml.GhError("gh pr list --repo rjmendez/broken failed (1): HTTP 404")
        return gh()(repo, state, limit)

    summary = ml.run(["rjmendez/broken", REPO], str(learn), fetch=fetch)
    assert summary["errors"] == {"rjmendez/broken": "gh pr list --repo rjmendez/broken failed (1): HTTP 404"}
    assert roles(read_labels(learn)) == SIX


def test_cli_dry_run_prints_the_summary_and_writes_nothing(learn: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(ml, "gh_fetch", gh())
    assert ml.main(["--repo", REPO, "--learn-dir", str(learn), "--dry-run"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert (out["labels_new"], out["dry_run"], len(out["labels"])) == (6, True, 6)
    assert sorted(p.name for p in learn.iterdir()) == [cr.ROWS_FILE]


def test_cli_without_a_repo_is_a_usage_error(learn: Path, monkeypatch, capsys) -> None:
    monkeypatch.delenv("LOCI_ROUTER_LABEL_REPOS", raising=False)
    assert ml.main(["--learn-dir", str(learn)]) == 2
    assert "no repo" in capsys.readouterr().err
    monkeypatch.setenv("LOCI_ROUTER_LABEL_REPOS", REPO)
    monkeypatch.setattr(ml, "gh_fetch", gh())
    assert ml.main(["--learn-dir", str(learn), "--dry-run"]) == 0


# --- (c) weights, replay and live ingestion ---------------------------------------------------

def test_observe_with_a_weight_adds_that_many_pseudo_counts_in_one_discount_step() -> None:
    cells = CellStore(min_n=1, discount=0.5)
    cells.observe("arm-a", "build", "-", 1.0)
    cells.observe("arm-a", "build", "-", 1.0, weight=20.0)
    # after the first: (2, 1); then alpha = 1 + (2 - 1) * 0.5 + 20 = 21.5, beta = 1 + 0 * 0.5 + 0 = 1
    assert cells.posterior("arm-a", "build", "-") == (21.5, 1.0)
    assert cells.n("arm-a", "build", "-") == 2


def test_observe_without_a_weight_is_one_pseudo_count() -> None:
    cells = CellStore(min_n=1, discount=0.5)
    cells.observe("arm-a", "build", "-", 1.0)
    cells.observe("arm-a", "build", "-", 0.0)
    assert cells.posterior("arm-a", "build", "-") == (1.5, 2.0)


def test_observe_rejects_a_non_positive_weight() -> None:
    with pytest.raises(ValueError, match="weight must be a positive number"):
        CellStore().observe("arm-a", "build", "-", 1.0, weight=0)


def label(label_id: str, arm: str = "arm-a", task_class: str = "build", quality: float = 1.0) -> dict:
    return {"label_id": label_id, "arm": arm, "task_class": task_class, "tier": "-", "quality": quality}


def write_labels(path: Path, labels: list, mode: str = "w") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, mode, encoding="utf-8", newline="\n") as handle:
        for item in labels:
            handle.write(json.dumps(item) + "\n")


def test_a_new_router_replays_the_labels_file_into_its_cells(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    write_labels(path, [label("L1"), label("L2", arm="arm-b", quality=0.0)])
    router = make_router(Clock(), labels=LabelFeed(str(path), weight=10.0, interval_s=30.0))
    assert router.cells.posterior("arm-a", "build", "-") == (11.0, 1.0)
    assert router.cells.posterior("arm-b", "build", "-") == (1.0, 11.0)
    assert router.stats()["labels_applied"] == 2


def test_a_restart_replays_labels_to_identical_cell_values(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    write_labels(path, [label("L1")])
    clock = Clock()
    live = make_router(clock, labels=LabelFeed(str(path), weight=10.0, interval_s=30.0))
    write_labels(path, [label("L2", arm="arm-c", task_class="review"), label("L3", quality=0.0)], mode="a")
    clock.now += 30.0
    assert live.ingest_labels() == 2
    restarted = make_router(Clock(), labels=LabelFeed(str(path), weight=10.0, interval_s=30.0))
    assert dict(restarted.cells._cells) == dict(live.cells._cells)
    assert restarted.cells.posterior("arm-a", "build", "-") == (1.0 + 10.0 * 0.995, 1.0 + 10.0)


def test_an_appended_label_is_ingested_exactly_once(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    write_labels(path, [label("L1")])
    clock = Clock()
    router = make_router(clock, labels=LabelFeed(str(path), weight=10.0, interval_s=30.0))
    write_labels(path, [label("L2", arm="arm-b"), label("L1")], mode="a")     # L1 again: a duplicate line
    clock.now += 30.0
    assert router.ingest_labels() == 1
    clock.now += 30.0
    assert router.ingest_labels() == 0
    assert router.cells.posterior("arm-a", "build", "-") == (11.0, 1.0)
    assert router.cells.posterior("arm-b", "build", "-") == (11.0, 1.0)
    assert (router.stats()["labels_applied"], router.stats()["labels_duplicate"]) == (2, 1)


def test_the_labels_file_is_not_read_again_before_the_poll_interval(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    write_labels(path, [label("L1")])
    clock = Clock()
    router = make_router(clock, labels=LabelFeed(str(path), weight=10.0, interval_s=30.0))
    write_labels(path, [label("L2", arm="arm-b")], mode="a")
    clock.now += 29.0
    assert router.ingest_labels() == 0
    clock.now += 1.0
    assert router.ingest_labels() == 1


def test_a_half_written_line_waits_for_its_newline(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    write_labels(path, [label("L1")])
    clock = Clock()
    router = make_router(clock, labels=LabelFeed(str(path), weight=10.0, interval_s=30.0))
    text = json.dumps(label("L2", arm="arm-b"))
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(text[:10])
    clock.now += 30.0
    assert router.ingest_labels() == 0
    with open(path, "a", encoding="utf-8", newline="\n") as handle:
        handle.write(text[10:] + "\n")
    clock.now += 30.0
    assert router.ingest_labels() == 1
    assert router.cells.posterior("arm-b", "build", "-") == (11.0, 1.0)


@pytest.mark.parametrize("bad", [
    {"label_id": "B1", "arm": "arm-a", "task_class": "build", "tier": "-", "quality": 1.5},
    {"label_id": "B2", "arm": "", "task_class": "build", "tier": "-", "quality": 1.0},
    {"arm": "arm-a", "task_class": "build", "tier": "-", "quality": 1.0},
    "not a label",
])
def test_an_invalid_label_is_counted_and_not_applied(tmp_path: Path, bad) -> None:
    path = tmp_path / "labels.jsonl"
    path.write_text((json.dumps(bad) if not isinstance(bad, str) else bad) + "\n" + json.dumps(label("OK")) + "\n",
                    encoding="utf-8")
    router = make_router(Clock(), labels=LabelFeed(str(path), weight=10.0, interval_s=30.0))
    assert (router.stats()["labels_invalid"], router.stats()["labels_applied"]) == (1, 1)
    assert router.cells.posterior("arm-a", "build", "-") == (11.0, 1.0)


def test_a_finished_call_ingests_labels_appended_while_the_router_runs(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("LOCI_ROUTER_SHADOW", "1")
    path = tmp_path / "labels.jsonl"
    clock = Clock()
    callback = LociColonyRouter(make_router(clock, labels=LabelFeed(str(path), weight=10.0, interval_s=30.0)))
    write_labels(path, [label("L1", arm="arm-c", task_class="review")])
    clock.now += 30.0
    kwargs = {"litellm_call_id": "x", "exception": type("Http503", (Exception,), {"status_code": 503})("503"),
              "litellm_params": {"metadata": {"model_group": "arm-a"}}}
    asyncio.run(callback.async_log_failure_event(kwargs, None, None, None))
    assert callback.router.cells.posterior("arm-c", "review", "-") == (11.0, 1.0)


def test_the_router_from_env_replays_labels_from_the_learn_dir_with_the_configured_weight(tmp_path, monkeypatch) -> None:
    learn_dir = tmp_path / "learn"
    write_labels(learn_dir / cr.LABELS_FILE, [label("L1")])
    for name in ("LOCI_ROUTER_CANARY_SHARE", "LOCI_ROUTER_SNAPSHOT", "LOCI_ROUTER_PAUSE_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LOCI_ROUTER_LEARN_DIR", str(learn_dir))
    monkeypatch.setenv("LOCI_ROUTER_LABEL_WEIGHT", "5")
    router = cr._router_from_env()
    assert (router.cells._cells[("arm-a", "build", "-")][:2], router.stats()["labels_applied"]) == ([6.0, 1.0], 1)
    monkeypatch.delenv("LOCI_ROUTER_LABEL_WEIGHT")
    assert cr._router_from_env().cells._cells[("arm-a", "build", "-")][:2] == [21.0, 1.0]   # default weight 20


def test_without_a_learn_dir_the_router_reads_no_labels(monkeypatch) -> None:
    for name in ("LOCI_ROUTER_CANARY_SHARE", "LOCI_ROUTER_SNAPSHOT", "LOCI_ROUTER_PAUSE_FILE", "LOCI_ROUTER_LEARN_DIR"):
        monkeypatch.delenv(name, raising=False)
    router = cr._router_from_env()
    assert (router.labels, router.ingest_labels(), len(router.cells)) == (None, 0, 0)


def test_the_labeller_output_feeds_the_router_end_to_end(learn: Path) -> None:
    ml.run([REPO], str(learn), fetch=gh())
    router = make_router(Clock(), labels=LabelFeed(str(learn / ml.LABELS_FILE), weight=20.0, interval_s=30.0))
    assert {k: tuple(v) for k, v in router.cells._cells.items()} == {
        (arm, tc, "-"): (21.0, 1.0, 1) for tc in ("build", "review") for arm in ("arm-a", "arm-b", "arm-c")}


def test_role_usage_keeps_only_rows_with_a_session(learn: Path) -> None:
    stats = {"rows_read": 0, "rows_invalid": 0, "rows_without_session": 0}
    usage = ml.role_usage([str(learn / cr.ROWS_FILE)], stats)
    assert sorted(usage) == sorted([MERGED_HASH, UNMERGED_HASH])
    assert sorted(usage[MERGED_HASH]) == sorted((tc, "-", arm) for tc in ("build", "review")
                                                for arm in ("arm-a", "arm-b", "arm-c"))
    assert [ok for _, ok in usage[MERGED_HASH][("build", "-", "arm-a")]] == [True] * 4
    assert (stats["rows_read"], stats["rows_without_session"]) == (28, 6)   # 14 calls x (decision + outcome)


# --- review fixes: attestation, file replacement, case, rotated rows ------------------------------

def test_rows_record_the_governor_attested_client(monkeypatch) -> None:
    monkeypatch.setenv("LOCI_ROUTER_SHADOW", "1")
    client_keys.attest("gov-attest-1", "hermes")
    data = {"model": "arm-a", "litellm_call_id": "att-1",
            "metadata": {**CHAT_ROUTE, "loci_governor_id": "gov-attest-1", "session_id": MERGED_SESSION}}
    assert cr.request_from_data(data).attested == "hermes"
    router = make_router(Clock())
    router.decide(cr.request_from_data(data))
    router.observe_result("arm-a", True, call_id="att-1", quality=1.0)
    assert [r["attested_client"] for r in router.recorder.rows()] == ["hermes", "hermes"]


@pytest.mark.parametrize("metadata", [
    {"loci_client": "hermes", "session_id": MERGED_SESSION},                 # claimed, never attested
    {"loci_governor_id": "gov-never-issued", "session_id": MERGED_SESSION},  # an id the governor never issued
    {"loci_governor_id": "gov-anon-1", "session_id": MERGED_SESSION},        # attested as anonymous
])
def test_a_claimed_or_anonymous_client_is_not_attested(metadata) -> None:
    client_keys.attest("gov-anon-1", "anonymous")
    assert cr.request_from_data({"model": "arm-a", "metadata": metadata}).attested == ""


def test_an_outcome_without_a_decision_takes_the_attestation_from_its_own_metadata(monkeypatch) -> None:
    monkeypatch.setenv("LOCI_ROUTER_SHADOW", "1")
    client_keys.attest("gov-attest-2", "bma-offload")
    callback = LociColonyRouter(make_router(Clock()))
    reply = type("R", (), {"choices": [type("C", (), {"message": type("M", (), {"content": "ok", "tool_calls": None})(),
                                                        "finish_reason": "stop"})()]})()
    for call_id, meta in (("o-att", {"loci_governor_id": "gov-attest-2"}), ("o-claim", {"loci_client": "bma-offload"})):
        kwargs = {"litellm_call_id": call_id, "litellm_params": {"metadata": {**CHAT_ROUTE, "model_group": "arm-a", **meta}}}
        asyncio.run(callback.async_log_success_event(kwargs, reply, None, None))
    assert [(r["call_id"], r["attested_client"]) for r in callback.router.recorder.rows()] == [
        ("o-att", "bma-offload"), ("o-claim", "")]


def test_unattested_rows_claiming_a_merged_session_get_no_label(tmp_path: Path) -> None:
    learn = tmp_path / "learn"
    router = make_router(Clock(), learn / cr.ROWS_FILE)
    for arm in ("arm-a", "arm-b"):
        call(router, MERGED_SESSION, "build", arm, attested="")
    router.recorder.flush()
    summary = ml.run([REPO], str(learn), fetch=gh())
    assert (read_labels(learn), summary["rows_unattested"]) == ([], 2)


def test_the_same_rows_attested_by_the_governor_are_labelled(tmp_path: Path) -> None:
    learn = tmp_path / "learn"
    router = make_router(Clock(), learn / cr.ROWS_FILE)
    for arm in ("arm-a", "arm-b"):
        call(router, MERGED_SESSION, "build", arm, attested="hermes")
    router.recorder.flush()
    summary = ml.run([REPO], str(learn), fetch=gh())
    assert roles(read_labels(learn)) == {(MERGED_HASH, "build", arm, "-", 1.0, 41) for arm in ("arm-a", "arm-b")}
    assert summary["rows_unattested"] == 0


def test_an_outcome_inherits_the_attestation_of_its_decision_and_is_labelled(tmp_path: Path) -> None:
    learn = tmp_path / "learn"
    router = make_router(Clock(), learn / cr.ROWS_FILE)
    router.decide(RouteRequest(requested="arm-a", session_id=MERGED_SESSION, task_class="build", call_id="d-att",
                               attested="hermes"))
    row = router.observe_result("arm-a", True, call_id="d-att", quality=1.0)
    assert row["attested_client"] == "hermes"
    router.recorder.flush()
    ml.run([REPO], str(learn), fetch=gh())
    assert roles(read_labels(learn)) == {(MERGED_HASH, "build", "arm-a", "-", 1.0, 41)}


def test_a_replaced_labels_file_at_least_as_large_is_read_from_the_start(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    write_labels(path, [label("R1")])
    clock = Clock()
    router = make_router(clock, labels=LabelFeed(str(path), weight=10.0, interval_s=30.0))
    replacement = tmp_path / "labels.new"
    write_labels(replacement, [label("R2", arm="arm-b"), label("R3", arm="arm-c"), label("R4", task_class="review")])
    os.replace(replacement, path)
    clock.now += 30.0
    assert router.ingest_labels() == 3
    assert [router.cells.n(a, tc, "-") for a, tc in (("arm-b", "build"), ("arm-c", "build"), ("arm-a", "review"))] \
        == [1, 1, 1]


def test_an_appended_file_is_not_mistaken_for_a_replacement(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    write_labels(path, [label("R1")])
    clock = Clock()
    feed = LabelFeed(str(path), weight=10.0, interval_s=30.0)
    router = make_router(clock, labels=feed)
    write_labels(path, [label("R2", arm="arm-b")], mode="a")
    clock.now += 30.0
    assert (router.ingest_labels(), feed.replaced) == (1, 0)


def test_owner_and_repo_are_case_folded_but_the_branch_is_not(tmp_path: Path) -> None:
    learn = tmp_path / "learn"
    router = make_router(Clock(), learn / cr.ROWS_FILE)
    call(router, f"{REPO}@Feat/Mixed-Case", "build", "arm-a")          # the client sends owner/repo lower case
    call(router, f"{REPO}@feat/mixed-case", "build", "arm-b")          # a different branch on a case-sensitive host
    router.recorder.flush()
    pr = dict(MERGED_PR, headRefName="Feat/Mixed-Case")
    ml.run(["RJMendez/Loci"], str(learn), fetch=FakeGh([pr]))
    labels = read_labels(learn)
    assert roles(labels) == {(cr.session_hash(f"{REPO}@Feat/Mixed-Case"), "build", "arm-a", "-", 1.0, 41)}
    assert {l["repo"] for l in labels} == {REPO}


def test_prs_merged_before_the_oldest_row_are_counted_as_out_of_range(learn: Path) -> None:
    old = dict(MERGED_PR, number=7, headRefName="feat/ancient", mergedAt="2026-01-01T00:00:00Z")
    summary = ml.run([REPO], str(learn), fetch=FakeGh([MERGED_PR, old]))
    assert (summary["prs_before_oldest_row"], summary["rows_oldest_ts"], summary["labels_new"]) == (1, T0, 6)


def test_no_pr_is_out_of_range_when_every_merge_is_after_the_oldest_row(learn: Path) -> None:
    summary = ml.run([REPO], str(learn), fetch=gh())
    assert summary["prs_before_oldest_row"] == 0


# --- review fixes 2: attestation from the route's holder, no inherited attestation, replacement checks ---

CHAT_URL = "http://127.0.0.1:4000/chat/completions"
MESSAGES_URL = "http://127.0.0.1:4000/v1/messages"


def _reply():
    return type("R", (), {"choices": [type("C", (), {"message": type("M", (), {"content": "ok", "tool_calls": None})(),
                                                      "finish_reason": "stop"})()]})()


@pytest.mark.parametrize("url, expected", [(CHAT_URL, ""), (MESSAGES_URL, "hermes")])
def test_the_pre_call_attestation_reads_only_the_routes_proxy_holder(url, expected) -> None:
    # On a chat route `litellm_metadata` is the caller's field: an attested id copied into it is not the call's.
    client_keys.attest("gov-h1", "hermes")
    data = {"model": "arm-a", "proxy_server_request": {"url": url, "headers": {}},
            "metadata": {**CHAT_ROUTE, "session_id": MERGED_SESSION},
            "litellm_metadata": {**(MESSAGES_ROUTE if url == MESSAGES_URL else {}), "loci_governor_id": "gov-h1"}}
    if url == MESSAGES_URL:
        del data["metadata"]["user_api_key_request_route"]        # the provider's field on /v1/messages
    assert cr.request_from_data(data).attested == expected


@pytest.mark.parametrize("url, expected", [(CHAT_URL, ""), (MESSAGES_URL, "hermes")])
def test_the_outcome_attestation_reads_only_the_routes_proxy_holder(url, expected, monkeypatch) -> None:
    monkeypatch.setenv("LOCI_ROUTER_SHADOW", "1")
    client_keys.attest("gov-h2", "hermes")
    callback = LociColonyRouter(make_router(Clock()))
    kwargs = {"litellm_call_id": "o-h2", "litellm_params": {
        "proxy_server_request": {"url": url, "headers": {}},
        "metadata": {**({} if url == MESSAGES_URL else CHAT_ROUTE), "model_group": "arm-a"},
        "litellm_metadata": {**(MESSAGES_ROUTE if url == MESSAGES_URL else {}), "model_group": "arm-a",
                             "loci_governor_id": "gov-h2"}}}
    asyncio.run(callback.async_log_success_event(kwargs, _reply(), None, None))
    assert [(r["call_id"], r["attested_client"]) for r in callback.router.recorder.rows()] == [("o-h2", expected)]


@pytest.mark.parametrize("route, outcome_meta, expected", [
    (CHAT_ROUTE, {"loci_governor_id": "gov-anon-2"}, ("", "")),   # attested anonymous: final, nothing inherited
    (CHAT_ROUTE, {}, ("", "")),          # an anon main-route caller is a caller ("anon"), not the decision's client
    ({}, {}, ("hermes", MERGED_HASH)),   # no proxy field at all (pass-through), so no identity: the decision's
])
def test_an_outcome_attested_anonymous_does_not_inherit_the_decisions_attestation(route, outcome_meta, expected,
                                                                                   monkeypatch) -> None:
    # The caller picks litellm_call_id (x-litellm-call-id): an anonymous call reusing an attested call's id
    # must not take that call's attestation or session.
    monkeypatch.setenv("LOCI_ROUTER_SHADOW", "1")
    client_keys.attest("gov-anon-2", "anonymous")
    callback = LociColonyRouter(make_router(Clock()))
    callback.router.decide(RouteRequest(requested="arm-a", session_id=MERGED_SESSION, task_class="build",
                                        call_id="shared-id", attested="hermes"))
    kwargs = {"litellm_call_id": "shared-id",
              "litellm_params": {"metadata": {**route, "model_group": "arm-a", **outcome_meta}}}
    asyncio.run(callback.async_log_success_event(kwargs, _reply(), None, None))
    outcome = callback.router.recorder.rows()[-1]
    assert (outcome["kind"], outcome["attested_client"], outcome["session_hash"]) == ("outcome", *expected)


def test_the_repo_is_case_folded_once_so_reruns_with_another_case_add_no_label(tmp_path: Path) -> None:
    learn = tmp_path / "learn"
    router = make_router(Clock(), learn / cr.ROWS_FILE)
    call(router, MERGED_SESSION, "build", "arm-a")
    router.recorder.flush()
    first = ml.run(["RJMendez/Loci"], str(learn), fetch=gh())
    second = ml.run([REPO], str(learn), fetch=gh())
    assert (first["labels_new"], second["labels_new"], len(read_labels(learn))) == (1, 0, 1)
    state = json.loads((learn / ml.STATE_FILE).read_text(encoding="utf-8"))
    assert sorted(state["repos"]) == [REPO]


@pytest.mark.parametrize("merged_at, before", [("2026-12-17T11:00:00Z", 0), ("2026-12-17T10:59:59Z", 1)])
def test_a_pr_merged_exactly_at_the_oldest_row_is_in_range(learn: Path, merged_at, before) -> None:
    edge = dict(MERGED_PR, number=8, headRefName="feat/edge", mergedAt=merged_at)
    summary = ml.run([REPO], str(learn), fetch=FakeGh([MERGED_PR, edge]))
    assert (summary["rows_oldest_ts"], summary["prs_merged"], summary["prs_before_oldest_row"]) == (T0, 2, before)


def _feed_after_first_poll(path: Path, first: list) -> tuple:
    write_labels(path, first)
    clock = Clock()
    feed = LabelFeed(str(path), weight=10.0, interval_s=30.0)
    router = make_router(clock, labels=feed)
    assert feed.applied == len(first)
    clock.now += 30.0
    return router, feed


def test_an_in_place_rewrite_with_a_new_first_line_is_a_replacement(tmp_path: Path) -> None:
    # Same inode, larger, another first line: only the head check can see it.
    path = tmp_path / "labels.jsonl"
    router, feed = _feed_after_first_poll(path, [label("R1")])
    ino = os.stat(path).st_ino
    write_labels(path, [label("R2-rewritten", arm="arm-b"), label("R3", arm="arm-c")])
    assert os.stat(path).st_ino == ino
    assert (router.ingest_labels(), feed.replaced, feed.invalid) == (2, 1, 0)


def test_a_new_inode_with_the_same_first_line_and_more_bytes_is_a_replacement(tmp_path: Path) -> None:
    # Same first line, grown: only the inode check can see it. The old offset lands inside the new second line.
    path = tmp_path / "labels.jsonl"
    router, feed = _feed_after_first_poll(path, [label("R1"), label("R2", arm="arm-b")])
    replacement = tmp_path / "labels.new"
    write_labels(replacement, [label("R1"), label("R4-a-much-longer-label-id", arm="arm-c"), label("R5", arm="arm-b")])
    os.replace(replacement, path)
    assert (router.ingest_labels(), feed.replaced, feed.invalid, feed.duplicate) == (2, 1, 0, 1)


def test_an_in_place_shrink_with_the_same_first_line_is_a_replacement(tmp_path: Path) -> None:
    # Same inode, same first line, fewer bytes: only the size check can see it.
    path = tmp_path / "labels.jsonl"
    router, feed = _feed_after_first_poll(path, [label("R1"), label("R2", arm="arm-b"), label("R3", arm="arm-c")])
    ino = os.stat(path).st_ino
    write_labels(path, [label("R1"), label("R6", arm="arm-c")])
    assert os.stat(path).st_ino == ino
    assert (router.ingest_labels(), feed.replaced, feed.duplicate) == (1, 1, 1)


# --- review fixes 3: an outcome attested as another client does not take the decision's session -----------

def _attested_outcome(callback, governor_id: str, session: str, route: Optional[dict] = None) -> dict:
    kwargs = {"litellm_call_id": "collide", "litellm_params": {"metadata": {
        **(CHAT_ROUTE if route is None else route), "model_group": "arm-a", "loci_governor_id": governor_id,
        "session_id": session}}}
    asyncio.run(callback.async_log_success_event(kwargs, _reply(), None, None))
    row = callback.router.recorder.rows()[-1]
    return {k: row[k] for k in ("attested_client", "session_hash", "task_class", "tier", "decision_id")}


@pytest.mark.parametrize("client, expected_session, inherits", [
    ("bma-offload", UNMERGED_HASH, False),    # another real client reusing the call id: its own session, no inherit
    ("hermes", MERGED_HASH, True),            # the twin: the decision's own client inherits its session and role
])
def test_an_outcome_attested_as_another_client_keeps_its_own_session(monkeypatch, client, expected_session,
                                                                     inherits) -> None:
    monkeypatch.setenv("LOCI_ROUTER_SHADOW", "1")
    client_keys.attest("gov-out", client)
    callback = LociColonyRouter(make_router(Clock()))
    decision = callback.router.decide(RouteRequest(requested="arm-a", session_id=MERGED_SESSION, task_class="build",
                                                   tier="t2", call_id="collide", attested="hermes"))
    assert _attested_outcome(callback, "gov-out", UNMERGED_SESSION) == {
        "attested_client": client, "session_hash": expected_session,
        "task_class": "build" if inherits else "unclassified", "tier": "t2" if inherits else "-",
        "decision_id": decision.decision_id if inherits else None}


def test_a_colliding_outcome_leaves_the_decision_to_its_own_client(monkeypatch) -> None:
    monkeypatch.setenv("LOCI_ROUTER_SHADOW", "1")
    client_keys.attest("gov-other", "bma-offload")
    client_keys.attest("gov-owner", "hermes")
    callback = LociColonyRouter(make_router(Clock()))
    decision = callback.router.decide(RouteRequest(requested="arm-a", session_id=MERGED_SESSION, task_class="build",
                                                   tier="t2", call_id="collide", attested="hermes"))
    _attested_outcome(callback, "gov-other", UNMERGED_SESSION)
    assert _attested_outcome(callback, "gov-owner", "") == {
        "attested_client": "hermes", "session_hash": MERGED_HASH, "task_class": "build", "tier": "t2",
        "decision_id": decision.decision_id}


async def _pre_call_attested(monkeypatch, auth, data: dict, call_type: str = "acompletion") -> list:
    """The `attested` of the request the router hook decides on (LiteLLM's route pinned first, as in the proxy)."""
    monkeypatch.setenv("LOCI_ROUTER_SHADOW", "1")
    seen: list = []
    stay = type("D", (), {"acted": False, "model": None, "decision_id": "d0", "slice": "s"})()
    router = type("R", (), {"decide": lambda self, request: seen.append(request.attested) or stay})()
    await LociColonyRouter(router=router).async_pre_call_hook(auth, None, data, call_type)
    return seen


@pytest.mark.parametrize("chat_route, expected", [(True, ""), (False, "hermes")])
def test_a_forged_holder_claim_behind_a_spoofed_url_is_not_attested(monkeypatch, chat_route, expected) -> None:
    # A chat call (LiteLLM's route in `metadata`) with a Host-spoofed URL and a caller field that claims
    # /v1/messages and carries an attested id. The hook pins LiteLLM's route (user_api_key_dict.request_route),
    # which strips the forged claim, so the governor's field is `metadata` and nothing is attested. The twin is
    # the honest /v1/messages call (no route in the provider's `metadata`).
    client_keys.attest("gov-sp", "hermes")
    data = {"model": "arm-a", "proxy_server_request": {"url": "http://127.0.0.1:4000/v1/messages?/chat/completions"},
            "metadata": {**(CHAT_ROUTE if chat_route else {}), "session_id": MERGED_SESSION},
            "litellm_metadata": {**MESSAGES_ROUTE, "loci_governor_id": "gov-sp"}}
    auth = type("A", (), {"request_route": "/chat/completions" if chat_route else "/v1/messages",
                          "key_alias": None, "api_key": None})()
    assert asyncio.run(_pre_call_attested(monkeypatch, auth, data)) == [expected]


@pytest.mark.parametrize("governor_id, expected", [("gov-pt", "hermes"), ("never-issued", "")])
def test_a_pass_through_decision_carries_the_governors_attestation(monkeypatch, governor_id, expected) -> None:
    # Pass-through: the raw body has no LiteLLM route, so no field is trusted; the governor wrote its id into its
    # bookkeeping field (`metadata`). The decision is attested from there, as pre_call_caller is. Twin: an id the
    # governor never issued attests nobody.
    client_keys.attest("gov-pt", "hermes")
    data = {"model": "arm-a", "metadata": {"loci_governor_id": governor_id, "loci_client": "hermes"}}
    auth = type("A", (), {"request_route": "/anthropic/v1/messages", "key_alias": None, "api_key": None})()
    assert asyncio.run(_pre_call_attested(monkeypatch, auth, data, "pass_through_endpoint")) == [expected]


# --- review fixes 3 (round 3): a consumed decision is gone ---------------------------------------------------

# An attested outcome, and one with no identity at all (no proxy field: a pass-through outcome). A main-route
# outcome with no attestation is the caller "anon", not the decision's client (test_colony_router).
@pytest.mark.parametrize("governor_id", ["gov-owner", ""])
def test_a_second_outcome_for_the_same_call_does_not_inherit_the_decision_again(monkeypatch, governor_id) -> None:
    # A retry or fallback reports a second outcome under the same litellm_call_id. The first outcome takes the
    # decision (the twin); the decision is then consumed, so the second keeps only what it carries itself.
    monkeypatch.setenv("LOCI_ROUTER_SHADOW", "1")
    client_keys.attest("gov-owner", "hermes")
    callback = LociColonyRouter(make_router(Clock()))
    decision = callback.router.decide(RouteRequest(requested="arm-a", session_id=MERGED_SESSION, task_class="build",
                                                   tier="t2", call_id="collide", attested="hermes"))

    route = None if governor_id else {}
    first = _attested_outcome(callback, governor_id, "", route)
    second = _attested_outcome(callback, governor_id, "", route)

    assert first == {"attested_client": "hermes", "session_hash": MERGED_HASH, "task_class": "build", "tier": "t2",
                     "decision_id": decision.decision_id}
    assert second == {"attested_client": "hermes" if governor_id else "", "session_hash": "",
                      "task_class": "unclassified", "tier": "-", "decision_id": None}
    assert callback.router.stats()["unmatched_outcomes"] == 1


def retract_line(label_id: str) -> dict:
    return {"label_id": label_id, "retract": True, "kind": "cairn_label_retract"}


def test_a_retracted_label_is_not_applied_when_a_new_router_replays_the_file(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    write_labels(path, [label("L1"), label("L2", arm="arm-b", quality=0.0), retract_line("L2")])
    router = make_router(Clock(), labels=LabelFeed(str(path), weight=10.0, interval_s=30.0))
    assert router.cells.posterior("arm-a", "build", "-") == (11.0, 1.0)             # positive twin: L1 still applies
    assert router.cells.posterior("arm-b", "build", "-") == (1.0, 1.0)              # L2 never applied
    assert (router.stats()["labels_applied"], router.labels.retracted_skipped, router.labels.retracted_live) == (1, 1, 0)


def test_a_retraction_that_precedes_its_label_in_the_file_still_wins(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    write_labels(path, [retract_line("L1"), label("L1")])
    router = make_router(Clock(), labels=LabelFeed(str(path), weight=10.0, interval_s=30.0))
    assert router.cells.posterior("arm-a", "build", "-") == (1.0, 1.0)
    assert router.labels.applied == 0 and router.labels.retracted_skipped == 1


def test_a_retraction_arriving_after_the_label_was_applied_is_counted_not_silently_dropped(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    write_labels(path, [label("L1")])
    clock = Clock()
    live = make_router(clock, labels=LabelFeed(str(path), weight=10.0, interval_s=30.0))
    write_labels(path, [retract_line("L1")], mode="a")
    clock.now += 30.0
    live.ingest_labels()
    assert live.labels.retracted_live == 1
    assert live.cells.posterior("arm-a", "build", "-") == (11.0, 1.0)               # live cells keep it until restart
    restarted = make_router(Clock(), labels=LabelFeed(str(path), weight=10.0, interval_s=30.0))
    assert restarted.cells.posterior("arm-a", "build", "-") == (1.0, 1.0)           # the restart drops it
