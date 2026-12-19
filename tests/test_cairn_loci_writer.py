"""Cairn facts -> Loci findings: model_asserted facts in dependency order, default-deny for restricted runs,
a ledger for idempotency, graded findings only with a real tier."""
from __future__ import annotations

import hashlib
import json
import sqlite3

import pytest

from loci_litellm import cairn_loci_writer as w


class Recorder:
    """Recording store: returns finding ids F1, F2, ... and keeps every call's kwargs."""

    def __init__(self):
        self.calls = []
        self.resolved = []

    def store(self, **kw):
        self.calls.append(kw)
        return f"F{len(self.calls)}"

    def resolve(self, **kw):
        self.resolved.append(kw)


def make_db(path, a="A", b="B"):
    conn = sqlite3.connect(path)
    conn.executescript("""
        create table facts (id text, project_id text, description text);
        create table intents (id text, project_id text, to_fact_id text, creator text, worker text);
        create table intent_sources (intent_id text, project_id text, fact_id text);
    """)
    conn.executemany("insert into facts values (?,?,?)", [
        ("origin", "p", "ctx"), ("goal", "p", "g"), ("f2", "p", b), ("f1", "p", a)])
    conn.executemany("insert into intents values (?,?,?,?,?)", [
        ("i1", "p", "f1", "worker", "cc-explore"), ("i2", "p", "f2", "worker", "cc-explore")])
    conn.executemany("insert into intent_sources values (?,?,?)", [("i2", "p", "f1"), ("i1", "p", "origin")])
    conn.commit()
    conn.close()
    return str(path)


@pytest.fixture
def env(tmp_path):
    db = make_db(tmp_path / "c.sqlite")
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"project": "p", "shareable": True}))
    return tmp_path, db, str(manifest), str(tmp_path / "ledger.json")


def go(env, rec, **kw):
    _, db, manifest, ledger = env
    return w.run(db, "p", manifest, ledger, rec.store, resolve=rec.resolve, **kw)


def test_dry_run_stores_nothing_and_plans_two_facts(env):
    rec = Recorder()
    summary = go(env, rec, dry_run=True)
    assert rec.calls == [] and summary["stored"] == ["f1", "f2"]
    assert not (env[0] / "ledger.json").exists()


def test_facts_go_in_dependency_order_with_lineage_and_model_asserted(env):
    rec = Recorder()
    go(env, rec)
    assert [c["source"] for c in rec.calls] == ["cairn:p/f1", "cairn:p/f2"]
    assert rec.calls[0]["derived_from"] is None and rec.calls[1]["derived_from"] == ["F1"]
    assert {c["evidence_provenance_tier"] for c in rec.calls} == {"model_asserted"}
    assert rec.calls[1]["metadata"]["cairn"]["source_fact_ids"] == ["f1"]
    assert rec.calls[0]["investigation_id"] == "cairn-trials"


def test_rerun_stores_nothing_and_the_key_is_stable(env):
    rec = Recorder()
    go(env, rec)
    again = go(env, rec)
    assert len(rec.calls) == 2 and again["existing"] == ["f1", "f2"] and again["stored"] == []
    want = hashlib.sha256(("p|f1|" + hashlib.sha256(b"A").hexdigest() + "|ungraded").encode()).hexdigest()[:32]
    assert rec.calls[0]["metadata"]["cairn"]["idempotency_key"] == want == w.fact_key("p", "f1", "A")


def test_a_changed_description_supersedes_the_old_finding_and_restages_its_child(env):
    rec = Recorder()
    go(env, rec)
    conn = sqlite3.connect(env[1])
    conn.execute("update facts set description='A2' where id='f1'")
    conn.commit()
    conn.close()
    summary = go(env, rec)
    assert summary["stored"] == ["f1", "f2"] and summary["superseded"] == ["f1", "f2"]
    assert [r["finding_id"] for r in rec.resolved] == ["F1", "F2"]
    assert all(r["investigation_id"] == "cairn-trials" and r["resolution"] == "superseded" for r in rec.resolved)
    assert rec.calls[2]["text"] == "A2" and rec.calls[3]["derived_from"] == ["F3"]       # child follows the new parent


def test_changed_fact_without_a_resolve_callable_is_refused_before_any_write(env):
    rec = Recorder()
    go(env, rec)
    conn = sqlite3.connect(env[1])
    conn.execute("update facts set description='A2' where id='f1'")
    conn.commit()
    conn.close()
    with pytest.raises(ValueError, match="resolve is None"):
        w.run(env[1], "p", env[2], env[3], rec.store)
    assert len(rec.calls) == 2


def test_a_graded_fact_gets_a_second_finding_that_cites_the_first(env):
    rec = Recorder()
    go(env, rec, grades={"f1": {"tier": "deterministic_derived", "quality": 1.0}})
    grade = rec.calls[2]
    assert (grade["evidence_provenance_tier"], grade["numeric_confidence"], grade["derived_from"]) == \
        ("deterministic_derived", 1.0, ["F1"])
    assert rec.calls[0]["evidence_provenance_tier"] == "model_asserted"       # the fact itself is never upgraded
    assert len(rec.calls) == 3
    go(env, rec, grades={"f1": {"tier": "deterministic_derived", "quality": 1.0}})
    assert len(rec.calls) == 3                                                # grade written once


def test_tool_verified_needs_receipts_and_passes_with_them(env):
    rec = Recorder()
    with pytest.raises(ValueError, match="needs receipt_ids"):
        go(env, rec, grades={"f1": {"tier": "tool_verified", "quality": 1.0}})
    assert rec.calls == []
    go(env, rec, grades={"f1": {"tier": "tool_verified", "quality": 1.0, "receipt_ids": ["r1"]}}, receipt_ok=lambda r: True)
    assert rec.calls[2]["metadata"]["cairn_grade"]["receipt_ids"] == ["r1"]


def test_an_unknown_grade_tier_is_refused(env):
    with pytest.raises(ValueError, match="must be one of"):
        go(env, Recorder(), grades={"f1": {"tier": "model_asserted", "quality": 1.0}})


def test_a_restricted_run_writes_nothing_and_a_shareable_one_does(env):
    tmp, db, manifest, ledger = env
    (tmp / "m.json").write_text(json.dumps({"project": "p", "shareable": False}))
    rec = Recorder()
    with pytest.raises(w.RestrictedRun, match="not marked shareable"):
        go(env, rec)
    assert rec.calls == []
    (tmp / "m.json").write_text(json.dumps({"project": "p", "shareable": True}))
    go(env, rec)
    assert len(rec.calls) == 2


def test_a_manifest_for_another_project_does_not_count(env):
    tmp = env[0]
    (tmp / "m.json").write_text(json.dumps({"project": "other", "shareable": True}))
    with pytest.raises(w.RestrictedRun):
        go(env, Recorder())


def test_a_fact_with_a_secret_is_refused_before_any_write(tmp_path):
    db = make_db(tmp_path / "c.sqlite", b="key sk-ant-api03-" + "A" * 40)
    manifest = tmp_path / "m.json"
    manifest.write_text(json.dumps({"project": "p", "shareable": True}))
    rec = Recorder()
    with pytest.raises(w.SecretInFact, match="fact f2"):
        w.run(db, "p", str(manifest), str(tmp_path / "l.json"), rec.store)
    assert rec.calls == []


class Boom(RuntimeError):
    pass


def test_a_crash_mid_run_keeps_what_was_stored_so_the_rerun_does_not_duplicate(env):
    rec = Recorder()
    original = rec.store

    def flaky(**kw):
        if kw["source"] == "cairn:p/f2":
            raise Boom("loci down")
        return original(**kw)

    with pytest.raises(Boom):
        w.run(env[1], "p", env[2], env[3], flaky, resolve=rec.resolve)
    assert [c["source"] for c in rec.calls] == ["cairn:p/f1"]
    again = go(env, rec)
    assert again["existing"] == ["f1"] and again["stored"] == ["f2"]
    assert [c["source"] for c in rec.calls] == ["cairn:p/f1", "cairn:p/f2"]


def test_a_crash_between_store_and_resolve_is_retried_not_duplicated(env):
    rec = Recorder()
    go(env, rec)
    conn = sqlite3.connect(env[1])
    conn.execute("update facts set description='A2' where id='f1'")
    conn.commit()
    conn.close()

    def broken_resolve(**kw):
        raise Boom("resolve failed")

    with pytest.raises(Boom):
        w.run(env[1], "p", env[2], env[3], rec.store, resolve=broken_resolve)
    stored_before = len(rec.calls)
    assert json.loads((env[0] / "ledger.json").read_text())["pending_resolve"] == ["F1"]
    summary = go(env, rec)
    assert rec.resolved[0]["finding_id"] == "F1"                      # the pending retire ran first
    assert len(rec.calls) == stored_before + 1 and summary["stored"] == ["f2"]   # only the child; f1 is not duplicated


@pytest.mark.parametrize("column", ["creator", "worker"])
def test_a_secret_in_an_intent_field_is_refused(env, column):
    conn = sqlite3.connect(env[1])
    conn.execute(f"update intents set {column}='sk-ant-api03-' || '{'A' * 40}' where id='i1'")
    conn.commit()
    conn.close()
    rec = Recorder()
    with pytest.raises(w.SecretInFact):
        go(env, rec)
    assert rec.calls == []


def test_a_secret_in_run_info_is_refused_and_clean_run_info_is_sent(env):
    rec = Recorder()
    with pytest.raises(w.SecretInFact):
        go(env, rec, run_info={"worker_image": "sk-ant-api03-" + "A" * 40})
    assert rec.calls == []
    go(env, rec, run_info={"worker_image": "cairn-worker-slim:0.3"})
    assert rec.calls[0]["metadata"]["cairn"]["worker_image"] == "cairn-worker-slim:0.3"


@pytest.mark.parametrize("grade, match", [
    ({"tier": "human_authored", "quality": 5}, "number in \\[0, 1\\]"),
    ({"tier": "human_authored", "quality": "x"}, "number in \\[0, 1\\]"),
    ({"tier": "human_authored"}, "number in \\[0, 1\\]"),
    ({"tier": "human_authored", "quality": True}, "number in \\[0, 1\\]"),
    ({"tier": "human_authored", "quality": float("nan")}, "number in \\[0, 1\\]"),
    ("bad", "must be an object"),
    ({"tier": "tool_verified", "quality": 1.0, "receipt_ids": "r"}, "needs receipt_ids"),
])
def test_bad_grades_are_refused_before_any_write(env, grade, match):
    rec = Recorder()
    with pytest.raises(ValueError, match=match):
        go(env, rec, grades={"f1": grade})
    assert rec.calls == []


def test_a_grade_for_an_unstored_fact_is_reported(env):
    summary = go(env, Recorder(), grades={"zz": {"tier": "human_authored", "quality": 1.0}})
    assert summary["grades_unstored"] == ["zz"]


def test_a_changed_grade_supersedes_the_old_grade_finding(env):
    rec = Recorder()
    go(env, rec, grades={"f1": {"tier": "human_authored", "quality": 1.0}})
    go(env, rec, grades={"f1": {"tier": "deterministic_derived", "quality": 1.0}})
    go(env, rec, grades={"f1": {"tier": "human_authored", "quality": 1.0}})
    assert [c["evidence_provenance_tier"] for c in rec.calls[2:]] == ["human_authored", "deterministic_derived", "human_authored"]
    assert [r["finding_id"] for r in rec.resolved] == ["F3", "F4"]
    go(env, rec, grades={"f1": {"tier": "human_authored", "quality": 1}})            # 1 and 1.0 are the same grade
    assert len(rec.calls) == 5


def test_a_source_from_another_project_is_not_a_parent_and_is_reported(env):
    conn = sqlite3.connect(env[1])
    conn.execute("insert into facts values ('x', 'q', 'other')")
    conn.execute("insert into intent_sources values ('i2', 'p', 'x')")
    conn.commit()
    conn.close()
    rec = Recorder()
    summary = go(env, rec)
    assert rec.calls[1]["derived_from"] == ["F1"] and rec.calls[1]["metadata"]["cairn"]["source_fact_ids"] == ["f1"]
    assert summary["unknown_sources"] == {"f2": ["x"]}


def test_a_corrupt_or_misshapen_ledger_is_a_clear_error_and_nothing_is_written(env):
    ledger = env[0] / "ledger.json"
    for content, match in [("{not json", "not valid JSON"), ("[]", "wrong shape"), ('{"facts": []}', "wrong shape")]:
        ledger.write_text(content)
        rec = Recorder()
        with pytest.raises(ValueError, match=match):
            go(env, rec)
        assert rec.calls == []
    ledger.write_text("{}")
    rec = Recorder()
    go(env, rec)
    assert len(rec.calls) == 2


def test_a_cycle_in_cairn_facts_is_an_error(env):
    conn = sqlite3.connect(env[1])
    conn.execute("insert into intent_sources values ('i1', 'p', 'f2')")
    conn.commit()
    conn.close()
    with pytest.raises(ValueError, match="cycle in Cairn facts"):
        go(env, Recorder())


def test_the_cli_plans_with_dry_run_and_refuses_to_run_without_a_target(env, capsys):
    tmp, db, manifest, ledger = env
    assert w.main(["--db", db, "--project", "p", "--manifest", manifest, "--ledger", ledger, "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["stored"] == ["f1", "f2"]
    with pytest.raises(SystemExit):
        w.main(["--db", db, "--project", "p", "--manifest", manifest, "--ledger", ledger])


def test_the_cli_writes_through_the_bound_loci_client_and_passes_grades_and_run_info(env, monkeypatch, capsys):
    tmp, db, manifest, ledger = env
    rec = Recorder()
    started = []

    class FakeLoci:
        def __init__(self, url):
            assert url == "http://127.0.0.1:8000/mcp"
            self.store, self.resolve = rec.store, rec.resolve

        def start(self, *args):
            started.append(args[0])

    import loci_litellm.loci_mcp_transport as transport
    monkeypatch.setattr(transport, "LociMcp", FakeLoci)
    (tmp / "grades.json").write_text(json.dumps({"f1": {"tier": "human_authored", "quality": 0.5}}))
    assert w.main(["--db", db, "--project", "p", "--manifest", manifest, "--ledger", ledger,
                   "--loci-url", "http://127.0.0.1:8000/mcp", "--grades", str(tmp / "grades.json"),
                   "--run-info", '{"worker_image": "cairn-worker-slim:0.3"}']) == 0
    summary = json.loads(capsys.readouterr().out)
    assert started == ["cairn-trials"] and summary["stored"] == ["f1", "f2"] and summary["grades_stored"] == ["f1"]
    assert rec.calls[0]["metadata"]["cairn"]["worker_image"] == "cairn-worker-slim:0.3"
    assert rec.calls[2]["numeric_confidence"] == 0.5


def test_the_ledger_folder_is_created_when_it_does_not_exist(env):
    tmp, db, manifest, _ = env
    deep = str(tmp / "ledgers" / "nested" / "l.json")
    w.run(db, "p", manifest, deep, Recorder().store)
    assert json.loads((tmp / "ledgers" / "nested" / "l.json").read_text())["facts"].keys() == {"f1", "f2"}


# ---- second-review fixes -------------------------------------------------------------------------------

def test_a_store_that_landed_but_never_answered_is_adopted_not_duplicated(env):
    rec = Recorder()
    landed = {}
    original = rec.store

    def lands_then_times_out(**kw):
        fid = original(**kw)
        landed[kw["metadata"]["cairn"]["idempotency_key"]] = fid
        raise Boom("read timeout after the write")

    with pytest.raises(Boom):
        w.run(env[1], "p", env[2], env[3], lands_then_times_out, resolve=rec.resolve)
    assert [c["source"] for c in rec.calls] == ["cairn:p/f1"]
    summary = go(env, rec, find=landed.get)
    assert summary["adopted"] == ["fact:f1"] and summary["stored"] == ["f2"]
    assert [c["source"] for c in rec.calls] == ["cairn:p/f1", "cairn:p/f2"]          # f1 once, f2 once
    assert rec.calls[1]["derived_from"] == ["F1"]                                    # the child cites the adopted id


def test_a_store_that_never_landed_is_stored_again_after_find_says_no(env):
    rec = Recorder()

    def dies_before_write(**kw):
        raise Boom("connection refused")

    with pytest.raises(Boom):
        w.run(env[1], "p", env[2], env[3], dies_before_write, resolve=rec.resolve)
    summary = go(env, rec, find=lambda key: None)
    assert summary["adopted"] == [] and summary["stored"] == ["f1", "f2"]


def test_a_grade_that_landed_is_adopted_too(env):
    rec = Recorder()
    original = rec.store
    landed = {}

    def flaky(**kw):
        fid = original(**kw)
        if kw["source"].startswith("cairn-grade:"):
            landed[kw["metadata"]["cairn_grade"]["idempotency_key"]] = fid
            raise Boom("timeout")
        return fid

    grades = {"f1": {"tier": "human_authored", "quality": 0.5}}
    with pytest.raises(Boom):
        w.run(env[1], "p", env[2], env[3], flaky, resolve=rec.resolve, grades=grades)
    n = len(rec.calls)
    summary = go(env, rec, grades=grades, find=landed.get)
    assert summary["adopted"] == ["grade:f1"] and summary["grades_stored"] == [] and len(rec.calls) == n


def test_the_loci_connection_opens_only_after_the_local_checks_pass(env):
    rec, opened = Recorder(), []
    bad_manifest = env[0] / "no.json"
    with pytest.raises(w.RestrictedRun):
        w.run(env[1], "p", str(bad_manifest), env[3], rec.store, resolve=rec.resolve, start=lambda: opened.append(1))
    assert opened == []
    go(env, rec, start=lambda: opened.append(1))
    assert opened == [1]


def test_an_already_resolved_pending_finding_does_not_wedge_the_project(env):
    rec = Recorder()
    go(env, rec)
    ledger = json.loads((env[0] / "ledger.json").read_text())
    ledger["pending_resolve"] = ["F1"]
    (env[0] / "ledger.json").write_text(json.dumps(ledger))

    def already(**kw):
        raise RuntimeError("finding_resolve did not confirm: already resolved")

    summary = w.run(env[1], "p", env[2], env[3], rec.store, resolve=already)
    assert summary["existing"] == ["f1", "f2"]
    assert json.loads((env[0] / "ledger.json").read_text())["pending_resolve"] == []


def test_a_resolve_failure_that_is_not_already_resolved_still_raises(env):
    rec = Recorder()
    go(env, rec)
    ledger = json.loads((env[0] / "ledger.json").read_text())
    ledger["pending_resolve"] = ["F1"]
    (env[0] / "ledger.json").write_text(json.dumps(ledger))

    def down(**kw):
        raise RuntimeError("loci down")

    with pytest.raises(RuntimeError, match="loci down"):
        w.run(env[1], "p", env[2], env[3], rec.store, resolve=down)


def test_the_old_grade_is_retired_when_its_fact_changes_and_nothing_grades_the_new_text(env):
    rec = Recorder()
    go(env, rec, grades={"f1": {"tier": "human_authored", "quality": 0.5}})
    conn = sqlite3.connect(env[1])
    conn.execute("update facts set description='A2' where id='f1'")
    conn.commit()
    conn.close()
    summary = go(env, rec)
    assert summary["grades_retired"] == ["f1"]
    assert sorted(r["finding_id"] for r in rec.resolved) == ["F1", "F2", "F3"]    # old f1, old f2 (child), old grade
    assert "f1" not in json.loads((env[0] / "ledger.json").read_text())["grades"]


def test_a_ledger_of_another_project_is_refused(env):
    rec = Recorder()
    go(env, rec)
    conn = sqlite3.connect(env[1])
    conn.execute("update facts set project_id='q'")
    conn.execute("update intents set project_id='q'")
    conn.execute("update intent_sources set project_id='q'")
    conn.commit()
    conn.close()
    manifest = env[0] / "mq.json"
    manifest.write_text(json.dumps({"project": "q", "shareable": True}))
    n = len(rec.calls)
    with pytest.raises(ValueError, match="belongs to project 'p'"):
        w.run(env[1], "q", str(manifest), env[3], rec.store, resolve=rec.resolve)
    assert len(rec.calls) == n and rec.resolved == []


def test_a_fact_with_two_intents_gets_the_union_of_their_sources_in_a_stable_order(env):
    conn = sqlite3.connect(env[1])
    conn.execute("insert into facts values ('f3','p','C')")
    conn.executemany("insert into intents values (?,?,?,?,?)", [("i9", "p", "f3", "w", "x"), ("i4", "p", "f3", "w", "x")])
    conn.executemany("insert into intent_sources values (?,?,?)", [("i9", "p", "f1"), ("i4", "p", "f2")])
    conn.commit()
    conn.close()
    facts = {f["id"]: f for f in w.load_facts(env[1], "p")}
    assert facts["f3"]["sources"] == ["f1", "f2"] and facts["f3"]["intent"] == "i4"


def test_a_deep_chain_does_not_hit_the_recursion_limit(tmp_path):
    conn = sqlite3.connect(tmp_path / "d.sqlite")
    conn.executescript("""create table facts (id text, project_id text, description text);
        create table intents (id text, project_id text, to_fact_id text, creator text, worker text);
        create table intent_sources (intent_id text, project_id text, fact_id text);""")
    n = 3000
    for i in range(n):
        conn.execute("insert into facts values (?,?,?)", (f"f{i:05d}", "p", "x"))
        conn.execute("insert into intents values (?,?,?,?,?)", (f"i{i}", "p", f"f{i:05d}", "w", "x"))
        if i:
            conn.execute("insert into intent_sources values (?,?,?)", (f"i{i}", "p", f"f{i - 1:05d}"))
    conn.commit()
    conn.close()
    ordered = [f["id"] for f in w.load_facts(str(tmp_path / "d.sqlite"), "p")]
    assert ordered == [f"f{i:05d}" for i in range(n)]


def test_a_changed_receipt_list_restores_the_grade_and_an_unknown_receipt_is_refused(env):
    rec = Recorder()
    g = lambda ids: {"f1": {"tier": "tool_verified", "quality": 1.0, "receipt_ids": ids}}
    ok = lambda r: True
    go(env, rec, grades=g(["r1"]), receipt_ok=ok)
    assert go(env, rec, grades=g(["r1"]), receipt_ok=ok)["grades_stored"] == []
    assert go(env, rec, grades=g(["r2"]), receipt_ok=ok)["grades_stored"] == ["f1"]
    with pytest.raises(ValueError, match="audit log does not know"):
        go(env, rec, grades=g(["ghost"]), receipt_ok=lambda r: r != "ghost")


def test_a_secret_in_a_grade_receipt_or_the_project_name_is_refused(env):
    rec = Recorder()
    with pytest.raises(w.SecretInFact):
        go(env, rec, grades={"f1": {"tier": "tool_verified", "quality": 1.0,
                                     "receipt_ids": ["sk-ant-api03-" + "A" * 40]}})
    assert rec.calls == []


def test_the_cli_refuses_a_missing_grades_file_a_bad_run_info_and_a_remote_loci(env):
    tmp, db, manifest, ledger = env
    base = ["--db", db, "--project", "p", "--manifest", manifest, "--ledger", ledger]
    with pytest.raises(FileNotFoundError):
        w.main(base + ["--dry-run", "--grades", str(tmp / "nope.json")])
    with pytest.raises(SystemExit):
        w.main(base + ["--dry-run", "--run-info", "[1]"])
    with pytest.raises(SystemExit):
        w.main(base + ["--loci-url", "https://loci.example.org/mcp"])


def test_a_dry_run_reports_what_it_would_supersede(env):
    rec = Recorder()
    go(env, rec)
    conn = sqlite3.connect(env[1])
    conn.execute("update facts set description='A2' where id='f1'")
    conn.commit()
    conn.close()
    assert go(env, rec, dry_run=True)["superseded"] == ["f1", "f2"]


def test_a_tool_verified_grade_without_a_receipt_verifier_is_refused(env):
    rec = Recorder()
    with pytest.raises(ValueError, match="no receipt verifier"):
        go(env, rec, grades={"f1": {"tier": "tool_verified", "quality": 1.0, "receipt_ids": ["invented"]}})
    assert rec.calls == []


def test_only_an_already_resolved_error_counts_as_done_not_any_error_with_already_in_it(env):
    rec = Recorder()
    go(env, rec)
    for text, ok in (("finding_resolve did not confirm: already resolved", True),
                     ("investigation already locked", False), ("connection already closed", False)):
        ledger = json.loads((env[0] / "ledger.json").read_text())
        ledger["pending_resolve"] = ["F1"]
        (env[0] / "ledger.json").write_text(json.dumps(ledger))

        def boom(**kw):
            raise RuntimeError(text)

        if ok:
            w.run(env[1], "p", env[2], env[3], rec.store, resolve=boom)
        else:
            with pytest.raises(RuntimeError, match="already"):
                w.run(env[1], "p", env[2], env[3], rec.store, resolve=boom)
            assert json.loads((env[0] / "ledger.json").read_text())["pending_resolve"] == ["F1"]


def test_a_marker_dropped_because_find_found_nothing_is_reported(env):
    rec = Recorder()
    ledger = {"facts": {}, "grades": {}, "pending_resolve": [], "inflight": {"fact:f1": {"key": "k", "prior": None}}}
    (env[0] / "ledger.json").write_text(json.dumps(ledger))
    summary = go(env, rec, find=lambda key: None)
    assert summary["inflight_dropped"] == ["fact:f1"] and summary["stored"] == ["f1", "f2"]


def test_an_inflight_prior_with_no_resolve_callable_is_refused_before_any_change(env):
    rec = Recorder()
    ledger = {"facts": {}, "grades": {}, "pending_resolve": [], "inflight": {"fact:f1": {"key": "k", "prior": "OLD"}}}
    (env[0] / "ledger.json").write_text(json.dumps(ledger))
    before = (env[0] / "ledger.json").read_text()
    with pytest.raises(ValueError, match="resolve is None"):
        w.run(env[1], "p", env[2], env[3], rec.store, find=lambda key: "NEW")
    assert (env[0] / "ledger.json").read_text() == before and rec.calls == []


def test_a_grade_left_behind_by_a_crash_after_the_fact_superseded_is_retired_on_the_next_run(env):
    rec = Recorder()
    grades = {"f1": {"tier": "human_authored", "quality": 0.5}}
    go(env, rec, grades=grades)
    conn = sqlite3.connect(env[1])
    conn.execute("update facts set description='A2' where id='f1'")
    conn.commit()
    conn.close()
    original = rec.resolve
    seen = []

    def die_on_grade_retire(**kw):
        seen.append(kw["finding_id"])
        if kw["finding_id"] == "F2":
            raise Boom("died after f1 was superseded, before the grade loop")
        original(**kw)

    with pytest.raises(Boom):
        w.run(env[1], "p", env[2], env[3], rec.store, resolve=die_on_grade_retire, grades=grades)
    # grades omitted now (grader failed once): the stale grade of the OLD fact text must still be retired
    summary = go(env, rec)
    assert seen == ["F1", "F2"] and summary["grades_retired"] == ["f1"]
    assert sorted(r["finding_id"] for r in rec.resolved) == ["F1", "F2", "F3"]


def test_a_run_info_that_is_not_an_object_is_a_clear_error(env):
    with pytest.raises(ValueError, match="JSON object"):
        go(env, Recorder(), run_info=[1])


def test_a_tool_verified_grade_cites_its_receipts_at_the_top_of_metadata_where_the_loci_gate_reads_them(env):
    rec = Recorder()
    go(env, rec, grades={"f1": {"tier": "tool_verified", "quality": 1.0, "receipt_ids": ["r1", "r2"]}},
       receipt_ok=lambda r: True)
    grade = [c for c in rec.calls if c["source"].startswith("cairn-grade:")][0]
    assert grade["metadata"]["receipt_ids"] == ["r1", "r2"]
    assert grade["metadata"]["cairn_grade"]["receipt_ids"] == ["r1", "r2"]
    assert grade["evidence_provenance_tier"] == "tool_verified"


def test_a_human_grade_has_no_receipt_ids_in_its_metadata(env):
    rec = Recorder()
    go(env, rec, grades={"f1": {"tier": "human_authored", "quality": 0.5}})
    grade = [c for c in rec.calls if c["source"].startswith("cairn-grade:")][0]
    assert "receipt_ids" not in grade["metadata"] and "receipt_ids" not in grade["metadata"]["cairn_grade"]


def test_the_cli_verifies_tool_verified_receipts_through_the_loci_client(env, monkeypatch, capsys):
    tmp, db, manifest, ledger = env
    rec, asked = Recorder(), []

    class FakeLoci:
        def __init__(self, url):
            self.store, self.resolve = rec.store, rec.resolve

        def start(self, *args):
            return None

        def receipt_evidence(self, investigation_id, receipt):
            asked.append((investigation_id, receipt))
            return receipt == "good"

    import loci_litellm.loci_mcp_transport as transport
    monkeypatch.setattr(transport, "LociMcp", FakeLoci)
    base = ["--db", db, "--project", "p", "--manifest", manifest, "--ledger", ledger,
            "--loci-url", "http://127.0.0.1:8000/mcp"]
    (tmp / "g.json").write_text(json.dumps({"f1": {"tier": "tool_verified", "quality": 1.0, "receipt_ids": ["bad"]}}))
    with pytest.raises(ValueError, match="receipt 'bad', which the audit log does not know"):
        w.main(base + ["--grades", str(tmp / "g.json")])
    assert asked == [("cairn-trials", "bad")] and rec.calls == []
    (tmp / "g.json").write_text(json.dumps({"f1": {"tier": "tool_verified", "quality": 1.0, "receipt_ids": ["good"]}}))
    assert w.main(base + ["--grades", str(tmp / "g.json")]) == 0
    assert json.loads(capsys.readouterr().out)["grades_stored"] == ["f1"]


@pytest.mark.parametrize("receipts", [[" r1"], ["r1 "], ["   "]])
def test_a_receipt_id_with_surrounding_spaces_is_refused_before_any_write(env, receipts):
    rec = Recorder()
    with pytest.raises(ValueError, match="needs receipt_ids"):
        go(env, rec, grades={"f1": {"tier": "tool_verified", "quality": 1.0, "receipt_ids": receipts}},
           receipt_ok=lambda r: True)
    assert rec.calls == []


def _ledger(path):
    return json.loads(open(path, encoding="utf-8").read())


def test_retract_resolves_every_finding_as_superseded_and_moves_the_entries(env):
    rec = Recorder()
    go(env, rec, grades={"f1": {"tier": "deterministic_derived", "quality": 1.0}})
    ledger = env[3]
    before = _ledger(ledger)
    ids = sorted({e["finding_id"] for e in before["facts"].values()} | {e["finding_id"] for e in before["grades"].values()})
    done = w.retract(ledger, rec.resolve, project="p", reason="restricted now", now=lambda: 5.0)
    assert done["facts"] == ["f1", "f2"] and sorted(done["findings"]) == ids
    assert sorted(r["finding_id"] for r in rec.resolved) == ids
    assert {r["resolution"] for r in rec.resolved} == {"superseded"}
    after = _ledger(ledger)
    assert after["facts"] == {} and after["grades"] == {} and after["pending_resolve"] == []
    assert after["retracted"]["f1"]["reason"] == "restricted now" and after["retracted"]["f1"]["at"] == 5.0


def test_retract_of_chosen_facts_leaves_the_others_stored(env):
    rec = Recorder()
    go(env, rec)
    done = w.retract(env[3], rec.resolve, project="p", reason="deleted", fact_ids=["f2"])
    after = _ledger(env[3])
    assert done["facts"] == ["f2"] and list(after["facts"]) == ["f1"] and list(after["retracted"]) == ["f2"]
    assert len(rec.resolved) == 1


def test_a_retract_that_dies_mid_way_is_finished_by_the_rerun(env):
    rec = Recorder()
    go(env, rec)
    seen = []

    def dying(**kw):
        seen.append(kw["finding_id"])
        if len(seen) == 2:
            raise RuntimeError("loci down")

    with pytest.raises(RuntimeError, match="loci down"):
        w.retract(env[3], dying, project="p", reason="r")
    mid = _ledger(env[3])
    assert mid["facts"] == {} and len(mid["pending_resolve"]) == 1               # the plan survived the crash
    w.retract(env[3], rec.resolve, project="p", reason="r")
    assert [r["finding_id"] for r in rec.resolved] == mid["pending_resolve"]
    assert _ledger(env[3])["pending_resolve"] == []


def test_retract_refuses_a_ledger_of_another_project(env):
    rec = Recorder()
    go(env, rec)
    with pytest.raises(ValueError, match="belongs to project 'p', not 'q'"):
        w.retract(env[3], rec.resolve, project="q", reason="r")
    assert rec.resolved == [] and len(_ledger(env[3])["facts"]) == 2


def test_retract_treats_loci_already_resolved_as_done_but_not_other_errors(env):
    rec = Recorder()
    go(env, rec)

    def already(**kw):
        raise RuntimeError("finding is already resolved")

    w.retract(env[3], already, project="p", reason="r")
    assert _ledger(env[3])["pending_resolve"] == []
    rec2 = Recorder()
    go(env, rec2)                                                                # fresh facts after the retraction
    assert len(_ledger(env[3])["facts"]) == 2

    def broken(**kw):
        raise RuntimeError("500 server error")

    with pytest.raises(RuntimeError, match="500 server error"):
        w.retract(env[3], broken, project="p", reason="r")
    assert len(_ledger(env[3])["pending_resolve"]) == 2


def test_a_store_in_flight_is_never_adopted_as_a_finding_that_was_retracted(env):
    rec = Recorder()
    go(env, rec)
    old = _ledger(env[3])["facts"]["f1"]["finding_id"]
    key = _ledger(env[3])["facts"]["f1"]["key"]
    w.retract(env[3], rec.resolve, project="p", reason="r", fact_ids=["f1"])
    ledger = _ledger(env[3])
    ledger["inflight"]["fact:f1"] = {"key": key, "prior": None}
    open(env[3], "w", encoding="utf-8").write(json.dumps(ledger))
    summary = go(env, rec, find=lambda k: old)
    assert summary["adopted"] == [] and summary["inflight_dropped"] == ["fact:f1"]
    assert _ledger(env[3])["facts"]["f1"]["finding_id"] != old
    positive = go(env, rec, find=lambda k: "FX")
    assert positive["adopted"] == []                                         # nothing in flight left to adopt


def test_a_store_in_flight_is_adopted_when_the_found_finding_was_not_retracted(env):
    rec = Recorder()
    go(env, rec)
    ledger = _ledger(env[3])
    key = ledger["facts"].pop("f1")["key"]
    ledger["inflight"]["fact:f1"] = {"key": key, "prior": None}
    open(env[3], "w", encoding="utf-8").write(json.dumps(ledger))
    summary = go(env, rec, find=lambda k: "FOUND")
    assert summary["adopted"] == ["fact:f1"] and _ledger(env[3])["facts"]["f1"]["finding_id"] == "FOUND"


def test_a_fact_retracted_twice_remembers_both_findings(env):
    rec = Recorder()
    go(env, rec)
    first = _ledger(env[3])["facts"]["f1"]["finding_id"]
    w.retract(env[3], rec.resolve, project="p", reason="r1", fact_ids=["f1"])
    go(env, rec)
    second = _ledger(env[3])["facts"]["f1"]["finding_id"]
    assert second != first
    w.retract(env[3], rec.resolve, project="p", reason="r2", fact_ids=["f1"])
    assert _ledger(env[3])["retracted"]["f1"]["findings"] == [first, second]
