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
    go(env, rec, grades={"f1": {"tier": "tool_verified", "quality": 1.0, "receipt_ids": ["r1"]}})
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
