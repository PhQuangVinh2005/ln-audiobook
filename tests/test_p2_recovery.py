"""Original synthetic P2 degradation and detached-worker failure regressions."""
import copy
from datetime import datetime, timezone
import io
import json
import re
import sys

import pytest
import typer

from lnab import tracing
from lnab.storage import file_hash
from lnab.translation import analysis, context, literary, turns
from lnab.translation.contracts import analysis_schema
from lnab.translation.inference import ValidationExhausted, validate_schema
from lnab.translation.pass_state import PassState
from test_v2 import ROOT, execute, setup
from test_v32 import full_fixture


def test_click_strings_and_bytes_through_worker_timestamp_path(tmp_path, monkeypatch):
    from lnab.config import load_config
    from lnab.queue import Queue
    from lnab.worker import run_worker
    settings, _ = load_config(ROOT/"config/default.yaml")
    work = tmp_path/"work"
    queue = Queue(work)
    queue.submit("synthetic", {"settings": settings.model_dump(), "root": str(ROOT),
                              "action": "translate", "chapters": "1", "explicit": False})
    stdout, stderr = io.StringIO(), io.StringIO()
    monkeypatch.setattr(sys, "stdout", stdout)
    monkeypatch.setattr(sys, "stderr", stderr)
    monkeypatch.setattr("lnab.application.validate_queued_inputs", lambda *args: None)
    class Pool:
        def __init__(self, *args):
            self.kind = "llm"
        def close(self):
            pass
    def task(*args, **kwargs):
        typer.echo("synthetic string")
        typer.echo(b"synthetic bytes")
        typer.echo(b"invalid utf8 \xff", err=True)
        assert sys.stdout.buffer is sys.stdout
        assert sys.stdout.encoding == "utf-8" and not sys.stdout.isatty()
        sys.stdout.flush()
        return {"ok": True}
    result = run_worker(work, once=True, execute=task, pool_factory=Pool)
    # Exercise the CLI's post-worker summary path as well.
    typer.echo(json.dumps(result))
    assert result["outcomes"][0]["status"] == "DONE"
    assert sys.stdout.write_errors == sys.stderr.write_errors == 0
    assert "synthetic string" in stdout.getvalue() and "synthetic bytes" in stdout.getvalue()
    assert "invalid utf8 \ufffd" in stderr.getvalue()
    for line in (stdout.getvalue()+stderr.getvalue()).splitlines():
        assert datetime.fromisoformat(line.split(" ", 1)[0]).utcoffset().total_seconds() == 0


def test_logging_io_errors_do_not_terminate_work(tmp_path):
    class Broken:
        def write(self, value):
            raise OSError("synthetic logging disk error")
        def flush(self):
            raise OSError("synthetic logging disk error")
    stream = tracing.TimestampStream(Broken())
    assert stream.write(b"synthetic \xff\n") > 0
    stream.flush()
    assert stream.write_errors == 2 and stream.encoding == "utf-8" and not stream.isatty()
    (tmp_path/"not-a-directory").write_text("synthetic")
    trace = tracing.Trace(tmp_path/"not-a-directory", "synthetic")
    trace.emit("call_end", duration_s=1)
    assert trace.io_error_class in {"NotADirectoryError", "FileExistsError"}


@pytest.mark.parametrize("scope", ["parent", "quote"])
@pytest.mark.parametrize("field", ["speaker", "addressee"])
def test_unlisted_requires_its_own_description_in_generation_schema(scope, field):
    sid, qid = "c001-s0001", "c001-s0001-q001"
    quote = {"type": "speech", "speaker": "unknown", "addressee": "none", "channel": "spoken",
             "confidence": "low", "cue_type": "context"}
    row = {"kind": "dialogue", "speaker": "unknown", "addressee": "none", "channel": "spoken",
           "confidence": "low", "cue_type": "context", "attitude": "", "register": "unknown",
           "emotion": "", "evidence": [sid], "quote_attribution": {qid: quote}}
    unit = row if scope == "parent" else quote
    unit[field] = "unlisted"
    schema = analysis_schema([sid], [sid], [], quote_ids=[qid])
    data = {"segments": {sid: row}, "pov": "unknown"}
    with pytest.raises(ValueError):
        validate_schema(data, schema)
    unit[field+"_description"] = ""
    with pytest.raises(ValueError):
        validate_schema(data, schema)
    unit[field+"_description"] = "an unnamed visitor"
    validate_schema(data, schema)


@pytest.mark.parametrize("interrupted", [False, True])
def test_p2_three_attempts_then_halves_once_salvage_and_cached_resume(tmp_path, monkeypatch, interrupted):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, action="enrich")
    original = pool.client.request
    bad, recover_from_parent = "c001-s0005", "c001-s0002"
    requests = []
    def invalid(prompt, text, **kwargs):
        response = original(prompt, text, **kwargs)
        payload = json.loads(text)
        if "target_ids" not in payload:
            pytest.fail("E1/E1b inference must stay cached")
        requests.append(payload["target_ids"])
        data = json.loads(response["content"])
        if bad in data["segments"]:
            data["segments"][bad]["speaker"] = "unlisted"
        # This half omits a segment that IS valid in the parent receipt.
        if bad not in data["segments"] and recover_from_parent in data["segments"]:
            data["segments"].pop(recover_from_parent)
        response["content"] = json.dumps(data)
        return response
    monkeypatch.setattr(pool.client, "request", invalid)
    save = PassState.save
    def interrupt(self, name, data):
        save(self, name, data)
        if self.stage == "p2_analysis" and name == "windows/w0001a.json":
            raise KeyboardInterrupt("synthetic half checkpoint stop")
    trace = tracing.Trace(work, "synthetic-recovery", book="school")
    with trace.active():
        if interrupted:
            with monkeypatch.context() as m:
                m.setattr(PassState, "save", interrupt)
                with pytest.raises(KeyboardInterrupt):
                    execute(s, root, work, pool, action="analyze", chapters="1")
        result = execute(s, root, work, pool, action="analyze", chapters="1", explicit=True)
    summary = result["p2"]["1"]
    assert summary["degraded_segments"] == 1 and summary["degraded_ids"] == [bad]
    assert summary["coverage"] == 13 and summary["split_count"] == 1
    saved = literary.saved(ctx, "p2_analysis", "ch001")
    rows = {r["id"]: r for r in saved["segments"]}
    assert rows[recover_from_parent]["kind"] == "narration"
    assert not rows[recover_from_parent].get("degradation")
    assert all(rows[bad][field] == "unknown" for field in ("speaker", "addressee", "channel"))
    assert "p2_validation_degraded" in rows[bad]["review_flags"]
    assert all(q["speaker"] == q["addressee"] == q["channel"] == "unknown"
               for q in rows[bad]["quote_attribution"].values())
    base = ctx.paths.path(f"analysis/v2/p2_analysis/ch001/{ctx.state.job('ch001', 'p2_analysis')['input_hash']}")
    assert {p.name for p in (base/"attempts").glob("w0001*.json")} == {
        "w0001-0.json", "w0001-1.json", "w0001-2.json", "w0001a-0.json", "w0001b-0.json"}
    recovery = json.loads((base/"recoveries/w0001a.json").read_text())
    assert "/attempts/w0001-" in recovery["selected_sources"][recover_from_parent]
    before = {p: (file_hash(p), p.stat().st_mtime_ns) for p in base.rglob("*.json")}
    calls = len(requests)
    assert execute(s, root, work, pool, action="analyze", chapters="1", explicit=True)["model_calls_this_run"] == 0
    assert len(requests) == calls
    assert before == {p: (file_hash(p), p.stat().st_mtime_ns) for p in before}
    events = tracing.read_events(trace.path)
    reasons = [r for r in events if r["event"] == "p2_validation_degraded"]
    assert len(reasons) == 1 and reasons[0]["unit"] == bad
    assert reasons[0]["reason_code"] and reasons[0]["chapter"] == 1
    assert tracing.timings(work, run_id="synthetic-recovery")["chapters"]["1"]["degraded_segments"] == 1


def test_unknown_recovery_is_not_filled_by_later_heuristics():
    from lnab.translation.p2_recovery import unknown_row
    source = {"id": "c001-s0001", "text": '"Wait," Mira said.', "styles": [], "scene_id": "scene"}
    hint = unknown_row(source, "synthetic invalid attribution", [])
    original = copy.deepcopy(hint)
    cards = [{"id": "mira", "entity_kind": "person", "label": "Mira", "facts": []}]
    assert context.effective(source, hint, cards, "mira")["speaker"] == "unknown"
    turns.fill_unknown_turns([hint], {source["id"]: source}, [
        {"id": "mira", "entity_kind": "person", "names": [{"value": "Mira"}]}])
    assert hint == original


def test_truncated_output_preserves_only_complete_segment_values():
    from lnab.translation.p2_recovery import complete_segments
    prefix = '{"pov":"unknown","segments":{"c001-s0001":{"kind":"narration"},'
    assert complete_segments(prefix+'"c001-s0002":{"kind":') == {
        "c001-s0001": {"kind": "narration"}}
    assert complete_segments('{"notes":"{\\"segments\\": {\\"c001-s0001\\": {}}}"') == {}
    assert complete_segments('{"segments":{"c001-s0001":{},"c001-s0001":{}}}') == {}


@pytest.mark.parametrize("interrupted", [False, True])
def test_prompt_correction_inherits_old_failed_batch_without_repeating_parent(tmp_path, monkeypatch, interrupted):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, action="enrich")
    prompt = root/"config/prompts/scene_analysis.md"
    old_prompt = prompt.read_text()
    original_request, original_call = pool.client.request, analysis.call
    def invalid(prompt, text, **kwargs):
        response = original_request(prompt, text, **kwargs)
        data = json.loads(response["content"])
        if "c001-s0005" in data.get("segments", {}):
            data["segments"]["c001-s0005"]["speaker"] = "unlisted"
        response["content"] = json.dumps(data)
        return response
    def old_blocking_call(*args, **kwargs):
        try:
            return original_call(*args, **kwargs)
        except ValidationExhausted as exc:
            raise ValueError(str(exc)) from exc  # Previous P2 had no degradation policy.
    with monkeypatch.context() as m:
        m.setattr(analysis, "STAGE_VERSION", 5)
        m.setattr(analysis, "call", old_blocking_call)
        m.setattr(pool.client, "request", invalid)
        with pytest.raises(ValueError, match="failed after 3"):
            execute(s, root, work, pool, action="analyze", chapters="1")
    old_hash = ctx.state.job("ch001", "p2_analysis")["input_hash"]
    base = ctx.paths.path(f"analysis/v2/p2_analysis/ch001/{old_hash}")
    before = {p: (file_hash(p), p.stat().st_mtime_ns) for p in base.rglob("*.json")}
    prompt.write_text(old_prompt+"\nSynthetic contract clarification.\n")
    if interrupted:
        read = PassState.read
        def crash(self, name):
            if self.stage == "p2_analysis" and name == "splits/w0001.json":
                raise KeyboardInterrupt("synthetic interruption after new identity")
            return read(self, name)
        with monkeypatch.context() as m:
            m.setattr(PassState, "read", crash)
            with pytest.raises(KeyboardInterrupt):
                execute(s, root, work, pool, action="analyze", chapters="1", explicit=True)
    calls = len(pool.client.calls)
    execute(s, root, work, pool, action="analyze", chapters="1", explicit=True)
    new_hash = ctx.state.job("ch001", "p2_analysis")["input_hash"]
    assert new_hash != old_hash
    fresh = ctx.paths.path(f"analysis/v2/p2_analysis/ch001/{new_hash}")
    split = json.loads((fresh/"splits/w0001.json").read_text())
    assert split["inherited_from"].endswith(old_hash)
    assert not list((fresh/"attempts").glob("w0001-*.json"))
    assert all(len(p["target_ids"]) < len(split["targets"]) for p in pool.client.calls[calls:])
    assert before == {p: (file_hash(p), p.stat().st_mtime_ns) for p in before}


def test_full_volume_continues_after_degraded_p2_and_reports_counts(tmp_path, monkeypatch):
    from lnab.volume_run import run
    settings, root, work, ctx, pool, client, _ = full_fixture(tmp_path, monkeypatch)
    original = client.request
    def invalid(prompt, text, **kwargs):
        response = original(prompt, text, **kwargs)
        data = json.loads(response["content"])
        if "c002-s0005" in data.get("segments", {}):
            data["segments"]["c002-s0005"]["speaker"] = "unlisted"
        response["content"] = json.dumps(data)
        return response
    monkeypatch.setattr(client, "request", invalid)
    result = run("school", settings, root, work, run_id="synthetic-full-degraded", explicit=True,
                 services=pool, cancel_check=lambda: None)
    assert result["chapters_done"] == [1, 2, 3, 4]
    assert result["p2_degraded_by_chapter"]["2"] == 1
    assert "Chapter 2: 1" in (work/"v3.2/progress.md").read_text()
    assert "Chapter 2: 1" in (work/"v3.2/report.md").read_text()
    p3 = literary.saved(ctx, "p3_context", "ch002")["contexts"]["c002-s0005"]
    assert p3["analysis"]["review_flags"] == ["p2_validation_degraded"]
    assert all(u["speaker"] == u["addressee"] == u["channel"] == "unknown" for u in p3["units"])
    calls = len(client.calls)
    run("school", settings, root, work, run_id="synthetic-full-degraded", explicit=True,
        services=pool, cancel_check=lambda: None)
    assert len(client.calls) == calls


def test_e1b_exhaustion_still_blocks_without_p2_degradation(tmp_path, monkeypatch):
    from lnab.volume_run import run
    from lnab.translation import consolidation
    settings, root, work, ctx, pool, client, _ = full_fixture(tmp_path, monkeypatch)
    original = client.request
    def invalid(prompt, text, **kwargs):
        if "proposals" in kwargs["schema"]["properties"]:
            return {"content": "not JSON", "finish_reason": "stop", "reasoning": "", "seconds": .1}
        return original(prompt, text, **kwargs)
    monkeypatch.setattr(client, "request", invalid)
    monkeypatch.setattr(consolidation, "IDENTITY_CUES", re.compile("."))
    with pytest.raises(ValidationExhausted):
        run("school", settings, root, work, run_id="synthetic-e1b-failed", explicit=True,
            services=pool, cancel_check=lambda: None)
    assert not ctx.state.job("ch001", "p2_analysis")
    text = (work/"v3.2/progress.md").read_text()
    assert "## FAILED" in text and "- stage: e1_consolidate" in text
    assert tracing.timings(work, run_id="synthetic-e1b-failed")["degraded_segments"] == 0


def test_progress_and_cli_share_persisted_eta_and_failure_detail(tmp_path):
    trace = tracing.Trace(tmp_path, "synthetic-eta", book="school",
                          clock=lambda: datetime(2026, 1, 1, tzinfo=timezone.utc))
    with trace.active():
        tracing.emit("run_start", total_segments=20)
        tracing.emit("chapter_end", chapter=1, status="done", segments=10, duration_s=20)
        tracing.emit("p2_validation_degraded", chapter=2, stage="p2_analysis", unit="c002-s0001")
        tracing.emit("p2_validation_degraded", chapter=2, stage="p2_analysis", unit="c002-s0001")
    destination = tmp_path/"progress.md"
    first = tracing.write_progress(tmp_path, "synthetic-eta", destination, book="school")
    # A fresh CLI invocation must not shift the date by time spent since checkpoint.
    again = tracing.timings(tmp_path, run_id="synthetic-eta", book="school")
    assert first["eta_local"] == again["eta_local"] == "2026-01-01T07:00:20.000+07:00"
    assert first["degraded_segments"] == 1
    assert "Chapter 2: 1" in destination.read_text()
    trace.emit("run_end", status="failed")
    tracing.record_failure(tmp_path, "synthetic-eta", book="school", chapter=2, stage="p4_draft",
                           unit="w0001", error_class="ValueError", message="synthetic exact reason")
    result = tracing.write_progress(tmp_path, "synthetic-eta", destination, book="school")
    assert result["eta_local"] is None
    assert "## FAILED" in destination.read_text() and "synthetic exact reason" in destination.read_text()


def test_pause_is_not_upstream_failure(tmp_path, monkeypatch):
    from lnab import volume_run
    from lnab.cache import CancelledWork
    settings, root, work, _, pool, _, _ = full_fixture(tmp_path, monkeypatch)
    def pause():
        raise CancelledWork("synthetic safe pause")
    with pytest.raises(CancelledWork):
        volume_run.run("school", settings, root, work, run_id="synthetic-pause", explicit=True,
                       services=pool, cancel_check=pause)
    events = tracing.read_events(work/"runs/synthetic-pause/events.jsonl")
    assert not any(r["event"] == "blocked" for r in events)
    assert events[-1]["status"] == "paused"
    assert "## FAILED" not in (work/"v3.2/progress.md").read_text()


@pytest.mark.parametrize("stage", ["p4_draft", "p5_refine", "p6_checks", "p7_memory"])
def test_non_p2_failure_still_blocks_and_writes_failed_before_reporting(tmp_path, monkeypatch, stage):
    from lnab import volume_run
    settings, root, work, ctx, pool, _, _ = full_fixture(tmp_path, monkeypatch)
    original = literary.run
    def fail(ctx, numbers, *args, **kwargs):
        if numbers == [2]:
            ctx.v2_active = ("ch002", stage)
            ctx.failure_context = {"stage": stage, "unit": "w0001", "chapter": 2}
            raise ValidationExhausted("synthetic non-P2 exhausted validation")
        return original(ctx, numbers, *args, **kwargs)
    monkeypatch.setattr(literary, "run", fail)
    real_report = volume_run.report
    def broken_report(*args, **kwargs):
        if kwargs["status"] == "failed":
            text = (work/"v3.2/progress.md").read_text()
            assert "## FAILED" in text and f"- stage: {stage}" in text and "- unit: w0001" in text
            raise RuntimeError("synthetic optional report failure")
        return real_report(*args, **kwargs)
    monkeypatch.setattr(volume_run, "report", broken_report)
    with pytest.raises(ValidationExhausted, match="synthetic non-P2"):
        volume_run.run("school", settings, root, work, run_id="synthetic-blocked", explicit=True,
                       services=pool, cancel_check=lambda: None)
    assert ctx.state.job("ch001", "p7_memory")["status"] == "DONE"
    assert not ctx.state.job("ch003", "p2_analysis")
    events = tracing.read_events(work/"runs/synthetic-blocked/events.jsonl")
    assert {r["chapter"] for r in events if r["event"] == "blocked"} == {2, 3, 4}
