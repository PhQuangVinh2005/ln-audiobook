"""Original synthetic tests for measured config, identity-free tracing and full text."""
from datetime import datetime, timezone
import copy
from pathlib import Path

import pytest
import yaml

from lnab import tracing
from lnab.providers.registry import Registry
from lnab.storage import file_hash
from test_v2 import setup, Client as AnalysisClient
from test_v3 import WriterClient

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("flag,value", [("--ctx-size", "16384"), ("--cache-type-k", "f16"),
                                        ("--cache-type-v", "f16")])
def test_service_and_model_profile_must_agree_at_load(flag, value):
    data = yaml.safe_load((ROOT/"config/models.yaml").read_text())
    args = data["services"]["llama-27b"]["launch"]["argv"]
    args[args.index(flag)+1] = value
    with pytest.raises(ValueError, match="must equal model profile"):
        Registry.model_validate(data)


def test_trace_is_allowlisted_and_times_are_explicit(tmp_path):
    def clock():
        return datetime(2026, 12, 15, 12, 30, 5, 123456, tzinfo=timezone.utc)
    trace = tracing.Trace(tmp_path, "synthetic", book="test", clock=clock)
    with trace.active():
        tracing.emit("run_start", total_segments=20)
        tracing.emit("call_end", chapter=1, stage="p4_draft", unit="c001-w001",
                     prompt_tokens=20, completion_tokens=10, duration_s=2, decode_tok_s=8, status="received")
        tracing.emit("stage_end", chapter=1, stage="p4_draft", duration_s=3)
        tracing.emit("retry", chapter=1, stage="p4_draft")
        tracing.emit("split", chapter=1, stage="p4_draft")
        tracing.emit("failure", chapter=1, stage="p4_draft", error_class="CancelledWork", status="paused")
        tracing.emit("chapter_end", chapter=1, status="done", segments=10, duration_s=20)
    rows = tracing.read_events(trace.path)
    assert rows[0]["ts_utc"] == "2026-12-15T12:30:05.123+00:00"
    assert rows[0]["ts_local"] == "2026-12-15T19:30:05.123+07:00"
    assert all(set(tracing.IDS).issubset(r) for r in rows)
    with pytest.raises(ValueError, match="Unsupported"):
        trace.emit("failure", prompt="PRIVATE_SYNTHETIC_DO_NOT_LOG")
    assert "PRIVATE_SYNTHETIC" not in trace.path.read_text()
    result = tracing.timings(tmp_path, run_id="synthetic")
    assert result["stages"]["p4_draft"]["calls"] == 1
    assert result["stages"]["p4_draft"]["wall_s"] == 3
    assert result["stages"]["p4_draft"]["request_s"] == 2
    assert result["stages"]["p4_draft"]["failures"] == 0
    assert result["stages"]["p4_draft"]["decode_median_tok_s"] == 8
    assert result["eta_seconds"] == 20


def test_different_trace_clocks_do_not_change_identity_and_resume_calls_zero(tmp_path, monkeypatch):
    from test_v2 import execute
    settings, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    with tracing.Trace(work, "clock-one", clock=lambda: datetime(2020, 1, 1, tzinfo=timezone.utc)).active():
        execute(settings, root, work, pool, chapters="1", generate_check=False)
    before = {name: file_hash(path) for path in ctx.paths.path("analysis/v2").rglob("*.json")
              if (name := str(path)).endswith("result.json")}
    calls = len(pool.client.calls)
    identities = [(j["unit"], j["stage"], j["input_hash"], j["config_hash"]) for j in ctx.state.jobs()]
    with tracing.Trace(work, "clock-two", clock=lambda: datetime(2030, 1, 1, tzinfo=timezone.utc)).active():
        result = execute(settings, root, work, pool, chapters="1", generate_check=False)
    assert result["model_calls_this_run"] == 0 and len(pool.client.calls) == calls
    assert identities == [(j["unit"], j["stage"], j["input_hash"], j["config_hash"]) for j in ctx.state.jobs()]
    assert all(file_hash(Path(name)) == digest for name, digest in before.items())
    assert ctx.state.job("ch001", "p2_analysis")["started_at"].endswith("+00:00")
    assert ctx.state.job("ch001", "p2_analysis")["finished_at"].endswith("+00:00")


def full_fixture(tmp_path, monkeypatch):
    from lnab.providers.router import ModelRouter
    settings, root, work, ctx, _ = setup(tmp_path, monkeypatch)
    config = root/"config/models.yaml"
    data = yaml.safe_load(config.read_text())
    for role in data["roles"].values():
        role["model"] = "qwen-local-openai"
    config.write_text(yaml.safe_dump(data, sort_keys=False))
    monkeypatch.setattr(ModelRouter, "provenance", lambda self, m: {"id": m.id, "test": True})
    analysis, writer = AnalysisClient(), WriterClient()
    class Client:
        def token_count(self, text):
            return len(text)//4
        def prompt_tokens(self, *args):
            return 100
        def request(self, prompt, text, *, schema, **kwargs):
            fields = schema["properties"]
            target = writer if "summary_en" in fields or any(k.startswith("c00") for k in fields) else analysis
            return target.request(prompt, text, schema=schema, **kwargs)
    class Pool:
        def ensure_openai(self, model):
            return Client()
        def configure_registry(self, registry):
            pass
    return settings, root, work, ctx, Pool(), analysis, writer


def test_full_volume_worker_core_passes_chapter_four_without_human_approval(tmp_path, monkeypatch):
    from lnab.volume_run import run
    settings, root, work, ctx, pool, analysis, writer = full_fixture(tmp_path, monkeypatch)
    result = run("school", settings, root, work, run_id="synthetic-full", explicit=True,
                 services=pool, cancel_check=lambda: None)
    assert result["chapters_done"] == [1, 2, 3, 4]
    assert result["automatic_approvals"] == result["audio_calls"] == 0
    assert (work/"v3.2/export/school/ch004.vi.md").is_file()
    assert all(ctx.state.head(n) is None for n in range(1, 5))
    before = len(analysis.calls) + len(writer.calls)
    again = run("school", settings, root, work, run_id="synthetic-full", explicit=True,
                services=pool, cancel_check=lambda: None)
    assert again["chapters_done"] == [1, 2, 3, 4]
    assert len(analysis.calls) + len(writer.calls) == before


def test_failed_chapter_does_not_process_later_dependents(tmp_path, monkeypatch):
    from lnab import volume_run
    settings, root, work, ctx, pool, _, _ = full_fixture(tmp_path, monkeypatch)
    original = volume_run.pipeline.run
    def failed(ctx, numbers, *args, **kwargs):
        if numbers == [2] and kwargs.get("action") == "analyze":
            raise ValueError("Synthetic chapter failure")
        return original(ctx, numbers, *args, **kwargs)
    monkeypatch.setattr(volume_run.pipeline, "run", failed)
    with pytest.raises(ValueError, match="Synthetic chapter"):
        volume_run.run("school", settings, root, work, run_id="synthetic-fail", explicit=True,
                       services=pool, cancel_check=lambda: None)
    rows = tracing.read_events(work/"runs/synthetic-fail/events.jsonl")
    assert {r["chapter"] for r in rows if r["event"] == "blocked"} == {2, 3, 4}
    assert ctx.state.job("ch001", "p7_memory")["status"] == "DONE"
    assert (work/"v3.2/export/school/ch001.vi.md").is_file()
    assert not (work/"v3.2/export/school/ch003.vi.md").exists()


def test_human_snapshot_rejects_changed_approval():
    from lnab.volume_run import ensure_human_unchanged, snapshot_human
    from lnab.storage import ArtifactConflict
    data = {"characters": [{"id": "a", "origin": "manual", "status": "approved", "facts": []}]}
    class Store:
        def load(self, **kwargs):
            return copy.deepcopy(data)
    before = snapshot_human(Store())
    data["characters"][0]["facts"].append({"value": "changed"})
    with pytest.raises(ArtifactConflict):
        ensure_human_unchanged(Store(), before)


def test_targeted_worker_claim_cannot_pick_unrelated_audio(tmp_path):
    from lnab.queue import Queue
    queue = Queue(tmp_path)
    audio = queue.submit("other-book", {"action": "tts"})
    wanted = queue.submit("one-book", {"action": "volume_text"})
    assert queue.claim("synthetic-owner", wanted["id"])["id"] == wanted["id"]
    assert queue.get(audio["id"])["status"] == "QUEUED"


def test_service_stop_stays_in_run_log_after_active_scope_exits(tmp_path, monkeypatch):
    import socket
    import sys
    from lnab.services import manager
    monkeypatch.setattr(manager, "gpu_memory", lambda: {"gpus": [{"used_mib": 100, "free_mib": 1000}]})
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    service = manager.Service([sys.executable, str(ROOT/"tests/fixtures/fake_openai_server.py"),
        "--port", str(port)], port, tmp_path, tmp_path/"unused.log", log_output=False)
    trace = tracing.Trace(tmp_path, "synthetic-service")
    with trace.active():
        service.__enter__()
    service.stop()
    assert [r["event"] for r in tracing.read_events(trace.path)] == [
        "service_start", "service_ready", "service_stop"]
