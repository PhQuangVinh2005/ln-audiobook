"""Synthetic tests for E1 window limits and supervised API volume runs. Mock HTTP only, no network."""
import json
from types import SimpleNamespace
from pathlib import Path
from zipfile import ZipFile

import httpx
import pytest
import yaml

from lnab import application, tracing, volume_run
from lnab.cache import CancelledWork, StaleWork
from lnab.providers.backends import APIProvider, ProviderRequestFailed
from lnab.providers.registry import Budget, load_registry
from lnab.providers.router import ModelRouter
from lnab.providers.safety import (CostCapExceeded, CostLedger, ProviderApprovalRequired, ProviderOutage,
                                   RunPaused, authorize)
from lnab.translation import recovery
from lnab.worker import run_worker
from test_v2 import execute
from test_v32 import full_fixture

ROOT = Path(__file__).resolve().parents[1]
ROLES = ("analysis", "translation", "refine", "review")
MOCK = {"id": "mock-api", "provider": "openai_compatible", "model": "mock", "model_name": "mock", "version": "1",
        "base_url": "https://api.example.invalid/v1", "key_env": "MOCK_API_KEY", "context_size": 32768,
        "max_output": 4096, "structured_output": "json_schema", "schema_counted": False,
        "cost_per_million": {"input": "0.28", "output": "1.20"}, "data_policy": "synthetic", "verified": True,
        "max_retries": 3, "backoff_s": 1, "backoff_cap_s": 8}


def two_chapter_epub(path):
    with ZipFile(path, "w") as z:
        z.writestr("META-INF/container.xml",
                   '<container><rootfiles><rootfile full-path="book.opf"/></rootfiles></container>')
        z.writestr("book.opf", '<package><manifest>' + "".join(
            f'<item id="c{n}" href="c{n}.xhtml"/>' for n in (1, 2)) + '</manifest><spine>' + "".join(
            f'<itemref idref="c{n}"/>' for n in (1, 2)) + '</spine></package>')
        for n in (1, 2):
            paragraphs = ["Mira, a schoolgirl, entered the classroom.", "Ivo, the teacher, greeted Mira.",
                          "Mira was a 13-year-old student.", '"Good morning, sir," Mira said to Ivo.',
                          "Ivo pointed at a blue notebook.", "Mira took a key from her pocket.",
                          "Ivo opened the garden door.", "Mira watched the clouds.",
                          "The next morning, Mira returned to the classroom.", "Ivo waved to Mira.", "Mira smiled."]
            z.writestr(f"c{n}.xhtml", f"<html><body><h1>Chapter {n}</h1>" + "".join(
                f"<p>{p}</p>" for p in paragraphs[:8]) + "<hr/>" + "".join(
                f"<p>{p}</p>" for p in paragraphs[8:]) + "</body></html>")
    return path


@pytest.fixture
def book(tmp_path, monkeypatch):
    import test_v2
    monkeypatch.setattr(test_v2, "fixture_epub", two_chapter_epub)
    monkeypatch.setenv("MOCK_API_KEY", "synthetic-key")
    settings, root, work, ctx, pool, _, _ = full_fixture(tmp_path, monkeypatch)
    path = root/"config/models.yaml"
    data = yaml.safe_load(path.read_text())
    data["models"].append(MOCK)
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    pool.close, pool.kind = lambda: None, None
    return SimpleNamespace(settings=settings, root=root, work=work, ctx=ctx, pool=pool)


class Provider:
    """Answers API requests with the synthetic role clients; can simulate an outage on translation calls."""
    def __init__(self, pool):
        self.client, self.requests, self.outage, self.sleeps = pool.ensure_openai(None), 0, None, []

    def __call__(self, request):
        self.requests += 1
        body = json.loads(request.content)
        schema = body["response_format"]["json_schema"]["schema"]
        fields = schema["properties"]
        if self.outage and ("summary_en" in fields or any(k.startswith("c00") for k in fields)):
            return httpx.Response(self.outage, headers={"Retry-After": "2"} if self.outage == 429 else {})
        reply = self.client.request(body["messages"][0]["content"], body["messages"][1]["content"], schema=schema)
        return httpx.Response(200, json={"choices": [{"message": {"content": reply["content"]},
            "finish_reason": reply["finish_reason"]}], "usage": {"prompt_tokens": 1000, "completion_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 400}}})


def use_provider(monkeypatch, provider):
    class Router(ModelRouter):
        def client(self, model):
            if model.provider != "openai_compatible":
                return super().client(model)
            return APIProvider(model, self.root, self.work, self.ledger, transport=httpx.MockTransport(provider),
                               cancel_check=lambda: self.cancel_check(), sleep=provider.sleeps.append)
    monkeypatch.setattr(volume_run, "ModelRouter", Router)


def submit(book, run="api-run", chapters="1", cap="5", consent=True, **kwargs):
    if consent:
        authorize(book.work/"model-permissions.json", load_registry(
            book.root/"config/models.yaml", use_local=False).entry("mock-api"))
    return application.submit_volume_text(
        "school", book.settings, book.root, book.work, run_id=run, chapters=chapters,
        model_roles=[f"{r}=mock-api" for r in ROLES], model_run_id="api-ledger", model_cost_cap=cap, **kwargs)


def work_through(book, run="api-run"):
    return run_worker(book.work, once=True, run_id=run, pool_factory=lambda *_: book.pool)["outcomes"][0]


def events(book, run="api-run"):
    return tracing.read_events(book.work/"runs"/run/"events.jsonl")


def test_submission_refuses_api_roles_without_ledger_or_consent(book):
    roles = [f"{r}=mock-api" for r in ROLES]
    args = ("school", book.settings, book.root, book.work)
    with pytest.raises(ValueError, match="--model-run-id"):
        application.submit_volume_text(*args, run_id="x", model_roles=roles)
    with pytest.raises(ValueError, match="go together"):
        application.submit_volume_text(*args, run_id="x", model_roles=roles, model_run_id="only-id")
    with pytest.raises(ProviderApprovalRequired):
        submit(book, consent=False)
    assert not (book.work/"model-permissions.json").exists()  # Consent is never recorded automatically.
    with pytest.raises(ValueError, match="not in this book"):
        submit(book, chapters="1,9")
    thinking = ["analysis=deepseek-flash-think"]
    with pytest.raises(ValueError, match="thinking-off"):
        application.submit_volume_text(*args, run_id="x", model_roles=thinking, model_run_id="i", model_cost_cap="1")


def test_api_run_with_chapter_subset_then_more_chapters_and_no_gpu(book, monkeypatch):
    provider = Provider(book.pool)
    use_provider(monkeypatch, provider)
    submit(book)
    assert json.loads((book.work/"runs/api-run/job.json").read_text())["remote"] is True
    assert work_through(book)["status"] == "DONE"
    assert not hasattr(book.pool, "launch_admission")  # No GPU admission for an API-only run.
    rows = events(book)
    assert [r["total_chapters"] for r in rows if r["event"] == "run_start"] == [1]
    assert {r["chapter"] for r in rows if r["event"] == "chapter_end"} == {1}
    assert book.ctx.state.job("v2-e1", "e1_extract")["status"] == "DONE"  # E1 covered the whole volume
    assert book.ctx.state.job("ch002", "p7_memory") is None
    report = json.loads((book.work/"v3.2/report.json").read_text())
    assert report["status"] == "done" and report["chapters_done"] == [1]
    export = (book.work/"v3.2/export/school/school.vi.md").read_text()
    assert "Chapter 1" in export and "Chapter 2" not in export
    ends = [r for r in rows if r["event"] == "call_end"]
    assert ends and all(r["cached_tokens"] == 400 and r["cost_usd"] > 0 for r in ends)
    expected = sum(r["cost_usd"] for r in ends)
    assert sum(v["settled_usd"] for v in report["usage_by_stage"].values()) == pytest.approx(expected)
    assert report["usage_by_stage"]["p4_draft"]["cached_tokens"] > 0
    assert report["per_chapter_calls"]["1"]["settled_usd"] > 0
    assert report["ledger"]["calls"] == len(ends) and float(report["ledger"]["settled_usd"]) == pytest.approx(expected)
    assert "## Tokens and USD" in (book.work/"v3.2/progress.md").read_text()
    # Same run ID, more chapters: finished chapters are not redone.
    submit(book, chapters="1-2")
    before = provider.requests
    assert work_through(book)["status"] == "DONE"
    rows = events(book)
    assert sorted(r["chapter"] for r in rows if r["event"] == "chapter_end") == [1, 2]
    assert json.loads((book.work/"v3.2/report.json").read_text())["chapters_done"] == [1, 2]
    assert provider.requests > before
    drafts = [r for r in rows if r["event"] == "call_start" and r["stage"] == "p4_draft"]
    assert {r["chapter"] for r in drafts} == {1, 2} and len({(r["chapter"], r["unit"]) for r in drafts}) == len(drafts)
    export = (book.work/"v3.2/export/school/school.vi.md").read_text()
    assert "Chapter 1" in export and "Chapter 2" in export


def test_outage_pauses_the_run_without_degraded_text_and_resumes(book, monkeypatch):
    provider = Provider(book.pool)
    provider.outage = 503
    use_provider(monkeypatch, provider)
    restarts = []
    monkeypatch.setattr(recovery, "restart_owned", lambda *a, **k: restarts.append(1) or True)
    submit(book)
    outcome = work_through(book)
    assert outcome["status"] == "CANCELLED" and "ProviderOutage" in outcome["error"]
    assert len(provider.sleeps) >= 3 and not restarts
    rows = events(book)
    assert rows[-1]["event"] == "run_end" and rows[-1]["status"] == "paused"
    assert not any(r["event"] == "degraded" for r in rows)
    assert not (book.work/"v3.2/degradations.json").exists()
    assert (book.work/"runs/api-run/pause").read_text().strip() == "requested"
    assert not any(j["status"] == "FAILED" for j in book.ctx.state.jobs())
    ledger = json.loads((book.work/"model-costs/api-ledger.json").read_text())["calls"]
    held = [c for c in ledger.values() if c["status"] == "reserved"]
    assert len(held) == 4  # 1 + max_retries attempts that may have been billed stay reserved
    paused = [r for r in rows if r["event"] == "call_end" and r["status"] == "paused"]
    assert paused and paused[0]["reserved_usd"] > 0
    assert "paused" in (book.work/"v3.2/progress.md").read_text()
    provider.outage = None
    # A restarted worker stays idle until an explicit resume.
    assert run_worker(book.work, once=True, run_id="api-run", pool_factory=lambda *_: book.pool)["outcomes"] == []
    assert application.control_volume_run(book.work, "api-run", "resume")["status"] == "QUEUED"
    assert work_through(book)["status"] == "DONE"
    ledger = json.loads((book.work/"model-costs/api-ledger.json").read_text())["calls"]
    assert any("~" in key for key in ledger)  # The interrupted call was retried under a derived ID.
    assert sum(c["status"] == "reserved" for c in ledger.values()) == 4  # and the old reservations still count
    assert recovery.MARKER not in (book.work/"v3.2/export/school/ch001.vi.md").read_text()
    assert not (book.work/"v3.2/degradations.json").exists()


def test_reached_cost_cap_pauses_at_once(book, monkeypatch):
    provider = Provider(book.pool)
    use_provider(monkeypatch, provider)
    submit(book, cap="0.0001")
    outcome = work_through(book)
    assert outcome["status"] == "CANCELLED" and "CostCapExceeded" in outcome["error"]
    assert provider.requests == 0 and events(book)[-1]["status"] == "paused"


def test_worker_and_watchdog_skip_gpu_probes_for_api_runs(book, tmp_path, monkeypatch):
    from lnab import watchdog
    submit(book)
    for name in ("service_healthy", "vram_free", "gpu_compute_foreign"):
        monkeypatch.setattr(watchdog, name, lambda *a, **k: pytest.fail("local probe used for an API run"))
    monkeypatch.setattr(watchdog, "unit_active", lambda unit: True)
    observed = watchdog.observe(book.work, "api-run", "u", port=None, root=book.root, remote=True)
    assert observed["server_healthy"] and not observed["foreign_compute"] and observed["vram_free_mib"] is None
    assert watchdog.classify(observed) is None

    class Ops:
        calls = []
        disk_min_gb = 5.0
        def __getattr__(self, name):
            def call(*a):
                self.calls.append(name)
                return True
            return call
    ops = Ops()
    supervisor = watchdog.Supervisor(work=book.work, run_id="api-run", book="school", unit="u", root=book.root,
                                     ops=ops, interval=10)
    assert supervisor.remote
    supervisor.restart("crashed", 1, [])
    assert not {"stop_owned_servers", "wait_vram", "admit"} & set(ops.calls) and "start_worker" in ops.calls


# ---- provider transport -------------------------------------------------------------------

def adapter(tmp_path, handler, *, cancel=None, **changes):
    model = type(load_registry(ROOT/"config/models.yaml", use_local=False).entry("deepseek-flash")).model_validate(
        {**MOCK, **changes})
    import os
    os.environ["MOCK_API_KEY"] = "synthetic-key"
    authorize(tmp_path/"model-permissions.json", model)
    ledger, sleeps = CostLedger(tmp_path, "r", "5"), []
    provider = APIProvider(model, ROOT, tmp_path, ledger, transport=httpx.MockTransport(handler),
                           cancel_check=cancel, sleep=sleeps.append)
    return provider, ledger, sleeps, model


def ask(provider, model, call_id="one"):
    return provider.request("p", "x", {"type": "object"}, Budget.from_model(model), call_id=call_id)


OK = {"choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
      "usage": {"prompt_tokens": 10, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 4}}}


def test_429_is_released_honours_retry_after_and_cached_tokens_cost_full_price(tmp_path):
    answers = iter([httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(200, json=OK)])
    provider, ledger, sleeps, model = adapter(tmp_path, lambda request: next(answers))
    response = ask(provider, model)
    assert sum(sleeps) >= 7 and response["usage"]["cached_tokens"] == 4
    assert response["cost"] == str((model.cost_per_million.input*10 + model.cost_per_million.output*5)/1000000)
    assert list(ledger.data["calls"]) == ["one#1"] and ledger.data["calls"]["one#1"]["status"] == "settled"
    assert response["retained_usd"] == "0"


def test_5xx_stays_reserved_then_outage_pauses_with_retained_amount(tmp_path):
    seen = []
    provider, ledger, sleeps, model = adapter(tmp_path, lambda r: seen.append(1) or httpx.Response(503))
    with pytest.raises(ProviderOutage) as caught:
        ask(provider, model)
    assert len(seen) == 4 and len(sleeps) >= 3 and isinstance(caught.value, RunPaused)
    assert sorted(ledger.data["calls"]) == ["one", "one#1", "one#2", "one#3"]
    assert all(c["status"] == "reserved" for c in ledger.data["calls"].values())
    assert caught.value.reserved_usd == pytest.approx(sum(float(c["amount"]) for c in ledger.data["calls"].values()))
    assert "synthetic-key" not in str(caught.value)


@pytest.mark.parametrize("status", [401, 402, 403])
def test_refused_credentials_pause_immediately_without_retry(tmp_path, status):
    seen = []
    provider, ledger, sleeps, model = adapter(tmp_path, lambda r: seen.append(1) or httpx.Response(status))
    with pytest.raises(ProviderOutage, match=str(status)):
        ask(provider, model)
    assert len(seen) == 1 and not sleeps and not ledger.data["calls"]


def test_refused_connection_is_released_and_timeout_stays_reserved(tmp_path):
    def refuse(request):
        raise httpx.ConnectError("refused")
    provider, ledger, sleeps, model = adapter(tmp_path, refuse, max_retries=1)
    with pytest.raises(ProviderOutage):
        ask(provider, model)
    assert not ledger.data["calls"]
    def slow(request):
        raise httpx.ReadTimeout("slow")
    provider, ledger, sleeps, model = adapter(tmp_path/"t", slow, max_retries=1)
    with pytest.raises(ProviderOutage):
        ask(provider, model)
    assert len(ledger.data["calls"]) == 2


def test_cut_stream_is_retried_but_done_without_finish_is_malformed(tmp_path):
    cut = 'data: {"choices":[{"delta":{"content":"{"}}]}\n\n'
    full = ('data: {"choices":[{"delta":{"content":"{}"},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\ndata: [DONE]\n\n')
    answers = iter([httpx.Response(200, text=cut), httpx.Response(200, text=full)])
    provider, ledger, sleeps, model = adapter(tmp_path, lambda r: next(answers), stream=True)
    assert ask(provider, model)["content"] == "{}" and len(sleeps) >= 1
    assert ledger.data["calls"]["one"]["status"] == "reserved"  # the cut attempt may have been billed
    provider, ledger, sleeps, model = adapter(tmp_path/"m", lambda r: httpx.Response(
        200, text='data: {"choices":[{"delta":{"content":"{"}}]}\n\ndata: [DONE]\n\n'), stream=True)
    with pytest.raises(ProviderRequestFailed, match="Malformed"):
        ask(provider, model)


def test_backoff_sleep_responds_to_cancel(tmp_path):
    state = {"n": 0}
    def cancel():
        state["n"] += 1
        if state["n"] > 3:
            raise CancelledWork("paused")
    provider, ledger, sleeps, model = adapter(tmp_path, lambda r: httpx.Response(503), cancel=cancel)
    with pytest.raises(CancelledWork):
        ask(provider, model)
    assert len(sleeps) <= 2


def test_ledger_keeps_interrupted_reservation_and_refuses_double_charge_in_one_run(tmp_path):
    ledger = CostLedger(tmp_path, "r", "1")
    assert ledger.reserve("call", ".1") == "call"
    with pytest.raises(CostCapExceeded):  # same process, same ID: accidental duplicate
        ledger.reserve("call", ".1")
    resumed = CostLedger(tmp_path, "r", "1")  # a new process after a kill
    assert resumed.reserve("call", ".1") == "call~1"
    assert resumed.data["calls"]["call"]["status"] == "reserved"
    with pytest.raises(CostCapExceeded):
        resumed.reserve("call~1", ".1")
    third = CostLedger(tmp_path, "r", "1")
    assert third.reserve("call", ".1") == "call~2"
    assert float(third.summary()["reserved_usd"]) == pytest.approx(.3)
    with pytest.raises(CostCapExceeded, match="cap reached"):
        third.reserve("other", ".8")


def test_restart_owned_never_fires_for_an_api_model():
    registry = load_registry(ROOT/"config/models.yaml", ["translation=deepseek-flash", "analysis=qwen38-27b-q3"],
                             use_local=False)
    closed = []
    ctx = SimpleNamespace(models=SimpleNamespace(registry=registry), services=SimpleNamespace(
        close=lambda: closed.append(1)))
    kwargs = dict(chapter=1, stage="p4_draft", unit="ch001", exc=ValueError("ProviderRequestFailed"))
    assert recovery.restart_owned(ctx, role="translation", **kwargs) is False and not closed
    assert recovery.restart_owned(ctx, role="analysis", **kwargs) is True and closed


# ---- E1 window size ------------------------------------------------------------------------

def test_e1_window_limit_is_enforced_and_a_cache_under_another_value_is_stale(tmp_path, monkeypatch):
    from test_v2 import setup
    settings, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    assert settings.translate.e1_window_segments == 80
    whole = execute(settings, root, work, pool, action="enrich")["e1"]["window_count"]
    assert whole == 4  # one window per chapter at the default
    settings.translate.e1_window_segments = 8
    with pytest.raises(StaleWork, match="max_window_segments"):
        execute(settings, root, work, pool, action="enrich")
    limited = execute(settings, root, work, pool, action="enrich", explicit=True)["e1"]
    assert limited["window_count"] == 8  # 13 new segments per chapter: windows of 8 and 5
    results = [json.loads(p.read_text()) for p in ctx.paths.path("analysis/v2/e1_extract").rglob("result.json")]
    windows = next(r["windows"] for r in results if len(r["windows"]) == 8)
    assert all(len(w["coverage"]) <= 8 + 2 for w in windows)  # new segments plus overlap
    for chapter in range(4):
        sizes = [len(w["coverage"]) for w in windows if w["first"].startswith(f"c{chapter + 1:03d}")]
        assert sizes == [8, 7]
