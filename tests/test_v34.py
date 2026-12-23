"""Synthetic tests for V3.4 production gating, drift, recovery, watchdog, autofix."""
import json
from pathlib import Path

import pytest
import yaml

from lnab import tracing
from lnab.translation import context, recovery, term_drift
from lnab.translation.inference import ValidationExhausted
from lnab.watchdog import Supervisor, classify
from test_v32 import full_fixture

ROOT = Path(__file__).resolve().parents[1]


def test_production_policy_excludes_automatic_glossary_and_keeps_v32_budget_order(tmp_path):
    root = tmp_path/"root"
    series = tmp_path/"series"
    (root/"config").mkdir(parents=True)
    series.mkdir()
    (root/"config/glossary.yaml").write_text(
        yaml.safe_dump([{"source": ["Legacy Term"], "vi": "Thuật ngữ", "status": "approved"}]))
    (root/"config/style.yaml").write_text(yaml.safe_dump({"tone": "synthetic"}))
    (series/"glossary.auto.yaml").write_text(yaml.safe_dump([{
        "id": "term_fake", "source": ["Automatic Term"], "vi": "Tự động", "category": "concept",
        "sense": "synthetic", "match": "literal", "keep_english": False, "forbidden": [],
        "status": "auto", "first_seen": "c001-s0001", "history": [], "version": 1,
        "evidence": ["c001-s0001"]}]))
    style, _, production = context.load_policy(root, series)
    assert [g["source"] for g in production] == [["Legacy Term"]]
    _, _, adaptive = context.load_policy(root, series, adaptive_glossary=True)
    assert {tuple(g["source"]) for g in adaptive} == {("Legacy Term",), ("Automatic Term",)}

    class Budget:
        input = 10

    class Client:
        budget = Budget()
        def prompt_tokens(self, prompt, text, schema):
            return 50 if '"glossary": [{' in text else 5

    payload = context.assemble([{"plain": "Legacy Term appears."}], style=style,
                               glossary=production, adaptive_glossary=False)
    assert [g["source"] for g in payload["glossary"]] == [["Legacy Term"]]
    fitted, stats = context.fit(Client(), "prompt", payload, {}, require_glossary=False)
    assert fitted["glossary"] == [] and "glossary" in stats["dropped"]
    payload["glossary"] = production
    with pytest.raises(Exception):
        context.fit(Client(), "prompt", payload, {}, require_glossary=True)


def test_production_p3_payload_has_empty_glossary_even_with_auto_file(tmp_path, monkeypatch):
    settings, root, work, ctx, pool, _, _ = full_fixture(tmp_path, monkeypatch)
    series = work/"series"/ctx.series_id
    series.mkdir(parents=True, exist_ok=True)
    (series/"glossary.auto.yaml").write_text(yaml.safe_dump([{
        "id": "term_fake", "source": ["Nimbus Grid"], "vi": "Lưới Mây", "category": "concept",
        "sense": "synthetic", "match": "literal", "keep_english": False, "forbidden": [],
        "status": "auto", "first_seen": "c001-s0001", "history": [], "version": 1,
        "evidence": ["c001-s0001"]}]))
    from lnab.volume_run import run
    run("school", settings, root, work, run_id="synthetic-v34-payload", explicit=True,
        services=pool, cancel_check=lambda: None)
    job = ctx.state.job("ch004", "p3_context")
    base = ctx.paths.path(f"analysis/v2/p3_context/ch004/{job['input_hash']}/chunks")
    payloads = [json.loads(path.read_text())["context"] for path in sorted(base.glob("*.json"))]
    assert payloads and all("glossary" not in payload for payload in payloads)
    assert not any("Lưới Mây" in json.dumps(payload, ensure_ascii=False) for payload in payloads)
    assert (work/"v3.2/export/school/ch004.vi.md").is_file()
    assert (work/"v3.2/export/school/school.vi.md").is_file()


def test_term_drift_accepts_the_id_keyed_v33_receipt(tmp_path):
    rows = [{"id": "c004-s0001", "chapter": 4, "text": "Nimbus Grid again.", "styles": []}]
    outputs = {"c004-s0001": "Lưới Mây lại."}
    (tmp_path/"v3.3/t1_discovery").mkdir(parents=True)
    (tmp_path/"v3.3/t1_discovery/result.json").write_text(json.dumps({"terms": {"term_fake": {
        "source": ["Nimbus Grid"], "observed": [{"segment": "c004-s0001", "rendering": "Nimbus Grid"}]}}}))
    data = term_drift.write(tmp_path, "book", rows, outputs, [4])
    assert data["terms"]


def test_term_drift_is_observability_only(tmp_path):
    rows = [
        {"id": "c001-s0001", "chapter": 1, "text": "Nimbus Grid accelerates.",
         "styles": []},
        {"id": "c004-s0001", "chapter": 4, "text": "Nimbus Grid again.", "styles": []},
    ]
    outputs = {"c001-s0001": "Nimbus Grid tăng tốc.", "c004-s0001": "Lưới Mây lại."}
    (tmp_path/"v3.3/t1_discovery").mkdir(parents=True)
    (tmp_path/"v3.3/t1_discovery/result.json").write_text(json.dumps({"terms": [{
        "source": ["Nimbus Grid"], "observed": [{"segment": "c001-s0001", "rendering": "Nimbus Grid"}]}]}))
    data = term_drift.write(tmp_path, "book", rows, outputs, [1, 4])
    assert data["terms"]
    markdown = (tmp_path/"v3.4/term-drift.md").read_text()
    assert "Nimbus Grid" in markdown and "Unresolved" in markdown
    assert (tmp_path/"v3.4/term-drift.json").is_file()
    summary = term_drift.summary(tmp_path)
    assert summary["terms"] == len(data["terms"])


def _run_with_failure(tmp_path, monkeypatch, stage, unit="ch004", refine=False):
    from lnab import volume_run
    from lnab.translation import literary
    settings, root, work, ctx, pool, _, _ = full_fixture(tmp_path, monkeypatch)
    settings.translate.refine = refine
    original = literary._call
    def failing(state, name, prompt, payload, schema, **kwargs):
        if state.stage == stage and state.unit == unit:
            raise ValidationExhausted("synthetic failure")
        return original(state, name, prompt, payload, schema, **kwargs)
    monkeypatch.setattr(literary, "_call", failing)
    result = volume_run.run("school", settings, root, work, run_id=f"synthetic-{stage}", explicit=True,
                            services=pool, cancel_check=lambda: None)
    return result, ctx, work


def test_p4_validation_failure_splits_then_keeps_visible_english(tmp_path, monkeypatch):
    result, ctx, work = _run_with_failure(tmp_path, monkeypatch, "p4_draft")
    assert result["chapters_done"] == [1, 2, 3, 4]
    degradations = json.loads((work/"v3.2/degradations.json").read_text())
    assert any(row["kind"] == "untranslated_failed" for row in degradations)
    from lnab.translation import literary
    source = literary.saved(ctx, "v2_source", "v2-source")["segments"]
    chapter_four = [r["id"] for r in source if r["chapter"] == 4]
    outputs = literary.checked_candidate(ctx, 4)
    assert all(outputs[sid].startswith(recovery.MARKER) for sid in chapter_four)
    assert recovery.MARKER in (work/"v3.2/export/school/ch004.vi.md").read_text()


def test_p5_failure_keeps_draft(tmp_path, monkeypatch):
    result, ctx, work = _run_with_failure(tmp_path, monkeypatch, "p5_refine", refine=True)
    degradations = json.loads((work/"v3.2/degradations.json").read_text())
    assert any(row["kind"] == "refine_skipped" for row in degradations)


def test_p7_failure_keeps_previous_memory(tmp_path, monkeypatch):
    result, ctx, work = _run_with_failure(tmp_path, monkeypatch, "p7_memory")
    degradations = json.loads((work/"v3.2/degradations.json").read_text())
    assert any(row["kind"] == "memory_stale" for row in degradations)


def test_transport_error_restarts_owned_service_once(tmp_path, monkeypatch):
    from lnab.translation import literary
    settings, root, work, ctx, pool, _, _ = full_fixture(tmp_path, monkeypatch)
    original = literary.call
    state = {"failed": False}
    def flaky(call_state, name, prompt, payload, schema, **kwargs):
        if call_state.stage == "p4_draft" and not state["failed"]:
            state["failed"] = True
            raise ValueError("ProviderRequestFailed: synthetic transport failure")
        return original(call_state, name, prompt, payload, schema, **kwargs)
    monkeypatch.setattr(literary, "call", flaky)
    from lnab.volume_run import run
    run("school", settings, root, work, run_id="synthetic-transport", explicit=True,
        services=pool, cancel_check=lambda: None)
    events = tracing.read_events(work/"runs/synthetic-transport/events.jsonl")
    assert [row for row in events if row["event"] == "service_restart"]


def _observation(**overrides):
    base = {"run_terminal": False, "foreign_compute": False, "disk_free_gb": 50.0,
            "traceback": None, "traceback_in_project": False, "log_oom": False,
            "worker_active": True, "active_call_age_s": 10, "longest_call_s": 100,
            "heartbeat_age_s": 5, "server_active": True, "server_healthy": True,
            "vram_free_mib": 8000, "chapter": 4, "active_unit": "ch004", "last_event": "call_start"}
    base.update(overrides)
    return base


@pytest.mark.parametrize("overrides,expected", [
    ({"foreign_compute": True}, "external_gpu_process"),
    ({"disk_free_gb": 1.0}, "disk_low"),
    ({"traceback": "Traceback src/lnab/x.py", "traceback_in_project": True}, "code_error"),
    ({"worker_active": False, "heartbeat_age_s": 5}, "crashed"),
    ({"server_active": False, "active_call_age_s": 60}, "server_down"),
    ({"active_call_age_s": 1000, "longest_call_s": 100}, "hung"),
    ({"active_call_age_s": None, "heartbeat_age_s": 1000}, "hung"),
    ({"run_terminal": True}, None),
])
def test_watchdog_classification(overrides, expected):
    assert classify(_observation(**overrides)) == expected


class FakeOps:
    disk_min_gb = 5.0
    def __init__(self, observations, autofix=None, paused=False):
        self.observations = list(observations)
        self.autofix_result = autofix or {"status": "fixed", "branch": "autofix/v3.4-test"}
        self.paused = paused
        self.started = self.stopped = 0
        self.waits = 0
        self.sleeps = []
    def observe(self):
        return self.observations.pop(0) if len(self.observations) > 1 else self.observations[0]
    def terminal(self):
        return False
    def stop_worker(self):
        self.stopped += 1
    def stop_owned_servers(self):
        pass
    def wait_vram(self):
        self.waits += 1
        return True
    def admit(self):
        return True
    def sleep(self, seconds):
        self.sleeps.append(seconds)
    def start_worker(self):
        self.started += 1
        return True
    def paused_still(self, kind):
        return self.paused
    def autofix(self, attempt):
        return self.autofix_result


def _supervisor(tmp_path, ops, **kwargs):
    return Supervisor(work=tmp_path, run_id="synthetic", book="book", unit="lnab-v34",
                      root=tmp_path, ops=ops, **kwargs)


def test_completed_run_ignores_trailing_shutdown_events():
    from lnab.watchdog import run_finished
    events = [{"event": "chapter_start", "chapter": 10}, {"event": "run_end", "status": "done"},
              {"event": "service_stop"}]
    assert run_finished(events)
    assert not run_finished(events[:-1] + [{"event": "run_start"}])
    assert not run_finished([{"event": "run_end", "status": "failed"}, {"event": "service_stop"}])


def test_watchdog_uses_the_managed_service_port_not_legacy_llm_port(monkeypatch):
    from lnab.config import load_config
    from lnab.providers import registry as module
    from lnab.watchdog import llm_service_port
    settings, _ = load_config(ROOT/"config/default.yaml")
    registry = module.load_registry(ROOT/settings.models_registry, ["translation=qwen38-27b-q3"])
    monkeypatch.setattr(module, "load_registry", lambda path: registry)
    entry = registry.entry(registry.roles["translation"].model)
    assert llm_service_port(settings, ROOT) == registry.services[entry.service].port


def test_owned_service_identification_requires_this_tree(tmp_path):
    from lnab.watchdog import is_owned_llama
    root, work = tmp_path, tmp_path/"work"
    ours = f"{(root/'runtime/llama/llama-server').resolve()} --model {(root/'models/x.gguf').resolve()}"
    foreign = "/opt/other/llama-server --model /models/other.gguf"
    assert is_owned_llama(ours, root, work)
    assert not is_owned_llama(foreign, root, work)
    assert not is_owned_llama("python lnab worker", root, work)


def test_watchdog_restart_passes_the_supervised_library(tmp_path, monkeypatch):
    import subprocess
    from lnab import application, watchdog

    commands = []
    work = tmp_path / "isolated"
    monkeypatch.setattr(application, "control_volume_run", lambda *_: None)
    monkeypatch.setattr(watchdog, "_systemctl", lambda *_: None)

    def run(command, **_):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(watchdog, "_run", run)
    supervisor = Supervisor(work=work, run_id="synthetic", book="book",
                            unit="lnab-test", root=tmp_path)
    assert supervisor.ops.start_worker()
    command = commands[0]
    assert command[command.index("--work") + 1] == str(work)
    assert command[command.index("--run") + 1] == "synthetic"


def test_optional_volume_observability_does_not_raise():
    from lnab.volume_run import _observe

    def broken_report():
        raise OSError("synthetic report failure")

    assert _observe("test-report", broken_report) is None


def test_p6_persona_repairs_require_approved_names_and_identity():
    from lnab.translation.checks import evaluate

    row = {"id": "c001-s0001", "text": "Silver Comet smiled.", "styles": []}
    context = {row["id"]: {"cards": [], "units": [], "pov": "unknown",
                          "personas": [{"id": "silver", "owner": "owner"}]}}
    persona = {"id": "silver", "label": "Silver Comet", "entity_kind": "persona",
               "status": "approved", "identity": {"status": "proposed", "persona_of": "owner"}}
    candidate = {"id": "other", "label": "Blue Comet", "entity_kind": "persona",
                 "status": "proposed"}
    owner = {"id": "owner", "label": "Mai An", "entity_kind": "person", "status": "approved",
             "facts": [{"field": "alias", "value": "Linh An", "status": "proposed"}]}
    output = {row["id"]: "Mai An và Linh An thấy Blue Comet."}

    def reveals():
        return [f["detail"] for f in evaluate([row], context, output,
                all_cards=[persona, candidate, owner])["flags"] if f["kind"] == "persona_reveal"]

    assert not reveals()
    persona["identity"]["status"] = "approved"
    candidate["status"] = "approved"
    assert reveals() == ["unrequested_persona_name:Blue Comet", "owner_name_substituted_for_persona:Mai An"]


def test_watchdog_restarts_crashed_worker_and_journals(tmp_path):
    ops = FakeOps([_observation(worker_active=False)])
    supervisor = _supervisor(tmp_path, ops, interval=60)
    result = supervisor.step()
    assert result == {"status": "RESTARTED", "incident": "crashed"}
    assert ops.started == 1 and ops.stopped == 1
    assert (tmp_path/"v3.4/incidents.md").read_text().count("crashed") >= 1
    status = json.loads((tmp_path/"runs/synthetic/status.json").read_text())
    assert status["status"] == "RUNNING"


def test_watchdog_code_error_uses_bounded_autofix(tmp_path):
    ops = FakeOps([_observation(traceback="Traceback src/lnab/x.py", traceback_in_project=True)])
    supervisor = _supervisor(tmp_path, ops)
    assert supervisor.step() == {"status": "FIXED", "incident": "code_error"}
    assert supervisor.state["fixes"] == 1


def test_watchdog_stops_after_repeated_incidents_and_foreign_pause(tmp_path):
    ops = FakeOps([_observation(worker_active=False)])
    supervisor = _supervisor(tmp_path, ops, max_chapter_restarts=1)
    outcomes = [supervisor.step()["status"] for _ in range(5)]
    assert "STOPPED" in outcomes
    ops = FakeOps([_observation(foreign_compute=True)], paused=True)
    supervisor = _supervisor(tmp_path/"foreign", ops, pause_budget=0)
    assert supervisor.step()["status"] == "STOPPED"


def test_autofix_scope_and_limit(tmp_path):
    from lnab import autofix
    assert autofix.check_scope(["src/lnab/x.py", "tests/test_x.py", "docs/X.md"])[0]
    assert not autofix.check_scope(["config/prompts/draft_v2.md"])[0]
    assert not autofix.check_scope(["work/private.md"])[0]


def test_autofix_branch_is_local_and_out_of_scope_is_reverted(tmp_path):
    import subprocess
    from lnab import autofix
    root = tmp_path
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root/"src").mkdir()
    (root/"src/app.py").write_text("value = 1\n")
    (root/"config").mkdir()
    (root/"config/prompt.md").write_text("original\n")
    for command in (["git", "add", "."], ["git", "-c", "user.email=t@local", "-c", "user.name=t",
                                          "commit", "-qm", "base"]):
        subprocess.run(command, cwd=root, check=True)
    class SupervisorStub:
        def __init__(self):
            self.root, self.work, self.phase = root, root, root/"v3.4"
            self.ops = type("Ops", (), {"observe": staticmethod(lambda: _observation())})()
    def bad_agent(command, **kwargs):
        (root/"config/prompt.md").write_text("changed\n")
    result = autofix.escalate(SupervisorStub(), attempt=1,
                              runner=lambda command, **kwargs: bad_agent(command, **kwargs),
                              verify_fn=lambda _: (True, []))
    assert result["status"] == "rejected"
    assert (root/"config/prompt.md").read_text() == "original\n"
    def good_agent(command, **kwargs):
        (root/"src/app.py").write_text("value = 2\n")
    result = autofix.escalate(SupervisorStub(), attempt=1,
                              runner=lambda command, **kwargs: good_agent(command, **kwargs),
                              verify_fn=lambda _: (True, []))
    assert result["status"] == "fixed" and result["branch"].startswith("autofix/v3.4-")
    current = subprocess.run(["git", "branch", "--show-current"], cwd=root, capture_output=True, text=True)
    assert current.stdout.strip() == result["branch"]
    assert result["pushed"] is False
