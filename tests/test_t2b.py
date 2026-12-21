"""Synthetic-only T2b safety, private configuration, transport and CPU worker tests."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import io
import json
from pathlib import Path
import stat
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile
from typer.testing import CliRunner

from lnab.cli import app
from lnab.config import RhythmSettings, load_config
from lnab.local_config import LocalConfigError, LocalOverrides
from lnab.providers.backends import ProviderCredentialMissing, ProviderRequestFailed
from lnab.providers.registry import load_registry
from lnab.providers.safety import CostCapExceeded, ProviderApprovalRequired, authorize
from lnab.providers.speech import OpenAISpeech, SpeechLedger, SpeechProfile
from lnab.secrets import SecretStore
from lnab.services.piper_engine import PiperCore, PiperWorker, discover_piper

ROOT = Path(__file__).resolve().parents[1]


def test_secret_dynamic_precedence_masking_and_private_atomic(tmp_path, monkeypatch):
    path = tmp_path / "local.secrets.yaml"
    store = SecretStore(path, environ={"DEMO_KEY": "env-demo-value"})
    assert store.get_secret("DEMO_KEY") == "env-demo-value"
    assert store.list_secret_statuses(["DEMO_KEY"])[0].source == "env"
    import lnab.local_config as module
    original = module.os.replace
    modes = []
    def replace(source, target):
        modes.append(stat.S_IMODE(Path(source).stat().st_mode))
        original(source, target)
    monkeypatch.setattr(module.os, "replace", replace)
    store.set_secret("DEMO_KEY", "local-demo-value")
    assert modes == [0o600] and stat.S_IMODE(path.stat().st_mode) == 0o600
    assert store.get_secret("DEMO_KEY") == "local-demo-value"
    other = SecretStore(path, environ={})
    other.set_secret("DEMO_KEY", "changed-demo-value")
    assert store.get_secret("DEMO_KEY") == "changed-demo-value"
    status = store.list_secret_statuses(["DEMO_KEY", "MISSING_KEY"])
    assert asdict(status[0]) == {"name": "DEMO_KEY", "is_set": True, "source": "local_store",
                                 "masked_hint": "***alue"}
    assert "changed-demo" not in repr(status)
    store.set_secret("SHORT_KEY", "tiny")
    assert store.list_secret_statuses(["SHORT_KEY"])[0].masked_hint == "***"
    assert store.unset_secret("DEMO_KEY") and not store.unset_secret("DEMO_KEY")
    assert store.get_secret("DEMO_KEY") == "env-demo-value"
    assert store.get_secret("MISSING_KEY") is None


def test_secrets_redact_invalid_yaml_reject_permissions_symlink(tmp_path):
    path = tmp_path / "local.secrets.yaml"
    path.write_text('secrets: ["do-not-echo-this-value"')
    path.chmod(0o600)
    store = SecretStore(path, environ={})
    with pytest.raises(LocalConfigError) as caught:
        store.get_secret("DEMO_KEY")
    assert "do-not-echo" not in str(caught.value)
    path.write_text("secrets: {}")
    path.chmod(0o644)
    with pytest.raises(LocalConfigError, match="0600"):
        store.get_secret("DEMO_KEY")
    link = tmp_path / "link.yaml"
    link.symlink_to(path)
    with pytest.raises(LocalConfigError):
        SecretStore(link).get_secret("DEMO_KEY")


@pytest.mark.parametrize("invalid", ["false", "[]", "0", '""'])
def test_local_yaml_rejects_falsey_nonmapping_roots(tmp_path, invalid):
    path = tmp_path / "local.secrets.yaml"
    path.write_text(invalid)
    path.chmod(0o600)
    with pytest.raises(LocalConfigError, match="mapping"):
        SecretStore(path, environ={}).get_secret("DEMO_KEY")


def test_secret_concurrent_updates_not_lost(tmp_path):
    store = SecretStore(tmp_path / "local.secrets.yaml", environ={})
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda n: store.set_secret(f"KEY_{n}", f"fixture-{n}"), range(12)))
    assert all(store.get_secret(f"KEY_{n}") == f"fixture-{n}" for n in range(12))


def test_local_overrides_merge_reload_and_validation(tmp_path):
    path = tmp_path / "config/local.yaml"
    store = LocalOverrides(path)
    store.update({"tts": {"rhythm": {"trim_pad_ms": 15}}, "audition": {"existing": "preserved"}})
    store.update({"tts": {"voice": "synthetic-voice"}})
    result = store.merged({"tts": {"rhythm": {"paragraph_gap_ms": 450}}})
    assert result["tts"]["rhythm"] == {"trim_pad_ms": 15, "paragraph_gap_ms": 450}
    assert result["audition"]["existing"] == "preserved"
    before = path.read_bytes()
    with pytest.raises(ValueError):
        store.update({"tts": {"rhythm": {"trim_pad_ms": -1}}},
                     validate=lambda d: RhythmSettings.model_validate(d["tts"]["rhythm"]))
    assert path.read_bytes() == before
    with pytest.raises(LocalConfigError):
        store.update({"api_key": "must-use-store"})
    config = tmp_path / "config/default.yaml"
    config.write_text((ROOT / "config/default.yaml").read_text())
    assert load_config(config)[0].tts.voice == "synthetic-voice"
    assert load_config(config, use_local=False)[0].tts.voice is None


def test_rhythm_per_call_overrides_typed_and_nonmutating():
    base = RhythmSettings()
    selected = base.overridden({"paragraph_gap_ms": 380, "target_lra": 9})
    assert selected.dsp().paragraph_gap_ms == 380 and base.paragraph_gap_ms == 550
    assert base.dsp().sentence_gap_ms == 320 and selected.target_lra == 9
    for invalid in ({"trim_pad_ms": -1}, {"target_lufs": float("nan")}, {"unknown": 1}):
        with pytest.raises(ValueError):
            base.overridden(invalid)


def test_secrets_cli_stdin_no_value_argument(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    result = runner.invoke(app, ["secrets", "set", "DEMO_KEY", "--stdin"], input="synthetic-key\n")
    assert result.exit_code == 0 and "synthetic-key" not in result.output
    assert SecretStore(tmp_path / "config/local.secrets.yaml", environ={}).get_secret("DEMO_KEY") == "synthetic-key"
    assert runner.invoke(app, ["secrets", "set", "DEMO_KEY", "--value", "not-accepted"]).exit_code != 0
    assert runner.invoke(app, ["secrets", "unset", "DEMO_KEY"]).exit_code == 0
    assert SecretStore(tmp_path / "config/local.secrets.yaml", environ={}).get_secret("DEMO_KEY") is None


@pytest.fixture
def mock_speech():
    buffer = io.BytesIO()
    wavfile.write(buffer, 22050, (np.sin(np.arange(22050) * .1) * .2).astype(np.float32))
    state = {"requests": [], "statuses": [200], "audio": buffer.getvalue(), "content_type": "audio/wav"}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass
        def do_POST(self):
            state["requests"].append({"path": self.path, "auth": self.headers.get("Authorization"),
                "body": json.loads(self.rfile.read(int(self.headers["Content-Length"])))})
            code = state["statuses"].pop(0) if len(state["statuses"]) > 1 else state["statuses"][0]
            self.send_response(code)
            self.send_header("Content-Type", state["content_type"])
            self.end_headers()
            self.wfile.write(state["audio"])
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def speech_client(tmp_path, url, *, consent=True, key=True, **limits):
    profile = SpeechProfile(enabled=True, base_url=url, model="Case.Sensitive",
                            api_key_env="DEMO_KEY", default_voice="arbitrary_voice",
                            data_policy="Synthetic tests only", backoff_s=0)
    permissions = tmp_path / "permissions.json"
    if consent:
        authorize(permissions, profile)
    store = SecretStore(tmp_path / "local.secrets.yaml", environ={})
    if key:
        store.set_secret("DEMO_KEY", "fixture-secret")
    ledger = SpeechLedger(tmp_path / "budget/ledger.json", **(
        {"max_calls": 2, "max_characters": 300, "usd_cap": ".01"} | limits))
    return OpenAISpeech(profile, tmp_path, permissions, ledger, store=store), store


def test_speech_http_binary_config_and_live_key_rotation(tmp_path, mock_speech):
    url, state = mock_speech
    client, store = speech_client(tmp_path, url)
    result = client.render("Xin chào.", call_id="first", voice="new-valid-id", response_format="wav")
    assert result["audio"] == state["audio"] and result["http_status"] == 200
    request = state["requests"][0]
    assert request["path"] == "/v1/audio/speech"
    assert request["body"] == {"input": "Xin chào.", "voice": "new-valid-id", "model": "Case.Sensitive",
                                "response_format": "wav", "speed": 1}
    store.set_secret("DEMO_KEY", "rotated-fixture")
    client.render("Xin chào.", call_id="second")
    assert state["requests"][-1]["auth"].endswith("rotated-fixture")
    assert "fixture-secret" not in client.ledger.path.read_text()


@pytest.mark.parametrize("reason", ["unauthorized", "missing", "disabled", "chars", "usd"])
def test_speech_rejection_precedes_network(tmp_path, mock_speech, reason):
    url, state = mock_speech
    limits = {"max_characters": 1} if reason == "chars" else {"usd_cap": ".000001"} if reason == "usd" else {}
    client, _ = speech_client(tmp_path, url, consent=reason != "unauthorized", key=reason != "missing", **limits)
    if reason == "disabled":
        client.profile = client.profile.model_copy(update={"enabled": False})
    with pytest.raises((ProviderApprovalRequired, ProviderCredentialMissing, CostCapExceeded, ValueError)):
        client.render("Xin chào.", call_id="blocked")
    assert not state["requests"]


def test_speech_transient_retry_counts_all_characters_and_is_durable(tmp_path, mock_speech):
    url, state = mock_speech
    client, _ = speech_client(tmp_path, url)
    state["statuses"] = [429, 200]
    assert client.render("Xin chào.", call_id="retry")["attempts"] == 2
    rows = client.ledger.read()["attempts"]
    assert len(rows) == 2 and sum(r["characters"] for r in rows.values()) == 18
    with pytest.raises(CostCapExceeded):
        client.render("Xin chào.", call_id="retry")
    assert len(state["requests"]) == 2
    with pytest.raises(CostCapExceeded):
        SpeechLedger(client.ledger.path, max_calls=3, max_characters=300, usd_cap=".01").read()


def test_speech_retry_and_invalid_body_never_echo_provider_data(tmp_path, mock_speech):
    url, state = mock_speech
    client, _ = speech_client(tmp_path, url, max_calls=1)
    state["statuses"] = [500]
    with pytest.raises(CostCapExceeded):
        client.render("Xin chào.", call_id="bounded")
    assert len(state["requests"]) == 1
    client, _ = speech_client(tmp_path / "other", url)
    state.update(statuses=[200], content_type="application/json", audio=b'{"error":"sensitive-echo"}')
    with pytest.raises(ProviderRequestFailed) as caught:
        client.render("Xin chào.", call_id="bad-body")
    assert "sensitive-echo" not in str(caught.value)


def test_registry_local_speech_overrides_without_production_role_change(tmp_path):
    path = tmp_path / "models.yaml"
    path.write_text((ROOT / "config/models.yaml").read_text())
    original = load_registry(path, use_local=False)
    LocalOverrides(tmp_path / "local.yaml").update({"registry": {"speech": {
        "fpt-tts-pro": {"enabled": True, "default_voice": "any-valid-id"}}}})
    merged = load_registry(path)
    assert merged.speech["fpt-tts-pro"].enabled and not original.speech["fpt-tts-pro"].enabled
    assert merged.roles == original.roles and merged.models == original.models


def piper_fixtures(tmp_path):
    root = tmp_path / "voices"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({"audio": {"sample_rate": 22050}}))
    for folder, model in (("Speaker One", "arbitrary250626"), ("Speaker Two", "another")):
        d = root / folder
        d.mkdir()
        (d / (model + ".onnx")).write_bytes(b"synthetic")
    sibling = root / "Speaker Two/another.onnx.json"
    sibling.write_text(json.dumps({"audio": {"sample_rate": 24000}}))
    d = root / "Sample Only"
    d.mkdir()
    (d / "sample.mp3").write_bytes(b"not-real-audio")
    return root


def test_piper_dynamic_resolution_and_sample_only(tmp_path):
    root = piper_fixtures(tmp_path)
    rows = {r.speaker: r for r in discover_piper(root)}
    assert rows["Speaker One"].config == root / "config.json"
    assert rows["Speaker Two"].config.name == "another.onnx.json"
    assert rows["Sample Only"].classification == "sample_only_no_onnx"
    (root / "Speaker One/ambiguous.onnx").write_bytes(b"synthetic")
    with pytest.raises(ValueError, match="Multiple"):
        discover_piper(root)


def test_piper_core_serializes_entire_generator_and_reuses_model(tmp_path):
    root = piper_fixtures(tmp_path)
    active = []
    calls = []
    class Voice:
        def synthesize(self, text, config):
            assert not active
            active.append(1)
            time.sleep(.005)
            calls.append(config)
            yield SimpleNamespace(sample_rate=22050, audio_float_array=np.ones(10, dtype=np.float32) * .1)
            active.pop()
    loaded = []
    def load(asset, scratch):
        loaded.append(asset.speaker)
        return Voice()
    core = PiperCore(discover_piper(root), tmp_path, loader=load, synthesis_factory=lambda **kw: kw)
    another = PiperCore(discover_piper(root), tmp_path, loader=load, synthesis_factory=lambda **kw: kw)
    with ThreadPoolExecutor(6) as pool:
        results = list(pool.map(lambda n: (core if n % 2 else another).speak("Xin chào.", "Speaker One"), range(12)))
    assert len(loaded) == 2 and all(r.sample_rate == 22050 for r in results)
    assert all(c["normalize_audio"] is False and c["noise_w_scale"] == .8 for c in calls)


def test_piper_subprocess_persistent_protocol_and_serialization(tmp_path):
    worker = tmp_path / "fake_worker.py"
    worker.write_text("""
import base64,json,sys
print(json.dumps({"status":"ready"}),flush=True)
for line in sys.stdin:
    request=json.loads(line)
    print(json.dumps({"status":"ok","sample_rate":22050,"model_loads":1,
        "audio":base64.b64encode(b"\\0\\0\\0\\0"*16).decode()}),flush=True)
""")
    with PiperWorker(sys.executable, tmp_path, tmp_path / "scratch",
                     command=[sys.executable, "-B", str(worker)]) as client:
        with ThreadPoolExecutor(4) as pool:
            rows = list(pool.map(lambda _: client.speak("Xin chào.", "fixture"), range(8)))
        process = client.process
        assert all(len(r.samples) == 16 for r in rows) and process.poll() is None
    assert process.poll() is not None
    with pytest.raises(ValueError, match="CPU only"):
        PiperWorker(sys.executable, tmp_path, tmp_path, use_cuda=True)


def test_privacy_audit_local_files_literals_and_modes(tmp_path):
    spec = importlib.util.spec_from_file_location("audit_t2b", ROOT / "environment/privacy_audit.py")
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)
    assert audit.inspect("config/local.secrets.yaml", b"secrets: {}", set())
    assert audit.inspect("config/local-machine.yaml", b"x: 1", set())
    for payload in ("sk-" + "a" * 30, "Bear" + "er " + "a" * 30, "hf_" + "a" * 30,
                    "DEMO_API_KEY: " + "a" * 30):
        assert "credential" in audit.inspect("demo.py", payload.encode(), set())
    assert audit.inspect("demo.py", b'headers = {"Authorization": "Bearer " + key}', set()) is None
    assert audit.inspect("demo.md", ("/home/" + "private-person/path").encode(), set())
    import subprocess
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    p = tmp_path / "config/local.secrets.yaml"
    p.parent.mkdir()
    p.write_text("secrets: {}")
    p.chmod(0o644)
    assert audit.audit(tmp_path)["status"] == "fail"
    p.chmod(0o600)
    assert audit.audit(tmp_path)["status"] == "pass"
    subprocess.run(["git", "add", "config/local.secrets.yaml"], cwd=tmp_path, check=True)
    assert audit.audit(tmp_path, staged=True)["status"] == "fail"


def test_application_config_cli_and_masked_secret_listing(tmp_path, monkeypatch):
    from lnab.application import manage_secrets, update_local_overrides
    config = tmp_path / "config"
    config.mkdir()
    for name in ("default.yaml", "models.yaml"):
        (config / name).write_text((ROOT / "config" / name).read_text())
    monkeypatch.chdir(tmp_path)
    manage_secrets(tmp_path, "set", name="FPT_API_KEY", value="fixture-only-value")
    rows = manage_secrets(tmp_path, "list")
    assert any(s["name"] == "FPT_API_KEY" and s["source"] == "local_store" for s in rows)
    assert "fixture-only" not in json.dumps(rows)
    runner = CliRunner()
    result = runner.invoke(app, ["config", "set", "tts.rhythm.trim_pad_ms", "20"])
    assert result.exit_code == 0 and load_config(config / "default.yaml")[0].tts.rhythm.trim_pad_ms == 20
    before = (config / "local.yaml").read_bytes()
    with pytest.raises(ValueError):
        update_local_overrides(tmp_path, {"registry": {"speech": {"fpt-tts-pro": {"speed": 0}}}})
    assert before == (config / "local.yaml").read_bytes()
    assert runner.invoke(app, ["config", "set", "secrets.FPT_API_KEY", "never-accept"]).exit_code != 0
    assert runner.invoke(app, ["secrets", "list"]).exit_code == 0


def test_retired_engine_and_addressable_f5_profiles():
    from lnab.services.audition_engines import create_engine, f5_profile
    with pytest.raises(ValueError, match="retired"):
        create_engine("vieneu", {})
    config = {"f5_profiles": {"f5_fixture_A": {
        "engine": "f5", "voice": "fixture", "name_mode": "A",
        "reference": {"path": "synthetic.wav", "provenance": "generated-preset", "text": "Xin chào."}}},
        "f5_settings": {"sdk_version": "1.0.1", "references": {"old": {}}}}
    settings, voice = f5_profile(config, "f5_fixture_A")
    assert voice == "fixture" and list(settings["references"]) == ["fixture"]
    assert list(config["f5_settings"]["references"]) == ["old"]


def test_speech_ledger_concurrent_caps_and_negative_reservation(tmp_path):
    ledger = SpeechLedger(tmp_path / "budget/ledger.json", max_calls=2, max_characters=300, usd_cap=".01")
    def reserve(i):
        try:
            ledger.reserve(str(i), 100)
            return True
        except (CostCapExceeded, RuntimeError):
            return False  # Existing repo lock is nonblocking; callers retry the operation explicitly.
    with ThreadPoolExecutor(4) as pool:
        assert sum(pool.map(reserve, range(8))) <= 2
    assert len(ledger.read()["attempts"]) <= 2
    with pytest.raises(ValueError):
        ledger.reserve("invalid", -10)


def test_shared_render_boundary_uses_per_call_overrides(tmp_path, monkeypatch):
    from lnab.audio import render
    seen = {}
    def assemble(rows, source, config):
        seen["gap"] = config.paragraph_gap_ms
        return {"sample_rate": 22050}
    def normalize(ffmpeg, source, target, **options):
        seen.update(options)
        return {}
    monkeypatch.setattr(render, "assemble", assemble)
    monkeypatch.setattr(render, "normalize_mp3", normalize)
    monkeypatch.setattr(render, "decode_audio", lambda *args: (22050, np.ones(22050) * .1))
    base = RhythmSettings()
    result = render.render_chunks([{}], tmp_path / "synthetic.mp3", tmp_path / "scratch",
        ffmpeg="not-executed", rhythm=base,
        overrides={"paragraph_gap_ms": 370, "peak_limit_dbtp": -2, "target_lra": 9})
    assert seen["gap"] == 370 and seen["true_peak_db"] == -2 and seen["lra"] == 9
    assert result["assembly"]["sample_rate"] == 22050 and base.paragraph_gap_ms == 550
