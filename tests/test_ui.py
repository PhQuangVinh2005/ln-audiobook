"""Local UI, in-place edits and reading speed. Synthetic text only; no GPU, no network."""
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from lnab import application
from lnab.audio import qc as qc_module, tempo
from lnab.audio.export import split_cues
from lnab.catalog import Catalog
from lnab.audio.rhythm import decode_wav, write_pcm
from lnab.config import load_config
from lnab.revisions import approve, load_chapter
from lnab.runner import StageContext
from lnab.stages.s7_speech_prep import prepare_chapter
from lnab.stages.s8_tts import synthesize_chapter
from lnab.stages.s9_export import export_chapter
from lnab.state import StateStore
from lnab.storage import ArtifactConflict, BookPaths, file_hash
from lnab.ui import library
from test_t3 import FakeAdapter, fake_f5_config, fake_qc_runner, make_chapter

ROOT = Path(__file__).resolve().parents[1]
FFMPEG = shutil.which("ffmpeg") or str(Path(sys.executable).parent / "ffmpeg")


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A whole project folder (config + work) with one approved chapter and one that depends on it."""
    (tmp_path / "config").mkdir()
    for folder in ("prompts", "pronunciation"):
        shutil.copytree(ROOT / "config" / folder, tmp_path / "config" / folder)
    for source in (ROOT / "config").glob("*.yaml"):
        if not source.name.startswith("local"):  # Never this machine's settings or keys.
            shutil.copy2(source, tmp_path / "config" / source.name)
    config = tmp_path / "config/default.yaml"
    settings, root = load_config(config)
    work = tmp_path / "work"
    paths = BookPaths(work, "synthetic")
    paths.initialize()
    source = paths.path("source/book.epub")
    source.write_bytes(b"synthetic source")
    Catalog(work).register("synthetic", "Synthetic Book", file_hash(source), "epub", "school", 1)
    ctx = StageContext(settings, paths, StateStore(paths), source, file_hash(source), "Synthetic Book", "school", 1)
    ctx.root = root
    assets = fake_f5_config(settings, tmp_path)
    monkeypatch.setattr(qc_module, "_conda_env_python", lambda *_: Path(sys.executable))
    monkeypatch.setattr(qc_module, "_asr_model_path", lambda *_: assets)
    make_chapter(ctx)
    make_chapter(ctx, number=2)
    return SimpleNamespace(config=config, settings=settings, root=root, work=work, paths=paths, ctx=ctx)


def make_audio(project):
    prepare_chapter(project.ctx, 1, explicit=True)
    adapter = FakeAdapter()
    synthesize_chapter(project.ctx, 1, explicit=True, adapter=adapter)
    return adapter, export_chapter(project.ctx, 1, explicit=True, qc_runner=fake_qc_runner)


# --- reading speed ---------------------------------------------------------------------

def test_stretch_changes_length_not_pitch(tmp_path):
    source = tmp_path / "tone.wav"
    write_pcm(source, 24000, .2 * np.sin(2 * np.pi * 220 * np.arange(48000) / 24000))
    before = source.read_bytes()
    rows = tempo.apply([{"id": "a", "path": str(source)}, {"id": "b", "path": str(source)}],
                       ffmpeg=FFMPEG, scratch=tmp_path / "s", book=1.0, overrides={"b": .8})
    assert rows[0] == {"id": "a", "path": str(source)}  # Normal speed uses the cached file itself.
    rate, slow = decode_wav(rows[1]["path"])
    assert abs(len(slow) / rate - 2 / .8) < .05
    spectrum = np.abs(np.fft.rfft(slow))
    assert abs(np.argmax(spectrum) * rate / len(slow) - 220) < 3
    assert source.read_bytes() == before


def test_sentence_speed_follows_its_text_and_is_bounded(project):
    rows = [{"id": "a", "tts_text": "Xin chào."}, {"id": "b", "tts_text": "Tạm biệt."}]
    tempo.set_override(project.paths, 1, rows, "a", .8)
    assert tempo.effective_overrides(project.paths, 1, rows) == {"a": .8}
    edited = [{"id": "a", "tts_text": "Chào bạn."}, rows[1]]
    assert tempo.effective_overrides(project.paths, 1, edited) == {}
    for bad in (("a", 3), ("missing", .9)):
        with pytest.raises(ValueError):
            tempo.set_override(project.paths, 1, rows, *bad)
    tempo.set_override(project.paths, 1, rows, "a", None)
    assert tempo.read_overrides(project.paths, 1) == {}
    assert tempo.combined(1.4, 1.4) == tempo.LIMITS[1]


def test_speed_change_reexports_without_new_speech(project):
    adapter, first = make_audio(project)
    calls = len(adapter.calls)
    length = first["assembly"]["duration_s"]
    assert not library.render_outdated(first, library.cues(project.paths, 1, first)[0], project.settings)
    chunk = first["timestamps"][0]["chunk_id"]
    application.set_sentence_tempo("synthetic", 1, project.settings, project.root, project.work, chunk, .8)
    assert library.render_outdated(first, library.cues(project.paths, 1, first)[0], project.settings)
    project.settings.tts.rhythm = project.settings.tts.rhythm.overridden({"tempo": 1.25})
    second = export_chapter(project.ctx, 1, explicit=True, qc_runner=fake_qc_runner)
    assert len(adapter.calls) == calls
    assert [round(c["tempo"], 3) for c in second["timestamps"]][:2] == [1, 1.25]
    assert second["assembly"]["duration_s"] < length
    assert not library.render_outdated(second, library.cues(project.paths, 1, second)[0], project.settings)


def test_default_speed_keeps_older_export_identities(project):
    from lnab.stages.s9_export import _render_settings
    settings = _render_settings(project.ctx, {1: {"audio": []}})
    assert set(settings) == {"rhythm", "bitrate"} and "tempo" not in settings["rhythm"]


def test_split_subtitles_keep_words_and_time():
    text = "Cậu bé bước chậm qua hành lang dài, rồi nhìn những khung cửa sổ gỗ cũ kỹ trong khu vườn yên tĩnh."
    cue = {"chunk_id": "a", "display_text": text, "start_s": 2.0, "end_s": 9.0}
    assert split_cues([cue], 0) == [cue]
    parts = split_cues([cue], 42)
    assert " ".join(p["display_text"] for p in parts) == text
    assert all(len(p["display_text"]) <= 42 for p in parts) and len(parts) > 2
    assert parts[0]["display_text"].endswith(",")
    assert parts[0]["start_s"] == 2 and parts[-1]["end_s"] == pytest.approx(9)
    assert all(a["end_s"] == pytest.approx(b["start_s"]) for a, b in zip(parts, parts[1:], strict=False))


# --- word timing -----------------------------------------------------------------------

def test_words_get_monotonic_times_even_when_asr_misspells():
    text = "“Haruka nhìn 12 ngôi sao, rồi cười.”"
    heard = [{"word": w, "start": i * .5, "end": i * .5 + .4}
             for i, w in enumerate("ha ru ca nhìn mười hai ngôi sao rồi cười".split())]
    words = library.align_words(text, heard, 6.0)
    assert [w for w, *_ in words] == text.split()
    flat = [t for _, a, b in words for t in (a, b)]
    assert flat == sorted(flat) and flat[-1] <= 6
    assert dict((w, a) for w, a, _ in words)["nhìn"] == 1.5  # Matching words use the heard time.
    guessed = library.align_words(text, [], 6.0)
    assert guessed[0][1] == 0 and guessed[-1][2] == 6
    assert library.align_words("", heard, 1) == []


# --- in-place edits --------------------------------------------------------------------

def edit(project, changes, **kwargs):
    return application.edit_segments("synthetic", 1, project.settings, project.root, project.work, changes, **kwargs)


def test_edit_makes_an_unapproved_revision_and_refuses_unsafe_input(project):
    head = project.ctx.state.head(1)["revision"]
    edit(project, {"c001-s0001": " Aoi đóng cửa. "}, base_revision=head)
    assert load_chapter(project.ctx, 1).segments[0].text_vi == "Aoi đóng cửa."
    after = project.ctx.state.head(1)
    assert after["revision"] != head and after["approved"] == head
    with pytest.raises(ArtifactConflict, match="reload"):
        edit(project, {"c001-s0001": "Khác."}, base_revision=head)
    for bad in ({}, {"c001-s0001": "  "}, {"c001-s0001": "a <!-- b"}, {"c009-s0001": "x"}):
        with pytest.raises(ValueError):
            edit(project, bad)
    assert project.ctx.state.head(1) == after


def test_edit_never_overwrites_hand_edits_waiting_for_import(project):
    path = project.paths.path("text/ch001.vi.md")
    path.write_text(path.read_text().replace("Aoi mở", "Aoi khép"))
    waiting = path.read_text()
    with pytest.raises(ArtifactConflict):
        edit(project, {"c001-s0001": "Aoi chạy."})
    assert path.read_text() == waiting


# --- server ----------------------------------------------------------------------------

@pytest.fixture
def client(project):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from lnab.ui.server import create_app
    launched = []
    app = create_app(project.config, token="secret-token", launch=lambda work, config: launched.append(work) or True)
    with TestClient(app, base_url="http://127.0.0.1:8765", headers={"X-Lnab-Token": "secret-token"}) as client:
        client.launched = launched
        yield client


BOOK = "/api/main/books/synthetic"


def test_server_refuses_other_hosts_and_requests_without_token(client):
    assert client.get("/api/library", headers={"Host": "evil.example"}).status_code == 403
    assert client.get("/api/library", headers={"Host": "127.0.0.1.evil.example"}).status_code == 403
    body = {"revision": "x"}
    assert client.post(f"{BOOK}/chapters/1/approve", json=body, headers={"X-Lnab-Token": ""}).status_code == 403
    assert client.post(f"{BOOK}/chapters/1/approve", json=body, headers={"X-Lnab-Token": "sai"}).status_code == 403
    page = client.get("/")
    assert "secret-token" in page.text and "{{token}}" not in page.text
    assert "default-src 'self'" in page.headers["content-security-policy"]
    assert client.get("/static/app.js").status_code == 200


def test_reading_flow_edit_then_explicit_approval(project, client):
    assert client.get("/api/library").json()["libraries"][0]["id"] == "main"
    shown = client.get(f"{BOOK}/chapters/1").json()
    assert shown["approved"] and shown["audio"] is None and len(shown["segments"]) == 1
    old = shown["revision"]
    changed = client.post(f"{BOOK}/chapters/1/edit",
                          json={"changes": {"c001-s0001": "Aoi đóng cửa."}, "revision": old})
    assert changed.status_code == 200
    shown = client.get(f"{BOOK}/chapters/1").json()
    assert not shown["approved"] and shown["segments"][0]["vi"] == "Aoi đóng cửa."
    assert client.post(f"{BOOK}/audio-jobs", json={"chapters": [1], "action": "run"}).status_code == 409
    assert client.post(f"{BOOK}/chapters/1/approve", json={"revision": old}).status_code == 409
    assert client.launched == []
    done = client.post(f"{BOOK}/chapters/1/approve", json={"revision": shown["revision"]})
    assert done.status_code == 200 and project.ctx.state.head(1)["approved"] == shown["revision"]
    queued = client.post(f"{BOOK}/audio-jobs", json={"chapters": [1], "action": "run"})
    assert queued.status_code == 200 and client.launched == [project.work]
    job = client.get("/api/main/activity").json()["jobs"][0]
    assert (job["action"], job["chapters"], job["status"]) == ("run", "1", "QUEUED")


def test_audio_is_seekable_and_names_cannot_escape(project, client):
    make_audio(project)
    part = client.get(f"{BOOK}/chapters/1/audio", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.content) == 100
    shown = client.get(f"{BOOK}/chapters/1").json()["audio"]
    assert shown["current"] and not shown["stale"] and shown["cues"][0]["words"]
    chunk = shown["cues"][0]["id"]
    trial = client.post(f"{BOOK}/chapters/1/preview", json={"chunk": chunk, "count": 1, "rhythm": {"tempo": 1.2}})
    assert trial.status_code == 200 and trial.content[:4] == b"RIFF"
    assert client.post(f"{BOOK}/chapters/1/tempo", json={"chunk": chunk, "tempo": .8}).status_code == 200
    assert client.get(f"{BOOK}/chapters/1").json()["audio"]["stale"]
    for name in ("state.db", "..%2Fstate.db", "%2e%2e%2fstate.db"):
        assert client.get(f"{BOOK}/download/{name}").status_code in {400, 404}
    assert client.get("/api/nowhere/books/synthetic").status_code == 400


def test_paid_translation_needs_consent_and_cap(project, client):
    # The default roles use an API model, so nothing may be queued without both.
    body = {"chapters": [1]}
    assert client.post(f"{BOOK}/translate", json=body).status_code == 400
    refused = client.post(f"{BOOK}/translate", json=body | {"cap_usd": 1})
    assert refused.status_code >= 400
    setup = client.get("/api/main/translation-setup").json()
    assert setup["remote"] and not any(m["allowed"] for m in setup["remote"])
    model = setup["remote"][0]["id"]
    assert client.post("/api/main/consent", json={"model": model, "confirmed": False}).status_code == 400
    assert not (project.work / "model-permissions.json").exists()
    assert client.launched == [] and client.get("/api/main/activity").json()["jobs"] == []


def test_settings_are_allowlisted_validated_and_local(project, client):
    before = project.config.read_bytes()
    saved = client.post("/api/settings", json={"tts.rhythm.tempo": 1.1, "audio.subtitle_max_chars": 84, "translate.refine": True})
    assert saved.status_code == 200
    settings, _ = load_config(project.config)
    assert settings.tts.rhythm.tempo == 1.1 and settings.audio.subtitle_max_chars == 84
    assert settings.translate.refine is True
    for bad in ({"paths.work": "/tmp"}, {"tts.rhythm.tempo": 9}, {"tts.rhythm.tempo": True}, {"translate.refine": 1}, {"tts.voice": "ai-do"}, {}):
        assert client.post("/api/settings", json=bad).status_code == 400
    assert load_config(project.config)[0] == settings and project.config.read_bytes() == before


def test_keys_are_never_sent_back(client):
    name = client.get("/api/keys").json()[0]["name"]
    saved = client.post(f"/api/keys/{name}", json={"value": "synthetic-secret-value-123"})
    assert saved.status_code == 200 and "synthetic-secret-value-123" not in saved.text
    assert "synthetic-secret-value-123" not in json.dumps(client.get("/api/keys").json())
    assert client.delete(f"/api/keys/{name}").status_code == 200


def test_approving_again_is_harmless(project):
    approve(project.ctx, 1)
    assert project.ctx.state.head(1)["approved"] == project.ctx.state.head(1)["revision"]
