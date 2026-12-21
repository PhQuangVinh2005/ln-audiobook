"""Synthetic tests for T1b per-request voice specs and audio cache identity."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from lnab.config import load_config, resolve
from lnab.services import voices
from lnab.storage import file_hash

ROOT = Path(__file__).resolve().parents[1]


def test_voice_request_fields_keep_legacy_payload():
    assert voices.request_voice_fields(None) == {"voice": "narrator"}
    assert voices.request_voice_fields("narrator") == {"voice": "narrator"}
    assert voices.request_voice_fields("Hải Đăng") == {"voice": "Hải Đăng"}
    assert voices.request_voice_fields({"kind": "preset", "name": "Trúc Ly"}) == {"voice": "Trúc Ly"}
    assert voices.request_voice_fields({"kind": "clone", "reference": "voices/narrator.wav"}) == {
        "voice_spec": {"kind": "clone", "reference": "voices/narrator.wav"}}


def test_resolve_voice_request_preset_alias_and_clone(tmp_path):
    clip = tmp_path/"ref.wav"
    clip.write_bytes(b"fake")
    presets = {"Hải Đăng": "Hải Đăng", "Minh Quân": "Hải Đăng"}
    resolve_preset = presets.get
    legacy = voices.resolve_voice_request("narrator", None, resolve_preset=resolve_preset,
                                          default_reference=str(clip), allow_clone=True)
    assert legacy == {"kind": "clone", "name": "narrator", "reference": str(clip)}
    preset = voices.resolve_voice_request("Minh Quân", None, resolve_preset=resolve_preset,
                                          default_reference=str(clip))
    assert preset == {"kind": "preset", "name": "Hải Đăng"}
    custom = voices.resolve_voice_request(None, {"kind": "clone", "reference": str(clip)},
                                          resolve_preset=resolve_preset, default_reference=str(clip),
                                          allow_clone=True)
    assert custom["kind"] == "clone"
    with pytest.raises(ValueError, match="Unknown preset"):
        voices.resolve_voice_request("Nobody", None, resolve_preset=resolve_preset,
                                     default_reference=str(clip))
    with pytest.raises(ValueError, match="does not exist"):
        voices.resolve_voice_request(None, {"kind": "clone", "reference": str(tmp_path/"missing.wav")},
                                     resolve_preset=resolve_preset, default_reference=str(clip), allow_clone=True)
    with pytest.raises(ValueError, match="local path"):
        voices.normalize_voice_spec({"kind": "clone", "reference": "https://example.test/ref.wav"})


def test_cache_context_does_not_fall_back_to_clone_and_spec_changes_key(tmp_path):
    reference = tmp_path/"narrator.wav"
    clip = tmp_path/"other.wav"
    reference.write_bytes(b"narrator")
    clip.write_bytes(b"other")
    settings = SimpleNamespace(reference=str(reference), voice_spec=None)
    legacy = voices.cache_context(settings, tmp_path, file_hash=file_hash, resolve=resolve)
    assert legacy == {"voice": None}
    settings.voice_spec = {"kind": "preset", "name": "Hải Đăng"}
    preset = voices.cache_context(settings, tmp_path, file_hash=file_hash, resolve=resolve)
    assert preset == {"voice_spec": {"kind": "preset", "name": "Hải Đăng"}}
    settings.voice_spec = {"kind": "clone", "reference": "other.wav"}
    clone = voices.cache_context(settings, tmp_path, file_hash=file_hash, resolve=resolve)
    assert clone["voice_spec"] == {"kind": "clone", "reference": "other.wav"}
    assert clone["voice_clip_hash"] == file_hash(clip)
    clip.write_bytes(b"changed")
    changed = voices.cache_context(settings, tmp_path, file_hash=file_hash, resolve=resolve)
    assert changed["voice_clip_hash"] != clone["voice_clip_hash"]


def test_s8_chunk_identity_t3_tracks_model_voice_reference_seed_not_rhythm(tmp_path):
    from lnab.stages.s8_tts import chunk_identity
    from test_t3 import fake_f5_config
    settings, _ = load_config(ROOT / "config/default.yaml", use_local=False)
    assert settings.tts.voice_spec is None and settings.tts.voice is None
    reference = fake_f5_config(settings, tmp_path)
    ctx = SimpleNamespace(settings=settings, root=ROOT)
    chunk = {"tts_text": "Xin chào"}
    current = chunk_identity(ctx, chunk)
    payload = current.payload()
    assert payload["stage_version"] == 3
    assert payload["model"]["engine"] == "f5" and payload["model"]["model_id"]
    assert payload["settings"]["voice_id"] == "f5_author_demo_A"
    assert payload["settings"]["ref_audio_sha256"] == file_hash(reference)
    assert payload["settings"]["seed"] == 42
    assert payload["inputs"] == {"tts_text": "Xin chào"}
    settings.tts.seed = 43
    assert chunk_identity(ctx, chunk).key != current.key
    settings.tts.seed = 42
    settings.tts.rhythm = settings.tts.rhythm.overridden({"sentence_gap_ms": 500})
    assert chunk_identity(ctx, chunk).key == current.key
    reference.write_bytes(reference.read_bytes() + b"synthetic-change")
    assert chunk_identity(ctx, chunk).key != current.key
    assert chunk_identity(ctx, {"tts_text": "Xin chào khác"}).key != current.key


def test_synthesize_variant_forwards_voice_spec(tmp_path, monkeypatch):
    import lnab.tts_eval as tts_eval
    seen = {}
    def fake(url, text, *, seed, temperature, voice=None):
        seen["voice"] = voice
        return b"RIFF", {"duration_seconds": 1.0, "inference_seconds": 0.1,
                         "http_seconds": 0.1, "chars": len(text)}
    monkeypatch.setattr(tts_eval, "synthesize", fake)
    spec = {"kind": "preset", "name": "Hải Đăng"}
    result = tts_eval.synthesize_variant(["Xin chào"], tmp_path/"out", url="http://x",
                                         pause_ms=350, voice=spec,
                                         model_identity={"revision": "test", "codec_revision": "test",
                                                         "sdk_version": "test"})
    assert seen["voice"] == spec and result["calls"] == 1 and not result["failures"]


def test_preset_catalog_lists_installed_metadata():
    class FakeTTS:
        _default_voice = "Hải Đăng"
        _preset_voices = {"Trúc Ly": {"description": "Nữ · Bắc · Phong cách tự nhiên",
                                      "gender": "female", "style": "tu_nhien", "featured": 2,
                                      "aliases": []}}
        def list_preset_voices(self):
            return [("⭐ Trúc Ly — Nữ · Bắc", "Trúc Ly")]
    catalog = voices.preset_catalog(FakeTTS())
    assert catalog["count"] == 1 and catalog["default"] == "Hải Đăng"
    assert catalog["voices"][0]["name"] == "Trúc Ly" and catalog["voices"][0]["style"] == "tu_nhien"
