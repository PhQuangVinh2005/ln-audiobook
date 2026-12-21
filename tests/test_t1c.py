"""Synthetic-only T1c pronunciation, routing, director and cache contracts."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from lnab import phrasing, tts_eval
from lnab.config import load_config
from lnab.services.voices import resolve_voice_request
from lnab.speech import normalize
from lnab.speech_g2p import installed
from lnab.speech_pron import Pronunciation, e1_names_from_candidates, load_rules, parse_romaji, respell_romaji
from lnab.stages.s8_tts import require_voice


@pytest.mark.parametrize(("source", "expected"), [
    ("Miyako", "mi-ia-cô"), ("Satoshi", "sa-tô-si"), ("Tetsuko", "tê-chư-cô"),
    ("Shin", "xin"), ("Gekkou", "ghê-cô"), ("Ryou", "ri-ô"), ("Chii", "chi"),
    ("Shin'ya", "sin-ia"), ("Kōta", "cô-ta"), ("Matcha", "ma-cha"),
])
def test_generic_romaji(source, expected):
    result, detail = respell_romaji(parse_romaji(source), load_rules())
    assert result == expected and detail["status"] == "validated"
    assert installed().validate(result)[0]


@pytest.mark.parametrize("text", ["Mxyz", "Tokyoq", "kk", "nn", "n", "system", "drive", "shin''ya"])
def test_full_parse_rejects_junk(text):
    assert parse_romaji(text) is None


def test_dictionary_evidence_not_ipa_heuristic():
    engine = installed()
    assert engine.readings("ku").get("en")
    assert engine.readings("cu").get("vi")
    assert engine.validate("cu")[0]
    assert not engine.validate("ku")[0]
    assert not engine.validate("kư")[0]
    assert not engine.validate("hi")[0]
    assert engine.validate("hi-mê")[0]  # real context, not forced-language tags
    assert engine.audit("xin hi chào")["tokens"][1]["route"] == "vi"
    assert engine.audit("hello hi")["tokens"][1]["route"] == "en"


def test_capitalization_frequency_and_unicode_boundaries():
    p = Pronunciation()
    text = "Miyako dùng Camera, Banana và System. Cô đi học."
    out = p.apply(text)
    assert "Mi-ia-cô" in out
    assert "Camera, Banana và System" in out
    assert "Cô đi học" in out
    assert p.apply("miyako nói") == "miyako nói"
    p = Pronunciation(names=["Miyako"])
    assert p.apply("miyako nói").startswith("mi-ia-cô")
    assert Pronunciation().apply("Kōta nói") == "Cô-ta nói"


def test_e1_evidence_sentences_are_not_name_dictionaries():
    names = e1_names_from_candidates({"characters": [
        {"label": "Miyako", "facts": [{"field": "alias", "value": "We do go to the place."},
                                    {"field": "mention", "value": "Miya"}]}]})
    assert names == {"Miyako", "Miya"}
    assert not {"do", "to", "We"}.intersection(names)


@pytest.mark.parametrize("suffix", ["san", "kun", "chan", "senpai", "sensei"])
def test_honorifics_keep_valid_whole_name_or_source(suffix):
    p = Pronunciation(names=["Miyako"])
    result = p.apply("Miyako-" + suffix)
    assert result == "Miyako-" + suffix or installed().validate(result)[0]
    assert p.apply("Miyako " + suffix) == result


def test_private_lexicon_override_wins_but_must_validate(tmp_path):
    series = tmp_path/"work"/"synthetic"
    series.mkdir(parents=True)
    override = series/"pronunciation.override.yaml"
    override.write_text("Miyako: Mi-a-cô\n")
    p = Pronunciation(names=["Miyako"], series_dir=series)
    assert p.apply("Miyako nói") == "Mi-a-cô nói"
    override.write_text("Miyako: ku-kư\n")
    p = Pronunciation(names=["Miyako"], series_dir=series)
    assert p.apply("Miyako nói") == "Miyako nói"
    assert p.stats["rejected"]
    assert p.resolve_lexicon(["Miyako nói"]) == {"Miyako": "Miyako"}
    override.write_text("{}")
    p = Pronunciation(names=["Miyako"], series_dir=series)
    assert p.apply("Miyako nói") == "Mi-ia-cô nói"
    assert p.auto_path.is_file()
    p.auto_path.write_text("Miyako: {respelling: BAD, identity: old}\n")
    assert Pronunciation(names=["Miyako"], series_dir=series).apply("Miyako nói") == "Mi-ia-cô nói"
    p.auto_path.write_text("Miyako: BAD\n")
    assert Pronunciation(names=["Miyako"], series_dir=series).apply("Miyako nói") == "Mi-ia-cô nói"


def test_prechunk_native_audit_has_no_recursion_depth_limit():
    text = "xin " + "chào " * 1400
    assert len(installed().audit(text)["tokens"]) == 1401


def test_context_validation_checks_the_exact_repeated_name_occurrence():
    p = Pronunciation(names=["Hina"])
    assert p.apply("hello Hina nói và Hina nói") == "hello Hina nói và Hi-na nói"
    assert p.stats["context_fallbacks"]


def test_speech_only_normalizes_technical_caps_before_numbers():
    p = Pronunciation()
    source = "NEURAL ENGINE2040.EXE và CPU2040.EXE."
    text, _ = normalize(source, [], pronunciation=p)
    assert text.startswith("Neural Engine hai nghìn")
    assert "chấm exe" in text and "CPU hai nghìn" in text
    assert source == "NEURAL ENGINE2040.EXE và CPU2040.EXE."


@pytest.mark.parametrize(("source", "proposal", "reason"), [
    ("Tăng tốc nhanh lên ngay bây giờ", "Tăng, tốc nhanh lên ngay bây giờ", "break_inside"),
    ("Cậu ấy đang học sinh học trong phòng", "Cậu ấy đang học sinh, học trong phòng", "break_inside"),
    ("Cậu đi về nhà. Sau đó tôi đi làm.", "Cậu đi về nhà,. Sau đó tôi đi làm.", "punctuation_adjacent"),
    ("Tôi đã về nhà vào buổi tối", "Tôi đã về nhà, vào buổi tối", "new_fragment"),
])
def test_director_guards(source, proposal, reason):
    # The final fixture deliberately isolates the fragment rule with a safe
    # boundary (the two-word leading fragment in the direct test below).
    if reason == "new_fragment":
        source, proposal = "Tôi đi về ngôi nhà rất xa", "Tôi đi, về ngôi nhà rất xa"
    with pytest.raises(ValueError, match=reason):
        phrasing.validate_director(source, proposal)
    edited, stats = tts_eval.director_edit(source, lambda _: proposal)
    assert edited == source and stats["fallbacks"] == 1 and len(stats["attempts"]) == 2
    assert reason in stats["error"]


def test_director_allows_existing_short_fragment_and_valid_new_break():
    text = "Vâng. Tôi trở về nhà rồi tiếp tục đọc sách."
    assert phrasing.validate_director(text, "Vâng. Tôi trở về nhà, rồi tiếp tục đọc sách.")


def test_no_null_voice_or_implicit_clone():
    settings, _ = load_config(Path(__file__).resolve().parents[1]/"config/default.yaml", use_local=False)
    assert settings.tts.reference is None and settings.tts.voice is None
    with pytest.raises(ValueError, match="explicit preset"):
        require_voice(settings.tts)
    with pytest.raises(ValueError, match="disabled"):
        resolve_voice_request(None, None, resolve_preset=lambda _: None)
    with pytest.raises(ValueError, match="disabled"):
        resolve_voice_request(None, {"kind": "clone", "reference": "nonexistent.wav"},
                              resolve_preset=lambda _: None)
    settings.tts.voice = "Synthetic preset"
    assert require_voice(settings.tts)["name"] == "Synthetic preset"


def test_eval_identity_cache_and_fixed_seed_retries(tmp_path, monkeypatch):
    calls = []
    def fake(url, text, **kwargs):
        calls.append((text, kwargs))
        if len(calls) == 1:
            raise ValueError("empty")
        return b"synthetic", {"duration_seconds": 2, "inference_seconds": .1}
    monkeypatch.setattr(tts_eval, "synthesize", fake)
    options = dict(url="http://fixture", pause_ms=350, voice="Synthetic", seed=42,
                   model_identity={"revision": "first", "codec_revision": "test", "sdk_version": "test"})
    first = tts_eval.synthesize_variant(["Xin chào bạn"], tmp_path, **options)
    assert len(calls) == 2 and [c[1]["seed"] for c in calls] == [42, 42]
    assert len(first["attempt_failures"]) == 1
    cached = tts_eval.synthesize_variant(["Xin chào bạn"], tmp_path, **options)
    assert cached["calls"] == 0 and cached["audio"][0]["pause_ms"] == 350
    changed = tts_eval.synthesize_variant(["Xin chào bạn khác"], tmp_path, **options)
    assert changed["calls"] == 1 and changed["identity"] != first["identity"]
    meta = Path(changed["audio"][0]["path"]).with_suffix(".json")
    assert json.loads(meta.read_text())["seed"] == 42
    options["model_identity"] = {"revision": "second", "codec_revision": "test", "sdk_version": "test"}
    assert tts_eval.synthesize_variant(["Xin chào bạn"], tmp_path, **options)["calls"] == 1


def test_eval_cannot_cache_without_revision_and_sdk(tmp_path):
    with pytest.raises(ValueError, match="revisions and sdk_version"):
        tts_eval.synthesize_variant(["Xin chào"], tmp_path, url="http://fixture", pause_ms=350,
                                   voice="Synthetic")


def test_eval_preserves_failure_body_and_original_chunk_indices(tmp_path, monkeypatch):
    import httpx
    def fake(url, text, **kwargs):
        if text == "Bad":
            response = httpx.Response(500, json={"error": "Raw audio clips: peak=1.1"},
                                      request=httpx.Request("POST", url))
            response.raise_for_status()
        return b"synthetic", {"duration_seconds": 2, "inference_seconds": .1}
    monkeypatch.setattr(tts_eval, "synthesize", fake)
    result = tts_eval.synthesize_variant(
        ["Bad", "Xin chào"], tmp_path, url="http://fixture", voice="Synthetic", pause_ms=350,
        model_identity={"revision": "test", "codec_revision": "test", "sdk_version": "test"})
    assert result["calls"] == 4 and result["failures"][0]["chunk"] == 1
    assert len(result["attempt_failures"]) == 3
    assert all("Raw audio clips" in failure["reason"] for failure in result["attempt_failures"])
    assert result["audio"][0]["chunk_index"] == 2


def test_s8_refuses_before_approval_or_service_access():
    with pytest.raises(ValueError, match="explicit preset"):
        from lnab.stages.s8_tts import synthesize_chapter
        synthesize_chapter(SimpleNamespace(settings=SimpleNamespace(
            tts=SimpleNamespace(voice=None, voice_spec=None))), 1)


def test_masked_timestamp_metrics_keep_non_name_errors():
    from lnab.tts_metrics import distribution, masked_metrics
    words = [{"word": word, "start": start, "end": end} for word, start, end in [
        ("Tôi", 0, .2), ("gặp", .2, .4), ("mi", .8, 1), ("ia", 1.1, 1.2),
        ("cô", 1.3, 1.5), ("ở", 1.5, 1.6), ("ngoài", 1.6, 1.8), ("sân", 1.8, 2)]]
    result = masked_metrics("Tôi gặp Miyako ở ngoài sân.", words, {"miyako": "Mi-ia-cô"})
    assert result["masked_cer"] == 0
    assert result["name_spans"][0]["pause_before_s"] == pytest.approx(.4)
    assert result["name_spans"][0]["max_internal_s"] == pytest.approx(.1)
    words[-1]["word"] = "trường"
    assert masked_metrics("Tôi gặp Miyako ở ngoài sân.", words, {"miyako": "Mi-ia-cô"})["masked_cer"] > 0
    assert distribution([1, 2, 3]) == {"n": 3, "mean": 2, "p90": 2.8}
