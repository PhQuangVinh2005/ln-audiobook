import io
import json
import math
from pathlib import Path
import struct
import wave

import pytest

from lnab.application import book_context, process_book, review_book
from lnab.cache import BlockedWork
from lnab.speech import integer_vi, normalize
from lnab.stages.s7_speech_prep import prepare_chapter
from lnab.stages.s8_tts import synthesize_chapter
from lnab.stages.s8_tts import refresh_audio_identity
from lnab.stages.s9_export import export_chapter
from test_a2_translation import FakePool, setup


@pytest.mark.parametrize(("value", "expected"), [
    (0, "không"), (15, "mười lăm"), (21, "hai mươi mốt"),
    (105, "một trăm lẻ năm"), (1001, "một nghìn không trăm lẻ một"), (-9, "âm chín")])
def test_vietnamese_numbers(value, expected):
    assert integer_vi(value) == expected


def test_normalization_dates_units_and_markup():
    text, flags = normalize("## Mira đi **2 km** ngày 03/12/2026, lúc 12:30, tăng 15%.", [])
    assert "hai ki lô mét" in text
    assert "ngày ba tháng mười hai" in text
    assert "ngày ngày" not in text
    assert "mười hai giờ ba mươi phút" in text
    assert "mười lăm phần trăm" in text
    assert not any(c.isdigit() for c in text)
    assert not flags


def synthetic_wav(seconds=1):
    out = io.BytesIO()
    rate = 48000
    with wave.open(out, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(b"".join(struct.pack("<h", int(3500 * math.sin(i * .08)))
                                  for i in range(round(rate * seconds))))
    return out.getvalue()


def test_approval_speech_tts_and_mp3_cached(tmp_path, monkeypatch):
    settings, root, work = setup(tmp_path)
    pool = FakePool()
    process_book("fixture", settings, root, work, services=pool, explicit=True)
    ctx = book_context("fixture", settings, root, work)
    ctx.services = pool
    with pytest.raises(BlockedWork):
        prepare_chapter(ctx, 1, explicit=True)
    review_book("fixture", 1, settings, root, work, operation="approve")
    prepare_chapter(ctx, 1, explicit=True)
    reference = tmp_path / "reference.wav"
    reference.write_bytes(synthetic_wav())
    settings.tts.reference = str(reference)
    calls = []

    def tts(url, text, **kwargs):
        calls.append(text)
        return synthetic_wav(2), {"duration_seconds": 2, "inference_seconds": .1}

    monkeypatch.setattr("lnab.stages.s8_tts.synthesize", tts)
    pool.ensure = lambda kind: "http://synthetic"
    synthesis = synthesize_chapter(ctx, 1, explicit=True)
    assert synthesis["speech_seconds"] > 0
    first_calls = len(calls)
    assert synthesize_chapter(ctx, 1)["calls_this_run"] == 0
    assert len(calls) == first_calls
    exported = export_chapter(ctx, 1, explicit=True)
    assert Path(exported["mp3"]).stat().st_size > 1000
    assert exported["normalization"]["first_pass"]["input_i"]
    assert export_chapter(ctx, 1)["cached"]
    manifest = json.loads(ctx.paths.path("speech/ch001.json").read_text())
    assert all(len(c["text"]) <= settings.tts.max_chars for c in manifest["chunks"])


def test_tts_bounded_retry_and_only_edited_segment_regenerates(tmp_path, monkeypatch):
    settings, root, work = setup(tmp_path)
    process_book("fixture", settings, root, work, services=FakePool(), explicit=True)
    review_book("fixture", 1, settings, root, work, operation="approve")
    ctx = book_context("fixture", settings, root, work)
    ctx.services = FakePool()
    ctx.services.ensure = lambda kind: "http://synthetic"
    reference = tmp_path / "reference.wav"
    reference.write_bytes(synthetic_wav())
    settings.tts.reference = str(reference)
    prepare_chapter(ctx, 1, explicit=True)
    attempts = []

    def tts(url, text, **kwargs):
        attempts.append(kwargs["seed"])
        if len(attempts) == 1:
            raise ValueError("Synthetic silent output")
        return synthetic_wav(2), {"duration_seconds": 2, "inference_seconds": .1}

    monkeypatch.setattr("lnab.stages.s8_tts.synthesize", tts)
    first = synthesize_chapter(ctx, 1, explicit=True)
    assert len(first["gate_failures"]) == 1
    assert attempts[:2] == [42, 43]
    count = len(attempts)
    path = ctx.paths.path("text/ch001.vi.md")
    original = path.read_text()
    path.write_text(original.replace("chiếc chìa khóa", "bông hoa", 1))
    review_book("fixture", 1, settings, root, work, operation="import")
    review_book("fixture", 1, settings, root, work, operation="approve")
    prepare_chapter(ctx, 1, explicit=True)
    synthesize_chapter(ctx, 1, explicit=True)
    assert len(attempts) - count == 1
    settings.tts.temperature = .9
    refresh_audio_identity(ctx, 1)
    assert ctx.state.job("ch001", "tts")["status"] == "STALE"
    before = len(attempts)
    with pytest.raises(Exception, match="Complete current TTS"):
        export_chapter(ctx, 1, explicit=True)
    assert len(attempts) == before
