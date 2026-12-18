"""Original synthetic fixtures only: no book content, clips or model loads."""
from dataclasses import asdict
import io

import httpx
import numpy as np
import pytest
from scipy.io import wavfile

from lnab.audio.rhythm import Rhythm, assemble, decode_wav, gap_ms, metrics, prepare, write_pcm
from lnab.audition import Client
from lnab.audition_text import pack, render_names, vietnamese_orthography
from lnab.services.audition_engines import create_engine, f5_duration_frames


def tone(rate=24000, seconds=1, peak=.2):
    return peak*np.sin(np.arange(round(seconds*rate))*2*np.pi*230/rate)


def test_trim_padding_and_float_peak_attenuation():
    rate = 24000
    original = np.r_[np.zeros(rate//5), tone(peak=1.2), np.zeros(rate//4)]
    cleaned, row = prepare(original, rate, Rhythm())
    assert row["limiter_hit"] and row["raw_peak"] > 1
    assert row["leading_trim_s"] == pytest.approx(.17, abs=.011)
    assert row["trailing_trim_s"] == pytest.approx(.22, abs=.011)
    assert len(cleaned)/rate == pytest.approx(1.06, abs=.011)
    assert row["output_peak"] <= 10**(-1.5/20) + 1e-8


@pytest.mark.parametrize("audio", [np.zeros(100), np.array([np.nan]), np.array([])])
def test_reject_unusable_audio(audio):
    with pytest.raises(ValueError):
        prepare(audio, 24000, Rhythm())


def test_float_wav_keeps_overshoots_until_shared_policy():
    stream = io.BytesIO()
    wavfile.write(stream, 24000, tone(peak=1.4).astype(np.float32))
    rate, decoded = decode_wav(stream.getvalue())
    assert rate == 24000 and np.max(np.abs(decoded)) > 1


def test_gap_metadata_and_no_final_gap(tmp_path):
    path = tmp_path/"synthetic.wav"
    write_pcm(path, 24000, tone())
    config = Rhythm(padding_ms=0)
    assert gap_ms({}, config) == 180
    assert gap_ms({"paragraph_end": True}, config) == 450
    assert gap_ms({"paragraph_end": True, "scene_end": True}, config) == 1200
    rows = [{"path": path}, {"path": path, "paragraph_end": True}, {"path": path, "scene_end": True}]
    result = assemble(rows, tmp_path/"out.wav", config)
    assert result["duration_s"] == pytest.approx(3 + .18 + .45)
    assert result["chunks"][-1]["gap_ms"] == 0 and result["limiter_hits"] == 0
    with pytest.raises(ValueError, match="hidden PCM clipping"):
        write_pcm(tmp_path/"bad.wav", 24000, np.array([1.1]))


def test_pause_metrics_exclude_edges_from_mean():
    import json
    rate = 24000
    samples = np.r_[np.zeros(rate//5), tone(), np.zeros(round(.2*rate)),
                    tone(), np.zeros(round(.3*rate))]
    stats = metrics(samples, rate, Rhythm(), "một hai ba bốn")
    assert stats["pause_count"] == 1
    assert stats["mean_pause_ms"] == pytest.approx(200)
    assert stats["pause_share_pct"] == pytest.approx(100*.7/2.7)
    assert stats["syllable_rate_proxy"] == pytest.approx(2)
    assert json.loads(json.dumps(stats))["pauses"][0]["edge"] is True


def test_packing_preserves_quotes_paragraphs_and_words():
    paragraphs = [{"text": "“Tôi đã về nhà.” Cậu bé tiếp tục đọc sách."},
                  {"text": "Ngoài sân có một hàng cây.", "scene_end": True}]
    chunks, warnings = pack(paragraphs, target_chars=30, sentence_limit=60)
    assert not warnings
    assert " ".join(c.text for c in chunks) == " ".join(p["text"] for p in paragraphs)
    assert sum(c.paragraph_end for c in chunks) == 2 and chunks[-1].scene_end
    assert all(c.paragraph == 0 for c in chunks[:-1])


def test_only_overlong_sentences_split_at_comma():
    small = "Cậu bé đi qua khu vườn và trở về nhà."
    chunks, warnings = pack([{"text": small}], target_chars=20, sentence_limit=50)
    assert len(chunks) == 1 and chunks[0].text == small and not warnings
    large = "Cậu bé đi qua khu vườn, rồi cậu dừng lại bên hàng cây, trước khi trở về ngôi nhà."
    chunks, warnings = pack([{"text": large}], target_chars=40, sentence_limit=50)
    assert len(chunks) > 1 and not warnings
    assert " ".join(c.text for c in chunks) == large
    assert all(c.text.endswith(",") for c in chunks[:-1])
    unbroken = " ".join(["một"]*80) + "."
    chunks, warnings = pack([{"text": unbroken}])
    assert len(chunks) == 1 and chunks[0].text == unbroken and warnings


@pytest.mark.parametrize("word", ["cu", "rô", "iu", "ki", "hi", "mê", "ha", "ra", "ia", "tê", "chư", "xan"])
def test_dictionary_independent_vietnamese_syllables(word):
    assert vietnamese_orthography(word)


@pytest.mark.parametrize("word", ["ku", "kư", "gê", "foo", "world", "ghiô", "", "<tag>"])
def test_invalid_orthography(word):
    assert not vietnamese_orthography(word)


def test_names_share_boundaries_not_hyphen_tokenization():
    lexicon = {"Miyako": {"status": "validated", "respelling": "Mi-ia-cô"}}
    text = "Miyako gọi Miyako, còn cô bé đứng cạnh."
    assert render_names(text, lexicon) == "mi ia cô gọi mi ia cô, còn cô bé đứng cạnh."
    assert render_names(text, lexicon, separator="-").startswith("Mi-ia-cô gọi")
    with pytest.raises(ValueError, match="orthography"):
        render_names(text, {"Miyako": "ku-kư"})


def test_engine_rejects_unknown_without_loading():
    with pytest.raises(ValueError, match="Unknown"):
        create_engine("not-an-engine", {})


def test_f5_duration_guard_matches_byte_rule_before_cap():
    assert f5_duration_frames(8*24000, 24000, "a"*200, "b"*200, 1) == 1500
    assert f5_duration_frames(8*24000, 24000, "a"*200, "b"*200, .5) == 2250
    assert f5_duration_frames(8*24000, 24000, "a"*200, "b"*2000, 1) > 4096


def test_resumable_client_keeps_retry_seed_budget_and_cache(tmp_path):
    stream = io.BytesIO()
    wavfile.write(stream, 24000, tone().astype(np.float32))
    calls = []
    def respond(request):
        import json
        body = json.loads(request.content)
        calls.append(body["seed"])
        if body["seed"] == 42:
            return httpx.Response(500, json={"error": "synthetic failure"})
        return httpx.Response(200, content=stream.getvalue(), headers={
            "X-Inference-Seconds": ".1", "X-Raw-Peak": ".2",
            "X-Peak-Allocated-MiB": "1", "X-Peak-Reserved-MiB": "2"})
    client = Client("http://fixture", tmp_path, {"model": "synthetic", "revision": "1"})
    client.http.close()
    client.http = httpx.Client(base_url="http://fixture", transport=httpx.MockTransport(respond))
    row = client.render("Xin chào.", "synthetic")
    assert calls == [42, 43] and row["seed"] == 43 and len(row["failures"]) == 1
    assert client.render("Xin chào.", "synthetic")["cached"] and len(calls) == 2
    client.close()
    assert asdict(Rhythm())["chunk_gap_ms"] == 180
