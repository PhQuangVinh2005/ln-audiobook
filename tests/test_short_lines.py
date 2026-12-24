"""Very short lines get enough time to be spoken; longer lines keep their exact audio."""
import json

import pytest

from lnab.services.audition_engines import SHORT_LINE, f5_duration_frames, f5_plan, is_short_line
from lnab.stages.s7_speech_prep import prepare_chapter
from lnab.stages.s8_tts import chunk_identity, refresh_audio_identity, synthesize_chapter
from test_t3 import FakeAdapter, fake_f5_config, make_chapter, make_ctx

SAMPLES, RATE, TRANSCRIPT = 2 * 24000, 24000, "xin chào các bạn đang nghe. "
REFERENCE = SAMPLES // 256
LONG = "cậu bé bước chậm qua hành lang dài và nhìn ra khung cửa sổ."


def seconds(text):
    _, frames = f5_plan(SAMPLES, RATE, TRANSCRIPT, text, 1.0)
    return (frames - REFERENCE) * 256 / 24000


@pytest.mark.parametrize("text", ["ồ?", "“ồ?”", "“hả?!”", "“…hả?”", "thứ hai.", "“cái gì?!”"])
def test_short_line_never_gets_less_than_the_minimum(text):
    letters = sum(c.isalpha() for c in text)
    assert seconds(text) >= SHORT_LINE["base_s"] + SHORT_LINE["per_letter_s"] * letters - .02


def test_quotes_neither_change_the_time_nor_reach_the_model():
    assert f5_plan(SAMPLES, RATE, TRANSCRIPT, "“hả?!”", 1.0) == f5_plan(SAMPLES, RATE, TRANSCRIPT, "hả?!", 1.0)
    assert f5_plan(SAMPLES, RATE, TRANSCRIPT, "“hả?!”", 1.0)[0] == "hả?!"


def test_one_more_byte_no_longer_makes_a_line_much_shorter():
    # The upstream rule gives 9 bytes three times the room of 10 bytes.
    assert abs(seconds("nhưng…") - seconds("nhưng…?")) < .1


def test_longer_line_is_left_exactly_as_before():
    quoted = f"“{LONG}”"
    assert not is_short_line(quoted)
    assert f5_plan(SAMPLES, RATE, TRANSCRIPT, quoted, 1.0) == (
        quoted, f5_duration_frames(SAMPLES, RATE, TRANSCRIPT, quoted, 1.0))


def test_a_slow_speed_still_lengthens_a_short_line():
    slow = f5_plan(SAMPLES, RATE, TRANSCRIPT, "thứ hai.", .5)[1]
    assert slow > f5_plan(SAMPLES, RATE, TRANSCRIPT, "thứ hai.", 1.0)[1]


def test_only_short_f5_lines_need_new_audio(tmp_path):
    ctx = make_ctx(tmp_path)
    fake_f5_config(ctx.settings, tmp_path)
    assert chunk_identity(ctx, {"tts_text": "“hả?!”"}).payload()["settings"]["short_line"] == SHORT_LINE
    assert "short_line" not in chunk_identity(ctx, {"tts_text": LONG}).payload()["settings"]


def test_line_without_words_is_a_pause_not_a_noise(tmp_path):
    ctx = make_ctx(tmp_path)
    fake_f5_config(ctx.settings, tmp_path)
    make_chapter(ctx, text_vi=f"{LONG}\n\n“…?”\n\n{LONG}")
    prepare_chapter(ctx, 1, explicit=True)
    adapter = FakeAdapter()
    synthesize_chapter(ctx, 1, explicit=True, adapter=adapter)
    assert all(any(c.isalnum() for c in text) for text, _ in adapter.calls)
    audio = json.loads(ctx.paths.path("tts/ch001/manifest.json").read_text())["audio"]
    assert [bool(row["path"]) for row in audio] == [True, False, True]
    refresh_audio_identity(ctx, 1)
    assert ctx.state.job("ch001", "tts")["status"] == "DONE"
