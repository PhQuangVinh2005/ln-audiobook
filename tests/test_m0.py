"""Original, synthetic fixtures only. Unit tests need neither GPU nor downloads."""
import io
import json
import math
from pathlib import Path
import struct
import wave

import httpx
import pymupdf
import pytest
from typer.testing import CliRunner

from lnab.audio.checks import check_wav
from lnab.cli import app
from lnab.config import Settings, load_config
from lnab.doctor import (character_error_rate, prepare_sample, validate_ocr,
                         validate_translation)
from lnab.probe import command
from lnab.services.llm_client import LLMClient, read_json_object
from lnab.services.manager import Service, gpu_lock


def wav_bytes(amplitude=5000, frames=48000):
    out = io.BytesIO()
    with wave.open(out, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(48000)
        f.writeframes(b"".join(struct.pack("<h", int(amplitude * math.sin(i * .1)))
                               for i in range(frames)))
    return out.getvalue()


def test_cer():
    assert character_error_rate("abc def", "abcdef") == 0
    assert character_error_rate("abcd", "abxd") == .25
    assert character_error_rate("abc", "abcdef") == 1
    with pytest.raises(ValueError):
        character_error_rate("", "anything")


def test_ocr_validation():
    text = "An original example sentence about a quiet morning in a small town."
    assert validate_ocr({"blocks": [{"type": "paragraph", "text": text}]}) == text
    for data in ({}, {"blocks": []}, {"blocks": [{"type": "nonsense", "text": text}]}):
        with pytest.raises(ValueError):
            validate_ocr(data)


def test_translation_validation():
    text = "Một buổi sáng yên tĩnh, cô gái mở cửa sổ và ngắm nhìn bầu trời."
    assert validate_translation({"smoke-001": text}, "An original English paragraph for testing.") == text
    for data in ({}, {"smoke-001": 4}, {"smoke-001": text, "extra": text},
                 {"smoke-001": "This was not translated."}):
        with pytest.raises(ValueError):
            validate_translation(data, "An original English paragraph for testing.")


def test_wav_quality():
    result = check_wav(wav_bytes())
    assert result["duration_seconds"] == 1
    assert result["clipped_samples"] == 0
    with pytest.raises(ValueError, match="Silent"):
        check_wav(wav_bytes(amplitude=0))
    with pytest.raises(ValueError, match="duration"):
        check_wav(wav_bytes(frames=100))


def test_strict_json():
    assert read_json_object('{"test": 1}') == {"test": 1}
    for text in ('[]', 'not json', '```json\n{}\n```'):
        with pytest.raises(ValueError):
            read_json_object(text)


def test_pdf_page_fixture(tmp_path):
    source = tmp_path / "synthetic.pdf"
    text = ("Mika opened the window before sunrise. The village was quiet and the sky "
            "was clear. She packed a notebook and walked toward the old bridge.")
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(50, 50, 500, 500), text)
        doc.save(source)
    sample = prepare_sample(source, 1, 72, tmp_path)
    assert sample["page_count"] == 1
    assert sample["image"].is_file()
    assert "Mika" in sample["source"]
    with pytest.raises(ValueError, match="outside"):
        prepare_sample(source, 2, 72, tmp_path)


def test_config_validation():
    config = Path(__file__).resolve().parents[1] / "config/default.yaml"
    settings, root = load_config(config)
    assert settings.llm.context == 8192
    assert not settings.doctor.consent
    data = settings.model_dump()
    data["unexpected"] = 1
    with pytest.raises(ValueError):
        Settings.model_validate(data)
    assert root.name == "ln-audiobook"


def test_missing_probe_tool():
    assert command(["a-tool-that-cannot-exist-lnab"])["available"] is False


def test_cli_help_has_no_side_effects():
    result = CliRunner().invoke(app, ["doctor", "--help"])
    assert result.exit_code == 0
    assert "voice-consent" in result.output


def test_gpu_lock_excludes_second_owner(tmp_path):
    with gpu_lock(tmp_path):
        with pytest.raises(RuntimeError, match="owns"):
            with gpu_lock(tmp_path):
                pass


def test_chat_payload_and_timings():
    def handler(request):
        body = json.loads(request.content)
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["cache_prompt"] is False
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": '{"key":"value"}'}}],
            "usage": {"completion_tokens": 10},
            "timings": {"predicted_per_second": 20},
        })
    client = LLMClient("http://127.0.0.1:12345", "synthetic")
    client.client.close()
    client.client = httpx.Client(base_url="http://127.0.0.1:12345",
                                 transport=httpx.MockTransport(handler))
    try:
        result = client.chat("Test system instruction", "Original test text")
        assert result["output"] == {"key": "value"}
        assert result["decode_tokens_per_second"] == 20
    finally:
        client.close()


def test_refuse_existing_port(tmp_path):
    import socket
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = sock.getsockname()[1]
        with pytest.raises(RuntimeError, match="already in use"):
            with Service(["should-not-launch"], port, tmp_path, tmp_path / "test.log"):
                pass
