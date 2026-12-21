"""Repeatable M0-only hardware, OCR, translation and cloned-voice smoke tests."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import unicodedata

import httpx
import pymupdf

from lnab.config import Settings, resolve
from lnab.probe import hardware_probe
from lnab.services.llm_client import LLMClient
from lnab.services.manager import MemorySampler, Service, gpu_lock
from lnab.services.tts_client import synthesize

TTS_SENTENCE = "Buổi sáng hôm ấy, ánh nắng nhẹ nhàng chiếu qua khung cửa sổ, báo hiệu một ngày mới bắt đầu."
BLOCK_TYPES = {"paragraph", "heading", "page_number", "running_header", "illustration", "footnote"}


def normalized(text: str) -> str:
    """Whitespace-normalized proxy CER; printed hyphenation is NOT corrected."""
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", text))


def character_error_rate(reference: str, hypothesis: str) -> float:
    a, b = normalized(reference), normalized(hypothesis)
    if not a:
        raise ValueError("CER requires reference text")
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[-1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1] / len(a)


def validate_ocr(data: dict) -> str:
    blocks = data.get("blocks")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("OCR must contain nonempty blocks")
    texts = []
    for b in blocks:
        if not isinstance(b, dict) or b.get("type") not in BLOCK_TYPES or not isinstance(b.get("text"), str):
            raise ValueError("Malformed OCR block")
        texts.append(b["text"])
    text = "\n\n".join(texts)
    if len(text.strip()) < 50:
        raise ValueError("Suspiciously short OCR output")
    return text


def validate_translation(data: dict, source: str) -> str:
    if set(data) != {"smoke-001"} or not isinstance(data["smoke-001"], str):
        raise ValueError("Missing/extra segment ids, or non-string translation")
    text = data["smoke-001"].strip()
    if not text or not 0.3 <= len(text) / len(source) <= 4:
        raise ValueError("Empty or implausible translation length")
    if "<think>" in text or "</think>" in text:
        raise ValueError("Reasoning leaked into translation")
    if sum(ord(c) > 127 and c.isalpha() for c in text) < 3:
        raise ValueError("Translation lacks expected Vietnamese diacritics")
    return text


def env_python(name: str) -> Path:
    data = json.loads(subprocess.check_output(["conda", "env", "list", "--json"], text=True))
    matches = [Path(p) / "bin/python" for p in data["envs"] if Path(p).name == name]
    if len(matches) != 1 or not matches[0].is_file():
        raise RuntimeError(f"Expected one conda environment named {name}; run environment/setup.sh")
    return matches[0]


def prepare_sample(pdf: Path, page_number: int, dpi: int, out: Path) -> dict:
    with pymupdf.open(pdf) as doc:
        if not 1 <= page_number <= len(doc):
            raise ValueError(f"Page {page_number} outside 1..{len(doc)}")
        page = doc[page_number - 1]
        image = out / "page.png"
        page.get_pixmap(dpi=dpi, alpha=False).save(image)
        reference = page.get_text(sort=True)
        paragraphs = [b[4].strip() for b in page.get_text("blocks", sort=True)
                      if b[6] == 0 and len(b[4].strip()) > 120]
        if not paragraphs or len(reference.strip()) < 100:
            raise ValueError("M0 requires a text-rich page with text-layer reference for its proxy CER")
        source = paragraphs[0]
        source = re.sub(r"(?<=\w)-\n(?=\w)", "", source)
        source = re.sub(r"\s+", " ", source)
        (out / "reference.en.txt").write_text(reference)
        (out / "paragraph.en.txt").write_text(source)
        return {"image": image, "reference": reference, "source": source,
                "page_count": len(doc), "physical_page": page_number, "dpi": dpi,
                "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest()}


def compact_result(result: dict) -> dict:
    return {k: v for k, v in result.items() if k != "output"}


def summary_numbers(runs: list[dict], key: str) -> float | None:
    values = [r[key] for r in runs if r.get(key) is not None]
    return statistics.median(values) if values else None


def run_doctor(settings: Settings, root: Path, *, probe_only: bool = False) -> dict:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = resolve(root, settings.paths.work) / "m0" / stamp
    out.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "run_id": stamp, "artifacts": str(out),
              "hardware": hardware_probe(root), "tests": {}}
    report_path = out / "report.json"

    def save():
        report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

    save()
    if probe_only:
        report["status"] = "probe_only"
        save()
        return report
    try:
        if not settings.tts.vieneu_enabled:
            raise ValueError("VieNeu is retired/disabled; historical GPU doctor TTS test is unavailable")
        if not settings.doctor.consent:
            raise ValueError("TTS smoke test requires --voice-consent (owned/consented voice only)")
        if not settings.doctor.pdf:
            raise ValueError("Supply --pdf for the private sample book")
        sample = prepare_sample(resolve(root, settings.doctor.pdf), settings.doctor.page,
                                settings.doctor.dpi, out)
        report["sample"] = {k: v for k, v in sample.items() if k not in ("image", "reference", "source")}
        llm_python = env_python("lnab-llm")
        tts_python = env_python(settings.tts.python_env)
        executable = resolve(root, settings.llm.executable)
        for p in (executable, resolve(root, settings.llm.model), resolve(root, settings.llm.projector)):
            if not p.is_file():
                raise FileNotFoundError(p)
        prompt_dir = root / "config/prompts"
        llm_args = [
            str(executable), "--model", str(resolve(root, settings.llm.model)),
            "--mmproj", str(resolve(root, settings.llm.projector)),
            "--alias", settings.llm.model_id, "--host", "127.0.0.1",
            "--port", str(settings.llm.port), "--ctx-size", str(settings.llm.context),
            "--n-gpu-layers", "99", "--parallel", "1",
            "--jinja", "--chat-template-kwargs", '{"enable_thinking":false}',
            "--reasoning", "off", "--perf", "--no-webui",
        ]
        # Set env paths, but use the released native binary (not a Python binding).
        llm_env = {"PATH": f"{llm_python.parent}:{os.environ['PATH']}",
                   "CONDA_PREFIX": str(llm_python.parent.parent),
                   "CONDA_DEFAULT_ENV": "lnab-llm",
                   "LD_LIBRARY_PATH": f"{executable.parent}:{resolve(root, settings.llm.cuda_libraries)}",
                   "CUDA_VISIBLE_DEVICES": "0"}
        from lnab.services.admission import assert_external_stopped
        assert_external_stopped(root, registry_path=settings.models_registry)
        with gpu_lock(resolve(root, settings.paths.work)):
            print("Starting Qwen3.5 text/vision service...", flush=True)
            llm_service = Service(llm_args, settings.llm.port, root, out / "llm.log", llm_env)
            try:
                with MemorySampler() as service_memory:
                    with llm_service as service:
                        report["llm_load_seconds"] = service.load_seconds
                        client = LLMClient(service.url, settings.llm.model_id)
                        try:
                            for kind in ("ocr", "translation"):
                                runs = []
                                try:
                                    # One first/cold request plus repeats warm requests.
                                    for i in range(settings.doctor.repeats + 1):
                                        with MemorySampler() as memory:
                                            if kind == "ocr":
                                                result = client.chat(
                                                    (prompt_dir / "ocr.md").read_text(),
                                                    "Transcribe this entire page.", image=sample["image"],
                                                    temperature=0)
                                                text = validate_ocr(result["output"])
                                                cer = character_error_rate(sample["reference"], text)
                                                if cer > 0.15:
                                                    raise ValueError(f"OCR text-layer proxy CER too high: {cer:.1%}")
                                                result["proxy_cer"] = cer
                                            else:
                                                result = client.chat(
                                                    (prompt_dir / "translate.md").read_text(),
                                                    json.dumps({"segments": {"smoke-001": sample["source"]},
                                                                "previous_summary": "", "context_segments": [],
                                                                "glossary": []}),
                                                    temperature=settings.llm.temperature)
                                                text = validate_translation(result["output"], sample["source"])
                                            (out / f"{kind}-{i}.json").write_text(
                                                json.dumps(result["output"], ensure_ascii=False, indent=2))
                                        runs.append({**compact_result(result),
                                                     "memory": memory.report(service.process.pid)})
                                        print(f"  {kind} {'first' if i == 0 else f'warm {i}'}: "
                                              f"{result['seconds']:.2f}s", flush=True)
                                    report["tests"][kind] = {
                                        "status": "pass", "first": runs[0], "warm": runs[1:],
                                        "median_warm_seconds": summary_numbers(runs[1:], "seconds"),
                                        "median_decode_tokens_per_second": summary_numbers(runs[1:], "decode_tokens_per_second"),
                                        "median_output_tokens_per_wall_second": summary_numbers(runs[1:], "output_tokens_per_wall_second"),
                                        "quality_note": "Smoke gate only; human reading review still required."
                                    }
                                except Exception as e:
                                    report["tests"][kind] = {"status": "fail", "error": str(e), "runs": runs}
                                save()
                        finally:
                            client.close()
                report["llm_service_memory"] = service_memory.report(llm_service.process.pid)
                report["llm_gpu_after_stop"] = llm_service.after
            except Exception as e:
                for kind in ("ocr", "translation"):
                    report["tests"].setdefault(kind, {"status": "fail", "error": str(e)})
                save()
            if llm_service.process is not None and llm_service.process.poll() is None:
                raise RuntimeError("Qwen process is still alive; refusing to start TTS")
            if llm_service.before and llm_service.after:
                before = llm_service.before["gpus"][0]["used_mib"]
                after = llm_service.after["gpus"][0]["used_mib"]
                if after > before + 256:
                    raise RuntimeError("GPU not released after Qwen; refusing to start TTS")
            print("Qwen stopped. Starting VieNeu-TTS alone...", flush=True)
            assert_external_stopped(root, registry_path=settings.models_registry)
            tts_args = [str(tts_python), "-m", "lnab.services.tts_server",
                        "--model", str(resolve(root, settings.tts.model)),
                        "--codec", str(resolve(root, settings.tts.codec)),
                        "--port", str(settings.tts.port), "--voice-consent",
                        "--sdk-version", settings.tts.sdk_version]
            tts_env = {"PYTHONPATH": str(root / "src"), "HF_HUB_OFFLINE": "1",
                       "PATH": f"{tts_python.parent}:{os.environ['PATH']}",
                       "CONDA_PREFIX": str(tts_python.parent.parent),
                       "CONDA_DEFAULT_ENV": settings.tts.python_env,
                       "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                       "CUDA_VISIBLE_DEVICES": "0", "TMPDIR": str(out)}
            tts_service = Service(tts_args, settings.tts.port, root, out / "tts.log", tts_env)
            try:
                with MemorySampler() as service_memory:
                    with tts_service as service:
                        report["tts_load_seconds"] = service.load_seconds
                        with httpx.Client(trust_env=False) as client:
                            health = client.get(service.url + "/health").json()
                            catalog = client.get(service.url + "/v1/voices").json()
                        if health.get("backend") != "pytorch" or health.get("device") != "cuda":
                            raise ValueError(f"TTS not using CUDA: {health}")
                        report["tts_health"] = health
                        names = [entry["name"] for entry in catalog.get("voices", [])]
                        voice = settings.tts.voice or catalog.get("default") or (names[0] if names else None)
                        if not voice:
                            raise ValueError("No preset TTS voice available")
                        report["tts_voice"] = voice
                        runs = []
                        for i in range(settings.doctor.repeats + 1):
                            with MemorySampler() as memory:
                                wav, stats = synthesize(service.url, TTS_SENTENCE, voice=voice)
                            (out / f"tts-{i}.wav").write_bytes(wav)
                            runs.append({**stats, "memory": memory.report(service.process.pid)})
                            print(f"  TTS {'first' if i == 0 else f'warm {i}'}: "
                                  f"{stats['inference_seconds']:.3f}s, RTF={stats['rtf_inference']:.3f}",
                                  flush=True)
                        report["tests"]["tts"] = {
                            "status": "pass", "first": runs[0], "warm": runs[1:],
                            "median_rtf_inference": summary_numbers(runs[1:], "rtf_inference"),
                            "median_rtf_http": summary_numbers(runs[1:], "rtf_http"),
                            "quality_note": "Non-silent, unclipped WAV; preset voice smoke test, no clone."
                        }
                report["tts_service_memory"] = service_memory.report(tts_service.process.pid)
                report["tts_gpu_after_stop"] = tts_service.after
            except Exception as e:
                report["tests"]["tts"] = {"status": "fail", "error": str(e)}
            save()
        report["status"] = "pass" if (len(report["tests"]) == 3 and
                                      all(t["status"] == "pass" for t in report["tests"].values())) else "fail"
    except Exception as e:
        report["status"] = "fail"
        report["error"] = str(e)
    finally:
        save()
    return report
