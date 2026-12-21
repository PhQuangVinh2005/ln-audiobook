"""Post-render ASR QC helpers and non-crashing best-effort wrapper."""
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys

from lnab import tracing
from lnab.audio.export import format_clock
from lnab.audition_text import vietnamese_orthography
from lnab.tts_metrics import masked_metrics

COMMON_ENGLISH = {
    "the", "and", "was", "were", "with", "from", "this", "that", "these", "those",
    "would", "could", "should", "said", "have", "has", "had", "there", "their", "they",
    "them", "into", "through", "before", "after", "because", "about", "without", "something",
    "someone", "where", "which", "while", "how", "what", "when", "why", "who",
}


def masked_terms(text, known_names=()):
    """Capitalized ASCII Romaji/English terms that should not inflate non-name CER."""
    known = {name.casefold() for name in known_names if name}
    result = {name: name for name in known if re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", text, re.I)}
    for token in re.findall(r"\b[A-Z][A-Za-z'-]{1,}\b", text):
        folded = token.casefold()
        if (folded in known or folded in COMMON_ENGLISH or
                (token.isupper() and len(token) >= 2) or
                not vietnamese_orthography(folded)):
            result[folded] = folded
    return result


def known_names_for_context(ctx):
    names = set()
    try:
        from lnab.speech_pron import for_context
        names.update(for_context(ctx).names)
    except Exception:
        pass
    try:
        work = ctx.paths.root.parents[1]
        series = work / ctx.series_id if getattr(ctx, "series_id", None) else None
        if series:
            import yaml
            for filename in ("pronunciation.auto.yaml", "pronunciation.override.yaml"):
                path = series / filename
                if path.is_file():
                    data = yaml.safe_load(path.read_text()) or {}
                    if isinstance(data, dict):
                        names.update(str(key) for key in data)
    except Exception:
        pass
    return names


def _asr_words(words):
    return [{"word": w.get("word", ""), "start": float(w.get("start", 0.0)),
             "end": float(w.get("end", 0.0))} for w in words
            if isinstance(w, dict) and str(w.get("word", "")).strip()]


def summarize_qc(qc_input, asr_result, *, known_names=()):
    """Compute masked non-name CER, duration outliers, truncation/silence flags."""
    chunk_results = []
    total_edits, total_reference_chars = 0, 0
    durations_per_char = []
    for chunk in qc_input["chunks"]:
        asr = (asr_result.get("chunks") or {}).get(chunk["id"], {})
        display = chunk.get("display_text", "")
        names = masked_terms(display, known_names)
        words = _asr_words(asr.get("words", []))
        metrics = masked_metrics(display, words, names)
        reference_chars = len(metrics["masked_reference"])
        total_edits += round(metrics["masked_cer"] * max(1, reference_chars))
        total_reference_chars += reference_chars
        ref_chars = len(metrics["masked_reference"].replace(" ", ""))
        hyp_chars = len(metrics["masked_hypothesis"].replace(" ", ""))
        char_ratio = hyp_chars / max(1, ref_chars)
        tts_chars = max(1, len(chunk.get("tts_text", display)))
        seconds = float(chunk.get("seconds") or (chunk.get("end_s", 0) - chunk.get("start_s", 0)))
        duration_per_char = seconds / tts_chars
        durations_per_char.append(duration_per_char)
        chunk_results.append({
            "chunk_id": chunk["id"], "segment_ids": chunk.get("segment_ids", []),
            "start_s": chunk["start_s"], "end_s": chunk["end_s"],
            "start_clock": format_clock(chunk["start_s"]),
            "end_clock": format_clock(chunk["end_s"]),
            "display_text": display, "asr_text": asr.get("text", ""),
            "masked_cer": metrics["masked_cer"], "char_ratio": char_ratio,
            "duration_seconds": seconds, "tts_chars": tts_chars,
            "duration_per_char": duration_per_char,
            "masked_reference": metrics["masked_reference"],
            "masked_hypothesis": metrics["masked_hypothesis"],
            "asr_words": metrics["asr_words"], "name_spans": metrics["name_spans"],
            "rms_dbfs": asr.get("rms_dbfs", chunk.get("rms_dbfs"))})
    median_dpc = statistics.median(durations_per_char) if durations_per_char else None
    flagged = []
    for row in chunk_results:
        flags = []
        if row["masked_cer"] >= 0.25:
            flags.append("masked_cer")
        if median_dpc and row["duration_per_char"] > 2.0 * median_dpc:
            flags.append("duration_high_outlier")
        elif median_dpc and row["duration_per_char"] < 0.5 * median_dpc:
            flags.append("duration_low_outlier")
        if row["masked_reference"] and row["char_ratio"] < 0.5:
            flags.append("truncated_or_silent")
        if row.get("rms_dbfs") is not None and row["rms_dbfs"] < -50:
            flags.append("silent")
        row["flags"] = flags
        if flags:
            flagged.append(row)
    severity = {"truncated_or_silent": 4, "silent": 3, "masked_cer": 2,
                "duration_high_outlier": 1, "duration_low_outlier": 1}
    flagged.sort(key=lambda r: (-max(severity.get(f, 0) for f in r["flags"]),
                                -r["masked_cer"], r["start_s"]))
    return {
        "status": "ok",
        "overall_masked_cer": total_edits / max(1, total_reference_chars),
        "masked_edit_count": total_edits, "masked_reference_chars": total_reference_chars,
        "chunks": len(chunk_results),
        "flagged_count": len(flagged),
        "flagged_chunks": flagged,
        "median_duration_per_char": median_dpc,
        "chunk_results": chunk_results,
        "metrics": qc_input.get("metrics", {}),
        "rtf": qc_input.get("rtf"),
        "inference_seconds": qc_input.get("inference_seconds"),
        "duration_s": qc_input.get("duration_s"),
        "chapter": qc_input.get("chapter"),
        "book_id": qc_input.get("book_id"),
        "output_m4b": qc_input.get("output_m4b"),
        "loudness": qc_input.get("loudness"),
        "note": "CER is weighted by masked reference characters across chunks; flags are listening cues.",
    }


def render_qc_markdown(payload):
    lines = ["# Chapter ASR QC", "",
             f"- Status: **{payload.get('status')}**",
             f"- Book/chapter: `{payload.get('book_id')}` / `{payload.get('chapter')}`",
             f"- Output M4B: `{payload.get('output_m4b')}`",
             f"- Overall masked non-name CER: **{payload.get('overall_masked_cer', 0):.4f}**",
             f"- Flagged chunks: **{payload.get('flagged_count', 0)} / {payload.get('chunks', 0)}**"]
    metrics = payload.get("metrics", {})
    lines += [f"- Duration: **{payload.get('duration_s', 0):.3f} s**",
              f"- Mean internal pause >=150 ms: **{metrics.get('mean_pause_ms')} ms**",
              f"- Pause share: **{metrics.get('pause_share_pct')} %**",
              f"- Syllable-rate proxy: **{metrics.get('syllable_rate_proxy')}**",
              f"- RTF (historical/inference): **{payload.get('rtf')}**",
              f"- Loudness: `{json.dumps(payload.get('loudness', {}), ensure_ascii=False)}`", "",
              "## Top flagged chunks (M4B timestamps)", "",
              "| Timestamp (HH:MM:SS.mmm) | Chunk | Flags | Masked CER |", "|---|---|---|---:|"]
    for row in payload.get("flagged_chunks", [])[:15]:
        lines.append(f"| {row['start_clock']}–{row['end_clock']} | `{row['chunk_id']}` | "
                     f"{', '.join(row['flags'])} | {row['masked_cer']:.3f} |")
    if not payload.get("flagged_chunks"):
        lines.append("| — | — | No flagged chunks | — |")
    lines += ["", "ASR text and exact references remain in the private QC JSON; "
              "masked non-name CER is not a narrator-quality verdict.", ""]
    return "\n".join(lines)


def _conda_env_python(env_name, root):
    sibling = Path(sys.executable).resolve().parents[2] / env_name / "bin/python"
    if sibling.is_file():
        return sibling
    try:
        data = json.loads(subprocess.check_output(["conda", "env", "list", "--json"],
                                                  text=True, timeout=30))
        candidates = [Path(p) / "bin/python" for p in data.get("envs", []) if Path(p).name == env_name]
        if len(candidates) == 1 and candidates[0].is_file():
            return candidates[0]
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    base = root / "envs" / env_name / "bin/python"
    if base.is_file():
        return base
    return None


def _asr_model_path(root):
    base = root / "work/t1/asr/models--Systran--faster-whisper-small/snapshots"
    candidates = sorted(p for p in base.glob("*") if (p / "model.bin").is_file()) if base.is_dir() else []
    if not candidates:
        raise FileNotFoundError("Cached faster-whisper small model is unavailable; no download attempted")
    return candidates[-1]


def _default_worker_runner(command, env, input_path, output_path):
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=1800)
    if result.returncode != 0:
        raise RuntimeError(f"ASR worker exited {result.returncode}")


def run_audio_qc(ctx, unit, qc_input, *, writer, worker_runner=None):
    """Run CPU ASR after F5 is released, returning QC payload and paths."""
    root = Path(ctx.root).resolve()
    asr_python = _conda_env_python("lnab-asr", root)
    if asr_python is None:
        raise FileNotFoundError("lnab-asr environment is unavailable")
    model = _asr_model_path(root)
    ffmpeg = Path(shutil.which("ffmpeg") or (Path(sys.executable).parent / "ffmpeg"))
    if not ffmpeg.is_file():
        raise FileNotFoundError("ffmpeg is unavailable for ASR QC")
    input_rel = f"reports/qc-input.{unit}.json"
    writer.write_json(input_rel, qc_input)
    output_path = ctx.paths.path(f"reports/qc-asr.{unit}.json")
    env = os.environ.copy()
    for key in list(env):
        if key.endswith(("_KEY", "_TOKEN")):
            env.pop(key)
    env.update(PYTHONPATH=str(root / "src"), PYTHONDONTWRITEBYTECODE="1",
                HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
               CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4")
    command = [str(asr_python), "-B", "-m", "lnab.audio.asr_worker",
               "--input", str(ctx.paths.path(input_rel)),
               "--output", str(output_path), "--model", str(model), "--ffmpeg", str(ffmpeg)]
    runner = worker_runner or _default_worker_runner
    with tracing.span("asr", chapter=qc_input.get("chapter"), unit=unit):
        runner(command, env, ctx.paths.path(input_rel), output_path)
    asr_result = json.loads(Path(output_path).read_text(encoding="utf-8"))
    if asr_result.get("status") != "ok" or set(asr_result.get("chunks", {})) != {
            chunk["id"] for chunk in qc_input["chunks"]}:
        raise ValueError("ASR returned incomplete chunks")
    payload = summarize_qc(qc_input, asr_result,
                           known_names=known_names_for_context(ctx))
    writer.write_json(f"reports/{unit}_qc.json", payload)
    writer.write(f"reports/{unit}_qc.md", render_qc_markdown(payload))
    return payload


def qc_best_effort(ctx, unit, qc_input, *, writer, worker_runner=None):
    """Observability/ASR errors must never crash or invalidate a completed render."""
    try:
        payload = run_audio_qc(ctx, unit, qc_input, writer=writer, worker_runner=worker_runner)
        return {"status": "ok", "chapter": qc_input.get("chapter"),
                "overall_masked_cer": payload.get("overall_masked_cer"),
                "flagged_count": payload.get("flagged_count"),
                "json": str(ctx.paths.path(f"reports/{unit}_qc.json")),
                "markdown": str(ctx.paths.path(f"reports/{unit}_qc.md"))}
    except Exception as exc:
        failure = {"status": "unavailable", "chapter": qc_input.get("chapter"),
                   "error_class": type(exc).__name__,
                   "note": "ASR QC unavailable; completed audio export remains valid."}
        try:
            writer.write_json(f"reports/{unit}_qc.json", failure)
            writer.write(f"reports/{unit}_qc.md",
                         f"# Chapter ASR QC\n\n- Status: **unavailable**\n"
                         f"- Error class: `{type(exc).__name__}`\n"
                         "- Completed audio export remains valid.\n")
        except Exception:
            pass
        return {**failure, "json": str(ctx.paths.path(f"reports/{unit}_qc.json")),
                "markdown": str(ctx.paths.path(f"reports/{unit}_qc.md"))}
