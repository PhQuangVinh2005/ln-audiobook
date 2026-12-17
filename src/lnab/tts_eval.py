"""Isolated TTS phrasing experiment: director, variants, QC and blind packet.

Private test harness only. It never touches production S7/S8/S9 state, never
approves a chapter and never promotes audio. Book text and audio stay under work/.
"""
import json
import random
import re
from pathlib import Path

from lnab import phrasing
from lnab.audio.stitch import stitch
from lnab.services.tts_client import synthesize

DIRECTOR_PROMPT = """Bạn là đạo diễn lời nói tiếng Việt cho một đoạn văn đọc thành tiếng.
Chỉ được thêm hoặc sửa dấu câu (phẩy, chấm, chấm phẩy, ba chấm) và khoảng nghỉ để
ngắt nhịp đọc. TUYỆT ĐỐI không thêm, bớt hay đổi từ; không thêm thẻ cảm xúc, chú
thích, markdown hay phiên âm. Trả về duy nhất văn bản đã sửa, giữ nguyên nội dung.
Không ngắt giữa các âm tiết của một từ tiếng Việt. Không chèn dấu sát dấu câu
có sẵn. Không tạo mảnh câu dưới ba từ nếu mảnh đó chưa có trong bản gốc.

Văn bản:
"""


def director_edit(text, call, *, retries=1):
    """One bounded retry, then deterministic fallback; never accepts word changes."""
    attempts, error = [], ""
    for _ in range(retries + 1):
        try:
            output = call(DIRECTOR_PROMPT + text).strip()
            if output.startswith("```"):
                output = re.sub(r"^```[a-z]*\n|\n```$", "", output).strip()
            phrasing.validate_director(text, output)
            return output, {"accepted": True, "fallbacks": 0, "attempts": attempts,
                            "error": ""}
        except Exception as exc:  # model/transport/validation: fall back deterministically
            error = f"{type(exc).__name__}: {exc}"
            attempts.append(error)
    return text, {"accepted": False, "fallbacks": 1, "attempts": attempts, "error": error}


def director_stats(original, edited):
    sentences = max(1, len(re.findall(r"[.!?…]", original)))
    breaks = len(re.findall(r"[,;:…]", edited)) - len(re.findall(r"[,;:…]", original))
    return {"sentences": sentences, "added_breaks": max(0, breaks),
            "breaks_per_sentence": max(0, breaks)/sentences}


def build_variant(text, strategy, *, director=None, max_chars=220, pause_ms=220):
    """Return (chunks, director_receipts) for A/B/C strategies."""
    cleaned, notes = phrasing.cleanup(text)
    receipts = []
    if strategy == "A":
        return phrasing.chunk_hard(cleaned, max_chars), {"cleanup": notes, "director": []}
    if strategy in {"B", "B-small"}:
        groups = phrasing.chunk_strong(cleaned)
        if director:
            edited_groups = []
            for group in groups:
                edited, receipt = director(group)
                receipts.append(receipt)
                edited_groups.append(edited)
            groups = edited_groups
        return groups, {"cleanup": notes, "director": receipts}
    if strategy == "C":
        directed = cleaned
        if director:
            directed, receipt = director(cleaned)
            receipts.append(receipt)
        return phrasing.split_breaths(directed), {"cleanup": notes, "director": receipts,
                                                  "pause_ms": pause_ms}
    raise ValueError("Unknown variant strategy")


def synthesize_variant(chunks, out_dir, *, url, pause_ms, seed=42, temperature=.8,
                       voice=None, model_identity=None, min_cps=2, max_cps=35,
                       retries=2, cancel_check=lambda: None):
    from lnab.storage import data_hash, file_hash
    if not isinstance(model_identity, dict) or any(
        not model_identity.get(key) for key in ("revision", "codec_revision", "sdk_version")
    ):
        raise ValueError("Eval caching requires explicit model/codec revisions and sdk_version")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    audio, failures, calls, attempts = [], [], 0, []
    # Fixed-seed retries: never cross-contaminate the 42/43/44 experiment cells.
    # Legacy files without this input identity are deliberately unreachable.
    identity = data_hash({"version": 2, "chunks": chunks, "voice": voice,
                          "model": model_identity, "seed": seed, "temperature": temperature,
                          "pause_ms": pause_ms, "min_cps": min_cps, "max_cps": max_cps,
                          "retries": retries})
    out_dir = out_dir / identity
    out_dir.mkdir(parents=True, exist_ok=True)
    for index, chunk in enumerate(chunks, 1):
        cancel_check()
        if not chunk.strip():
            audio.append({"path": None, "pause_ms": pause_ms})
            continue
        path = out_dir/f"chunk-{index:03d}.wav"
        meta = out_dir/f"chunk-{index:03d}.json"
        if path.is_file() and meta.is_file():
            cached = json.loads(meta.read_text())
            if cached.get("identity") == identity and cached.get("wav_hash") == file_hash(path):
                audio.append({**cached, "path": str(path), "pause_ms": pause_ms})
                attempts.extend(cached.get("attempt_failures", []))
                continue
        data, stats, error = None, {}, ""
        chunk_attempts = []
        for attempt in range(retries + 1):
            try:
                calls += 1
                candidate, stats = synthesize(url, chunk, seed=seed,
                                              temperature=temperature, voice=voice)
                duration = stats["duration_seconds"]
                if duration <= 0:
                    raise ValueError("empty_audio")
                cps = len(chunk) / duration
                if not min_cps <= cps <= max_cps:
                    raise ValueError(f"duration_band: {cps:.2f} chars/s")
                if stats.get("clipped_samples"):
                    raise ValueError("clipping")
                data = candidate
                break
            except Exception as exc:
                error = str(exc)
                response = getattr(exc, "response", None)
                if response is not None:
                    try:
                        error += ": " + str(response.json().get("error", ""))
                    except (ValueError, AttributeError):
                        pass
                chunk_attempts.append({"chunk": index, "attempt": attempt + 1, "seed": seed,
                                       "reason": error})
        attempts.extend(chunk_attempts)
        if data is None:
            failures.append({"chunk": index, "error": error, "text_chars": len(chunk),
                             "attempts": retries + 1})
            continue
        path.write_bytes(data)
        stats = {**stats, "identity": identity, "chunk_index": index, "chars": len(chunk), "seed": seed,
                 "pause_ms": pause_ms, "attempt_failures": chunk_attempts,
                 "wav_hash": file_hash(path)}
        meta.write_text(json.dumps(stats, indent=2))
        audio.append({**stats, "path": str(path)})
    return {"audio": audio, "failures": failures, "calls": calls,
            "attempt_failures": attempts, "identity": identity}


def assemble(audio, target, *, cancel_check=lambda: None):
    class Paths:
        def path(self, value):
            return Path(value)
    result = stitch(Paths(), [item | {"pause_ms": item.get("pause_ms", 220)} for item in audio],
                    Path(target), cancel_check=cancel_check)
    return result


def qc(rows, failures, reference_chars, *, total_seconds, min_rtf=0, max_rtf=None):
    durations = [row["duration_seconds"] for row in rows if row.get("duration_seconds")]
    inference = [row["inference_seconds"] for row in rows if row.get("inference_seconds")]
    rtf = sum(inference)/sum(durations) if durations and inference else None
    clipping = sum(1 for row in rows if row.get("clipped_samples"))
    silent = sum(1 for row in rows if (row.get("rms_dbfs") or 0) < -50)
    return {"chunks": len(rows), "failures": failures, "clipping": clipping, "silent": silent,
            "speech_seconds": sum(durations), "total_seconds": total_seconds,
            "rtf_inference": rtf,
            "chars_per_second": reference_chars/sum(durations) if durations else None}


def cer(reference, hypothesis):
    """Character error rate on punctuation-free, lowercased text."""
    def normalize(text):
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text.casefold())).strip()
    a, b = normalize(reference), normalize(hypothesis)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j-1] + 1, previous[j-1] + (ca != cb)))
        previous = current
    return previous[-1]/max(1, len(a)), a, b


def blind_packet(variants, folder, sample_text):
    """Shuffle labels and copy audio to blind names; the key stays separate."""
    import shutil
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    labels = ["X", "Y", "Z", "W"][:len(variants)]
    order = list(variants)
    random.SystemRandom().shuffle(order)
    mapping = {}
    for label, variant in zip(labels, order):
        source = Path(variants[variant])
        target = folder/f"{label}{source.suffix or '.mp3'}"
        if source.resolve() != target.resolve():
            shutil.copy2(source, target)
        mapping[label] = str(source)
    key = {"mapping": mapping}
    (folder/"key.json").write_text(json.dumps(key, indent=2))
    lines = ["# TTS blind rating", "", "Variants X/Y/Z/W are randomized. Ratings blank.", "",
             "Rate: rhythm, intonation continuity, break placement, reading errors, English terms.", ""]
    for label in labels:
        lines += [f"## {label}", "", f"Audio: {folder.name}/{label}.mp3", "",
                  "Rhythm: ___  Intonation: ___  Breaks: ___  Errors: ___  English: ___  Preferred: ___", ""]
    (folder/"ratings.md").write_text("\n".join(lines) + "\n")
    (folder/"sample.md").write_text(sample_text)
    return key
