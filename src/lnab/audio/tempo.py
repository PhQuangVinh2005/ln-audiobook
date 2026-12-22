"""Pitch-preserving reading speed, applied to cached speech at assembly time.

No synthesis: changing the speed of a book or of one sentence only re-assembles audio.
"""
import hashlib
import json
from pathlib import Path
import subprocess

from lnab.storage import atomic_write, json_text

MINIMUM, MAXIMUM = 0.7, 1.4
LIMITS = 0.55, 1.8  # Combined book speed x sentence speed; atempo itself starts at 0.5.


def text_key(row):
    text = row.get("tts_text") or row.get("text") or ""
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _path(paths, number):
    return paths.path(f"speech/tempo.ch{number:03d}.json")


def read_overrides(paths, number):
    path = _path(paths, number)
    return json.loads(path.read_text()) if path.is_file() else {}


def effective_overrides(paths, number, rows):
    """Sentence speeds that still belong to the current text; edited sentences fall back to the book speed."""
    saved = read_overrides(paths, number)
    return {r["id"]: saved[r["id"]]["tempo"] for r in rows
            if r.get("id") in saved and saved[r["id"]]["text"] == text_key(r)}


def set_override(paths, number, rows, chunk_id, tempo):
    """tempo=None or 1 returns the sentence to the book speed."""
    row = next((r for r in rows if r.get("id") == chunk_id), None)
    if row is None:
        raise ValueError(f"Unknown speech chunk: {chunk_id}")
    if tempo is not None and not MINIMUM <= float(tempo) <= MAXIMUM:
        raise ValueError(f"Speed must be between {MINIMUM} and {MAXIMUM}")
    saved = read_overrides(paths, number)
    if tempo is None or abs(float(tempo) - 1) < .005:
        saved.pop(chunk_id, None)
    else:
        saved[chunk_id] = {"tempo": round(float(tempo), 3), "text": text_key(row)}
    atomic_write(_path(paths, number), json_text(saved))
    return saved


def combined(book, sentence=1.0):
    return min(LIMITS[1], max(LIMITS[0], book * sentence))


def stretch(ffmpeg, source, target, tempo):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(ffmpeg), "-v", "error", "-nostdin", "-y", "-i", str(source),
                    "-af", f"atempo={tempo:.4f}", "-c:a", "pcm_f32le", str(target)],
                   check=True, capture_output=True)
    return target


def apply(rows, *, ffmpeg, scratch, book=1.0, overrides=None, cancel_check=lambda: None):
    """Point rows at stretched copies in scratch; cached speech files are never modified."""
    overrides = overrides or {}
    for index, row in enumerate(rows):
        tempo = combined(book, overrides.get(row.get("id"), 1.0))
        if abs(tempo - 1) < .005:
            continue
        cancel_check()
        row["path"] = str(stretch(ffmpeg, row["path"], Path(scratch) / "tempo" / f"{index:05d}.wav", tempo))
        row["tempo"] = tempo
    return rows
