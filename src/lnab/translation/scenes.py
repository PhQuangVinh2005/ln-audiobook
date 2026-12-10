"""P1: stable scene sidecars and a whole-volume auxiliary rich-source index."""
import re

from lnab.models import ChapterRecord
from lnab.stages.s1_ingest import ingest
from lnab.stages.s3_clean import clean
from lnab.stages.s4_structure import structure
from lnab.storage import data_hash

STAGE_VERSION = 2
SOURCE_VERSION = 1
TIME_JUMP = re.compile(
    r"(?i)^(?:the (?:next|following) (?:day|morning|afternoon|evening|night)|"
    r"(?:later|meanwhile|that (?:evening|night)),|"
    r"(?:a few|several|two|three) (?:hours|days) later\b)")


def source_inputs(ctx):
    records = []
    for path in sorted(ctx.paths.path("segments").glob("ch*.json")):
        chapter = ChapterRecord.model_validate_json(path.read_text())
        records.append({"chapter": chapter.chapter, "title": chapter.title_en,
                        "segments": [{"id": s.id, "text": s.text_en, "kind": s.kind,
                                      "anchors": [a.model_dump() for a in s.anchors],
                                      "styles": [s.model_dump() for s in s.styles]}
                                     for s in chapter.segments]})
    return records


def rich_index(ctx, inputs):
    """Overlay unmigrated emphasis without rewriting any canonical chapter."""
    manifest = ingest(ctx.source, ctx.paths.root.name, ctx.source_hash, ctx.settings.text)
    extracted = structure(clean(manifest), manifest, ctx.settings.text)
    fresh = {c.chapter: c for c in extracted.chapters}
    rows, warnings = [], []
    for chapter in inputs:
        other = fresh.get(chapter["chapter"])
        candidates = other.segments if other else []
        aligned = len(candidates) == len(chapter["segments"])
        for ordinal, raw in enumerate(chapter["segments"]):
            styles = raw["styles"]
            if not styles and aligned:
                match = candidates[ordinal]
                if match.text_en == raw["text"] and [a.model_dump() for a in match.anchors] == raw["anchors"]:
                    styles = [s.model_dump() for s in match.styles]
                else:
                    warnings.append(f"auxiliary_emphasis_unaligned:{raw['id']}")
            rows.append({**raw, "styles": styles, "chapter": chapter["chapter"], "ordinal": ordinal})
    return {"segments": rows, "warnings": warnings, "source_hash": ctx.source_hash,
            "unavailable_pages": [p.page_id for p in manifest.pages if p.route == "ocr"],
            "note": "Auxiliary English only; no migration, OCR, translation or semantic style labels"}


def split_scenes(rows):
    """Explicit breaks first. Evidence-backed lexical time cues are only hypotheses."""
    scenes, current = [], None
    for row in rows:
        explicit = row["kind"] == "scene_break"
        inferred = bool(TIME_JUMP.match(row["text"]))
        boundary = current is None or current["chapter"] != row["chapter"] or explicit or inferred
        if boundary:
            number = row["chapter"]
            reason = "chapter_start" if current is None or current["chapter"] != number else (
                "explicit_scene_break" if explicit else "inferred_time_cue")
            current = {"id": f"scene-{row['id']}", "chapter": number, "segments": [],
                       "pov": {"character_id": "unknown", "narration": "unknown", "source": "P1_pending_E1"},
                       "boundary": {"reason": reason, "evidence": [row["id"]],
                                    "confidence": "high" if reason != "inferred_time_cue" else "medium"}}
            scenes.append(current)
        current["segments"].append(row["id"])
    assert sum(len(s["segments"]) for s in scenes) == len(rows)
    return scenes


def source_fingerprint(inputs):
    return {str(c["chapter"]): data_hash(c) for c in inputs}
