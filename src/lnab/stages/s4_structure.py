"""TOC-first chapters, stable segment identities and clean English Markdown."""
from collections import defaultdict
import re
from typing import TYPE_CHECKING

from lnab.config import TextPipeline
from lnab.models import (BookManifest, ChapterRecord, CleanDocument, Segment,
                          StageResult, StructureResult)
from lnab.richtext import render, slice_styles
from lnab.stages.s1_ingest import READING, is_front
from lnab.stages.s3_clean import reflow
from lnab.storage import ArtifactConflict

if TYPE_CHECKING:
    from lnab.runner import StageContext, WorkUnit

STAGE_VERSION = 2


def split_text(text: str, limit: int) -> list[str]:
    parts = []
    while len(text) > limit:
        matches = list(re.finditer(r'[.!?…]["”’]?\s+', text[:limit + 1]))
        end = matches[-1].end() if matches else text.rfind(" ", 0, limit + 1)
        if end <= 0:
            end = limit
        parts.append(text[:end].strip())
        text = text[end:].lstrip()
    if text:
        parts.append(text)
    return parts


def structure(document: CleanDocument, manifest: BookManifest, options: TextPipeline,
              previous: StructureResult | None = None) -> StructureResult:
    result = StructureResult(flags=list(document.flags))
    pattern = re.compile(options.heading_pattern)
    pages = {page.page_id: page for page in manifest.pages}
    boundaries = {}
    reading_levels = [t.level for t in manifest.toc if READING.match(t.title)]
    other_levels = [t.level for t in manifest.toc if not is_front(t.title)]
    primary_level = min(reading_levels or other_levels or [1])
    for entry in manifest.toc:
        if not is_front(entry.title) and entry.level != primary_level:
            continue
        positions = [i for i, p in enumerate(document.paragraphs)
                     if any(a.page_id == entry.page_id and (
                         not entry.fragment or a.fragment == entry.fragment) for a in p.anchors)]
        if not positions:
            if not is_front(entry.title):
                result.flags.append(f"toc_destination_without_text:{entry.title}:{entry.page_id}")
            continue
        position = positions[0]
        if position not in boundaries or entry.level < boundaries[position].level:
            boundaries[position] = entry
    has_reading_boundary = any(not is_front(t.title) for t in boundaries.values())
    has_heading = any(pattern.fullmatch(p.text) for p in document.paragraphs)
    if not has_reading_boundary and has_heading:
        result.flags.append("heading_based_boundaries_review_required")
    current = None
    in_front = has_reading_boundary or has_heading
    raw_chapters = []
    for index, paragraph in enumerate(document.paragraphs):
        entry = boundaries.get(index)
        page = pages[paragraph.anchors[0].page_id]
        title = None
        skip_heading = False
        if entry:
            if is_front(entry.title):
                in_front, current = True, None
            else:
                title = entry.title
                in_front = False
                skip_heading = (
                    reflow(paragraph.text).casefold() == reflow(title).casefold()
                    or paragraph.text.isdigit() and bool(re.match(r"(?i)^chapter\b", title)))
        elif pattern.fullmatch(paragraph.text) and page.role != "front_matter":
            if current is not None and not current[1] and (
                    current[0].casefold() == paragraph.text.casefold()):
                skip_heading = True
            else:
                title, in_front, skip_heading = paragraph.text, False, True
        if title:
            current = (title, [])
            raw_chapters.append(current)
        if in_front or page.role == "front_matter":
            result.front_matter.append(paragraph)
            continue
        if current is None:
            current = ("Chapter 1", [])
            raw_chapters.append(current)
            result.flags.append("chapter_boundaries_not_found_manual_review")
        if not skip_heading:
            current[1].append(paragraph)
    old_chapters = previous.chapters if previous else []
    if old_chapters and [c.title_en for c in old_chapters] != [title for title, _ in raw_chapters]:
        raise ArtifactConflict("Chapter boundaries changed. Use a new --book ID; "
                               "revision-aware chapter migration is deferred to A2.")
    for number, (title, paragraphs) in enumerate(raw_chapters, 1):
        old = next((c for c in old_chapters if c.chapter == number and c.title_en == title), None)
        available = defaultdict(list)
        max_id = 0
        if old:
            for segment in old.segments:
                available[segment.text_en].append(segment)
                max_id = max(max_id, int(segment.id.rsplit("-s", 1)[-1]))
        segments = []
        used = set()
        for paragraph in paragraphs:
            if paragraph.kind == "illustration":
                continue
            cursor = 0
            for text in split_text(paragraph.text, options.max_segment_chars):
                start = paragraph.text.index(text, cursor)
                cursor = start + len(text)
                matches = [s for s in available[text] if s.id not in used]
                prior = next((s for s in matches if s.anchors == paragraph.anchors),
                             matches[0] if matches else None)
                if prior:
                    segment_id = prior.id
                else:
                    max_id += 1
                    segment_id = f"c{number:03d}-s{max_id:04d}"
                used.add(segment_id)
                parents = []
                if prior:
                    parents = prior.parent_ids
                elif old:
                    parents = [s.id for s in old.segments if (
                        text in s.text_en or s.text_en in text) and any(
                            a == b for a in s.anchors for b in paragraph.anchors)]
                kind = "narration"
                if paragraph.kind in ("heading", "scene_break"):
                    kind = paragraph.kind
                elif text.startswith(('"', "“", "‘", "'")):
                    kind = "dialogue"
                segments.append(Segment(id=segment_id, text_en=text, kind=kind,
                                        anchors=paragraph.anchors, parent_ids=parents,
                                        styles=slice_styles(paragraph.styles, start, cursor)))
        flags = [] if segments else ["no_reading_text"]
        result.chapters.append(ChapterRecord(schema_version=2, chapter=number, title_en=title,
                                             segments=segments, flags=flags))
    if not result.chapters:
        result.flags.append("no_chapters_found")
    return result


def english_markdown(chapter: ChapterRecord) -> str:
    title = chapter.title_en.replace("\n", " ")
    chunks = [f"# {title}"]
    for segment in chapter.segments:
        text = render(segment.text_en, segment.styles)
        if segment.kind == "heading":
            text = "## " + text
        chunks.append(f"<!-- {segment.id} -->\n\n{text}")
    return "\n\n".join(chunks) + "\n"


def run(ctx: "StageContext", unit: "WorkUnit") -> StageResult:
    manifest = BookManifest.model_validate_json(ctx.paths.path("book.json").read_text())
    document = CleanDocument.model_validate_json(ctx.paths.path("metadata/clean.json").read_text())
    old_path = ctx.paths.path("metadata/structure.json")
    previous = StructureResult.model_validate_json(old_path.read_text()) if old_path.is_file() else None
    result = structure(document, manifest, ctx.settings.text, previous)
    ctx.write_json("metadata/front_matter.json", {
        "paragraphs": [p.model_dump() for p in result.front_matter],
        "pages": [p.model_dump() for p in manifest.pages if p.role == "front_matter"],
    })
    ctx.write_json("metadata/structure.json", result.model_dump())
    for chapter in result.chapters:
        ctx.write_json(f"segments/ch{chapter.chapter:03d}.json", chapter.model_dump())
        ctx.write(f"text/ch{chapter.chapter:03d}.en.md", english_markdown(chapter))
    return ctx.result(counts={"chapters": len(result.chapters),
                              "segments": sum(len(c.segments) for c in result.chapters),
                              "front_matter_paragraphs": len(result.front_matter)},
                      warnings=result.flags)
