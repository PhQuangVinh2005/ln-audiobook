"""Versioned, transparent contracts shared by stages, CLI and future UI."""
from typing import Literal

from pydantic import Field

from lnab.config import StrictModel


class SourceAnchor(StrictModel):
    page_id: str
    block: int = 0
    href: str | None = None
    fragment: str | None = None


class TextBlock(StrictModel):
    text: str
    anchor: SourceAnchor
    kind: Literal["paragraph", "heading", "scene_break", "illustration"] = "paragraph"
    bbox: tuple[float, float, float, float] | None = None


class PageRecord(StrictModel):
    page_id: str
    number: int
    route: Literal["text", "ocr", "illustration", "empty"]
    blocks: list[TextBlock] = Field(default_factory=list)
    role: str | None = None
    width: float | None = None
    height: float | None = None
    flags: list[str] = Field(default_factory=list)


class TocEntry(StrictModel):
    title: str
    page_id: str
    level: int = 1
    fragment: str | None = None


class BookManifest(StrictModel):
    schema_version: int = 1
    book_id: str
    title: str
    source_type: Literal["pdf", "epub"]
    source_path: str
    source_hash: str
    series_id: str | None = None
    volume: int | None = None
    metadata: dict[str, str] = Field(default_factory=dict)
    pages: list[PageRecord] = Field(default_factory=list)
    toc: list[TocEntry] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


class Paragraph(StrictModel):
    text: str
    anchors: list[SourceAnchor]
    kind: Literal["paragraph", "heading", "scene_break", "illustration"] = "paragraph"


class CleanDocument(StrictModel):
    schema_version: int = 1
    paragraphs: list[Paragraph] = Field(default_factory=list)
    removed: list[TextBlock] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


class Segment(StrictModel):
    id: str
    kind: Literal["narration", "dialogue", "thought", "heading", "scene_break"] = "narration"
    speaker: str = "narrator"
    text_en: str
    text_vi: str = ""
    tts_text: str = ""
    flags: list[str] = Field(default_factory=list)
    anchors: list[SourceAnchor] = Field(default_factory=list)
    parent_ids: list[str] = Field(default_factory=list)


class ChapterRecord(StrictModel):
    schema_version: int = 1
    chapter: int
    title_en: str
    segments: list[Segment]
    flags: list[str] = Field(default_factory=list)


class StructureResult(StrictModel):
    schema_version: int = 1
    chapters: list[ChapterRecord] = Field(default_factory=list)
    front_matter: list[Paragraph] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


class StageResult(StrictModel):
    outputs: dict[str, str]
    counts: dict[str, int] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    seconds: float = 0
    cached: bool = False
