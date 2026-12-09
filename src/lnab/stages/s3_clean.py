"""Conservative deterministic reflow; raw extraction always remains in book.json."""
from collections import Counter
import re
from typing import TYPE_CHECKING

from lnab.models import BookManifest, CleanDocument, Paragraph, StageResult
from lnab.richtext import normalize, shift_styles, slice_styles
from lnab.stages.s1_ingest import READING

if TYPE_CHECKING:
    from lnab.runner import StageContext, WorkUnit

SCENE = re.compile(r"^(?:\*\s*){3,}$|^(?:[-—]\s*){3,}$|^(?:[◆◇]\s*)+$")
STAGE_VERSION = 2


def reflow(text: str) -> str:
    text = text.replace("\u00ad", "").replace("\u00a0", " ")
    text = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "", text)
    return re.sub(r"\s+", " ", text).strip()


def clean(manifest: BookManifest) -> CleanDocument:
    result = CleanDocument(flags=list(manifest.flags))
    edges = Counter()
    candidates = {}
    for page in manifest.pages:
        if manifest.source_type != "pdf" or page.role == "front_matter":
            continue
        margins = [block for block in page.blocks if block.bbox and len(reflow(block.text)) < 100
                   and (block.bbox[3] < 45 or page.height and block.bbox[1] > page.height - 45)]
        candidates[page.page_id] = margins
        edges.update(set(reflow(block.text) for block in margins))
    repeated = {text for text, count in edges.items() if count >= 3 and not READING.match(text)}
    previous_page = None
    for page in manifest.pages:
        page_paragraphs = []
        for block in page.blocks:
            text, styles = normalize(block.text, block.styles)
            toc_start = any(t.page_id == page.page_id and not t.fragment for t in manifest.toc)
            page_number = bool(re.fullmatch(r"\d+|[ivxlcdm]+", text, re.I))
            margin = block in candidates.get(page.page_id, [])
            if (manifest.source_type == "pdf" and page_number and margin
                    and block.kind != "heading" and not (
                    toc_start and block == page.blocks[0])) or (margin and text in repeated):
                result.removed.append(block)
                continue
            if not text:
                continue
            kind = "scene_break" if SCENE.fullmatch(text) else block.kind
            page_paragraphs.append(Paragraph(text=text, anchors=[block.anchor],
                                             kind=kind, styles=styles))
        # Merge only clear lower-case continuations across adjacent PDF pages.
        if (manifest.source_type == "pdf" and previous_page is not None
                and previous_page.number + 1 == page.number
                and previous_page.role == page.role and result.paragraphs and page_paragraphs
                and not any(t.page_id == page.page_id for t in manifest.toc)):
            last, first = result.paragraphs[-1], page_paragraphs[0]
            if (last.kind == first.kind == "paragraph"
                    and not re.search(r'[.!?…:;”"]$', last.text)
                    and first.text[:1].islower()):
                offset = len(last.text) - 1 if last.text.endswith("-") else len(last.text) + 1
                last.styles = slice_styles(last.styles, 0, min(offset, len(last.text))) + \
                    shift_styles(first.styles, offset)
                last.text = last.text[:-1] + first.text if last.text.endswith("-") \
                    else last.text + " " + first.text
                last.anchors.extend(first.anchors)
                page_paragraphs = page_paragraphs[1:]
        result.paragraphs.extend(page_paragraphs)
        previous_page = page
    return result


def run(ctx: "StageContext", unit: "WorkUnit") -> StageResult:
    manifest = BookManifest.model_validate_json(ctx.paths.path("book.json").read_text())
    document = clean(manifest)
    ctx.write_json("metadata/clean.json", document.model_dump())
    return ctx.result(counts={"paragraphs": len(document.paragraphs),
                              "removed": len(document.removed)}, warnings=document.flags)
