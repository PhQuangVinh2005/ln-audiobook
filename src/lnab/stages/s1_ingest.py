"""Extract text-layer PDF or EPUB spine/TOC without OCR or network access."""
from pathlib import Path, PurePosixPath
import posixpath
import re
from typing import TYPE_CHECKING
from urllib.parse import unquote, urlsplit
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import pymupdf

from lnab.config import TextPipeline
from lnab.models import (BookManifest, PageRecord, SourceAnchor, StageResult,
                         StyleRange, TextBlock, TocEntry)
from lnab.richtext import normalize, shift_styles, slice_styles

if TYPE_CHECKING:
    from lnab.runner import StageContext, WorkUnit

FRONT = re.compile(
    r"(?i)^(?:cover|colou?r illustrations?|illustrations?|title(?: page)?|"
    r"copyright(?: page)?|contents|table of contents|dedication|"
    r"also by\b.*|publisher\b.*|newsletter\b.*|about the author)\s*$")
READING = re.compile(r"(?i)^(?:chapter\b|prologue\b|epilogue\b|afterword\b|commentary\b|interlude\b)")
STAGE_VERSION = 2


def is_front(title: str) -> bool:
    return bool(FRONT.fullmatch(title.strip()))


def ingest(source: Path, book_id: str, source_hash: str,
           options: TextPipeline) -> BookManifest:
    if source.suffix.lower() == ".pdf":
        return _pdf(source, book_id, source_hash, options)
    if source.suffix.lower() == ".epub":
        return _epub(source, book_id, source_hash)
    raise ValueError("Only .pdf and .epub sources are supported")


def _pdf(source: Path, book_id: str, digest: str, options: TextPipeline) -> BookManifest:
    with pymupdf.open(source) as doc:
        if doc.needs_pass:
            raise ValueError("Encrypted PDF needs an unlocked copy; original was not modified")
        toc = [TocEntry(title=title.strip(), page_id=f"p{page:04d}", level=level)
               for level, title, page in doc.get_toc() if 1 <= page <= len(doc)]
        pages = []
        current_role = None
        for index, page in enumerate(doc):
            page_id = f"p{index + 1:04d}"
            entries = [entry for entry in toc if entry.page_id == page_id]
            if entries:
                current_role = "front_matter" if is_front(entries[-1].title) else "body"
            blocks = []
            # Disable embedded image bytes; immutable PDF remains the image source.
            data = page.get_text("dict", sort=True,
                                 flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES)
            for block in data["blocks"]:
                if block["type"] != 0:
                    continue
                anchor = SourceAnchor(page_id=page_id, block=block["number"])
                raw, styles = "", []
                for line in block["lines"]:
                    for span in line["spans"]:
                        start = len(raw)
                        raw += span["text"]
                        font, flags = span["font"], span["flags"]
                        kinds = []
                        if flags & pymupdf.TEXT_FONT_ITALIC or re.search(
                                r"italic|oblique", font, re.I):
                            kinds.append("italic")
                        if flags & pymupdf.TEXT_FONT_BOLD or re.search(
                                r"bold|black|demi", font, re.I):
                            kinds.append("bold")
                        if span["text"]:
                            styles.extend(StyleRange(
                                start=start, end=len(raw), style=kind, anchor=anchor,
                                evidence="pdf_font_flags_and_name", font=font, font_flags=flags)
                                for kind in kinds)
                    raw += "\n"
                text = raw.strip()
                if text:
                    start = len(raw) - len(raw.lstrip())
                    blocks.append(TextBlock(text=text, anchor=anchor, bbox=tuple(block["bbox"]),
                                            styles=slice_styles(styles, start, start + len(text))))
            text = "\n".join(block.text for block in blocks)
            has_image = bool(page.get_images())
            alpha = sum(char.isalpha() for char in text)
            if alpha >= options.min_text_chars or (alpha > 0 and not has_image):
                route = "text"
            elif has_image and current_role == "front_matter":
                route = "illustration"
            elif has_image:
                # Image content is unknown until OCR; never silently discard it.
                route = "ocr"
            else:
                route = "empty"
            pages.append(PageRecord(page_id=page_id, number=index + 1, route=route,
                                    role=current_role, blocks=blocks,
                                    width=page.rect.width, height=page.rect.height,
                                    flags=["needs_ocr"] if route == "ocr" else []))
        return BookManifest(book_id=book_id, title=doc.metadata.get("title") or source.stem,
                            source_type="pdf", source_path=f"source/book{source.suffix.lower()}",
                            source_hash=digest, pages=pages, toc=toc,
                            metadata={k: str(v) for k, v in doc.metadata.items() if v},
                            flags=["incomplete_until_ocr"] if any(
                                p.route == "ocr" for p in pages) else [])


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _target(base: str, href: str) -> tuple[str, str | None]:
    url = urlsplit(href)
    if url.scheme or url.netloc or "\\" in href:
        raise ValueError("EPUB resource must be a local archive path")
    path = posixpath.normpath(posixpath.join(posixpath.dirname(base), unquote(url.path)))
    if path.startswith("../") or path.startswith("/"):
        raise ValueError("EPUB resource escapes archive")
    return path, unquote(url.fragment) or None


def _xml(archive: ZipFile, name: str) -> ET.Element:
    data = archive.read(name)
    if b"<!ENTITY" in data.upper() or b"<!DOCTYPE" in data.upper() and b"[" in data:
        raise ValueError("EPUB entity declarations/internal DTDs are not supported")
    return ET.fromstring(data)


def _epub(source: Path, book_id: str, digest: str) -> BookManifest:
    with ZipFile(source) as archive:
        infos = archive.infolist()
        if len(infos) > 20000 or sum(i.file_size for i in infos) > 512 * 1024**2:
            raise ValueError("EPUB exceeds safe entry/uncompressed-size limits")
        names = [i.filename for i in infos]
        if len(names) != len(set(names)):
            raise ValueError("EPUB contains duplicate archive members")
        container = _xml(archive, "META-INF/container.xml")
        package = next((e.attrib["full-path"] for e in container.iter()
                        if _local(e.tag) == "rootfile"), None)
        if not package or package.startswith("/") or ".." in PurePosixPath(package).parts:
            raise ValueError("Invalid EPUB package path")
        root = _xml(archive, package)
        manifest = {e.attrib["id"]: e for e in root.iter() if _local(e.tag) == "item"}
        spine = next((e for e in root if _local(e.tag) == "spine"), None)
        if spine is None:
            raise ValueError("EPUB has no spine")
        metadata = {str(_local(e.tag)): (e.text or "").strip()
                    for parent in root if _local(parent.tag) == "metadata" for e in parent
                    if e.text and e.text.strip()}
        ordered = []
        non_linear = set()
        for ref in spine:
            item = manifest[ref.attrib["idref"]]
            href, _ = _target(package, item.attrib["href"])
            ordered.append((href, item))
            if ref.attrib.get("linear", "yes") == "no":
                non_linear.add(href)
        if not ordered:
            raise ValueError("EPUB spine has no reading documents")
        page_map = {href: f"p{i + 1:04d}" for i, (href, _) in enumerate(ordered)}
        toc = []
        nav_items = [item for item in manifest.values()
                     if "nav" in item.attrib.get("properties", "").split()]
        for item in nav_items:
            nav_path, _ = _target(package, item.attrib["href"])
            nav = _xml(archive, nav_path)
            for section in nav.iter():
                if _local(section.tag) != "nav":
                    continue
                types = next((v for k, v in section.attrib.items()
                              if _local(k) == "type"), "").split()
                if "toc" not in types:
                    continue
                for link in section.iter():
                    if _local(link.tag) == "a" and link.attrib.get("href"):
                        href, fragment = _target(nav_path, link.attrib["href"])
                        if href in page_map:
                            toc.append(TocEntry(title=" ".join("".join(link.itertext()).split()),
                                                page_id=page_map[href], fragment=fragment))
        if not toc:
            ncx = manifest.get(spine.attrib.get("toc", ""))
            if ncx is not None:
                ncx_path, _ = _target(package, ncx.attrib["href"])
                for point in _xml(archive, ncx_path).iter():
                    if _local(point.tag) != "navPoint":
                        continue
                    content = next((e for e in point if _local(e.tag) == "content"), None)
                    label = next((e for e in point if _local(e.tag) == "navLabel"), None)
                    if content is not None and label is not None:
                        href, fragment = _target(ncx_path, content.attrib["src"])
                        if href in page_map:
                            toc.append(TocEntry(title=" ".join("".join(label.itertext()).split()),
                                                page_id=page_map[href], fragment=fragment))
        pages = []
        for href, item in ordered:
            page_id = page_map[href]
            tree = _xml(archive, href)
            blocks = []
            body = next((e for e in tree.iter() if _local(e.tag) == "body"), tree)
            block_tags = {"p", "h1", "h2", "h3", "h4", "h5", "h6", "li", "blockquote",
                          "hr", "div", "section", "article", "figure", "figcaption",
                          "ul", "ol", "table", "tr", "td", "pre"}
            ignored = {"script", "style", "nav", "head"}

            def text_content(element):
                if _local(element.tag) in ignored:
                    return "", []
                content, styles = element.text or "", []
                for child in element:
                    child_text, child_styles = ("\n", []) if _local(child.tag) == "br" \
                        else text_content(child)
                    styles.extend(shift_styles(child_styles, len(content)))
                    content += child_text
                    content += child.tail or ""
                tag = _local(element.tag)
                if content and tag in {"i", "em", "b", "strong"}:
                    styles.append(StyleRange(
                        start=0, end=len(content), style="italic" if tag in {"i", "em"} else "bold",
                        anchor=SourceAnchor(page_id=page_id, href=href), evidence=f"epub_tag:{tag}"))
                return content, styles

            def add(text, fragment, kind="paragraph", styles=None):
                text, styles = normalize(text, styles or [])
                if text:
                    anchor = SourceAnchor(page_id=page_id, block=len(blocks),
                                          href=href, fragment=fragment)
                    styles = [s.model_copy(update={"anchor": anchor}) for s in styles]
                    blocks.append(TextBlock(text=text, kind=kind, anchor=anchor, styles=styles))

            def collect(element, inherited_id=None):
                tag = _local(element.tag)
                if tag in ignored:
                    return
                fragment = element.attrib.get("id", inherited_id)
                if tag == "hr":
                    add("* * *", fragment, "scene_break")
                    return
                if not any(_local(child.tag) in block_tags for child in element.iter()
                           if child is not element):
                    text, styles = text_content(element)
                    add(text, fragment,
                        "heading" if tag in {"h1", "h2", "h3", "h4", "h5", "h6"} else "paragraph",
                        styles)
                    return
                pending = element.text or ""
                pending_styles = []
                for child in element:
                    if _local(child.tag) in block_tags:
                        add(pending, fragment, styles=pending_styles)
                        pending = ""
                        pending_styles = []
                        collect(child, fragment)
                    else:
                        child_text, child_styles = text_content(child)
                        pending_styles.extend(shift_styles(child_styles, len(pending)))
                        pending += child_text
                    pending += child.tail or ""
                add(pending, fragment, styles=pending_styles)

            collect(body)
            types = {word for key, value in body.attrib.items()
                     if _local(key) == "type" for word in value.split()}
            titles = [t.title for t in toc if t.page_id == page_id]
            reading_title = any(READING.match(title) for title in titles)
            role = "front_matter" if types.intersection(
                {"cover", "titlepage", "copyright-page", "toc", "dedication"}) or (
                    titles and all(is_front(t) for t in titles)) or (
                        "nav" in item.attrib.get("properties", "").split()) or (
                            href in non_linear and not reading_title) else None
            if ({"afterword", "epilogue"} & types) or reading_title:
                role = None
            pages.append(PageRecord(page_id=page_id, number=len(pages) + 1,
                                    route="text" if blocks else "illustration",
                                    blocks=blocks, role=role,
                                    flags=[] if blocks or role else ["image_only_epub_document"]))
        return BookManifest(book_id=book_id, title=metadata.get("title") or source.stem,
                            source_type="epub", source_path="source/book.epub",
                            source_hash=digest, metadata=metadata, pages=pages, toc=toc,
                            flags=["image_only_epub_content_requires_review"]
                            if any(p.flags for p in pages) else [])


def run(ctx: "StageContext", unit: "WorkUnit") -> StageResult:
    manifest = ingest(ctx.source, ctx.paths.root.name, ctx.source_hash, ctx.settings.text)
    if not manifest.metadata.get("title"):
        manifest.title = ctx.title
    manifest.series_id = ctx.series_id
    manifest.volume = ctx.volume
    ctx.write_json("book.json", manifest.model_dump())
    ctx.write_json("metadata/source.json", {
        "metadata": manifest.metadata,
        "toc": [entry.model_dump() for entry in manifest.toc],
        "front_matter_pages": [page.model_dump() for page in manifest.pages
                               if page.role == "front_matter"],
        "note": "Images are retained in the immutable source, referenced by page; no OCR in A1.",
    })
    return ctx.result(counts={route: sum(p.route == route for p in manifest.pages)
                             for route in ("text", "ocr", "illustration", "empty")},
                      warnings=manifest.flags)
