"""Original synthetic PDF/EPUB fixtures; tests never use the private novel."""
import json
from pathlib import Path
import sqlite3
from zipfile import ZipFile

import pymupdf
import pytest
from typer.testing import CliRunner

from lnab.application import get_status, import_book, select_source
from lnab.cli import app
from lnab.config import TextPipeline, load_config
from lnab.models import (BookManifest, CleanDocument, PageRecord, Paragraph,
                         SourceAnchor, TextBlock, TocEntry)
from lnab.runner import StageContext, WorkUnit, run_stage
from lnab.stages.s1_ingest import _target, ingest
from lnab.stages.s3_clean import clean, reflow
from lnab.stages.s4_structure import english_markdown, split_text, structure
from lnab.state import StateStore
from lnab.storage import ArtifactConflict, BookPaths, file_hash

CONFIG = Path(__file__).resolve().parents[1] / "config/default.yaml"


@pytest.fixture
def settings():
    return load_config(CONFIG)[0]


def make_pdf(path: Path, *, toc=True):
    with pymupdf.open() as doc:
        for heading, body in (
            ("Title Page", "The Clockmaker's Garden\nAn original test story."),
            ("Chapter 1", "Mira opened the garden gate. The morning smelled of rain."),
            ("Chapter 2", '"Good morning," said the clockmaker. Mira waved.'),
            ("Afterword", "Thank you for visiting this imaginary garden."),
        ):
            page = doc.new_page()
            page.insert_text((55, 90), heading, fontsize=18)
            page.insert_textbox(pymupdf.Rect(55, 130, 500, 500), body, fontsize=12)
            page.insert_text((290, 820), str(len(doc)))
        if toc:
            doc.set_toc([[1, title, i + 1] for i, title in enumerate(
                ("Title Page", "Chapter 1", "Chapter 2", "Afterword"))])
        doc.set_metadata({"title": "The Clockmaker's Garden"})
        doc.save(path)
    return path


def make_epub(path: Path, *, ncx=False, fragments=False):
    ns = 'xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops"'
    documents = {
        "front": f'<html {ns}><body epub:type="titlepage"><h1>Title Page</h1>'
                 '<p>The Clockmaker’s Garden</p></body></html>',
        "one": f'<html {ns}><body><h1 id="one">Chapter 1</h1>'
               '<p>Mira found a <em>silver</em> key.</p><p>123</p>'
               '<p>“Who left this here?” she asked.</p></body></html>',
        "two": f'<html {ns}><body><h1 id="two">Chapter 2</h1>'
               '<p>The clockmaker smiled.</p></body></html>',
        "after": f'<html {ns}><body epub:type="afterword"><h1 id="after">Afterword</h1>'
                 '<p>Thank you for reading this original fixture.</p></body></html>',
    }
    if fragments:
        documents = {"front": documents["front"],
                     "story": f'<html {ns}><body><section id="one"><h1>Chapter 1</h1>'
                              '<p>Mira found a key.</p></section><section id="after">'
                              '<h1>Afterword</h1><p>Thank you for reading.</p></section></body></html>'}
    order = list(documents)
    entries = [("Title Page", "front.xhtml")]
    if fragments:
        entries += [("Chapter 1", "story.xhtml#one"), ("Afterword", "story.xhtml#after")]
    else:
        entries += [(f"Chapter {i}", f"{name}.xhtml#{name}") for i, name in enumerate(("one", "two"), 1)]
        entries += [("Afterword", "after.xhtml#after")]
    nav = f'<html {ns}><body><nav epub:type="toc"><ol>' + "".join(
        f'<li><a href="{href}">{title}</a></li>' for title, href in entries) + "</ol></nav></body></html>"
    items = "".join(f'<item id="{name}" href="{name}.xhtml" media-type="application/xhtml+xml"/>'
                    for name in reversed(order))  # Manifest order must NOT determine reading order.
    extra = ('<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>'
             if ncx else '<item id="nav" href="nav.xhtml" properties="nav" '
             'media-type="application/xhtml+xml"/>')
    package = ('<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
               '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
               "<dc:title>The Clockmaker’s Garden</dc:title></metadata>"
               f'<manifest>{items}{extra}</manifest><spine toc="ncx">' +
               "".join(f'<itemref idref="{name}"/>' for name in order) + "</spine></package>")
    with ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/epub+zip")
        archive.writestr("META-INF/container.xml",
                         '<container><rootfiles><rootfile full-path="OEBPS/package.opf"/>'
                         '</rootfiles></container>')
        archive.writestr("OEBPS/package.opf", package)
        archive.writestr("OEBPS/nav.xhtml", nav)
        archive.writestr("OEBPS/toc.ncx", '<ncx><navMap>' + "".join(
            f'<navPoint><navLabel><text>{title}</text></navLabel><content src="{href}"/></navPoint>'
            for title, href in entries) + "</navMap></ncx>")
        for name, body in documents.items():
            archive.writestr(f"OEBPS/{name}.xhtml", body)
    return path


@pytest.mark.parametrize("kind", ["pdf", "epub", "ncx", "fragments", "pdf-no-toc"])
def test_complete_import_and_noop(tmp_path, settings, kind):
    folder = tmp_path / "inbox"
    folder.mkdir()
    source = make_pdf(folder / "original.pdf", toc=kind != "pdf-no-toc") if kind.startswith(
        "pdf") else make_epub(folder / "original.epub", ncx=kind == "ncx", fragments=kind == "fragments")
    original_hash = file_hash(source)
    work = tmp_path / "work"
    first = import_book(folder, settings, work, book_id="garden", series_id="gardens", volume=1)
    paths = BookPaths(work, "garden")
    status = get_status(work, "garden")
    expected = ["Chapter 1", "Afterword"] if kind == "fragments" else [
        "Chapter 1", "Chapter 2", "Afterword"]
    assert [c["title"] for c in status["chapters"]] == expected
    front = json.loads(paths.path("metadata/front_matter.json").read_text())
    assert "Clockmaker" in json.dumps(front)
    markdown = paths.path("text/ch001.en.md").read_text()
    assert "<!-- c001-s0001 -->" in markdown
    assert "Title Page" not in markdown
    assert "Mira" in markdown
    if kind in ("epub", "ncx"):
        assert "123" in markdown
        assert "*silver* key" in markdown
    assert "Thank you" in paths.path(f"text/ch{len(expected):03d}.en.md").read_text()
    snapshot = {p: p.stat().st_mtime_ns for p in paths.path("text").glob("*.md")}
    second = import_book(source, settings, work, book_id="garden")
    assert all(s["cached"] for s in second["stages"].values())
    assert all(j["attempt"] == 1 for j in get_status(work, "garden")["jobs"])
    assert snapshot == {p: p.stat().st_mtime_ns for p in snapshot}
    assert source.is_file() and file_hash(source) == original_hash
    assert file_hash(paths.path(f"source/book{source.suffix}")) == original_hash
    assert Path(first["root"]) == paths.root
    assert (work / "series/gardens/series.json").is_file()


def test_pdf_mixed_routes_and_missing_chapter(tmp_path):
    source = tmp_path / "mixed.pdf"
    with pymupdf.open() as doc:
        for _ in range(3):
            doc.new_page()
        image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), False)
        image.clear_with(150)
        for index in (0, 2):
            doc[index].insert_image(doc[index].rect, pixmap=image)
        doc[1].insert_text((50, 100), "Mira opened a new chapter in the garden.")
        doc.set_toc([[1, "Cover", 1], [1, "Chapter 1", 2], [1, "Afterword", 3]])
        doc.save(source)
    manifest = ingest(source, "mixed", file_hash(source), TextPipeline())
    assert [p.route for p in manifest.pages] == ["illustration", "text", "ocr"]
    result = structure(clean(manifest), manifest, TextPipeline())
    assert "incomplete_until_ocr" in result.flags
    assert any("Afterword:p0003" in flag for flag in result.flags)


def test_manual_edit_and_source_conflict_preserve_bytes(tmp_path, settings):
    source = make_pdf(tmp_path / "story.pdf")
    work = tmp_path / "work"
    import_book(source, settings, work, book_id="one")
    paths = BookPaths(work, "one")
    markdown = paths.path("text/ch001.en.md")
    markdown.write_text(markdown.read_text() + "\nMy manual edit.\n")
    manual = markdown.read_bytes()
    with pytest.raises(ArtifactConflict, match="Edited artifact"):
        import_book(source, settings, work, book_id="one")
    assert markdown.read_bytes() == manual
    assert get_status(work, "one")["integrity"]
    other = make_epub(tmp_path / "different.epub")
    with pytest.raises(ValueError, match="another source"):
        import_book(other, settings, work, book_id="one")
    assert markdown.read_bytes() == manual


def test_missing_output_is_repaired_without_changing_ids(tmp_path, settings):
    source = make_epub(tmp_path / "story.epub")
    work = tmp_path / "work"
    import_book(source, settings, work, book_id="one")
    path = BookPaths(work, "one").path("text/ch001.en.md")
    original = path.read_bytes()
    # Simulate external loss without removing any real user files.
    path.rename(path.with_suffix(".lost"))
    result = import_book(source, settings, work, book_id="one")
    assert result["stages"]["s1_ingest"]["cached"]
    assert not result["stages"]["s4_structure"]["cached"]
    assert path.read_bytes() == original


def test_config_rerun_keeps_originals_and_ids(tmp_path, settings):
    source = make_epub(tmp_path / "story.epub")
    work = tmp_path / "work"
    import_book(source, settings, work, book_id="one")
    paths = BookPaths(work, "one")
    original = paths.path("text/ch001.en.md").read_bytes()
    settings.text.max_segment_chars = 500
    result = import_book(source, settings, work, book_id="one")
    assert result["stages"]["s1_ingest"]["cached"]
    assert not result["stages"]["s4_structure"]["cached"]
    assert paths.path("text/ch001.en.md").read_bytes() == original


def paragraph(text, page="p0001", block=0, kind="paragraph"):
    return Paragraph(text=text, kind=kind, anchors=[SourceAnchor(page_id=page, block=block)])


def test_reflow_headers_page_numbers_and_cross_page_hyphen():
    pages = []
    for number, body in enumerate(("Mira found a silver key and a won-", "derful little clock.",
                                    "She went home."), 1):
        page_id = f"p{number:04d}"
        blocks = [
            TextBlock(text="A Garden Story", anchor=SourceAnchor(page_id=page_id),
                      bbox=(50, 10, 180, 25)),
            TextBlock(text=body, anchor=SourceAnchor(page_id=page_id, block=1),
                      bbox=(50, 100, 450, 140)),
            TextBlock(text=str(number), anchor=SourceAnchor(page_id=page_id, block=2),
                      bbox=(250, 810, 270, 825)),
        ]
        pages.append(PageRecord(page_id=page_id, number=number, route="text",
                                blocks=blocks, width=595, height=842))
    manifest = BookManifest(book_id="test", title="Test", source_type="pdf",
                            source_path="source/book.pdf", source_hash="abc", pages=pages)
    result = clean(manifest)
    assert [p.text for p in result.paragraphs] == [
        "Mira found a silver key and a wonderful little clock.", "She went home."]
    assert len(result.removed) == 6
    assert len(result.paragraphs[0].anchors) == 2
    assert reflow("A won-\nderful day.") == "A wonderful day."


def test_stable_ids_and_split_lineage():
    text = "Mira watched the garden. " * 20
    manifest = BookManifest(book_id="test", title="Test", source_type="epub",
                            source_path="source/book.epub", source_hash="abc",
                            pages=[PageRecord(page_id="p0001", number=1, route="text")],
                            toc=[TocEntry(title="Chapter 1", page_id="p0001")])
    document = CleanDocument(paragraphs=[paragraph("Chapter 1", kind="heading"), paragraph(text, block=1)])
    old = structure(document, manifest, TextPipeline(max_segment_chars=1800))
    new = structure(document, manifest, TextPipeline(max_segment_chars=100), old)
    parent = old.chapters[0].segments[0].id
    assert all(s.parent_ids == [parent] for s in new.chapters[0].segments)
    assert all(s.id != parent for s in new.chapters[0].segments)
    again = structure(document, manifest, TextPipeline(max_segment_chars=100), new)
    assert [s.id for s in again.chapters[0].segments] == [s.id for s in new.chapters[0].segments]
    assert all(s.parent_ids == [parent] for s in again.chapters[0].segments)
    assert all(len(text) <= 100 for text in split_text(text, 100))
    assert english_markdown(old.chapters[0]).startswith("# Chapter 1\n")


def test_runner_recovers_mid_stage_crash(tmp_path, settings):
    paths = BookPaths(tmp_path, "test")
    paths.initialize()
    state = StateStore(paths)
    context = StageContext(settings, paths, state, tmp_path / "source", "abc", "Test")
    calls = []

    def interrupted(ctx, unit):
        ctx.write("metadata/test.json", '{"safe": true}\n')
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("synthetic interruption")
        return ctx.result(counts={"one": 1})

    with pytest.raises(RuntimeError, match="synthetic interruption"):
        run_stage(context, WorkUnit("test"), "fixture", interrupted, "input", "config")
    assert state.jobs()[0]["status"] == "FAILED"
    recovered = StageContext(settings, paths, StateStore(paths), tmp_path / "source", "abc", "Test")
    result = run_stage(recovered, WorkUnit("test"), "fixture", interrupted, "input", "config")
    assert result.counts == {"one": 1}
    assert state.jobs()[0]["attempt"] == 2
    assert run_stage(recovered, WorkUnit("test"), "fixture", interrupted, "input", "config").cached
    assert len(calls) == 2


def test_recovers_atomic_write_before_checkpoint(tmp_path, settings, monkeypatch):
    paths = BookPaths(tmp_path, "test")
    paths.initialize()
    state = StateStore(paths)
    context = StageContext(settings, paths, state, tmp_path / "source", "abc", "Test")
    unit = WorkUnit("test")

    def stage(ctx, unit):
        ctx.write("metadata/atomic.txt", "Complete new version\n")
        return ctx.result(counts={"one": 1})

    def crash(*args):
        raise RuntimeError("power loss after atomic replacement")

    with monkeypatch.context() as patch:
        patch.setattr(state, "record_artifact", crash)
        with pytest.raises(RuntimeError, match="power loss"):
            run_stage(context, unit, "fixture", stage, "input", "config")
    recovered = StageContext(settings, paths, StateStore(paths), tmp_path / "source", "abc", "Test")
    result = run_stage(recovered, unit, "fixture", stage, "input", "config")
    assert result.counts == {"one": 1}
    assert paths.path("metadata/atomic.txt").read_text() == "Complete new version\n"


def test_generated_revisions_and_untracked_conflicts(tmp_path, settings):
    paths = BookPaths(tmp_path, "test")
    paths.initialize()
    context = StageContext(settings, paths, StateStore(paths), tmp_path / "source", "abc", "Test")

    def stage(ctx, unit):
        ctx.write("text/example.md", f"{ctx.title}\n")
        return ctx.result()

    run_stage(context, WorkUnit("test"), "fixture", stage, "input", "v1")
    old_hash = file_hash(paths.path("text/example.md"))
    context.title = "Updated"
    run_stage(context, WorkUnit("test"), "fixture", stage, "input", "v2")
    assert paths.path(f"revisions/generated/text/example.md/{old_hash}").read_text() == "Test\n"
    paths.path("text/other.md").write_text("Untracked manual text")

    def other(ctx, unit):
        ctx.write("text/other.md", "Model result")
        return ctx.result()

    with pytest.raises(ArtifactConflict, match="Untracked/edited"):
        run_stage(context, WorkUnit("test"), "other", other, "input", "config")
    assert paths.path("text/other.md").read_text() == "Untracked manual text"


def test_cannot_repurpose_chapter_ids():
    manifest = BookManifest(book_id="test", title="Test", source_type="epub",
                            source_path="source/book.epub", source_hash="abc",
                            pages=[PageRecord(page_id="p0001", number=1, route="text")])
    document = CleanDocument(paragraphs=[paragraph("Chapter 1"), paragraph("Mira walked home.")])
    old = structure(document, manifest, TextPipeline())
    document.paragraphs[0].text = "Prologue"
    with pytest.raises(ArtifactConflict, match="Chapter boundaries"):
        structure(document, manifest, TextPipeline(), old)


def test_nested_toc_does_not_split_sections_into_chapters():
    manifest = BookManifest(book_id="test", title="Test", source_type="epub",
                            source_path="source/book.epub", source_hash="abc",
                            pages=[PageRecord(page_id="p0001", number=1, route="text")],
                            toc=[TocEntry(title="Chapter 1", page_id="p0001", fragment="a"),
                                 TocEntry(title="The key", page_id="p0001", fragment="b", level=2)])
    first = paragraph("Chapter 1", kind="heading")
    first.anchors[0].fragment = "a"
    section = paragraph("The key", block=1, kind="heading")
    section.anchors[0].fragment = "b"
    document = CleanDocument(paragraphs=[first, section, paragraph("Mira found a key.", block=2)])
    result = structure(document, manifest, TextPipeline())
    assert len(result.chapters) == 1
    assert result.chapters[0].segments[0].kind == "heading"


def test_epub_inline_divs_and_non_linear_afterword(tmp_path):
    source = tmp_path / "inline.epub"
    with ZipFile(source, "w") as archive:
        archive.writestr("META-INF/container.xml",
                         '<container><rootfiles><rootfile full-path="book.opf"/></rootfiles></container>')
        archive.writestr("book.opf", '<package><metadata><title>Fixture</title></metadata>'
                         '<manifest><item id="a" href="a.xhtml"/><item id="b" href="b.xhtml"/>'
                         '</manifest><spine><itemref idref="a"/><itemref idref="b" linear="no"/>'
                         '</spine></package>')
        archive.writestr("a.xhtml", '<html><body><h1>Chapter 1</h1><div>Mira found '
                         '<em>another</em> key.<br/>She smiled.</div></body></html>')
        archive.writestr("b.xhtml", '<html xmlns:epub="http://www.idpf.org/2007/ops">'
                         '<body epub:type="afterword"><h1>Afterword</h1>'
                         '<p>Thank you.</p></body></html>')
    manifest = ingest(source, "inline", file_hash(source), TextPipeline())
    result = structure(clean(manifest), manifest, TextPipeline())
    assert [c.title_en for c in result.chapters] == ["Chapter 1", "Afterword"]
    assert result.chapters[0].segments[0].text_en == "Mira found another key. She smiled."


def test_source_selection_and_cli(tmp_path):
    source = make_pdf(tmp_path / "garden.pdf")
    work = tmp_path / "work"
    cli = CliRunner()
    result = cli.invoke(app, ["ingest", str(tmp_path), "--file", source.name,
                             "--book", "garden", "--work", str(work), "--config", str(CONFIG)])
    assert result.exit_code == 0, result.output
    status = cli.invoke(app, ["status", "garden", "--work", str(work),
                             "--config", str(CONFIG), "--json"])
    assert status.exit_code == 0, status.output
    parsed = json.loads(status.output)
    assert parsed["chapters"][-1]["title"] == "Afterword"
    listing = cli.invoke(app, ["status", "--work", str(work), "--config", str(CONFIG)])
    assert listing.exit_code == 0 and "garden" in listing.output
    make_epub(tmp_path / "other.epub")
    with pytest.raises(ValueError, match="one PDF/EPUB"):
        select_source(tmp_path)
    with pytest.raises(ValueError, match="inside"):
        select_source(work, "../garden.pdf")
    assert cli.invoke(app, ["ingest", "--help"]).exit_code == 0
    assert cli.invoke(app, ["status", "--help"]).exit_code == 0
    with sqlite3.connect(work / "books/garden/state.db") as db:
        assert db.execute("SELECT count(*) FROM jobs WHERE status='DONE'").fetchone()[0] == 3


def test_epub_unsafe_paths_and_entities(tmp_path):
    for href in ("../../etc/passwd", "https://example.com/book", "/etc/passwd", r"..\secret"):
        with pytest.raises(ValueError):
            _target("OEBPS/book.opf", href)
    source = tmp_path / "unsafe.epub"
    with ZipFile(source, "w") as archive:
        archive.writestr("META-INF/container.xml",
                         '<!DOCTYPE x [<!ENTITY e "boom">]><container>&e;</container>')
    with pytest.raises(ValueError, match="entity"):
        ingest(source, "unsafe", file_hash(source), TextPipeline())


def test_stage_modules_do_not_import_streamlit():
    stages = Path(__file__).resolve().parents[1] / "src/lnab/stages"
    assert all("import streamlit" not in p.read_text().lower() for p in stages.glob("*.py"))
