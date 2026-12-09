"""Original synthetic rich-text/migration fixtures; no real-book data."""
import json
from pathlib import Path
from unittest.mock import Mock
from zipfile import ZipFile

import pymupdf
import pytest
from typer.testing import CliRunner

from lnab import migration
from lnab.application import (book_context, get_status, import_book, migrate_book,
                              process_book, review_book, submit_job, validate_queued_inputs)
from lnab.cache import BlockedWork, StaleWork
from lnab.cli import app
from lnab.config import TextPipeline, load_config
from lnab.models import (BookManifest, PageRecord, SourceAnchor, StyleRange, TextBlock)
from lnab.revisions import chapter_hash, load_chapter, markdown, save_revision
from lnab.richtext import normalize, parse_edited, render, slice_styles
from lnab.stages.s1_ingest import ingest
from lnab.stages.s3_clean import clean, reflow
from lnab.stages.s4_structure import structure
from lnab.storage import ArtifactConflict, data_hash, file_hash

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/default.yaml"
ANCHOR = SourceAnchor(page_id="p0001", block=1)


def span(start, end, style="italic", anchor=ANCHOR):
    return StyleRange(start=start, end=end, style=style, anchor=anchor, evidence="synthetic")


def rich_pdf(path):
    with pymupdf.open() as doc:
        for n in range(1, 5):
            page = doc.new_page()
            page.insert_text((55, 90), f"Chapter {n}", fontsize=18)
            x = 55
            for text, font in (("Mira found a ", "helv"), ("silver", "heit"),
                               (" key and a ", "helv"), ("brass", "hebi"), (" clock.", "helv")):
                page.insert_text((x, 140), text, fontname=font, fontsize=12)
                x += pymupdf.get_text_length(text, fontname=font, fontsize=12)
        doc.set_toc([[1, f"Chapter {n}", n] for n in range(1, 5)])
        doc.save(path)
    return path


def setup(tmp_path):
    settings, root = load_config(CONFIG)
    work = tmp_path / "work"
    import_book(rich_pdf(tmp_path / "garden.pdf"), settings, work, book_id="fixture")
    ctx = book_context("fixture", settings, root, work)
    # Recreate legacy chapter views; the immutable import metadata is intentionally retained.
    for n in (1, 2, 3):
        ch = load_chapter(ctx, n)
        ch.schema_version = 1
        for s in ch.segments:
            s.styles = []
            s.text_vi = "Mira tìm thấy chiếc chìa khóa và một chiếc đồng hồ."
        save_revision(ctx, ch, "synthetic_legacy")
        ctx.state.start(f"ch{n:03d}", "translate", "old", "old")
        ctx.state.finish(f"ch{n:03d}", "translate", ctx.writer("unused", "unused").result())
        for stage in ("summary", "speech", "tts", "export"):
            ctx.state.start(f"ch{n:03d}", stage, "old", "old")
            ctx.state.finish(f"ch{n:03d}", stage, ctx.writer("unused", "unused").result())
    return settings, root, work, ctx


def operation(settings, root, work, action="dry-run", identifier=None):
    return migrate_book("fixture", settings, root, work, operation=action, migration_id=identifier)


def test_rich_pdf_spans_match_legacy_blocks(tmp_path):
    source = rich_pdf(tmp_path / "rich.pdf")
    manifest = ingest(source, "fixture", file_hash(source), TextPipeline())
    with pymupdf.open(source) as doc:
        for page, extracted in zip(doc, manifest.pages):
            expected = [(b[4].strip(), b[5]) for b in page.get_text("blocks", sort=True) if b[6] == 0]
            assert [(b.text, b.anchor.block) for b in extracted.blocks] == expected
    result = structure(clean(manifest), manifest, TextPipeline())
    segment = result.chapters[0].segments[0]
    assert segment.text_en == "Mira found a silver key and a brass clock."
    assert {s.style for s in segment.styles} == {"italic", "bold"}
    assert all(s.font and s.font_flags is not None for s in segment.styles)
    assert "*silver*" in markdown(result.chapters[0], "en")
    assert "***brass***" in markdown(result.chapters[0], "en")


def test_nested_epub_tags_and_tail_offsets(tmp_path):
    source = tmp_path / "nested.epub"
    with ZipFile(source, "w") as z:
        z.writestr("META-INF/container.xml",
                   '<container><rootfiles><rootfile full-path="book.opf"/></rootfiles></container>')
        z.writestr("book.opf", '<package><manifest><item id="a" href="a.xhtml"/></manifest>'
                   '<spine><itemref idref="a"/></spine></package>')
        z.writestr("a.xhtml", '<html><body><h1>Chapter 1</h1><p>Mira <em>found '
                   '<strong>a key</strong> today</em>. <b>Come <i>here</i></b> now.</p>'
                   '<div>A <i>quiet</i> room.<p>A new room.</p>Tail <strong>text</strong>.</div>'
                   '</body></html>')
    manifest = ingest(source, "fixture", file_hash(source), TextPipeline())
    paragraphs = clean(manifest).paragraphs
    p = paragraphs[1]
    assert p.text == "Mira found a key today. Come here now."
    for text, kind in (("found a key today", "italic"), ("a key", "bold"),
                       ("Come here", "bold"), ("here", "italic")):
        assert any(p.text[s.start:s.end] == text and s.style == kind for s in p.styles)
    assert paragraphs[2].text == "A quiet room."
    assert paragraphs[2].text[paragraphs[2].styles[0].start:paragraphs[2].styles[0].end] == "quiet"
    assert paragraphs[-1].text == "Tail text."
    assert all(s.anchor == paragraphs[-1].anchors[0] for s in paragraphs[-1].styles)


@pytest.mark.parametrize("text", ["  A won-\nderful\u00a0 day. ", "a\u00adb\n\n c", "x-\n  y", ""])
def test_normalization_preserves_legacy_text(text):
    styles = [span(0, len(text))] if text else []
    plain, ranges = normalize(text, styles)
    assert plain == reflow(text)
    assert all(0 <= s.start < s.end <= len(plain) for s in ranges)


def test_cross_page_dehyphenation_and_split_ranges():
    first = "Mira found a won-"
    second = "derful clock. " + "A quiet room. " * 20
    manifest = BookManifest(book_id="fixture", title="Fixture", source_type="pdf",
                            source_path="source/book.pdf", source_hash="synthetic",
                            pages=[
        PageRecord(page_id="p0001", number=1, route="text", blocks=[
            TextBlock(text=first, anchor=ANCHOR, styles=[span(13, len(first))])]),
        PageRecord(page_id="p0002", number=2, route="text", blocks=[
            TextBlock(text=second, anchor=SourceAnchor(page_id="p0002"),
                      styles=[span(0, 6, anchor=SourceAnchor(page_id="p0002"))])])])
    document = clean(manifest)
    p = document.paragraphs[0]
    assert p.text.startswith("Mira found a wonderful clock.")
    assert render(p.text, p.styles).startswith("Mira found a *wonderful* clock.")
    result = structure(document, manifest, TextPipeline(max_segment_chars=100))
    assert all(s.end <= len(seg.text_en) for seg in result.chapters[0].segments for s in seg.styles)
    assert slice_styles([span(2, 7)], 4, 6)[0].model_dump() == span(0, 2).model_dump()


@pytest.mark.parametrize("text,styles", [
    ("A silver key.", [span(2, 8)]),
    ("A brass key.", [span(2, 7, "bold"), span(2, 7)]),
    ("A new silver key.", [span(2, 16, "bold"), span(6, 12)]),
    ("A new silver key.", [span(2, 16), span(6, 12, "bold")]),
    ("a*b_c", [span(0, 5)]),
])
def test_markdown_emphasis_roundtrip(text, styles):
    encoded = render(text, styles)
    plain, decoded = parse_edited(encoded, ANCHOR)
    assert plain == text
    assert [{s.style for s in decoded if s.start <= i < s.end}
            for i in range(len(text)) if not text[i].isspace()] == [
        {s.style for s in styles if s.start <= i < s.end}
        for i in range(len(text)) if not text[i].isspace()]


def test_old_revision_hash_compatible():
    from lnab.models import ChapterRecord, Segment
    chapter = ChapterRecord(chapter=1, title_en="Chapter 1", segments=[Segment(id="c001-s0001", text_en="Hello.")])
    raw = chapter.model_dump()
    raw["segments"][0].pop("styles")
    assert chapter_hash(chapter) == data_hash(raw)
    with pytest.raises(ValueError):
        ChapterRecord(chapter=1, title_en="Invalid", segments=[
            Segment(id="c001-s0001", text_en="Hi", styles=[span(0, 4)])])


def test_migration_apply_noop_scoped_stale_and_baseline_preserved(tmp_path, monkeypatch):
    settings, root, work, ctx = setup(tmp_path)
    forbidden = Mock(side_effect=AssertionError("V1 must never load models"))
    monkeypatch.setattr("lnab.services.factory.ServicePool.ensure", forbidden)
    before_ids = {n: [s.id for s in load_chapter(ctx, n).segments] for n in (1, 2, 3)}
    vi = ctx.paths.path("text/ch001.vi.md").read_bytes()
    outside = {p: file_hash(p) for p in (ctx.paths.path("segments/ch004.json"),
                                       ctx.paths.path("text/ch004.en.md"), ctx.paths.path("book.json"),
                                       ctx.paths.path("metadata/structure.json"))}
    prepared = operation(settings, root, work)
    identifier = prepared["id"]
    assert prepared["status"] == "prepared"
    assert all(c["ids_preserved"] == c["segments"] for c in prepared["counts"].values())
    assert ctx.paths.path(f"migrations/{identifier}/before/text/ch001.vi.md").read_bytes() == vi
    applied = operation(settings, root, work, "apply", identifier)
    assert applied["stale_range"] == "1-3"
    for n in (1, 2, 3):
        current = load_chapter(ctx, n)
        assert [s.id for s in current.segments] == before_ids[n]
        assert current.schema_version == 2 and current.segments[0].styles
        assert ctx.state.head(n)["approved"] is None
        assert ctx.state.job(f"ch{n:03d}", "translate")["status"] == "STALE"
    assert ctx.paths.path("text/ch001.vi.md").read_bytes() == vi
    assert outside == {p: file_hash(p) for p in outside}
    assert not get_status(work, "fixture")["integrity"]
    paths = list(ctx.paths.root.rglob("*"))
    mtimes = {p: p.stat().st_mtime_ns for p in paths if p.is_file() and p.name != "state.db"}
    assert operation(settings, root, work, "apply", identifier)["cached"]
    assert operation(settings, root, work)["cached"]
    assert all(p.stat().st_mtime_ns == t for p, t in mtimes.items())
    with pytest.raises(StaleWork):
        process_book("fixture", settings, root, work, action="resume")
    with pytest.raises(StaleWork, match="V3 candidate"):
        process_book("fixture", settings, root, work, action="translate", explicit=True)
    forbidden.assert_not_called()


def test_dry_run_conflicts_stop_before_any_chapter_write(tmp_path):
    settings, root, work, ctx = setup(tmp_path)
    ch = load_chapter(ctx, 2)
    ch.segments[0].text_en += " A later source correction."
    save_revision(ctx, ch, "human_markdown_import")
    heads = [ctx.state.head(n) for n in (1, 2, 3)]
    result = operation(settings, root, work)
    assert result["status"] == "conflict" and not result["applied"]
    assert [ctx.state.head(n) for n in (1, 2, 3)] == heads
    assert migration.pointer(ctx) is None


def test_edits_after_dryrun_block_apply_entire_range(tmp_path):
    settings, root, work, ctx = setup(tmp_path)
    plan = operation(settings, root, work)
    ch = load_chapter(ctx, 3)
    ch.segments[0].text_vi += " Một sửa đổi."
    save_revision(ctx, ch, "human_markdown_import")
    head = ctx.state.head(1)
    with pytest.raises(ArtifactConflict, match="changed since dry-run"):
        operation(settings, root, work, "apply", plan["id"])
    assert ctx.state.head(1) == head


def test_unimported_edit_and_tampered_snapshot_are_not_overwritten(tmp_path):
    settings, root, work, ctx = setup(tmp_path)
    prepared = operation(settings, root, work)
    path = ctx.paths.path("text/ch002.vi.md")
    path.write_text(path.read_text() + "\nUnimported edit\n")
    manual = path.read_bytes()
    with pytest.raises(ArtifactConflict, match="Edited artifact"):
        operation(settings, root, work, "apply", prepared["id"])
    assert path.read_bytes() == manual
    snapshot = ctx.paths.path(f"migrations/{prepared['id']}/before/text/ch001.en.md")
    snapshot.write_text("Tampered synthetic snapshot")
    with pytest.raises(ArtifactConflict, match="snapshot changed"):
        operation(settings, root, work, "apply", prepared["id"])


def test_apply_crash_resume_and_processing_gate(tmp_path, monkeypatch):
    settings, root, work, ctx = setup(tmp_path)
    prepared = operation(settings, root, work)
    original = migration.save_revision
    calls = []

    def crash(ctx, chapter, reason):
        value = original(ctx, chapter, reason)
        calls.append(chapter.chapter)
        if chapter.chapter == 1:
            raise RuntimeError("synthetic crash after publication")
        return value

    with monkeypatch.context() as m:
        m.setattr(migration, "save_revision", crash)
        with pytest.raises(RuntimeError, match="synthetic crash"):
            operation(settings, root, work, "apply", prepared["id"])
    head = ctx.state.head(1)
    with pytest.raises(BlockedWork, match="migration interrupted"):
        review_book("fixture", 1, settings, root, work, operation="import")
    with pytest.raises(BlockedWork, match="migration interrupted"):
        submit_job("fixture", settings, root, work)
    assert operation(settings, root, work, "apply", prepared["id"])["status"] == "applied"
    assert ctx.state.head(1) == head


def test_rollback_retains_later_imported_edits_and_revision_history(tmp_path):
    settings, root, work, ctx = setup(tmp_path)
    before = {n: load_chapter(ctx, n) for n in (1, 2, 3)}
    plan = operation(settings, root, work)
    operation(settings, root, work, "apply", plan["id"])
    path = ctx.paths.path("text/ch001.vi.md")
    path.write_text(path.read_text().replace("chiếc chìa khóa", "một chiếc chìa khóa"))
    imported = review_book("fixture", 1, settings, root, work, operation="import")
    assert imported["changed"]
    assert load_chapter(ctx, 1).segments[0].styles
    edited_vi = path.read_bytes()
    result = operation(settings, root, work, "rollback", plan["id"])
    assert result["status"] == "rolled_back"
    assert path.read_bytes() == edited_vi
    for n in (1, 2, 3):
        current = load_chapter(ctx, n)
        assert migration._source(current) == migration._source(before[n])
        assert ctx.state.head(n)["approved"] is None
    assert ctx.paths.path(f"revisions/ch001/{imported['revision']}.json").is_file()
    assert operation(settings, root, work, "rollback", plan["id"])["cached"]


def test_rollback_source_conflict_protects_all_chapters(tmp_path):
    settings, root, work, ctx = setup(tmp_path)
    plan = operation(settings, root, work)
    operation(settings, root, work, "apply", plan["id"])
    ch = load_chapter(ctx, 2)
    ch.segments[0].text_en += " A source correction."
    save_revision(ctx, ch, "human_markdown_import")
    heads = [ctx.state.head(n) for n in (1, 2, 3)]
    with pytest.raises(ArtifactConflict, match="English/style changed"):
        operation(settings, root, work, "rollback", plan["id"])
    assert [ctx.state.head(n) for n in (1, 2, 3)] == heads


def test_rollback_crash_resumes_without_losing_later_vi(tmp_path, monkeypatch):
    settings, root, work, ctx = setup(tmp_path)
    plan = operation(settings, root, work)
    operation(settings, root, work, "apply", plan["id"])
    original = migration.save_revision

    def crash(ctx, chapter, reason):
        result = original(ctx, chapter, reason)
        if chapter.chapter == 2:
            raise RuntimeError("rollback crash")
        return result

    with monkeypatch.context() as m:
        m.setattr(migration, "save_revision", crash)
        with pytest.raises(RuntimeError, match="rollback crash"):
            operation(settings, root, work, "rollback", plan["id"])
    assert operation(settings, root, work, "rollback", plan["id"])["status"] == "rolled_back"


def test_queued_request_detects_format_only_migration(tmp_path):
    settings, root, work, ctx = setup(tmp_path)
    request = submit_job("fixture", settings, root, work, action="translate")
    from lnab.queue import Queue
    row = Queue(work).get(request["id"])
    queued = json.loads(row["request"])
    plan = operation(settings, root, work)
    operation(settings, root, work, "apply", plan["id"])
    with pytest.raises(StaleWork, match="English source changed"):
        validate_queued_inputs("fixture", settings, root, work, queued)


def test_cli_and_scope(tmp_path):
    settings, root, work, ctx = setup(tmp_path)
    cli = CliRunner()
    assert cli.invoke(app, ["migrate", "--help"]).exit_code == 0
    result = cli.invoke(app, ["migrate", "fixture", "--work", str(work), "--config", str(CONFIG)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["status"] == "prepared"
    with pytest.raises(ValueError, match="limited to chapters 1-3"):
        migrate_book("fixture", settings, root, work, chapters="1-4")


def test_untranslated_chapters_adopt_without_manufacturing_translation(tmp_path):
    settings, root = load_config(CONFIG)
    work = tmp_path / "work"
    import_book(rich_pdf(tmp_path / "untranslated.pdf"), settings, work, book_id="fixture")
    ctx = book_context("fixture", settings, root, work)
    assert ctx.state.head(2) is None
    plan = operation(settings, root, work)
    applied = operation(settings, root, work, "apply", plan["id"])
    assert applied["stale"] == []
    assert ctx.state.head(2)["approved"] is None
    assert ctx.state.job("ch002", "translate") is None
    assert not get_status(work, "fixture")["integrity"]
    assert get_status(work, "fixture")["chapters"][1]["vietnamese"] is None


def test_migration_pointer_atomic_recovery_and_tamper_detection(tmp_path, monkeypatch):
    settings, root, work, ctx = setup(tmp_path)
    plan = operation(settings, root, work)
    original = ctx.state.record_artifact

    def crash(relative, *args):
        if relative == migration.POINTER:
            raise RuntimeError("pointer checkpoint crash")
        return original(relative, *args)

    with monkeypatch.context() as m:
        m.setattr(ctx.state, "record_artifact", crash)
        with pytest.raises(RuntimeError, match="checkpoint crash"):
            migration._pointer(ctx, plan["id"], "applying", [1, 2, 3])
    assert migration.pointer(ctx)["status"] == "applying"
    ctx.paths.path(migration.POINTER).write_text('{"status": "applied"}')
    with pytest.raises(ArtifactConflict, match="edited artifact"):
        migration.pointer(ctx)


def test_privacy_audit_diagnostics_never_echo_private_phrase():
    import runpy
    helpers = runpy.run_path(str(ROOT / "environment/privacy_audit.py"))
    text = "These twelve invented words form a sufficiently long private passage for this test."
    phrases = helpers["windows"](text)
    reason = helpers["inspect"]("docs/example.md", text.encode(), phrases)
    assert reason and text not in reason and "overlap" in reason
    assert helpers["inspect"]("work/private.txt", b"not public", set())
    assert helpers["inspect"]("voices/synthetic.wav", b"not public", set())
    assert helpers["inspect"]("tests/test_example.py", b"# invented fixture", phrases) is None
