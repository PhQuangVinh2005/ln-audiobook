"""Library operations shared by CLI and the future thin UI."""
import json
from pathlib import Path
import re
import shutil

from lnab.catalog import Catalog
from lnab.config import Settings
from lnab.models import BookManifest, StructureResult
from lnab.runner import StageContext, run_text_pipeline
from lnab.state import StateStore
from lnab.storage import (ArtifactConflict, BookPaths, atomic_copy, atomic_write,
                          file_hash, json_text, library_lock, validate_id)


def select_source(source: Path, filename: str | None = None) -> Path:
    source = source.expanduser().resolve(strict=True)
    if source.is_dir():
        if filename:
            selected = (source / filename).resolve(strict=True)
            if not selected.is_relative_to(source):
                raise ValueError("--file must stay inside the selected server folder")
            source = selected
        else:
            matches = sorted(p for p in source.iterdir() if p.is_file()
                             and p.suffix.lower() in (".pdf", ".epub"))
            if len(matches) != 1:
                raise ValueError("Server folder must contain one PDF/EPUB, or specify --file")
            source = matches[0]
    elif filename:
        raise ValueError("--file applies only to a server folder")
    if not source.is_file() or source.suffix.lower() not in (".pdf", ".epub"):
        raise ValueError("Select a .pdf or .epub file")
    return source


def import_book(source: Path, settings: Settings, work: Path, *,
                book_id: str | None = None, filename: str | None = None,
                series_id: str | None = None, volume: int | None = None) -> dict:
    """Copy immutable input, then synchronously run only S1/S3/S4."""
    source = select_source(source, filename)
    digest = file_hash(source)
    slug = re.sub(r"[^a-z0-9]+", "-", source.stem.lower()).strip("-")[:50] or "book"
    book_id = validate_id(book_id or f"{slug}-{digest[:8]}")
    if series_id:
        validate_id(series_id)
    if volume is not None and (volume < 1 or not series_id):
        raise ValueError("--volume requires --series and a positive integer")
    work = work.expanduser().resolve()
    with library_lock(work):
        catalog = Catalog(work)
        try:
            existing = catalog.get(book_id)
        except ValueError:
            existing = None
        if existing:
            if existing["source_hash"] != digest:
                raise ValueError("Book ID already belongs to another source; choose a new --book ID")
            if (series_id is not None and existing["series_id"] != series_id) or (
                    volume is not None and existing["volume"] != volume):
                raise ValueError("Series/volume differs from existing import; no metadata overwritten")
            series_id, volume = existing["series_id"], existing["volume"]
        paths = BookPaths(work, book_id)
        paths.initialize()
        state = StateStore(paths)
        state.verify_artifacts("book")
        managed = paths.path(f"source/book{source.suffix.lower()}")
        if managed.exists() and file_hash(managed) != digest:
            raise ArtifactConflict("Managed source changed; it will not be replaced")
        if not managed.exists():
            if shutil.disk_usage(work).free < source.stat().st_size + 16 * 1024**2:
                raise RuntimeError("Insufficient free space to safely copy source; nothing deleted")
            atomic_copy(source, managed)
        if file_hash(managed) != digest or file_hash(source) != digest:
            raise ArtifactConflict("Source changed during import; no processing was started")
        title = existing["title"] if existing else source.stem
        catalog.register(book_id, title, digest, source.suffix.lower()[1:], series_id, volume)
        if series_id:
            series = work / "series" / series_id
            if not series.resolve().is_relative_to(work / "series"):
                raise ValueError("Series path escapes library storage")
            for folder in ("glossary/versions", "graph/versions", "summaries"):
                (series / folder).mkdir(parents=True, exist_ok=True)
            if not (series / "series.json").exists():
                atomic_write(series / "series.json", json_text(
                    {"schema_version": 1, "series_id": series_id, "title": series_id}))
        ctx = StageContext(settings, paths, state, managed, digest, title, series_id, volume)
        # A2 chapter views have separate ownership. Never overwrite reviewed work
        # just because an A1 Python helper/config model changed.
        if state.has_revisions():
            state.verify_artifacts("book")
            return {"book_id": book_id, "root": str(paths.root), "stages": {
                j["stage"]: json.loads(j["result_json"]) | {"cached": True}
                for j in state.jobs() if j["unit"] == "book" and j["result_json"]},
                "note": "Reviewed chapter structure frozen; use another ID for structural re-import"}
        results = run_text_pipeline(ctx)
        manifest = BookManifest.model_validate_json(paths.path("book.json").read_text())
        catalog.register(book_id, manifest.title, digest, manifest.source_type, series_id, volume)
        return {"book_id": book_id, "root": str(paths.root),
                "stages": {name: result.model_dump() for name, result in results.items()}}


def list_books(work: Path) -> list[dict]:
    return Catalog(work).list_books() if (work / "library.db").is_file() else []


def get_status(work: Path, book_id: str, *, settings=None, root=None) -> dict:
    validate_id(book_id)
    if not (work / "library.db").is_file():
        raise ValueError("Library is empty; import a book first")
    book = Catalog(work).get(book_id)
    paths = BookPaths(work, book_id)
    state = StateStore(paths)
    if settings is not None and root is not None:
        from lnab.stages.s6_translate import refresh_translation_identity
        ctx = book_context(book_id, settings, root, work)
        for job in state.jobs():
            if job["stage"] == "translate" and job["chapter"]:
                refresh_translation_identity(ctx, job["chapter"])
    integrity = []
    try:
        state.verify_artifacts()
    except ArtifactConflict as exc:
        integrity.append(str(exc))
    integrity.extend(f"Missing artifact: {path}; re-import to recover"
                     for path in state.missing_artifacts())
    source = paths.path(f"source/book.{book['source_type']}")
    if not source.is_file() or file_hash(source) != book["source_hash"]:
        integrity.append("Managed source is missing or changed; no automatic replacement")
    structure_path = paths.path("metadata/structure.json")
    chapters = []
    warnings = []
    if structure_path.is_file():
        structure = StructureResult.model_validate_json(structure_path.read_text())
        for chapter in structure.chapters:
            head = state.head(chapter.chapter)
            chapters.append({"chapter": chapter.chapter, "title": chapter.title_en,
                             "segments": len(chapter.segments), "flags": chapter.flags,
                             "markdown": f"text/ch{chapter.chapter:03d}.en.md",
                             "vietnamese": f"text/ch{chapter.chapter:03d}.vi.md" if head else None,
                             "revision": head["revision"] if head else None,
                             "approved": bool(head and head["revision"] == head["approved"])})
        warnings = structure.flags
    jobs = state.jobs()
    for job in jobs:
        result = json.loads(job["result_json"] or "{}")
        job["counts"] = result.get("counts", {})
        job["warnings"] = result.get("warnings", [])
    return {"book": book, "root": str(paths.root), "jobs": jobs, "chapters": chapters,
            "warnings": warnings, "integrity": integrity}


def chapter_numbers(value: str) -> list[int]:
    numbers = set()
    for part in value.split(","):
        limits = part.strip().split("-")
        if len(limits) == 1:
            numbers.add(int(limits[0]))
        elif len(limits) == 2:
            start, stop = map(int, limits)
            if stop < start or stop - start > 1000:
                raise ValueError("Invalid chapter range")
            numbers.update(range(start, stop + 1))
        else:
            raise ValueError("Use chapter numbers/ranges such as 1,3-5")
    if not numbers or min(numbers) < 1 or max(numbers) > 9999:
        raise ValueError("Chapters must be between 1 and 9999")
    return sorted(numbers)


def book_context(book_id: str, settings: Settings, root: Path, work: Path) -> StageContext:
    book = Catalog(work).get(book_id)
    paths = BookPaths(work, book_id)
    ctx = StageContext(settings, paths, StateStore(paths),
                       paths.path(f"source/book.{book['source_type']}"), book["source_hash"],
                       book["title"], book["series_id"], book["volume"])
    ctx.root = root
    return ctx


def process_book(book_id: str, settings: Settings, root: Path, work: Path, *,
                 chapters: str = "1", action: str = "translate", explicit: bool = False,
                 services=None, cancel_check=None) -> dict:
    """Shared synchronous dispatch; the queue worker will call this same function."""
    from contextlib import nullcontext
    from lnab.services.factory import ServicePool
    from lnab.stages.s6_translate import refresh_translation_identity, translate_chapter
    from lnab.cache import BlockedWork

    numbers = chapter_numbers(chapters)
    work = work.expanduser().resolve()
    with library_lock(work):
        ctx = book_context(book_id, settings, root, work)
        ctx.cancel_check = cancel_check or (lambda: None)
        results = {}
        with (nullcontext(services) if services is not None else ServicePool(settings, root, work)) as pool:
            ctx.services = pool
            for index, number in enumerate(numbers):
                ctx.cancel_check()
                try:
                    refresh_translation_identity(ctx, number)
                    result = {}
                    if action in ("translate", "run", "resume"):
                        result = translate_chapter(ctx, number, explicit=explicit)
                    if action in ("tts", "export", "run", "resume"):
                        head = ctx.state.head(number)
                        if action in ("run", "resume") and (
                                not head or head["approved"] != head["revision"]):
                            results[number] = result | {"awaiting_approval": True}
                            continue
                        if action != "export":
                            from lnab.stages.s7_speech_prep import prepare_chapter
                            from lnab.stages.s8_tts import synthesize_chapter
                            result["speech"] = prepare_chapter(ctx, number, explicit=explicit).model_dump()
                            result["tts"] = synthesize_chapter(ctx, number, explicit=explicit)
                        if action != "tts":
                            from lnab.stages.s9_export import export_chapter
                            result["export"] = export_chapter(ctx, number, explicit=explicit)
                    if action not in ("translate", "tts", "export", "run", "resume"):
                        raise ValueError("Unknown processing action")
                    results[number] = result
                except Exception as exc:
                    for later in numbers[index + 1:]:
                        ctx.state.set_status(f"ch{later:03d}", "translate", "BLOCKED",
                                             f"Chapter {number} failed: {exc}")
                    if isinstance(exc, BlockedWork):
                        raise
                    raise
        return {"book_id": book_id, "chapters": results}


def review_book(book_id: str, chapter: int, settings: Settings, root: Path, work: Path,
                *, operation: str = "show") -> dict:
    from lnab.revisions import approve, import_edits, review_status
    if operation not in ("show", "import", "approve"):
        raise ValueError("Review operation must be show, import or approve")
    with library_lock(work):
        ctx = book_context(book_id, settings, root, work)
        if operation != "import":
            from lnab.stages.s6_translate import refresh_translation_identity
            refresh_translation_identity(ctx, chapter)
        return {"book_id": book_id, **{
            "show": review_status, "import": import_edits, "approve": approve
        }[operation](ctx, chapter)}
