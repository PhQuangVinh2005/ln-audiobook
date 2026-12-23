"""Library operations shared by CLI and the future thin UI."""
import json
from pathlib import Path
import re
import shutil

from lnab.catalog import Catalog
from lnab.config import Settings, resolve
from lnab.models import BookManifest, StructureResult
from lnab.runner import StageContext, run_text_pipeline
from lnab.state import StateStore
from lnab.storage import (ArtifactConflict, BookPaths, atomic_copy, atomic_write,
                          file_hash, json_text, library_lock, validate_id)


def manage_secrets(root, operation, *, name=None, value=None, secrets_path=None):
    """Shared CLI/UI boundary; only masked statuses leave read/list operations."""
    from dataclasses import asdict
    from lnab.secrets import SecretStore
    from lnab.providers.registry import load_registry
    store = SecretStore(secrets_path or root / "config/local.secrets.yaml")
    if operation == "set":
        store.set_secret(name, value)
        return {"name": name, "saved": True}
    if operation == "unset":
        return {"name": name, "removed": store.unset_secret(name)}
    if operation != "list":
        raise ValueError("Unknown secret operation")
    data = load_registry(root / "config/models.yaml")
    names = {m.key_env for m in data.models if m.key_env}
    names.update(p.api_key_env for p in getattr(data, "speech", {}).values())
    names.add("HF_TOKEN")  # Gated model-asset provider, also managed by the UI/CLI.
    return [asdict(s) for s in store.list_secret_statuses(sorted(names))]


def update_local_overrides(root, changes):
    """Future UI calls this, then reloads settings/registry at the render boundary."""
    from lnab.config import normalize_rhythm_layer
    from lnab.local_config import LocalOverrides, deep_merge
    import yaml
    defaults = normalize_rhythm_layer(yaml.safe_load((root / "config/default.yaml").read_text()))
    def validate(data):
        Settings.model_validate(deep_merge(defaults, normalize_rhythm_layer(data)))
        if "registry" in data:
            from lnab.providers.registry import Registry
            registry = yaml.safe_load((root / "config/models.yaml").read_text())
            overlay = data["registry"]
            if set(overlay) - {"models", "speech", "roles", "services"}:
                raise ValueError("Unknown registry override")
            if "models" in overlay:
                changes = overlay["models"]
                if not isinstance(changes, dict) or set(changes) - {m["id"] for m in registry["models"]}:
                    raise ValueError("Registry overrides require existing model IDs")
                registry["models"] = [deep_merge(m, changes.get(m["id"], {})) for m in registry["models"]]
            for key in set(overlay) - {"models"}:
                registry[key] = deep_merge(registry.get(key, {}), overlay[key])
            Registry.model_validate(registry)
    return LocalOverrides(root / "config/local.yaml").update(
        changes, validate=validate, normalize=normalize_rhythm_layer)


def bridge_book(book_id: str, settings: Settings, root: Path, work: Path, *,
                 chapters: str = "1-10") -> dict:
    """Adopt verified V3.2/V3.4 candidates as unapproved chapter revisions."""
    from lnab.bridge import bridge_chapter
    from lnab.migration import require_ready
    numbers = chapter_numbers(chapters)
    work = work.expanduser().resolve()
    with library_lock(work):
        ctx = book_context(book_id, settings, root, work)
        require_ready(ctx)
        results = {}
        for number in numbers:
            ctx.cancel_check()
            missing = ctx.paths.path(f"segments/ch{number:03d}.json")
            if not missing.is_file():
                raise ValueError(f"Unknown chapters: {[number]}")
            results[number] = bridge_chapter(ctx, number)
        return {"book_id": book_id, "chapters": results}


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


def run_glossary_experiment(book_id, settings, root, work, *, run_id, operation="run",
                            chapters="1-3", services=None):
    from lnab.glossary_run import execute
    return execute(book_id, settings, root, work, run_id=run_id, operation=operation,
                   chapters=chapters, services=services)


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
                "note": "Reviewed chapter structure frozen; use explicit migrate for rich-source changes"}
        results = run_text_pipeline(ctx)
        manifest = BookManifest.model_validate_json(paths.path("book.json").read_text())
        catalog.register(book_id, manifest.title, digest, manifest.source_type, series_id, volume)
        return {"book_id": book_id, "root": str(paths.root),
                "stages": {name: result.model_dump() for name, result in results.items()}}


def list_books(work: Path) -> list[dict]:
    return Catalog(work).list_books() if (work / "library.db").is_file() else []


def measure_local_service(settings, root, work, *, model_id, context, attempt_id):
    from lnab.services.measurement import measure
    if context not in (32768, 24576, 16384):
        raise ValueError("Use 32k, 24k or 16k for the q8_0 measurement")
    validate_id(attempt_id)
    return measure(settings, root, work/"v3.1/profiles"/attempt_id,
                   model_id=model_id, context=context)


def freeze_fixed_evaluation(book_id, settings, root, work, targets):
    from lnab.translation.fixed_eval import freeze
    from lnab.translation.frozen_source import book_context as saved_book_context
    with library_lock(work):
        ctx = saved_book_context(book_id, settings, root, work)
        return freeze(ctx, work, work/"v3.1/frozen", targets)


def run_fixed_evaluation(settings, root, work, *, run_id, model_id, context):
    from lnab.context_benchmark import BenchStore
    from lnab.providers.registry import Budget, load_registry
    from lnab.services.factory import ServicePool
    from lnab.services.manager import MemorySampler
    from lnab.services.measurement import configured_profile
    from lnab.translation.fixed_eval import adapter_gate, run
    if run_id not in {"R0", "R0b", "R1"} or context not in (32768, 24576, 16384):
        raise ValueError("Only the approved R0/R0b/R1 and 32k/24k/16k profiles are supported")
    phase = work/"v3.1"
    if run_id == "R0b" and not (phase/"runs/R0/result.json").is_file():
        raise ValueError("Run R0 before R0b")
    if run_id == "R1":
        controls = [BenchStore(phase/"runs"/name).read("result.json") for name in ("R0", "R0b")]
        if not all(controls):
            raise ValueError("Complete R0 and R0b before R1")
        gate = adapter_gate(*controls)
        atomic_write(phase/"adapter-gate.json", json_text(gate))
        if not gate["passed"]:
            raise ValueError("R0/R0b adapter gate failed; R1 is blocked")
    registry = load_registry(root/settings.models_registry)
    selection_path = phase/"selection.json"
    if not selection_path.is_file():
        raise ValueError("Measure and select a safe local profile before fixed evaluation")
    selection = json.loads(selection_path.read_text())
    if selection["context"] != context or selection["minimum_free_mib"] < 700 or selection["kv"] != "q8_0":
        raise ValueError("Evaluation must use the measured safe q8_0 selection")
    if registry.entry(model_id).provider == "local_openai":
        registry, _, spec = configured_profile(registry, model_id, context)
        spec.schema_format = "llama_legacy"
    else:
        # Isolated experimental copy ONLY. The on-disk legacy entry stays byte-identical.
        model = registry.entry(model_id)
        model.context_size = context
        model.profile.update(cache_k="q8_0", cache_v="q8_0")
    if run_id != "R0":
        prior = BenchStore(phase/"runs"/("R0" if run_id == "R0b" else "R0b")).read("result.json")
        if prior["budget"] != Budget.from_model(registry.entry(model_id)).__dict__:
            raise ValueError("Control/model context, max_output and budgets must match exactly")
    run_folder = phase/"runs"/run_id
    with ServicePool(settings, root, run_folder) as pool:
        # Sampling does not launch a model, including on a guarded cached resume.
        with MemorySampler(lambda: pool.service.process.pid if pool.service and pool.service.process else None) as sampler:
            result = run(settings, root, work, phase/"frozen", run_folder, registry, model_id, pool)
            process = pool.service.process.pid if pool.service and pool.service.process else None
            if process:
                memory = sampler.report(process)
                atomic_write(run_folder/"memory.json", json_text(memory))
                atomic_write(run_folder/"startup.json", json_text({
                    "load_seconds": pool.service.load_seconds, "baseline": pool.service.before,
                    "argv": pool.service.args}))
    return result


def get_status(work: Path, book_id: str, *, settings=None, root=None) -> dict:
    validate_id(book_id)
    if not (work / "library.db").is_file():
        raise ValueError("Library is empty; import a book first")
    book = Catalog(work).get(book_id)
    paths = BookPaths(work, book_id)
    state = StateStore(paths)
    integrity = []
    if settings is not None and root is not None:
        from lnab.stages.s6_translate import refresh_translation_identity
        ctx = book_context(book_id, settings, root, work, verify_source=False)
        for job in state.jobs():
            if job["stage"] == "translate" and job["chapter"]:
                head = state.head(job["chapter"])
                if head and head["pending"]:
                    continue  # A progress read must not materialize the worker's revision.
                try:
                    refresh_translation_identity(ctx, job["chapter"])
                    from lnab.stages.s8_tts import refresh_audio_identity
                    refresh_audio_identity(ctx, job["chapter"])
                except (OSError, ValueError, ArtifactConflict) as exc:
                    integrity.append(f"ch{job['chapter']:03d}: {exc}")
    try:
        state.verify_artifacts()
    except ArtifactConflict as exc:
        integrity.append(str(exc))
    integrity.extend(f"Missing artifact: {path}; use A1 ingest or explicit A2 stage repair"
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
                             "vietnamese": f"text/ch{chapter.chapter:03d}.vi.md"
                             if paths.path(f"text/ch{chapter.chapter:03d}.vi.md").is_file() else None,
                             "revision": head["revision"] if head else None,
                             "approved": bool(head and head["revision"] == head["approved"])})
        warnings = structure.flags
    jobs = state.jobs()
    for job in jobs:
        result = json.loads(job["result_json"] or "{}")
        job["counts"] = result.get("counts", {})
        job["warnings"] = result.get("warnings", [])
        job["progress"] = json.loads(job.get("progress_json") or "{}")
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


def book_context(book_id: str, settings: Settings, root: Path, work: Path, *,
                 verify_source=True) -> StageContext:
    book = Catalog(work).get(book_id)
    paths = BookPaths(work, book_id)
    source = paths.path(f"source/book.{book['source_type']}")
    if verify_source and (not source.is_file() or file_hash(source) != book["source_hash"]):
        raise ArtifactConflict("Managed source is missing or modified; no inference was started")
    ctx = StageContext(settings, paths, StateStore(paths),
                       source, book["source_hash"],
                       book["title"], book["series_id"], book["volume"])
    ctx.root = root
    return ctx


def process_book(book_id: str, settings: Settings, root: Path, work: Path, *,
                  chapters: str = "1", action: str = "translate", explicit: bool = False,
                  services=None, cancel_check=None, model_roles=(), model_windows=(),
                  model_run_id=None, model_cost_cap=None, run_id=None, rhythm_overrides=None) -> dict:
    """Shared synchronous dispatch; the queue worker will call this same function."""
    from contextlib import ExitStack, nullcontext
    from lnab import tracing
    from lnab.revisions import BRIDGE_SOURCES, require_approval, revision_source
    from lnab.services.factory import ServicePool
    from lnab.stages.s6_translate import refresh_translation_identity, translate_chapter
    numbers = chapter_numbers(chapters)
    if rhythm_overrides:
        rhythm = settings.tts.rhythm.overridden(rhythm_overrides)
        settings = settings.model_copy(update={"tts": settings.tts.model_copy(update={"rhythm": rhythm})})
    work = work.expanduser().resolve()
    with library_lock(work):
        ctx = book_context(book_id, settings, root, work)
        trace_stack = ExitStack()
        if action in ("tts", "export", "run", "resume"):
            from datetime import datetime, timezone
            chosen_run = run_id or f"t3-{action}-{book_id}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}"
            trace = tracing.Trace(work, chosen_run, book=book_id)
            trace_stack.enter_context(trace.active())
            tracing.emit("run_start", total_chapters=len(numbers))
        try:
            from lnab.migration import require_ready
            require_ready(ctx)
            missing = [n for n in numbers if not ctx.paths.path(f"segments/ch{n:03d}.json").is_file()]
            if missing:
                raise ValueError(f"Unknown chapters: {missing}")
            ctx.cancel_check = cancel_check or (lambda: None)
            results = {}
            with (nullcontext(services) if services is not None else ServicePool(settings, root, work)) as pool:
                ctx.services = pool
                from lnab.providers.router import ModelRouter
                ctx.models = ModelRouter(settings, root, work, pool, overrides=model_roles,
                    window_overrides=model_windows, run_id=model_run_id, cost_cap=model_cost_cap, legacy=True)
                if action not in ("translate", "tts", "export", "run", "resume"):
                    raise ValueError("Unknown processing action")
                for index, number in enumerate(numbers):
                    ctx.cancel_check()
                    head = ctx.state.head(number)
                    source = revision_source(ctx, number, head["revision"]) if head else None
                    bridged = (source or {}).get("kind") in BRIDGE_SOURCES
                    translate = action == "translate" or (action in ("run", "resume") and not bridged)
                    if translate:
                        from lnab.migration import require_legacy_source
                        require_legacy_source(ctx, number)
                    refresh_translation_identity(ctx, number)
                    results[number] = {}
                    if translate:
                        try:
                            results[number] = translate_chapter(ctx, number, explicit=explicit)
                        except Exception as exc:
                            for later in numbers[index + 1:]:
                                ctx.state.set_status(f"ch{later:03d}", "translate", "BLOCKED",
                                                     f"Chapter {number} failed: {exc}")
                            raise
                ready = []
                if action in ("tts", "export", "run", "resume"):
                    for number in numbers:
                        head = ctx.state.head(number)
                        if action in ("run", "resume") and (
                                not head or head["approved"] != head["revision"]):
                            results[number]["awaiting_approval"] = True
                        else:
                            require_approval(ctx, number)
                            ready.append(number)
                    from lnab.stages.s8_tts import refresh_audio_identity
                    for number in ready:
                        refresh_audio_identity(ctx, number)
                # Stage-major batching keeps TTS/model resident across chapters.
                if action != "export" and ready:
                    from lnab.stages.s7_speech_prep import prepare_chapter
                    from lnab.stages.s8_tts import require_voice, synthesize_chapter
                    from lnab.services.tts_adapters import require_engine, tts_identity, tts_session
                    require_voice(settings.tts)
                    require_engine(settings.tts)
                    tts_identity(settings, root)
                    for number in ready:
                        ctx.cancel_check()
                        with tracing.span("speech", chapter=number, unit=f"ch{number:03d}"):
                            results[number]["speech"] = prepare_chapter(ctx, number, explicit=explicit).model_dump()
                    with ExitStack() as sessions:
                        adapter = getattr(ctx, "tts_adapter", None)

                        def get_adapter():
                            nonlocal adapter
                            if adapter is None:
                                if hasattr(pool, "close"):
                                    pool.close()
                                adapter = sessions.enter_context(tts_session(
                                    settings, root, ctx.paths.path("tts/runtime")))
                            return adapter

                        for number in ready:
                            ctx.cancel_check()
                            with tracing.span("tts", chapter=number, unit=f"ch{number:03d}"):
                                results[number]["tts"] = synthesize_chapter(
                                    ctx, number, explicit=explicit, get_adapter=get_adapter)
                if action != "tts" and ready:
                    from lnab.stages.s9_export import export_book, export_chapter
                    if hasattr(pool, "close"):
                        pool.close()  # Export is CPU-only; release the GPU first.
                    if len(ready) == 1:
                        number = ready[0]
                        ctx.cancel_check()
                        with tracing.span("export", chapter=number, unit=f"ch{number:03d}"):
                            results[number]["export"] = export_chapter(ctx, number, explicit=explicit)
                    else:
                        ctx.cancel_check()
                        with tracing.span("export", unit="book"):
                            book_export = export_book(ctx, ready, explicit=explicit)
                        for number in ready:
                            results[number]["export"] = {
                                "cached": book_export.get("cached", False),
                                "m4b": book_export["m4b"], "srt": book_export["srt"],
                                "vtt": book_export["vtt"], "book_export": True}
                if action in ("tts", "export", "run", "resume"):
                    tracing.emit("run_end", status="done")
            return {"book_id": book_id, "chapters": results}
        except BaseException:
            if action in ("tts", "export", "run", "resume"):
                tracing.emit("run_end", status="failed")
            raise
        finally:
            trace_stack.close()


def review_book(book_id: str, chapter: int, settings: Settings, root: Path, work: Path,
                *, operation: str = "show") -> dict:
    from lnab.revisions import approve, import_edits, review_status
    if operation not in ("show", "import", "approve"):
        raise ValueError("Review operation must be show, import or approve")
    with library_lock(work):
        ctx = book_context(book_id, settings, root, work)
        from lnab.migration import require_ready
        require_ready(ctx)
        if operation != "import":
            from lnab.stages.s6_translate import refresh_translation_identity
            refresh_translation_identity(ctx, chapter)
        return {"book_id": book_id, **{
            "show": review_status, "import": import_edits, "approve": approve
        }[operation](ctx, chapter)}


def edit_segments(book_id: str, chapter: int, settings: Settings, root: Path, work: Path,
                  changes: dict[str, str], *, base_revision: str | None = None) -> dict:
    """Edit reading text in place, through the same marked-Markdown import used for hand edits."""
    from lnab.migration import require_ready
    from lnab.revisions import import_edits, load_chapter, markdown
    with library_lock(work):
        ctx = book_context(book_id, settings, root, work)
        require_ready(ctx)
        current = load_chapter(ctx, chapter)
        head = ctx.state.head(chapter)
        if base_revision and (not head or head["revision"] != base_revision):
            raise ArtifactConflict("This chapter changed since the page was loaded; reload before editing")
        unknown = set(changes) - {s.id for s in current.segments}
        if unknown or not changes:
            raise ValueError(f"Unknown or missing segment IDs: {sorted(unknown)}")
        clean = {sid: text.strip() for sid, text in changes.items()}
        if any(not text or "<!--" in text or "-->" in text for text in clean.values()):
            raise ValueError("Edited text must not be empty or contain comment markers")
        relative = f"text/ch{chapter:03d}.vi.md"
        ctx.state.verify_file(relative)  # Hand edits not imported yet are never mixed in or overwritten.
        path = ctx.paths.path(relative)
        original = path.read_text(encoding="utf-8")
        for segment in current.segments:
            segment.text_vi = clean.get(segment.id, segment.text_vi)
        atomic_write(path, markdown(current, "vi"))
        try:
            return {"book_id": book_id, **import_edits(ctx, chapter)}
        except BaseException:
            if ctx.state.head(chapter) == head:
                atomic_write(path, original)
            raise


def set_sentence_tempo(book_id: str, chapter: int, settings: Settings, root: Path, work: Path,
                       chunk_id: str, tempo: float | None) -> dict:
    """Speed of one spoken sentence, relative to the book speed; heard after the next export."""
    from lnab.audio.tempo import set_override
    with library_lock(work):
        ctx = book_context(book_id, settings, root, work, verify_source=False)
        manifest = ctx.paths.path(f"tts/ch{chapter:03d}/manifest.json")
        if not manifest.is_file():
            raise ValueError("This chapter has no synthesized speech yet")
        return set_override(ctx.paths, chapter, json.loads(manifest.read_text())["audio"], chunk_id, tempo)


def edit_knowledge(book_id: str, settings: Settings, root: Path, work: Path, operation: str, **values) -> None:
    """One explicit user decision about people, address or terms. Applies to later translation only."""
    from lnab.glossary import edit
    operations = {"address": edit.set_address, "character": edit.set_character,
                  "term": edit.set_term, "remove_term": edit.remove_term}
    if operation not in operations:
        raise ValueError(f"Unknown knowledge operation: {operation}")
    with library_lock(work):  # Refused while a translation runs: its knowledge must stay fixed.
        ctx = book_context(book_id, settings, root, work, verify_source=False)
        if not ctx.series_id:
            raise ValueError("Sách này chưa thuộc bộ nào nên chưa có danh sách nhân vật")
        if operation in {"address", "character"}:
            values["volume"] = ctx.volume or 1
        operations[operation](work / "series" / ctx.series_id, **values)


def submit_job(book_id: str, settings: Settings, root: Path, work: Path, *,
               chapters="1", action="run", explicit=False, idempotency_key=None) -> dict:
    from lnab.queue import Queue
    from lnab.revisions import load_chapter
    if action not in ("run", "resume", "translate", "tts", "export"):
        raise ValueError("Unsupported queued action")
    ctx = book_context(book_id, settings, root, work)
    from lnab.migration import require_ready
    require_ready(ctx)
    inputs, sources, targets = {}, {}, {}
    for number in chapter_numbers(chapters):
        chapter = load_chapter(ctx, number)
        previous = ctx.paths.path(f"summaries/ch{number - 1:03d}.md")
        inputs[number] = {
            "source": [{"id": s.id, "text": s.text_en} for s in chapter.segments],
            "revision": ctx.state.head(number),
            "previous_summary": file_hash(previous) if previous.is_file() else None}
        from lnab.storage import data_hash
        sources[str(number)] = data_hash(source_fingerprint(chapter))
        if action in ("tts", "export"):
            from lnab.revisions import require_approval
            targets[str(number)] = require_approval(ctx, number)
    from lnab.storage import data_hash
    request = {"action": action, "chapters": chapters, "explicit": explicit,
               "settings": settings.model_dump(), "root": str(root.resolve()),
               "submission_inputs": data_hash(inputs), "source_inputs": sources,
               "target_revisions": targets,
               "policy_files": queued_policy_fingerprint(settings, root)}
    result = Queue(work).submit(book_id, request, idempotency_key)
    return {key: result[key] for key in ("id", "status", "idempotency_key", "duplicate")}


def queued_policy_fingerprint(settings, root):
    from lnab.stages import s6_translate, s7_speech_prep, s8_tts, s9_export
    paths = {name: root / f"config/prompts/{name}.md" for name in ("translate", "summarize")}
    paths["style"] = root / "config/style.yaml"
    paths["glossary"] = resolve(root, settings.translate.glossary)
    paths["reference"] = (resolve(root, settings.tts.reference)
                          if settings.tts.enable_clone and settings.tts.reference else None)
    return {name: (file_hash(path) if path and path.is_file() else None) for name, path in paths.items()} | {
        "stage_versions": {"translate": s6_translate.STAGE_VERSION,
                           "summary": s6_translate.SUMMARY_VERSION,
                           "speech": s7_speech_prep.STAGE_VERSION,
                           "tts": s8_tts.STAGE_VERSION, "export": s9_export.STAGE_VERSION}}


def validate_queued_inputs(book_id, settings, root, work, request):
    from lnab.cache import StaleWork
    from lnab.models import ChapterRecord
    from lnab.storage import data_hash
    from lnab.volume_run import policy_fingerprint
    expected_policy = policy_fingerprint(root) if request["action"] == "volume_text" else queued_policy_fingerprint(settings, root)
    if request.get("policy_files") != expected_policy:
        raise StaleWork("Queued policy/stage-version fingerprint changed; submit a new explicit request")
    ctx = book_context(book_id, settings, root, work)
    for number, expected in request.get("source_inputs", {}).items():
        chapter = ChapterRecord.model_validate_json(
            ctx.paths.path(f"segments/ch{int(number):03d}.json").read_text())
        actual = data_hash(source_fingerprint(chapter))
        if actual != expected:
            raise StaleWork(f"Queued chapter {number} English source changed; submit a new request")
    for number, expected in request.get("target_revisions", {}).items():
        head = ctx.state.head(int(number))
        if not head or head["revision"] != expected or head["approved"] != expected:
            raise StaleWork(f"Queued audio chapter {number} approval/revision changed; submit a new request")


def cancel_job(work: Path, identifier: str) -> dict:
    from lnab.queue import Queue
    result = Queue(work).cancel(identifier)
    return {key: result[key] for key in ("id", "status", "cancel_requested")}


def list_jobs(work: Path, book_id=None) -> list[dict]:
    from lnab.queue import Queue
    if not (work / "library.db").exists():
        return []
    return [{key: row[key] for key in ("id", "book", "status", "attempt", "heartbeat", "error",
                                     "cancel_requested")} for row in Queue(work).list(book_id)]


def work_jobs(work: Path, *, once=False, drain=False, run_id=None) -> dict:
    from lnab.worker import run_worker
    return run_worker(work, once=once, drain=drain, run_id=run_id)


def submit_volume_text(book_id, settings, root, work, *, run_id, regenerate=False, chapters=None,
                       model_roles=(), model_run_id=None, model_cost_cap=None):
    from lnab.queue import Queue
    from lnab.volume_run import archive, policy_fingerprint, volume_models
    from lnab.translation.frozen_source import book_context as saved_book
    from lnab.providers.safety import CostLedger, require_consent
    from lnab.storage import data_hash
    validate_id(run_id)
    _, remote = volume_models(settings, root, model_roles)
    if bool(model_run_id) != (model_cost_cap is not None):
        raise ValueError("--model-run-id and --model-cost-cap go together")
    if remote:
        if not model_run_id:
            raise ValueError("API roles require --model-run-id and --model-cost-cap; nothing was queued")
        CostLedger(work, model_run_id, model_cost_cap)  # Validates the cap against any durable ledger.
        for model in remote:
            if not model.verified:
                raise ValueError("API model metadata/capabilities/prices must be verified before use")
            require_consent(work / "model-permissions.json", model)  # Never recorded automatically.
    with library_lock(work):
        ctx = saved_book(book_id, settings, root, work)
        from lnab.models import ChapterRecord
        chapters_hash = {}
        for path in ctx.paths.path("segments").glob("ch*.json"):
            chapter = ChapterRecord.model_validate_json(path.read_text())
            chapters_hash[str(chapter.chapter)] = data_hash(source_fingerprint(chapter))
        selected = chapter_numbers(chapters) if chapters else sorted(map(int, chapters_hash))
        if not set(map(str, selected)) <= set(chapters_hash):
            raise ValueError("--chapters names a chapter that is not in this book")
        archive(root, work, book_id)
        request = {"action": "volume_text", "explicit": regenerate, "run_id": run_id,
            "settings": settings.model_dump(), "root": str(root.resolve()),
            "source_inputs": chapters_hash, "policy_files": policy_fingerprint(root),
            "chapters": ",".join(map(str, selected))}
        extra = {k: v for k, v in {"model_roles": list(model_roles), "model_run_id": model_run_id,
                                   "model_cost_cap": model_cost_cap and str(model_cost_cap)}.items() if v}
        request.update(extra)
        # A later explicit resume after a legitimate policy/source change is a
        # NEW request; keep the same private run/event stream but never reuse a
        # stale idempotency key or mutate the historical job row.
        key = "volume-text-" + run_id + "-" + data_hash(
            [request["policy_files"], request["source_inputs"],
             *([{"chapters": request["chapters"], **extra}] if chapters or extra else [])])[:16]
        job = Queue(work).submit(book_id, request, idempotency_key=key)
        atomic_write(work/"runs"/run_id/"job.json", json_text({
            "id": job["id"], "run_id": run_id, "book": book_id, "remote": bool(remote)}))
        return {key: job[key] for key in ("id", "status", "duplicate")}


def control_volume_run(work, run_id, operation):
    from lnab.queue import Queue
    from lnab.catalog import connect
    validate_id(run_id)
    folder = work/"runs"/run_id
    job = json.loads((folder/"job.json").read_text())
    queue = Queue(work)
    if operation == "pause":
        atomic_write(folder/"pause", "requested\n")
    elif operation == "resume":
        row = queue.get(job["id"])
        if row["status"] == "RUNNING":
            raise ValueError("Wait for safe pause before resume")
        if row["status"] == "DONE":
            return {"id": job["id"], "status": "DONE", "cached": True}
        # A control marker, not a user data file; never delete user artifacts.
        atomic_write(folder/"pause", "resumed\n")
        with connect(queue.path) as db:
            db.execute("UPDATE queue_jobs SET status='QUEUED',cancel_requested=0,error=NULL WHERE id=?", (job["id"],))
    else:
        raise ValueError("Use pause or resume")
    return queue.get(job["id"])


def diagnose(settings, root, *, probe_only=False):
    from lnab.doctor import run_doctor
    return run_doctor(settings, root, probe_only=probe_only)


def source_fingerprint(chapter):
    return {"schema_version": chapter.schema_version, "segments": [
        {"id": s.id, "text": s.text_en, "styles": [r.model_dump() for r in s.styles]}
        for s in chapter.segments]}


def migrate_book(book_id: str, settings: Settings, root: Path, work: Path, *,
                 chapters="1-3", operation="dry-run", migration_id=None) -> dict:
    """Explicit local migration operations. Never load inference services."""
    from lnab import migration
    if operation not in {"dry-run", "apply", "rollback", "show"}:
        raise ValueError("Migration operation must be dry-run, apply, rollback or show")
    numbers = chapter_numbers(chapters)
    work = work.expanduser().resolve()
    with library_lock(work):
        ctx = book_context(book_id, settings, root, work)
        if operation == "dry-run":
            result = migration.prepare(ctx, numbers)
        else:
            if not migration_id:
                raise ValueError("--migration-id is required")
            plan = migration._read(ctx, migration_id)
            if numbers != plan["chapters"]:
                raise ArtifactConflict("Requested chapters differ from the migration snapshot")
            result = {"apply": migration.apply, "rollback": migration.rollback,
                      "show": migration.summary}[operation](ctx, migration_id)
        return {"book_id": book_id, **result}


def inspect_context_runtime(settings, root, work):
    from lnab.services.manager import gpu_lock
    from lnab.services.profiles import inspect_runtime
    with gpu_lock():
        return inspect_runtime(settings, root, work / "v5/runtime")


def benchmark_context(settings, root, work, *, repeats=2, fresh=False, thinking=True):
    from lnab.context_benchmark import run_benchmark
    work = work.expanduser().resolve()
    with library_lock(work):
        return run_benchmark(settings, root, work, repeats=repeats, fresh=fresh, thinking=thinking)


def select_context_profile(work, run_id, context):
    from lnab.context_benchmark import select_profile
    with library_lock(work):
        return select_profile(work, run_id, context)


def selected_context_profile(work):
    from lnab.context_benchmark import load_selection
    return load_selection(work)


def analyze_book(book_id: str, settings: Settings, root: Path, work: Path, *,
                  chapters="1-3", action="run", explicit=False, services=None, cancel_check=None,
                  model_roles=(), model_windows=(), model_run_id=None, model_cost_cap=None,
                  generate_check=True):
    """V2 only: English P1/E1/P2. No translation, approval or audio."""
    from contextlib import nullcontext
    from datetime import datetime, timezone
    from lnab.cache import StaleWork
    from lnab.services.factory import ServicePool
    from lnab.translation.pipeline import run
    work = work.expanduser().resolve()
    with library_lock(work):
        ctx = book_context(book_id, settings, root, work)
        ctx.cancel_check = cancel_check or (lambda: None)
        ctx.v2_calls, ctx.v2_active = 0, None
        selection = selected_context_profile(work) if action != "scenes" else None
        logs = work / "v2-services" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        try:
            with nullcontext(services) if services is not None else ServicePool(settings, root, logs) as pool:
                ctx.services = pool
                from lnab.providers.router import ModelRouter
                ctx.models = ModelRouter(settings, root, work, pool, overrides=model_roles,
                    window_overrides=model_windows, run_id=model_run_id, cost_cap=model_cost_cap)
                ctx.models.cancel_check = ctx.cancel_check
                result = run(ctx, chapter_numbers(chapters), selection, work, action=action, explicit=explicit,
                             generate_check=generate_check)
                return {**result, "model_calls_this_run": ctx.v2_calls, "service_logs": str(logs)}
        except BaseException as exc:
            if ctx.v2_active and not isinstance(exc, StaleWork):
                ctx.state.fail(*ctx.v2_active, f"{type(exc).__name__}: {exc}")
            raise


def translate_literary(book_id: str, settings: Settings, root: Path, work: Path, *,
                      chapters="1-3", explicit=False, services=None, cancel_check=None):
    """V3 saved P2 -> separate literary candidates. No approval, audio or P2 calls."""
    from contextlib import nullcontext
    from datetime import datetime, timezone
    from lnab.cache import StaleWork
    from lnab.providers.router import ModelRouter
    from lnab.services.factory import ServicePool
    from lnab.translation.literary import run
    work = work.expanduser().resolve()
    with library_lock(work):
        ctx = book_context(book_id, settings, root, work)
        ctx.cancel_check = cancel_check or (lambda: None)
        ctx.v2_calls, ctx.v2_active = 0, None
        logs = work / "v3-services" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        heads = {n: ctx.state.head(n) for n in chapter_numbers(chapters)}
        try:
            with nullcontext(services) if services is not None else ServicePool(settings, root, logs) as pool:
                ctx.services = pool
                ctx.models = ModelRouter(settings, root, work, pool)
                result = run(ctx, chapter_numbers(chapters), work, explicit=explicit)
                if heads != {n: ctx.state.head(n) for n in heads}:
                    raise RuntimeError("V3 unexpectedly changed a reading head")
                return {**result, "model_calls_this_run": ctx.v2_calls, "service_logs": str(logs)}
        except BaseException as exc:
            if ctx.v2_active and not isinstance(exc, StaleWork):
                ctx.state.fail(*ctx.v2_active, f"{type(exc).__name__}: {exc}")
            raise


def score_attribution(path: Path, *, complete=False):
    """Read user ticks only; never mutate knowledge, revisions or approvals."""
    from lnab.translation.attribution import score
    return score(path.expanduser().resolve(), complete=complete)


def preserve_analysis_before_regeneration(book_id: str, settings: Settings, root: Path, work: Path, *,
                                          phase="v2.1"):
    """Versioned private snapshot; old pass directories remain in place."""
    import json
    import sqlite3
    from lnab.storage import ArtifactConflict, atomic_write, file_hash, json_text
    work = work.expanduser().resolve()
    with library_lock(work):
        ctx = book_context(book_id, settings, root, work)
        if phase not in {"v2.1", "v2.2", "v2.3", "v2.4"}:
            raise ValueError("Unsupported analysis snapshot phase")
        destination = work / phase / "before"
        manifest_path = destination / "manifest.json"
        if manifest_path.exists():
            manifest = json.loads(manifest_path.read_text())
            if manifest["book_id"] != book_id:
                raise ArtifactConflict(f"{phase} before snapshot belongs to another book")
            for name, digest in manifest["old_analysis"].items():
                if file_hash(ctx.paths.root / name) != digest:
                    raise ArtifactConflict(f"Previous V2 output changed: {name}")
            return str(manifest_path)
        series = work / "series" / ctx.series_id
        for name in ("attribution-check.md", "attribution-check.json"):
            path = work / "v2" / name
            if path.exists() and not (destination / name).exists():
                atomic_write(destination / name, path.read_bytes())
        archived = {}
        for path in series.rglob("*"):
            if not path.is_file() or path.suffix in {".db", ".db-wal", ".db-shm"}:
                continue
            relative = path.relative_to(series)
            target = destination / "series" / relative
            if target.exists() and file_hash(target) != file_hash(path):
                raise ArtifactConflict(f"Interrupted before snapshot conflicts: {relative}")
            if not target.exists():
                atomic_write(target, path.read_bytes())
            archived[str(relative)] = file_hash(target)
        database = destination / "state.db"
        database.parent.mkdir(parents=True, exist_ok=True)
        if not database.exists():
            with sqlite3.connect(ctx.state.path) as src, sqlite3.connect(database) as dst:
                src.backup(dst)
        analysis = {str(p.relative_to(ctx.paths.root)): file_hash(p)
                    for p in ctx.paths.path("analysis/v2").rglob("*") if p.is_file()}
        atomic_write(manifest_path, json_text({
            "book_id": book_id, "old_analysis": analysis, "series_snapshot": archived,
            "heads": {str(n): ctx.state.head(n) for n in range(1, 11)},
            "jobs": ctx.state.jobs()}))
        return str(manifest_path)


def create_attribution_gold(book_id, settings, root, work, corrections, *, exclusions=(), equivalences=None):
    from lnab.glossary.store import KnowledgeStore
    from lnab.storage import atomic_write, json_text
    from lnab.translation import regression
    import json
    with library_lock(work):
        ctx = book_context(book_id, settings, root, work)
        predictions = regression.load_predictions(ctx.paths.root)
        sample = json.loads((work / "v2/attribution-check.json").read_text())["ids"]
        path = work / "v2/attribution-gold.yaml"
        regression.create(path, predictions, sample, corrections, exclusions, equivalences=equivalences)
        before = work / "v2.2/before"
        before.mkdir(parents=True, exist_ok=True)
        saved = before / "p2-predictions.json"
        if not saved.exists():
            atomic_write(saved, json_text(predictions))
        cards = KnowledgeStore(work / "series" / ctx.series_id).load(include_retired=True)["characters"]
        result = regression.evaluate(path, predictions, cards)
        regression.save_comparison(work / "v2.2/gold-v2.1.json", result)
        return result


def evaluate_attribution_gold(book_id, settings, root, work, gold):
    from lnab.glossary.store import KnowledgeStore
    from lnab.translation import regression
    with library_lock(work):
        ctx = book_context(book_id, settings, root, work)
        predictions = regression.load_predictions(ctx.paths.root)
        cards = KnowledgeStore(work / "series" / ctx.series_id).load(include_retired=True)["characters"]
        return regression.evaluate(gold, predictions, cards)


def authorize_model_provider(settings, root, work, model_id, *, confirm_paid=False, confirm_data_policy=False):
    """Only invoked after explicit user authorization; never run by inference."""
    from lnab.providers.registry import load_registry
    from lnab.providers.safety import authorize
    if not confirm_paid or not confirm_data_policy:
        raise ValueError("Ask the user first; both paid-call and book-data-policy consent are required")
    registry = load_registry(root / settings.models_registry)
    model = registry.entry(model_id)
    with library_lock(work):
        authorize(work / "model-permissions.json", model)
    return {"provider": model.provider, "consent_recorded": True, "inference_calls": 0}
