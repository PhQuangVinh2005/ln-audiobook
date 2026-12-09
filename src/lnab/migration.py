"""Explicit rich-source migration, immutable snapshots and one scoped rollback.

No models, services, approvals or general undo system. Public callers use application.py.
"""
from contextlib import nullcontext
import json
from pathlib import Path
import subprocess

import pymupdf

from lnab.models import ChapterRecord
from lnab.revisions import load_chapter, save_revision
from lnab.richtext import render
from lnab.stages.s1_ingest import ingest
from lnab.stages.s3_clean import clean
from lnab.stages.s4_structure import structure
from lnab.storage import ArtifactConflict, data_hash, file_hash, validate_id

STAGE_VERSION = 1
LEGACY_REVISION = "13422f59e8daa51ff43f2869fa33187e65f594c3"
POINTER = "metadata/rich-migration.json"


def pointer(ctx):
    path = ctx.paths.path(POINTER)
    if path.is_file() or ctx.state.artifact(POINTER):
        ctx.state.verify_file(POINTER)
    return json.loads(path.read_text()) if path.is_file() else None


def require_ready(ctx):
    from lnab.cache import BlockedWork
    active = pointer(ctx)
    if active and active["status"] in {"applying", "rolling_back"}:
        raise BlockedWork("Source migration interrupted; resume its apply/rollback before processing")


def require_legacy_source(ctx, number):
    """Do not let old draft checkpoints silently 'translate' rich-source migrations."""
    from lnab.cache import StaleWork
    active = pointer(ctx)
    if active and active["status"] == "applied" and number in active["chapters"]:
        raise StaleWork(f"Chapter {number}: rich-source migration requires the V3 candidate pipeline; "
                        "legacy checkpoints and reading revisions are protected")


def _scope(numbers):
    if not numbers or any(n not in (1, 2, 3) for n in numbers):
        raise ValueError("V1 migration is limited to chapters 1-3")


def _writer(ctx, identifier):
    return ctx.writer("rich_migration", f"migration-{identifier}")


def _pointer(ctx, identifier, status, numbers):
    # One scoped migration at a time; never restore an entire database.
    ctx.writer("rich_migration", "book").write_json(
        POINTER, {"id": identifier, "status": status, "chapters": numbers})


def _read(ctx, identifier):
    validate_id(identifier)
    relative = f"migrations/{identifier}/plan.json"
    path = ctx.paths.path(relative)
    plan = json.loads(path.read_text())
    if data_hash(plan) != identifier or plan["stage_version"] != STAGE_VERSION:
        raise ArtifactConflict("Migration plan digest mismatch")
    _scope(plan["chapters"])
    if plan["source_hash"] != ctx.source_hash or file_hash(ctx.source) != ctx.source_hash:
        raise ArtifactConflict("Migration source changed")
    for name, digest in plan["files"].items():
        if file_hash(ctx.paths.path(f"migrations/{identifier}/before/{name}")) != digest:
            raise ArtifactConflict(f"Migration snapshot changed: {name}")
    legacy = json.loads(ctx.paths.path("legacy-a2/manifest.json").read_text())
    if data_hash(legacy) != plan["legacy_manifest"]:
        raise ArtifactConflict("Frozen A2 manifest changed")
    for name, digest in legacy["files"].items():
        if file_hash(ctx.paths.path(f"legacy-a2/{name}")) != digest:
            raise ArtifactConflict(f"Frozen A2 file changed: {name}")
    ctx.state.verify_artifacts(f"migration-{identifier}")
    return plan


def _verify_chapter(ctx, number):
    chapter = load_chapter(ctx, number)
    ctx.state.verify_artifacts(f"ch{number:03d}")
    for relative in (f"segments/ch{number:03d}.json", f"text/ch{number:03d}.en.md",
                     f"text/ch{number:03d}.vi.md", f"text/ch{number:03d}.vi.txt"):
        path = ctx.paths.path(relative)
        record = ctx.state.artifact(relative)
        if record and (not path.is_file() or file_hash(path) != record["hash"]):
            raise ArtifactConflict(f"Missing/edited chapter view: {relative}; import edits first")
        if path.exists() and not record:
            raise ArtifactConflict(f"Untracked chapter view: {relative}")
    return chapter


def freeze_legacy(ctx):
    """Freeze approved A2 code/config bytes, not whatever newer checkout is active."""
    writer = ctx.writer("legacy_freeze", "book")
    base = "legacy-a2"
    index_path = ctx.paths.path(f"{base}/manifest.json")
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        for name, digest in index["files"].items():
            if file_hash(ctx.paths.path(f"{base}/{name}")) != digest:
                raise ArtifactConflict(f"Frozen A2 file changed: {name}")
        return index
    repo = Path(__file__).resolve().parents[2]
    names = subprocess.check_output(
        ["git", "ls-tree", "-r", "--name-only", LEGACY_REVISION, "--",
         "src", "config", "pyproject.toml"], cwd=repo, text=True).splitlines()
    for name in names:
        payload = subprocess.check_output(["git", "show", f"{LEGACY_REVISION}:{name}"], cwd=repo)
        writer.write(f"{base}/{name}", payload)
    # Settings include actual overrides; chapters 2/3 will be newly generated, not historical.
    writer.write_json(f"{base}/settings.json", ctx.settings.model_dump())
    index = {"revision": LEGACY_REVISION, "files": {
        name.removeprefix(base + "/"): digest for name, digest in writer.outputs.items()},
        "note": "No inference. Preserve existing chapter 1; chapters 2-3 baselines deferred."}
    writer.write_json(f"{base}/manifest.json", index)
    return index


def prepare(ctx, numbers):
    _scope(numbers)
    active = pointer(ctx)
    if active:
        plan = _read(ctx, active["id"])
        if plan["chapters"] != numbers:
            raise ArtifactConflict("Existing scoped migration has different chapters")
        if active["status"] != "rolled_back":
            if active["status"] == "prepared":
                _samples(ctx, active["id"], plan["after"])
            return summary(ctx, active["id"], cached=True)
        raise ArtifactConflict("Migration was rolled back; this V1 snapshot is retained, not replaced")
    before = {str(n): _verify_chapter(ctx, n).model_dump() for n in numbers}
    manifest = ingest(ctx.source, ctx.paths.root.name, ctx.source_hash, ctx.settings.text)
    fresh = structure(clean(manifest), manifest, ctx.settings.text)
    by_number = {c.chapter: c for c in fresh.chapters}
    after, counts, conflicts = {}, {}, []
    for n in numbers:
        old = ChapterRecord.model_validate(before[str(n)])
        new = by_number.get(n)
        if not new or old.title_en != new.title_en or len(old.segments) != len(new.segments):
            conflicts.append(f"chapter {n}: chapter/segment boundaries differ")
            continue
        target = old.model_copy(deep=True)
        target.schema_version = 2
        for prior, extracted, dest in zip(old.segments, new.segments, target.segments):
            if prior.text_en != extracted.text_en or prior.anchors != extracted.anchors:
                conflicts.append(f"{prior.id}: plain-text/source-anchor alignment differs")
            else:
                dest.styles = extracted.styles
        after[str(n)] = target.model_dump()
        counts[str(n)] = {"segments": len(old.segments),
                          "ids_preserved": sum(a.id == b.id for a, b in zip(old.segments, target.segments)),
                          "styled_segments": sum(bool(s.styles) for s in target.segments),
                          "style_ranges": sum(len(s.styles) for s in target.segments)}
    if conflicts:
        return {"status": "conflict", "conflicts": conflicts, "applied": False,
                "note": "No chapter, revision or migration snapshot written"}
    files = {}
    for n in numbers:
        for name in (f"segments/ch{n:03d}.json", f"text/ch{n:03d}.en.md",
                     f"text/ch{n:03d}.vi.md", f"text/ch{n:03d}.vi.txt"):
            path = ctx.paths.path(name)
            if path.is_file():
                files[name] = file_hash(path)
    legacy = freeze_legacy(ctx)
    plan = {"stage_version": STAGE_VERSION, "source_hash": ctx.source_hash,
            "text_settings": ctx.settings.text.model_dump(), "engine": pymupdf.VersionBind,
            "chapters": numbers, "before": before, "after": after, "counts": counts,
            "heads": {str(n): ctx.state.head(n) for n in numbers}, "files": files,
            "legacy_manifest": data_hash(legacy)}
    identifier = data_hash(plan)
    writer = _writer(ctx, identifier)
    for name, digest in files.items():
        payload = ctx.paths.path(name).read_bytes()
        if file_hash(ctx.paths.path(name)) != digest:
            raise ArtifactConflict("Chapter changed while preparing migration")
        writer.write(f"migrations/{identifier}/before/{name}", payload)
    writer.write_json(f"migrations/{identifier}/plan.json", plan)
    writer.write_json(f"migrations/{identifier}/journal.json", {"status": "prepared"})
    _pointer(ctx, identifier, "prepared", numbers)
    _samples(ctx, identifier, after)
    return summary(ctx, identifier)


def _samples(ctx, identifier, chapters):
    """Private page renders plus recovered spans; never returned as inline book text."""
    writer = _writer(ctx, identifier)
    selected = {}
    for raw in chapters.values():
        chapter = ChapterRecord.model_validate(raw)
        for segment in chapter.segments:
            if segment.styles:
                page = segment.styles[0].anchor.page_id
                if sum(key.startswith(f"ch{chapter.chapter:03d}-") for key in selected) < 3:
                    selected.setdefault(f"ch{chapter.chapter:03d}-{page}", segment)
    records = []
    with pymupdf.open(ctx.source) if ctx.source.suffix == ".pdf" else nullcontext() as doc:
        for key, segment in selected.items():
            image = None
            if doc is not None:
                page_id = segment.styles[0].anchor.page_id
                image = f"migrations/{identifier}/samples/{key}.png"
                writer.write(image, doc[int(page_id[1:]) - 1].get_pixmap(
                    matrix=pymupdf.Matrix(1.5, 1.5)).tobytes("png"))
            records.append({"segment": segment.id, "image": image, "plain": segment.text_en,
                            "markdown": render(segment.text_en, segment.styles),
                            "styles": [s.model_dump() for s in segment.styles]})
    writer.write_json(f"migrations/{identifier}/samples/index.json", records)


def _journal(ctx, identifier):
    return json.loads(ctx.paths.path(f"migrations/{identifier}/journal.json").read_text())


def _source(chapter):
    return {"schema_version": chapter.schema_version, "title": chapter.title_en,
            "segments": [{"id": s.id, "text": s.text_en, "anchors": [a.model_dump() for a in s.anchors],
                          "styles": [r.model_dump() for r in s.styles]} for s in chapter.segments]}


def apply(ctx, identifier):
    plan = _read(ctx, identifier)
    active = pointer(ctx)
    journal = _journal(ctx, identifier)
    if not active or active["id"] != identifier or journal["status"] in {"rolling_back", "rolled_back"}:
        raise ArtifactConflict("Not the active applicable V1 migration")
    if journal["status"] == "applied":
        for n in plan["chapters"]:
            _verify_chapter(ctx, n)
        if active["status"] != "applied":
            _pointer(ctx, identifier, "applied", plan["chapters"])
        return summary(ctx, identifier, cached=True)
    # Preflight the entire range before the first write; allow only our exact crash-recovery target.
    for n in plan["chapters"]:
        current = _verify_chapter(ctx, n)
        before = ChapterRecord.model_validate(plan["before"][str(n)])
        after = ChapterRecord.model_validate(plan["after"][str(n)])
        if current != before and not (journal["status"] == "applying" and current == after):
            raise ArtifactConflict(f"Chapter {n} changed since dry-run; no source overwritten")
        head = ctx.state.head(n)
        if current == before and head != plan["heads"][str(n)]:
            raise ArtifactConflict(f"Chapter {n} review state changed since dry-run")
    writer = _writer(ctx, identifier)
    writer.write_json(f"migrations/{identifier}/journal.json", {"status": "applying"})
    _pointer(ctx, identifier, "applying", plan["chapters"])
    for n in plan["chapters"]:
        save_revision(ctx, ChapterRecord.model_validate(plan["after"][str(n)]),
                      f"rich_migration:{identifier}")
        _invalidate(ctx, plan, identifier, "apply")
    writer.write_json(f"migrations/{identifier}/journal.json", {"status": "applied"})
    _pointer(ctx, identifier, "applied", plan["chapters"])
    return summary(ctx, identifier)


def rollback(ctx, identifier):
    plan = _read(ctx, identifier)
    active = pointer(ctx)
    journal = _journal(ctx, identifier)
    if not active or active["id"] != identifier or journal["status"] not in {
            "applied", "rolling_back", "rolled_back"}:
        raise ArtifactConflict("Only the applied V1 migration can be rolled back")
    if journal["status"] == "rolled_back":
        if active["status"] != "rolled_back":
            _pointer(ctx, identifier, "rolled_back", plan["chapters"])
        return summary(ctx, identifier, cached=True)
    targets = journal.get("targets", {})
    currents = {}
    for n in plan["chapters"]:
        current = _verify_chapter(ctx, n)
        currents[str(n)] = current.model_dump()
        migrated = ChapterRecord.model_validate(plan["after"][str(n)])
        if journal["status"] == "rolling_back":
            target = ChapterRecord.model_validate(targets[str(n)])
            if current.model_dump() not in (journal["currents"][str(n)], target.model_dump()):
                raise ArtifactConflict(f"Chapter {n} edited during rollback; nothing overwritten")
        else:
            if _source(current) != _source(migrated):
                raise ArtifactConflict(f"Chapter {n} English/style changed after migration; "
                                       "rollback stopped, later edits retained")
            original = ChapterRecord.model_validate(plan["before"][str(n)])
            target = current.model_copy(deep=True)
            target.schema_version = original.schema_version
            for dest, prior in zip(target.segments, original.segments):
                dest.text_en, dest.styles = prior.text_en, prior.styles
                dest.tts_text = ""
            targets[str(n)] = target.model_dump()
    writer = _writer(ctx, identifier)
    if journal["status"] != "rolling_back":
        writer.write_json(f"migrations/{identifier}/journal.json",
                          {"status": "rolling_back", "currents": currents, "targets": targets})
    _pointer(ctx, identifier, "rolling_back", plan["chapters"])
    for n in plan["chapters"]:
        save_revision(ctx, ChapterRecord.model_validate(targets[str(n)]),
                      f"rich_migration_rollback:{identifier}")
        _invalidate(ctx, plan, identifier, "rollback")
    writer.write_json(f"migrations/{identifier}/journal.json",
                      {"status": "rolled_back", "targets": targets})
    _pointer(ctx, identifier, "rolled_back", plan["chapters"])
    return summary(ctx, identifier)


def _invalidate(ctx, plan, identifier, action):
    numbers = plan["chapters"]
    reason = (f"Rich-source migration {action} {identifier}; source chapters "
              f"{min(numbers)}-{max(numbers)}; dependent range {min(numbers)} onward; "
              "explicit regeneration required")
    return ctx.state.stale_migration(numbers, reason)


def summary(ctx, identifier, *, cached=False):
    plan = _read(ctx, identifier)
    journal = _journal(ctx, identifier)
    stale = [{"chapter": j["chapter"], "stage": j["stage"], "reason": j["error"]}
             for j in ctx.state.jobs() if j["chapter"] and j["status"] == "STALE"]
    affected = sorted({s["chapter"] for s in stale})
    return {"id": identifier, "status": journal["status"], "cached": cached,
            "chapters": plan["chapters"], "counts": plan["counts"],
            "source_range": f"{min(plan['chapters'])}-{max(plan['chapters'])}",
            "stale": stale, "stale_range": f"{min(affected)}-{max(affected)}" if affected else None,
            "plan": str(ctx.paths.path(f"migrations/{identifier}/plan.json")),
            "samples": str(ctx.paths.path(f"migrations/{identifier}/samples/index.json")),
            "legacy": str(ctx.paths.path("legacy-a2/manifest.json")), "model_calls": 0}
