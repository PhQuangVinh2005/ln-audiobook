"""Revision snapshots and strict marked-text import, independent of UI and models."""
import json
import hashlib
import re

from lnab.catalog import connect
from lnab.models import ChapterRecord
from lnab.runner import StageContext
from lnab.stages.s4_structure import english_markdown
from lnab.storage import ArtifactConflict, atomic_write, data_hash, file_hash, json_text

MARKER = re.compile(r"^<!-- (c\d+-s\d+) -->[ \t]*$", re.M)
BRIDGE_SOURCES = {"v3.4_candidate", "human_markdown_import_of_bridge"}


def revision_source(ctx, number, revision):
    path = ctx.paths.path(f"revisions/ch{number:03d}/{revision}.json")
    return json.loads(path.read_text()).get("translation_source") if path.is_file() else None


def chapter_hash(chapter: ChapterRecord) -> str:
    payload = chapter.model_dump()
    # Preserve hashes of pre-rich snapshots, including interrupted A2 revisions.
    for segment in payload["segments"]:
        if not segment["styles"]:
            segment.pop("styles")
    return data_hash(payload)


def markdown(chapter: ChapterRecord, language: str) -> str:
    if language == "en":
        return english_markdown(chapter)
    return "# " + chapter.title_en + "\n\n" + "\n\n".join(
        f"<!-- {s.id} -->\n\n{s.text_vi}" for s in chapter.segments) + "\n"


def plain_text(chapter: ChapterRecord) -> str:
    return chapter.title_en + "\n\n" + "\n\n".join(s.text_vi for s in chapter.segments) + "\n"


def parse_markdown(text: str, chapter: ChapterRecord) -> dict[str, str]:
    markers = list(MARKER.finditer(text))
    actual = [m.group(1) for m in markers]
    expected = [s.id for s in chapter.segments]
    if actual != expected or text.count("<!--") != len(markers):
        raise ArtifactConflict("Marker conflict: unknown, duplicated, missing or reordered segment IDs")
    prefix = text[:markers[0].start()].strip() if markers else text.strip()
    if prefix != "# " + chapter.title_en:
        raise ArtifactConflict("Unexpected chapter heading or unmarked text")
    result = {}
    for index, marker in enumerate(markers):
        body = text[marker.end():markers[index + 1].start() if index + 1 < len(markers) else len(text)].strip()
        if not body:
            raise ArtifactConflict(f"Empty edited segment: {marker.group(1)}")
        result[marker.group(1)] = body
    return result


def load_chapter(ctx: StageContext, number: int) -> ChapterRecord:
    if number < 1:
        raise ValueError("Chapter must be positive")
    recover(ctx, number)
    return ChapterRecord.model_validate_json(ctx.paths.path(f"segments/ch{number:03d}.json").read_text())


def save_revision(ctx: StageContext, chapter: ChapterRecord, reason: str,
                  accepted: dict[str, str] | None = None,
                  evidence: dict | None = None) -> str:
    number = chapter.chapter
    unit = f"ch{number:03d}"
    head = ctx.state.head(number)
    if head and not head["pending"]:
        current = json.loads(ctx.paths.path(f"revisions/{unit}/{head['revision']}.json").read_text())
        if (ChapterRecord.model_validate(current["chapter"]) == chapter
                and (evidence is None or current.get("translation_source") == evidence)):
            return head["revision"]
    digest = data_hash({"content": chapter_hash(chapter), "parent": head["revision"] if head else None,
                        "reason": reason})
    snapshot = {"chapter": chapter.model_dump(), "accepted_files": accepted or {},
                "base_revision": head["revision"] if head else None,
                "content_hash": chapter_hash(chapter), "revision": digest}
    if evidence is not None:
        snapshot["translation_source"] = evidence
    relative = f"revisions/{unit}/{digest}.json"
    path = ctx.paths.path(relative)
    if not path.exists():
        atomic_write(path, json_text(snapshot))
    elif json.loads(path.read_text())["chapter"] != chapter.model_dump():
        raise ArtifactConflict("Revision snapshot was modified")
    ctx.state.adopt_chapter(number)
    with connect(ctx.state.path) as db:
        db.execute("INSERT OR IGNORE INTO chapter_revisions(chapter,revision,snapshot,reason) VALUES (?,?,?,?)",
                   (number, digest, relative, reason))
        db.execute("""INSERT INTO chapter_heads(chapter,revision,pending) VALUES (?,?,1)
                      ON CONFLICT(chapter) DO UPDATE SET revision=excluded.revision,pending=1""",
                   (number, digest))
    recover(ctx, number)
    for stage in ("speech", "tts", "export"):
        if ctx.state.job(unit, stage):
            ctx.state.set_status(unit, stage, "STALE", f"Chapter {number} replaced by revision {digest}")
    return digest


def recover(ctx: StageContext, number: int) -> None:
    head = ctx.state.head(number)
    if not head or not head["pending"]:
        return
    unit = f"ch{number:03d}"
    snapshot = json.loads(ctx.paths.path(f"revisions/{unit}/{head['revision']}.json").read_text())
    chapter = ChapterRecord.model_validate(snapshot["chapter"])
    if chapter_hash(chapter) != snapshot["content_hash"] or snapshot["revision"] != head["revision"]:
        raise ArtifactConflict("Revision snapshot digest mismatch")
    # Accept only the exact files validated when the revision was prepared.
    for relative, digest in snapshot["accepted_files"].items():
        path = ctx.paths.path(relative)
        tracked = ctx.state.artifact(relative)
        if path.is_file() and file_hash(path) == digest:
            ctx.state.record_artifact(relative, unit, "chapter", digest)
        elif not tracked or (path.is_file() and file_hash(path) != tracked["hash"]):
            raise ArtifactConflict(f"Edited again during revision recovery: {relative}")
    writer = ctx.writer("chapter", unit)
    writer.write_json(f"segments/{unit}.json", chapter.model_dump())
    writer.write(f"text/{unit}.en.md", markdown(chapter, "en"))
    if all(s.text_vi for s in chapter.segments):
        writer.write(f"text/{unit}.vi.md", markdown(chapter, "vi"))
        writer.write(f"text/{unit}.vi.txt", plain_text(chapter))
    with connect(ctx.state.path) as db:
        db.execute("UPDATE chapter_heads SET pending=0 WHERE chapter=?", (number,))


def import_edits(ctx: StageContext, number: int) -> dict:
    unit = f"ch{number:03d}"
    chapter = load_chapter(ctx, number)
    accepted = {}
    candidate = chapter.model_copy(deep=True)
    for language in ("en", "vi"):
        relative = f"text/ch{number:03d}.{language}.md"
        path = ctx.paths.path(relative)
        if not path.is_file():
            if language == "vi":
                raise ArtifactConflict("Vietnamese Markdown is missing")
            continue
        raw = path.read_bytes()
        values = parse_markdown(raw.decode("utf-8"), chapter)
        for segment in candidate.segments:
            value = values[segment.id]
            if language == "en" and segment.kind == "heading" and value.startswith("## "):
                value = value[3:]
            if language == "en" and candidate.schema_version >= 2:
                from lnab.richtext import parse_edited, render
                if value == render(segment.text_en, segment.styles):
                    continue
                value, segment.styles = parse_edited(value, segment.anchors[0])
            setattr(segment, f"text_{language}", value)
        accepted[relative] = hashlib.sha256(raw).hexdigest()
    # Canonical JSON is not an independent editable stream: reject divergence.
    tracked = ctx.state.artifact(f"segments/ch{number:03d}.json")
    if tracked and file_hash(ctx.paths.path(f"segments/ch{number:03d}.json")) != tracked["hash"]:
        raise ArtifactConflict("Segments JSON also changed; resolve it before Markdown import")
    changed = chapter_hash(candidate) != chapter_hash(chapter)
    if not changed:
        head = ctx.state.head(number)
        return {"changed": False, "revision": head["revision"] if head else chapter_hash(chapter),
                "stale_chapters": []}
    if any(file_hash(ctx.paths.path(relative)) != digest for relative, digest in accepted.items()):
        raise ArtifactConflict("Markdown changed while importing; no revision was written")
    from lnab.stages.s6_translate import policies, quality_flags
    _, glossary, _ = policies(ctx)
    for segment in candidate.segments:
        segment.tts_text = ""
        segment.flags = quality_flags(segment.text_en, segment.text_vi, glossary)
    base_head = ctx.state.head(number)
    base_source = revision_source(ctx, number, base_head["revision"]) if base_head else None
    evidence = None
    if base_source and base_source.get("kind") in BRIDGE_SOURCES:
        evidence = {"kind": "human_markdown_import_of_bridge",
                    "base_revision": base_head["revision"],
                    "base_source": base_source.get("base_source", base_source),
                    "note": "Human-edited revision based on adopted V3.4 candidate; source text untouched."}
    revision = save_revision(ctx, candidate, "human_markdown_import", accepted, evidence=evidence)
    # Human-corrected source/translation is now authoritative. Rebaseline only
    # the accepted source text, NOT model/prompt/settings changes.
    from lnab.cache import CacheIdentity
    with connect(ctx.state.path) as db:
        row = db.execute("SELECT payload FROM identities WHERE unit=? AND stage='translate'",
                         (unit,)).fetchone()
        if row:
            payload = json.loads(row["payload"])
            payload["inputs"] = [{"id": s.id, "text": s.text_en} for s in candidate.segments]
            identity = CacheIdentity(**payload)
            db.execute("UPDATE identities SET payload=? WHERE unit=? AND stage='translate'",
                       (json.dumps(payload, sort_keys=True), unit))
            db.execute("UPDATE jobs SET input_hash=?,config_hash=? WHERE unit=? AND stage='translate'",
                       (identity.key, identity.key, unit))
    if ctx.state.job(unit, "summary"):
        ctx.state.set_status(unit, "summary", "STALE", f"Chapter {number} edited; summary needs refresh")
    return {"changed": True, "revision": revision, "stale_chapters": [],
            "note": "Approval required; later dependency invalidation occurs on approval"}


def approve(ctx: StageContext, number: int) -> dict:
    from lnab.cache import BlockedWork
    chapter = load_chapter(ctx, number)
    unit = f"ch{number:03d}"
    ctx.state.verify_artifacts(unit)
    head = ctx.state.head(number)
    translation = ctx.state.job(unit, "translate")
    if not head or not head.get("revision"):
        raise BlockedWork("Only a completed current translation can be approved")
    job = ctx.state.job(unit, "approval")
    if job and job["status"] == "STALE" and job["input_hash"] == head["revision"]:
        raise BlockedWork("Current translation is stale; review a new revision before approval")
    snapshot = json.loads(ctx.paths.path(f"revisions/{unit}/{head['revision']}.json").read_text())
    source_kind = (snapshot.get("translation_source") or {}).get("kind")
    if source_kind == "v3.4_candidate":
        from lnab.bridge import verify_bridge_source
        verify_bridge_source(ctx, number)
    elif source_kind == "human_markdown_import_of_bridge":
        pass  # Explicit human-imported revision, based on an already verified bridge revision.
    elif not translation or translation["status"] != "DONE":
        raise BlockedWork("Only a completed current translation can be approved")
    if not all(s.text_vi.strip() for s in chapter.segments):
        raise BlockedWork("Empty translations cannot be approved")
    if ChapterRecord.model_validate(snapshot["chapter"]) != chapter:
        raise ArtifactConflict("Chapter differs from current revision")
    affected = []
    receipt = ctx.paths.path(f"revisions/{unit}/approvals/{head['revision']}.json")
    if head["approved"] != head["revision"] or not receipt.is_file():
        with connect(ctx.state.path) as db:
            row = db.execute("SELECT reason FROM chapter_revisions WHERE chapter=? AND revision=?",
                             (number, head["revision"])).fetchone()
        if row and row["reason"] == "human_markdown_import":
            # P2-P7 chapters continue from the saved translation and its memory, never from
            # edited reading text. Only older single-pass translations depend on this edit.
            with connect(ctx.state.path) as db:
                heads = db.execute("SELECT chapter,revision FROM chapter_heads").fetchall()
            independent = {h["chapter"] for h in heads if (
                revision_source(ctx, h["chapter"], h["revision"]) or {}).get("kind") in BRIDGE_SOURCES}
            affected = ctx.state.stale_after(number, f"Approved edit to chapter {number}: {head['revision']}",
                                             independent=independent)
        if not receipt.exists():
            atomic_write(receipt, json_text({"chapter": number, "revision": head["revision"],
                                            "stale_chapters": affected, "action": "explicit_approval"}))
        with connect(ctx.state.path) as db:
            db.execute("UPDATE chapter_heads SET approved=revision WHERE chapter=?", (number,))
    job = ctx.state.job(unit, "approval")
    if not job or job["input_hash"] != head["revision"] or job["status"] != "DONE":
        from lnab.models import StageResult
        ctx.state.start(unit, "approval", head["revision"], "approval-v1")
        relative = f"revisions/{unit}/approvals/{head['revision']}.json"
        ctx.state.record_artifact(relative, unit, "approval", file_hash(ctx.paths.path(relative)))
        ctx.state.finish(unit, "approval", StageResult(outputs={
            relative: file_hash(ctx.paths.path(relative))}, counts={"approved": 1}))
    return {"chapter": number, "revision": head["revision"], "approved": True,
            "stale_chapters": affected,
            "stale_range": f"{min(affected)}-{max(affected)}" if affected else None}


def require_approval(ctx: StageContext, number: int) -> str:
    from lnab.cache import BlockedWork
    unit = f"ch{number:03d}"
    head = ctx.state.head(number)
    approval = ctx.state.job(unit, "approval")
    if (not head or head["pending"] or head["approved"] != head["revision"]
            or not approval or approval["status"] != "DONE" or approval["input_hash"] != head["revision"]):
        raise BlockedWork(f"Chapter {number} requires approval of its current, non-stale translation")
    ctx.state.verify_file(f"revisions/{unit}/approvals/{head['revision']}.json")
    snapshot_path = ctx.paths.path(f"revisions/{unit}/{head['revision']}.json")
    snapshot = json.loads(snapshot_path.read_text()) if snapshot_path.is_file() else {}
    job = ctx.state.job(unit, "translate")
    source_kind = (snapshot.get("translation_source") or {}).get("kind")
    if source_kind == "v3.4_candidate":
        from lnab.bridge import verify_bridge_source
        verify_bridge_source(ctx, number)
    elif source_kind == "human_markdown_import_of_bridge":
        pass
    elif not job or job["status"] != "DONE":
        raise BlockedWork(f"Chapter {number} requires approval of its current, non-stale translation")
    ctx.state.verify_artifacts(unit)
    if ChapterRecord.model_validate(snapshot["chapter"]) != load_chapter(ctx, number):
        raise ArtifactConflict("Chapter differs from current revision")
    return head["revision"]


def review_status(ctx: StageContext, number: int) -> dict:
    chapter = load_chapter(ctx, number)
    with connect(ctx.state.path) as db:
        rows = [dict(r) for r in db.execute(
            "SELECT revision,reason,created_at FROM chapter_revisions WHERE chapter=? ORDER BY rowid",
            (number,))]
    head = ctx.state.head(number)
    source = None
    if head:
        snapshot_path = ctx.paths.path(f"revisions/ch{number:03d}/{head['revision']}.json")
        if snapshot_path.is_file():
            source = json.loads(snapshot_path.read_text()).get("translation_source")
    return {"chapter": number, "head": head, "history": rows,
            "approval_status": (ctx.state.job(f"ch{number:03d}", "approval") or {}).get("status"),
            "segments": len(chapter.segments),
            "warnings": {s.id: s.flags for s in chapter.segments if s.flags},
            "translation_source": source,
            "markdown": str(ctx.paths.path(f"text/ch{number:03d}.vi.md"))}
