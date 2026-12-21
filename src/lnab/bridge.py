"""Non-destructive adoption of verified V3.2/V3.4 literary candidates.

Creates unapproved chapter revisions from existing verified P6 artifacts (and
cross-checks the frozen V3.4 export when present). Never writes under work/v3.4,
never approves, and never changes reading English/styles/anchors.
"""
from pathlib import Path
import re

from lnab.cache import BlockedWork, StaleWork
from lnab.revisions import load_chapter, save_revision
from lnab.stages.s6_translate import policies, quality_flags, validate_output
from lnab.storage import ArtifactConflict, data_hash, file_hash


def _render_candidate(ctx, number):
    from lnab.translation import formatting
    from lnab.translation.literary import checked_candidate
    chapter = load_chapter(ctx, number)
    ids = [segment.id for segment in chapter.segments]
    raw = checked_candidate(ctx, number)
    try:
        checked = validate_output(raw, ids)
    except ValueError as exc:
        raise ArtifactConflict(f"V3.4 candidate IDs/text invalid for chapter {number}: {exc}") from None
    rendered = {sid: formatting.markdown(checked[sid]).strip() for sid in ids}
    if any(not value for value in rendered.values()):
        raise ArtifactConflict(f"V3.4 candidate has empty display text for chapter {number}")
    return chapter, ids, rendered


def _v34_export_context(ctx):
    """Return verified export path/body parser when the V3.4 volume report is present."""
    work = ctx.paths.root.parents[1]
    report_path = work / "v3.4" / "report.json"
    if not report_path.is_file():
        return None
    import json
    try:
        report = json.loads(report_path.read_text())
    except (OSError, ValueError):
        raise ArtifactConflict("V3.4 report is unreadable; bridge not written") from None
    if report.get("run_id") is None or ctx.paths.root.name not in str(report.get("volume_export", "")):
        return None
    path = Path(report["volume_export"])
    if not path.is_absolute():
        # work is <repository>/work; volume_export is repository-relative.
        path = work.parent / path
    if not path.is_file():
        raise ArtifactConflict("Saved V3.4 report points to a missing volume export")
    return path


def _verify_export(ctx, title, rendered):
    path = _v34_export_context(ctx)
    if path is None:
        return None
    text = path.read_text(encoding="utf-8")
    parts = re.split(r"(?m)^# (.+)\n\n", text)
    sections = dict(zip(parts[1::2], parts[2::2]))
    if title not in sections:
        raise ArtifactConflict(f"V3.4 export lacks chapter title {title!r}")
    raw = sections[title].strip()
    split = re.split(r"<!-- (c\d+-s\d+) -->\n\n", raw)
    if split[1::2] != list(rendered):
        raise ArtifactConflict("V3.4 export segment markers differ from verified candidate")
    exported = dict(zip(split[1::2], (body.strip() for body in split[2::2])))
    if exported != rendered:
        raise ArtifactConflict("V3.4 export differs from verified P6 candidate; no bridge written")
    return {"path": str(path), "sha256": file_hash(path)}


def candidate_evidence(ctx, number):
    """Read/verify current candidate without writing state or chapter views."""
    chapter, ids, rendered = _render_candidate(ctx, number)
    export = _verify_export(ctx, chapter.title_en, rendered)
    fingerprint = data_hash({"candidate": rendered, "export_sha256": export["sha256"] if export else None})
    return {"chapter": chapter, "ids": ids, "rendered": rendered, "export": export,
            "fingerprint": fingerprint, "candidate_chars": sum(len(v) for v in rendered.values())}


def verify_bridge_source(ctx, number):
    """Enforce A7: a bridge revision is valid only while its verified source matches."""
    unit = f"ch{number:03d}"
    head = ctx.state.head(number)
    if not head:
        return None
    snapshot_path = ctx.paths.path(f"revisions/{unit}/{head['revision']}.json")
    if not snapshot_path.is_file():
        raise ArtifactConflict("Bridge revision snapshot is missing")
    import json
    snapshot = json.loads(snapshot_path.read_text())
    source = snapshot.get("translation_source")
    if not source:
        return None
    try:
        evidence = candidate_evidence(ctx, number)
    except (BlockedWork, ArtifactConflict, StaleWork):
        for stage in ("speech", "tts", "export"):
            if ctx.state.job(unit, stage):
                ctx.state.set_status(unit, stage, "STALE", "V3.4 bridge source changed or unavailable")
        raise StaleWork("V3.4 bridge source changed/unavailable; explicit bridge and approval required") from None
    if source.get("fingerprint") != evidence["fingerprint"]:
        for stage in ("speech", "tts", "export"):
            if ctx.state.job(unit, stage):
                ctx.state.set_status(unit, stage, "STALE", "V3.4 bridge source changed")
        raise StaleWork("V3.4 bridge source changed; explicit bridge and approval required")
    return source


def bridge_chapter(ctx, number):
    """Adopt a verified V3.4 candidate as a new unapproved chapter revision."""
    before = ctx.state.head(number)
    ctx.state.verify_artifacts(f"ch{number:03d}")
    evidence = candidate_evidence(ctx, number)
    chapter = evidence["chapter"].model_copy(deep=True)
    _, glossary, _ = policies(ctx)
    rendered = evidence["rendered"]
    for segment in chapter.segments:
        segment.text_vi = rendered[segment.id]
        segment.tts_text = ""
        segment.flags = quality_flags(segment.text_en, segment.text_vi, glossary)
    source = {"kind": "v3.4_candidate", "fingerprint": evidence["fingerprint"],
              "candidate_sha256": data_hash(rendered),
              "export_sha256": evidence["export"]["sha256"] if evidence["export"] else None,
              "export_path": evidence["export"]["path"] if evidence["export"] else None,
              "note": "Adopted from verified V3.2/V3.4 P6 candidate; raw V3.4 files unchanged."}
    reason = f"v3.4_bridge:{evidence['fingerprint'][:24]}"
    revision = save_revision(ctx, chapter, reason, evidence=source)
    writer = ctx.writer("bridge", f"ch{number:03d}")
    head = ctx.state.head(number)
    approval = ctx.state.job(f"ch{number:03d}", "approval")
    approved = head["approved"] == revision and approval is not None and approval["status"] == "DONE"
    receipt = {"chapter": number, "revision": revision, "approved": approved,
               "source": source, "segments": len(chapter.segments),
               "candidate_chars": evidence["candidate_chars"],
               "markdown": str(ctx.paths.path(f"text/ch{number:03d}.vi.md")),
               "note": "Existing approval retained." if approved else "Explicit user approval required."}
    writer.write_json(f"reports/bridge.ch{number:03d}.json", receipt)
    changed = not before or before["revision"] != revision
    return {**receipt, "changed": changed, "previous_revision": before["revision"] if before else None}
