"""Shared synchronous A1 runner. Persistent scheduling belongs to A2, not stages."""
from dataclasses import dataclass
import copy
import hashlib
from pathlib import Path
from time import perf_counter
from typing import Callable

import pymupdf

from lnab.config import Settings
from lnab.models import StageResult
from lnab.state import StateStore
from lnab.storage import (ArtifactConflict, BookPaths, atomic_copy, atomic_write,
                          data_hash, file_hash, json_text)


@dataclass(frozen=True)
class WorkUnit:
    book_id: str
    key: str = "book"
    chapter: int | None = None


class StageContext:
    def __init__(self, settings: Settings, paths: BookPaths, state: StateStore,
                 source: Path, source_hash: str, title: str,
                 series_id: str | None = None, volume: int | None = None):
        self.settings, self.paths, self.state = settings, paths, state
        self.source, self.source_hash, self.title = source, source_hash, title
        self.series_id, self.volume = series_id, volume
        self.stage, self.unit = "", "book"
        self.outputs = {}
        self.root = Path(__file__).resolve().parents[2]
        self.cancel_check = lambda: None

    def writer(self, stage: str, unit: str):
        writer = copy.copy(self)
        writer.stage, writer.unit, writer.outputs = stage, unit, {}
        return writer

    def write(self, relative: str, data: str | bytes) -> None:
        path = self.paths.path(relative)
        payload = data.encode("utf-8") if isinstance(data, str) else data
        digest = hashlib.sha256(payload).hexdigest()
        tracked = self.state.artifact(relative)
        if tracked and (tracked["stage"] != self.stage or tracked["unit"] != self.unit):
            raise ArtifactConflict(f"Artifact owned by a different stage: {relative}")
        current = None
        if path.exists():
            current = file_hash(path)
            if current != digest:
                if not tracked or current != tracked["hash"]:
                    raise ArtifactConflict(f"Untracked/edited artifact: {relative}; nothing overwritten")
                # Before replacing a generated version, retain its exact original bytes.
                revision = self.paths.path(f"revisions/generated/{relative}/{current}")
                if revision.exists() and file_hash(revision) != current:
                    raise ArtifactConflict(f"Edited revision archive for {relative}")
                if not revision.exists():
                    atomic_copy(path, revision)
                self.state.prepare_write(relative, self.unit, self.stage, digest, current)
                atomic_write(path, payload)
        else:
            self.state.prepare_write(relative, self.unit, self.stage, digest, current)
            atomic_write(path, payload)
        self.state.record_artifact(relative, self.unit, self.stage, digest)
        self.outputs[relative] = digest

    def write_json(self, relative: str, data: object) -> None:
        self.write(relative, json_text(data))

    def write_file(self, relative: str, source: Path) -> None:
        """Publish large audio without loading an entire chapter WAV into RAM."""
        target = self.paths.path(relative)
        digest = file_hash(source)
        tracked = self.state.artifact(relative)
        if tracked and (tracked["stage"] != self.stage or tracked["unit"] != self.unit):
            raise ArtifactConflict(f"Artifact owned by a different stage: {relative}")
        previous = file_hash(target) if target.exists() else None
        if previous != digest:
            if previous and (not tracked or previous != tracked["hash"]):
                raise ArtifactConflict(f"Edited audio artifact: {relative}")
            if previous:
                archive = self.paths.path(f"revisions/generated/{relative}/{previous}")
                if archive.exists() and file_hash(archive) != previous:
                    raise ArtifactConflict(f"Edited revision archive for {relative}")
                if not archive.exists():
                    atomic_copy(target, archive)
            self.state.prepare_write(relative, self.unit, self.stage, digest, previous)
            atomic_copy(source, target)
        self.state.record_artifact(relative, self.unit, self.stage, digest)
        self.outputs[relative] = digest

    def result(self, *, counts=None, warnings=None) -> StageResult:
        return StageResult(outputs=dict(self.outputs), counts=counts or {}, warnings=warnings or [])


def run_stage(ctx: StageContext, unit: WorkUnit, stage: str, function: Callable,
              inputs: object, config: object) -> StageResult:
    ctx.state.verify_artifacts(unit.key)
    input_hash = data_hash(inputs)
    config_hash = data_hash(config)
    cached = ctx.state.cached(unit.key, stage, input_hash, config_hash)
    if cached:
        return cached
    ctx.stage, ctx.unit, ctx.outputs = stage, unit.key, {}
    ctx.state.start(unit.key, stage, input_hash, config_hash)
    started = perf_counter()
    try:
        result = function(ctx, unit)
        result.seconds = perf_counter() - started
        ctx.write_json(f"reports/{stage}.{unit.key}.json", {
            "stage": stage, "unit": unit.key, "input_hash": input_hash,
            "config_hash": config_hash, "counts": result.counts,
            "warnings": result.warnings, "seconds": result.seconds,
            "outputs": result.outputs,
        })
        result.outputs = dict(ctx.outputs)
        ctx.state.finish(unit.key, stage, result)
        return result
    except Exception as exc:
        ctx.state.fail(unit.key, stage, f"{type(exc).__name__}: {exc}")
        raise


def run_text_pipeline(ctx: StageContext) -> dict[str, StageResult]:
    from lnab.stages import s1_ingest, s3_clean, s4_structure

    unit = WorkUnit(ctx.paths.root.name)
    common_code = {name: file_hash(Path(__file__).with_name(name))
                   for name in ("runner.py", "models.py", "config.py")}
    results = {}
    for stage, module, options in (
        ("s1_ingest", s1_ingest, {"min_text_chars": ctx.settings.text.min_text_chars,
                                "engine": pymupdf.VersionBind,
                                "series_id": ctx.series_id, "volume": ctx.volume}),
        ("s3_clean", s3_clean, {}),
        ("s4_structure", s4_structure, ctx.settings.text.model_dump()),
    ):
        # Include helper modules too: S3/S4 share heading/reflow policy with S1.
        code = {m.__name__: file_hash(Path(m.__file__))
                for m in (s1_ingest, s3_clean, s4_structure)}
        inputs = {"source": ctx.source_hash,
                  "dependencies": {key: {path: digest for path, digest in value.outputs.items()
                                         if not path.startswith("reports/")}
                                   for key, value in results.items()}}
        results[stage] = run_stage(ctx, unit, stage, module.run, inputs,
                                   {"options": options, "code": code, "shared": common_code})
    return results
