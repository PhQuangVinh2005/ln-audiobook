"""Durable unattended whole-volume TEXT pipeline. No approval or audio operations."""
import json
import shutil
import sqlite3
from time import perf_counter

from lnab import tracing
from lnab.cache import CancelledWork, StaleWork
from lnab.models import ChapterRecord
from lnab.providers.registry import load_registry
from lnab.providers.router import ModelRouter
from lnab.providers.safety import RunPaused
from lnab.services.hardware import preflight
from lnab.storage import ArtifactConflict, atomic_write, file_hash, json_text, library_lock
from lnab.translation import literary, pipeline, term_drift


def archive(root, work, book_id):
    """Immutable copy and SQLite backup before any regeneration; never remove originals."""
    destination = work/"v3.2/archive"/book_id
    receipt = destination/"manifest.json"
    if receipt.is_file():
        manifest = json.loads(receipt.read_text())
        for name, digest in manifest["files"].items():
            if file_hash(destination/name) != digest:
                raise ArtifactConflict("Edited archive retained: " + name)
        return manifest
    from lnab.translation.frozen_source import book_context
    from lnab.config import load_config
    settings, _ = load_config(root/"config/default.yaml")
    ctx = book_context(book_id, settings, root, work)
    destination.mkdir(parents=True, exist_ok=True)
    files = {}
    for source, target in ((ctx.paths.root, destination/"book"),
                           (work/"series"/ctx.series_id, destination/"series")):
        for path in source.rglob("*"):
            if not path.is_file() or path.name.endswith(("-wal", "-shm", ".lock")):
                continue
            relative = path.relative_to(source)
            out = target/relative
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists():
                if path.suffix == ".db":
                    with sqlite3.connect(path.resolve().as_uri()+"?mode=ro", uri=True) as src, sqlite3.connect(out) as dst:
                        src.backup(dst)
                else:
                    shutil.copy2(path, out)
            elif path.suffix != ".db" and file_hash(path) != file_hash(out):
                raise ArtifactConflict("Archive collision: " + str(out))
            files[str(out.relative_to(destination))] = file_hash(out)
    manifest = {"book": book_id, "files": files, "created_at": tracing.utc_now()}
    atomic_write(receipt, json_text(manifest))
    return manifest


def report_phase(work, run_id):
    """Private report directory for this run; V3.2 stays the default."""
    marker = work/"runs"/run_id/"report-phase.json"
    name = json.loads(marker.read_text())["phase"] if marker.is_file() else "v3.2"
    if not name.replace("-", "").replace(".", "").isalnum():
        raise ArtifactConflict("Invalid report phase name")
    return work/name


def _degradations(phase):
    path = phase/"degradations.json"
    return json.loads(path.read_text()) if path.is_file() else []


def _save_degradations(phase, ctx):
    rows = getattr(ctx, "degradations", [])
    if not rows:
        return _degradations(phase)
    known = _degradations(phase)
    signatures = {(r["chapter"], r["stage"], r["unit"], r["kind"], tuple(r["ids"])) for r in known}
    for row in rows:
        signature = (row["chapter"], row["stage"], row["unit"], row["kind"], tuple(row["ids"]))
        if signature not in signatures:
            known.append(row)
            signatures.add(signature)
    atomic_write(phase/"degradations.json", json_text(known))
    return known


def volume_models(settings, root, model_roles=()):
    """Role registry for a volume run plus its API (non-local) models. Thinking and fallback stay refused."""
    registry = load_registry(root/settings.models_registry, model_roles)
    models = [registry.entry(r.model) for r in registry.roles.values()]
    if any(m.thinking for m in models) or any(r.fallback.mode != "off" for r in registry.roles.values()):
        raise ValueError("Unattended volume text run requires thinking-off roles without fallback")
    return registry, [m for m in {m.id: m for m in models}.values() if m.provider not in {"llamacpp", "local_openai"}]


def policy_fingerprint(root):
    return {str(p.relative_to(root)): file_hash(p) for p in (root/"config").rglob("*")
            if p.is_file() and p.name != "local.yaml" and not p.name.startswith("local-")}


def snapshot_human(store):
    data = store.load(include_retired=True, include_rejected=True)
    # Preserve whole protected records, not only their status labels.
    result = {}
    for kind, values in data.items():
        result[kind] = {r["id"]: r for r in values if r["origin"] == "manual" or
                        r["status"] in {"approved", "rejected"} or r.get("same_as") or
                        any(f["status"] in {"approved", "rejected"} for f in r.get("facts", [])) or
                        (r.get("identity") or {}).get("status") in {"approved", "rejected"}}
    return result


def ensure_human_unchanged(store, snapshot):
    latest = store.load(include_retired=True, include_rejected=True)
    for kind, records in snapshot.items():
        lookup = {r["id"]: r for r in latest[kind]}
        if any(lookup.get(identifier) != row for identifier, row in records.items()):
            raise ArtifactConflict("Protected human knowledge changed; refusing unattended continuation")


USAGE = ("prompt_tokens", "cached_tokens", "completion_tokens", "settled_usd", "reserved_usd")


def report(ctx, work, run_id, numbers, *, status, blocked=()):
    """Executed by the worker after every chapter, including partial/failed runs."""
    from lnab.translation.fixed_eval import score
    phase = report_phase(work, run_id)
    phase.mkdir(parents=True, exist_ok=True)
    timing = tracing.write_progress(work, run_id, phase/"progress.md", book=ctx.paths.root.name)
    source = literary.saved(ctx, "v2_source", "v2-source")["segments"]
    complete, contexts, outputs, hints = [], {}, {}, []
    for number in numbers:
        job = ctx.state.job(f"ch{number:03d}", "p7_memory")
        if not job or job["status"] != "DONE":
            continue
        complete.append(number)
        contexts.update(literary.saved(ctx, "p3_context", f"ch{number:03d}")["contexts"])
        outputs.update(literary.checked_candidate(ctx, number))
        hints.extend(literary.saved(ctx, "p2_analysis", f"ch{number:03d}")["segments"])
    selected = [r for r in source if r["chapter"] in complete]
    from lnab.glossary.store import KnowledgeStore
    from lnab.translation.context import load_policy
    import yaml
    series = work/"series"/ctx.series_id
    _, _, glossary = load_policy(ctx.root, series)
    inputs = {"rows": selected, "contexts": contexts, "all_cards": KnowledgeStore(series).load()["characters"],
              "glossary": glossary, "calques": yaml.safe_load((ctx.root/"config/calques.yaml").read_text()) or []}
    scores = score(inputs, outputs) if outputs else None
    unknown = {key: sum(h.get(key) in {"unknown", "unlisted", None} for h in hints)
               for key in ("speaker", "addressee")}
    quote_units = [q for h in hints for q in h.get("quote_attribution", {}).values() if q.get("type") == "speech"]
    quote_unknown = {key: sum(q.get(key) in {"unknown", "unlisted", None} for q in quote_units)
                     for key in ("speaker", "addressee")}
    unknown_rates = {"parent": {k: v/len(hints) if hints else None for k, v in unknown.items()},
                     "speech_quote": {k: v/len(quote_units) if quote_units else None for k, v in quote_unknown.items()}}
    reference_path = work/"v3.1/reference/full.json"
    reference = json.loads(reference_path.read_text()) if reference_path.is_file() else None
    comparison = None
    first = [r for r in selected if r["chapter"] <= 3]
    if first:
        comparison = score({**inputs, "rows": first}, {r["id"]: outputs[r["id"]] for r in first})
    inventory = json.loads((phase/"inventory.json").read_text()) if (phase/"inventory.json").is_file() else {}
    projection = [{"volume": r["volume"], "segments": r.get("segments"),
        "estimated_hours": r.get("segments", 0)*timing["seconds_per_segment"]/3600
            if timing["seconds_per_segment"] and r.get("segments") else None,
        "scope": "P2-P7 measured rate; whole-volume E1/E1b bootstrap estimated separately at final completion"}
        for r in inventory.get("volumes", []) if r["volume"] > 1 and r["format"] != "image-only PDF"]
    # At completion, include measured E1/E1b bootstrap cost per segment in total projection.
    bootstrap = sum(v["request_s"] for stage, v in timing["stages"].items()
                    if stage in {"e1_extract", "e1_consolidate"})
    if status == "done" and timing["segments_done"]:
        for row in projection:
            if row["estimated_hours"] is not None:
                row["estimated_hours"] += row["segments"]*bootstrap/timing["segments_done"]/3600
                row["scope"] = "Measured volume-1 E1/E1b request + P2-P7 chapter wall seconds per segment; extrapolation, not guarantee"
    events = tracing.read_events(work/"runs"/run_id/"events.jsonl")
    per_chapter = {}
    for row in events:
        if row["event"] != "call_end" or not row.get("chapter"):
            continue
        bucket = per_chapter.setdefault(str(row["chapter"]), {"calls": 0, "request_s": 0.0,
            "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "settled_usd": 0.0,
            "reserved_usd": 0.0, "decode_tok_s": []})
        bucket["calls"] += 1
        bucket["request_s"] += row.get("duration_s", 0) or 0
        bucket["prompt_tokens"] += row.get("prompt_tokens", 0) or 0
        bucket["completion_tokens"] += row.get("completion_tokens", 0) or 0
        bucket["cached_tokens"] += row.get("cached_tokens") or 0
        bucket["settled_usd"] += row.get("cost_usd") or 0
        bucket["reserved_usd"] += row.get("reserved_usd") or 0
        if row.get("decode_tok_s"):
            bucket["decode_tok_s"].append(row["decode_tok_s"])
    for bucket in per_chapter.values():
        values = bucket.pop("decode_tok_s")
        bucket["decode_median_tok_s"] = sorted(values)[len(values)//2] if values else None
    for start in (row for row in events if row["event"] == "chapter_start"):
        end = next((row for row in events if row["event"] == "chapter_end"
                    and row.get("chapter") == start.get("chapter") and row.get("status") == "done"), None)
        if end:
            per_chapter.setdefault(str(start["chapter"]), {})["wall_s"] = end.get("duration_s")
    incidents = phase/"incidents.md"
    autofix = phase/"autofix.json"
    export = phase/"export"/ctx.paths.root.name/f"{ctx.paths.root.name}.vi.md"
    result = {"run_id": run_id, "status": status, "chapters_done": complete, "blocked_chapters": list(blocked),
        "degradations": _degradations(phase), "per_chapter_calls": per_chapter,
        "incidents_path": str(incidents) if incidents.is_file() else None,
        "incidents_tail": incidents.read_text().splitlines() if incidents.is_file() else [],
        "autofix": json.loads(autofix.read_text()) if autofix.is_file() else {"fixes": []},
        "term_drift": term_drift.summary(work),
        "volume_export": str(export) if export.is_file() else None,
        "p2_degraded_by_chapter": {n: r["degraded_segments"] for n, r in timing["chapters"].items()},
        "timings": timing, "usage_by_stage": {k: {f: v[f] for f in USAGE} for k, v in timing["stages"].items()},
        "ledger": ctx.models.ledger.summary() if getattr(ctx, "models", None) and ctx.models.ledger else None,
        "scores": scores, "unknown_parent_counts": unknown, "parent_units": len(hints),
        "unknown_quote_counts": quote_unknown, "speech_quote_units": len(quote_units),
        "unknown_rates": unknown_rates, "hard_flags": scores["checker"]["hard"] if scores else None,
        "first_three_scores": comparison, "v3_9b_reference": reference["scores"] if reference else None,
        "projection": projection, "automatic_approvals": 0, "audio_calls": 0}
    atomic_write(phase/"report.json", json_text(result))
    lines = ["# V3.2 unattended text run", "", f"Status: {status}", f"Run: {run_id}",
        f"Completed chapters: {complete}; blocked: {list(blocked)}", "",
        "## Timings", "", (phase/"progress.md").read_text(), "## L1–L6 and coverage", "",
        json_text(scores and {k: scores[k] for k in ("counts", "coverage")}), "",
        f"Hard checker flags: {result['hard_flags']}",
        "## Unknown attribution (counts / denominators)", "", json_text({
            "parents": unknown, "parent_denominator": len(hints),
            "speech_quotes": quote_unknown, "speech_quote_denominator": len(quote_units), "rates": unknown_rates}),
        "", "## Chapter 1–3 vs V3 9B reference", "",
        json_text({"new": comparison and comparison["counts"], "old": reference and reference["scores"]["counts"]}),
        "", "## Per-chapter calls/tokens (events)", "", json_text(per_chapter),
        "", "## Tokens and USD by stage (settled / reserved)", "", json_text(result["usage_by_stage"]),
        "", "## Cost ledger", "", json_text(result["ledger"]),
        "", "## Degradations (never invented content)", "", json_text(_degradations(phase)),
        "", "## Incidents and recoveries", "", *(result["incidents_tail"] or ["No incidents recorded."]),
        "", "## Automatic code fixes", "", json_text(result["autofix"]),
        "", "## Term drift summary", "", json_text(result["term_drift"]),
        "", "## Full-volume Markdown export", "", result["volume_export"] or "not written (incomplete run)",
        "", "## Volumes 2–26 projection (no inference authorized)", "", json_text(projection),
        "", "Knowledge remains proposed/provisional. Reading heads/approvals unchanged. No audio.",
        "Lexical flags are not semantic acceptance; paired anchors may be empty. Human review intentionally not required for this run.", ""]
    atomic_write(phase/"report.md", "\n".join(lines))
    return result


def volume_export(ctx, phase, numbers):
    """Deterministic whole-volume Markdown export, chapters in order."""
    source = literary.saved(ctx, "v2_source", "v2-source")["segments"]
    parts = []
    for number in numbers:
        chapter = json.loads(ctx.paths.path(f"segments/ch{number:03d}.json").read_text())
        rows = [r for r in source if r["chapter"] == number]
        output = literary.checked_candidate(ctx, number)
        parts.append(literary._markdown(chapter["title_en"], rows, output).strip())
    path = phase/"export"/ctx.paths.root.name/f"{ctx.paths.root.name}.vi.md"
    atomic_write(path, "\n\n".join(parts) + "\n")
    return path


def _drift(ctx, work, numbers):
    """Cumulative private observability; reads completed text, never writes state."""
    source = literary.saved(ctx, "v2_source", "v2-source")["segments"]
    outputs = {}
    for number in numbers:
        job = ctx.state.job(f"ch{number:03d}", "p7_memory")
        if job and job["status"] == "DONE":
            try:
                outputs.update(literary.checked_candidate(ctx, number))
            except Exception:
                continue
    done = sorted({r["chapter"] for r in source if r["id"] in outputs})
    term_drift.write(work, ctx.paths.root.name, source, outputs, done)


def _observe(label, operation, *args, **kwargs):
    try:
        return operation(*args, **kwargs)
    except Exception as exc:
        tracing.emit("measurement_unavailable", stage=label, error_class=type(exc).__name__)
        print(f"{label} report unavailable: {type(exc).__name__}", flush=True)
        return None


def run(book_id, settings, root, work, *, run_id, explicit, services, cancel_check, chapters=None,
        model_roles=(), model_run_id=None, model_cost_cap=None):
    from lnab.application import book_context, chapter_numbers
    from lnab.glossary.store import KnowledgeStore
    registry, remote = volume_models(settings, root, model_roles)
    local = len(remote) < len({r.model for r in registry.roles.values()})
    trace = tracing.Trace(work, run_id, book=book_id)
    phase = report_phase(work, run_id)
    phase.mkdir(parents=True, exist_ok=True)
    with library_lock(work), trace.active():
        if not (phase/"archive"/book_id/"manifest.json").is_file():
            archive(root, work, book_id)
        ctx = book_context(book_id, settings, root, work)
        numbers = sorted(int(p.stem[2:]) for p in ctx.paths.path("segments").glob("ch*.json"))
        # E1/E1b cover the whole volume; P2-P7, export and the report only the selected chapters.
        selected = [n for n in chapter_numbers(chapters) if n in numbers] if chapters else numbers
        total = sum(len(ChapterRecord.model_validate_json(ctx.paths.path(f"segments/ch{n:03d}.json").read_text()).segments)
                    for n in selected)
        ctx.cancel_check = cancel_check
        ctx.v2_calls, ctx.v2_active = 0, None
        ctx.services = services
        ctx.models = ModelRouter(settings, root, work, services, registry=registry,
                                 run_id=model_run_id, cost_cap=model_cost_cap)
        ctx.models.cancel_check = cancel_check
        original_heads = {n: ctx.state.head(n) for n in numbers}
        knowledge = KnowledgeStore(work/"series"/ctx.series_id)
        protected = snapshot_human(knowledge)
        def admission():
            try:
                record = preflight(root)
            except Exception as exc:
                tracing.emit("blocked", error_class=type(exc).__name__, status="gpu_admission")
                raise
            gpu = record["gpu"]["gpus"][0]
            tracing.emit("admission", used_mib=gpu["used_mib"], free_mib=gpu["free_mib"])
        if local:  # An API-only run needs no GPU admission.
            services.launch_admission = admission
        tracing.emit("run_start", total_segments=total, total_chapters=len(selected))
        _observe("progress", tracing.write_progress, work, run_id, phase/"progress.md", book=book_id)
        active_chapter = None
        try:
            cancel_check()
            pipeline.run(ctx, numbers, None, work, action="enrich", explicit=explicit,
                         generate_check=False, full_volume=True)
            ensure_human_unchanged(knowledge, protected)
            for number in selected:
                active_chapter = number
                cancel_check()
                previous = [r for r in tracing.read_events(trace.path) if r["event"] == "chapter_end"
                            and r["chapter"] == number and r.get("status") == "done"]
                old = ctx.state.job(f"ch{number:03d}", "p7_memory")
                if previous and old and old["status"] == "DONE":
                    continue
                start = perf_counter()
                ctx.current_chapter = number
                ctx.failure_context = {"chapter": number, "stage": "p2_analysis", "unit": f"ch{number:03d}"}
                tracing.emit("chapter_start", chapter=number)
                pipeline.run(ctx, [number], None, work, action="analyze", explicit=explicit,
                             generate_check=False, full_volume=True)
                literary.run(ctx, [number], work, explicit=explicit, full_volume=True)
                ensure_human_unchanged(knowledge, protected)
                if original_heads != {n: ctx.state.head(n) for n in numbers}:
                    raise RuntimeError("Unattended run changed reading heads")
                chapter = ChapterRecord.model_validate_json(ctx.paths.path(f"segments/ch{number:03d}.json").read_text())
                output = literary.checked_candidate(ctx, number)
                rows = [{"id": s.id, "styles": [v.model_dump() for v in s.styles], "text": s.text_en} for s in chapter.segments]
                export = phase/"export"/book_id/f"ch{number:03d}.vi.md"
                with tracing.span("markdown_export", chapter=number):
                    atomic_write(export, literary._markdown(chapter.title_en, rows, output))
                tracing.emit("chapter_end", chapter=number, status="done", segments=len(chapter.segments),
                             duration_s=perf_counter()-start)
                _save_degradations(phase, ctx)
                _observe("term_drift", _drift, ctx, work, selected)
                _observe("report", report, ctx, work, run_id, selected, status="running")
            volume_export(ctx, phase, selected)
            tracing.emit("run_end", status="done")
            return _observe("report", report, ctx, work, run_id, selected, status="done") or {
                "run_id": run_id, "status": "done", "chapters_done": selected,
                "report_unavailable": True}
        except BaseException as exc:
            if ctx.v2_active and not isinstance(exc, (StaleWork, CancelledWork, RunPaused)):
                ctx.state.fail(*ctx.v2_active, f"{type(exc).__name__}: {exc}")
            status = "paused" if isinstance(exc, (CancelledWork, RunPaused)) else "failed"
            location = getattr(ctx, "failure_context", {
                "chapter": active_chapter, "stage": "volume_text", "unit": book_id})
            tracing.emit("failure", **location, error_class=type(exc).__name__, status=status)
            blocked = [] if status == "paused" else [
                n for n in selected if active_chapter is None or n >= active_chapter]
            for number in blocked:
                tracing.emit("blocked", chapter=number, status="upstream_failure")
            tracing.emit("run_end", status=status)
            # Publish the failure BEFORE optional score/report construction can fail.
            try:
                if status == "failed":
                    tracing.record_failure(work, run_id, book=book_id, **location,
                                           error_class=type(exc).__name__, message=str(exc))
                tracing.write_progress(work, run_id, phase/"progress.md", book=book_id)
                if ctx.state.job("v2-source", "v2_source") and ctx.state.job("v2-source", "v2_source")["status"] == "DONE":
                    report(ctx, work, run_id, selected, status=status, blocked=blocked)
            except Exception as reporting_error:
                print(f"Failure reporting error: {type(reporting_error).__name__}", flush=True)
            if isinstance(exc, RunPaused):
                # Resumable stop: the marker keeps the watchdog and any restarted worker idle until
                # `run-control resume`; the error text is already redacted.
                atomic_write(work/"runs"/run_id/"pause", "requested\n")
                raise CancelledWork(f"{type(exc).__name__}: {exc}") from exc
            raise
