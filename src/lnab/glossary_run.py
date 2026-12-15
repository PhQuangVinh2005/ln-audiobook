"""Application boundary for the authorized, isolated glossary experiment."""
import json
import signal
import threading

from lnab import tracing
from lnab.cache import CancelledWork
from lnab.services.factory import ServicePool
from lnab.storage import atomic_write, json_text, library_lock, validate_id
from lnab.translation import glossary_run
from lnab.translation.frozen_source import book_context


def execute(book, settings, root, work, *, run_id, operation="run", chapters="1-3", services=None):
    validate_id(run_id)
    if chapters != "1-3":
        raise ValueError("V3.3 scope is exactly volume 1 chapters 1–3")
    if operation not in {"prepare", "run", "status"}:
        raise ValueError("Use prepare, run or status")
    work = work.expanduser().resolve()
    phase = work/"v3.3"
    if operation == "status":
        report = phase/"report.json"
        if report.exists():
            data = json.loads(report.read_text())
            return {k: data[k] for k in ("run_id", "status", "segments", "changed_segments")}
        return tracing.timings(work, run_id=run_id, book=book)
    with library_lock(work):
        ctx = book_context(book, settings, root, work)
        if ctx.volume != 1:
            raise ValueError("V3.3 inference authorizes volume 1 only")
        manifest = phase/"run.json"
        identity = {"run_id": run_id, "book": book, "series": ctx.series_id, "chapters": [1, 2, 3]}
        if not manifest.exists() and (work/"runs"/run_id/"events.jsonl").exists():
            raise ValueError("Use a new isolated run ID; an existing event stream is retained")
        if manifest.exists() and json.loads(manifest.read_text()) != identity:
            raise ValueError("Existing V3.3 workspace belongs to another run; retained unchanged")
        atomic_write(manifest, json_text(identity))
        event_alias = phase/"events.jsonl"
        if not event_alias.exists() and not event_alias.is_symlink():
            event_alias.symlink_to(work/"runs"/run_id/"events.jsonl")
        prepared = glossary_run.prepare(ctx, work, phase)
        if operation == "prepare":
            return {**prepared, "run_id": run_id, "status": "prepared", "artifacts": str(phase)}
        tracing.timestamp_logs()
        stopped = threading.Event()
        previous = {}
        if threading.current_thread() is threading.main_thread():
            for signum in (signal.SIGINT, signal.SIGTERM):
                previous[signum] = signal.signal(signum, lambda *_: stopped.set())
        def cancel():
            pause = work/"runs"/run_id/"pause"
            if stopped.is_set() or pause.is_file() and pause.read_text().strip() == "requested":
                raise CancelledWork("Glossary experiment paused at a safe request boundary")
        pool = services or ServicePool(settings, root, work)
        try:
            value = glossary_run.run(settings, root, work, phase, book=book, series_id=ctx.series_id,
                                     run_id=run_id, pool=pool, cancel_check=cancel)
            return {k: value[k] for k in ("run_id", "status", "segments", "changed_segments")}
        finally:
            pool.close()
            for signum, handler in previous.items():
                signal.signal(signum, handler)
