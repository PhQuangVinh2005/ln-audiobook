"""Identity-neutral, allowlisted ID/numeric events. Never serialize content/errors."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone, timedelta
import fcntl
import json
import re
import statistics
import sys
import time
import threading
from zoneinfo import ZoneInfo

from lnab.storage import atomic_write, json_text, validate_id

LOCAL = ZoneInfo("Asia/Bangkok")
CURRENT = ContextVar("lnab_trace", default=None)
IDS = ("book", "chapter", "stage", "unit", "attempt", "role", "model_id", "service_id")
FIELDS = set(IDS) | {"duration_s", "prompt_tokens", "completion_tokens", "prefill_tok_s",
    "decode_tok_s", "finish_reason", "status", "error_class", "cached", "segments",
    "total_segments", "total_chapters", "used_mib", "free_mib", "count", "pid",
    "reason_code", "degraded_segments", "cached_tokens", "cost_usd", "reserved_usd"}


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Trace:
    def __init__(self, work, run_id, *, book=None, clock=None, monotonic=None):
        self.run_id = validate_id(run_id)
        self.path = work/"runs"/run_id/"events.jsonl"
        self.book = book
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self.monotonic = monotonic or time.monotonic
        self.io_error_class = None

    def emit(self, event, **values):
        unknown = values.keys() - FIELDS
        if unknown:
            raise ValueError("Unsupported trace fields: " + ",".join(sorted(unknown)))
        now = self.clock()
        values = {key: value for key, value in values.items() if value is None or
                  isinstance(value, (str, int, float, bool))}
        row = dict.fromkeys(IDS)
        row.update(book=self.book)
        row.update(values)
        row.update(ts_utc=now.astimezone(timezone.utc).isoformat(timespec="milliseconds"),
                   ts_local=now.astimezone(LOCAL).isoformat(timespec="milliseconds"),
                   run_id=self.run_id, event=event)
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                fcntl.flock(stream, fcntl.LOCK_EX)
                stream.write(json.dumps(row, ensure_ascii=True, separators=(",", ":")) + "\n")
                stream.flush()
                fcntl.flock(stream, fcntl.LOCK_UN)
        except OSError as exc:
            # Receipts remain strict/durable; optional observability cannot kill work.
            self.io_error_class = type(exc).__name__

    @contextmanager
    def active(self):
        token = CURRENT.set(self)
        try:
            yield self
        finally:
            CURRENT.reset(token)


def emit(event, **values):
    trace = CURRENT.get()
    if trace:
        trace.emit(event, **values)


def coordinates(state, name="", **extra):
    unit = name or state.unit
    match = re.search(r"(?:ch|c)(\d{3})(?:[-/]|$)", unit) or re.search(r"ch(\d+)", state.unit)
    return {"stage": getattr(state, "stage", "inference"), "unit": unit,
            "chapter": int(match[1]) if match else None, **extra}


@contextmanager
def span(stage, *, chapter=None, unit=None, **extra):
    trace = CURRENT.get()
    start = trace.monotonic() if trace else time.monotonic()
    emit("stage_start", stage=stage, chapter=chapter, unit=unit, **extra)
    try:
        yield
    except BaseException as exc:
        emit("failure", stage=stage, chapter=chapter, unit=unit, error_class=type(exc).__name__, status="failed")
        raise
    finally:
        end = trace.monotonic() if trace else time.monotonic()
        emit("stage_end", stage=stage, chapter=chapter, unit=unit, duration_s=end-start, **extra)


class TimestampStream:
    """Prefix every physical worker log line; content never enters events."""
    def __init__(self, stream):
        self.stream, self.start = stream, True
        self.lock = threading.RLock()
        self.write_errors = 0

    def write(self, text):
        length = len(text)
        try:
            if isinstance(text, (bytes, bytearray, memoryview)):
                text = bytes(text).decode("utf-8", errors="replace")
            def output(value):
                try:
                    self.stream.write(value)
                except TypeError:
                    self.stream.write(value.encode("utf-8", errors="replace"))
            with self.lock:
                for part in text.splitlines(keepends=True):
                    if self.start and part:
                        now = datetime.now(timezone.utc)
                        output(now.isoformat(timespec="milliseconds") + " " +
                               now.astimezone(LOCAL).isoformat(timespec="milliseconds") + " ")
                    output(part)
                    self.start = part.endswith("\n")
        except Exception:
            self.write_errors += 1
        return length

    def flush(self):
        try:
            self.stream.flush()
        except Exception:
            self.write_errors += 1

    @property
    def buffer(self):
        # Click probes/writes binary output here. Keep it on the same safe path.
        return self

    @property
    def encoding(self):
        return getattr(self.stream, "encoding", None) or "utf-8"

    @property
    def errors(self):
        return "replace"

    def isatty(self):
        try:
            return self.stream.isatty()
        except Exception:
            return False

    def __getattr__(self, name):
        return getattr(self.stream, name)


def timestamp_logs():
    if not isinstance(sys.stdout, TimestampStream):
        sys.stdout = TimestampStream(sys.stdout)
    if not isinstance(sys.stderr, TimestampStream):
        sys.stderr = TimestampStream(sys.stderr)


def read_events(path):
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # Interrupted last append is not a complete event.
    return rows


def timings(work, *, run_id=None, book=None):
    if run_id:
        validate_id(run_id)
    paths = [work/"runs"/run_id/"events.jsonl"] if run_id else sorted((work/"runs").glob("*/events.jsonl"))
    rows = [r for p in paths for r in read_events(p) if book is None or r["book"] == book]
    if not run_id and rows:
        latest = max(rows, key=lambda r: r["ts_utc"])["run_id"]
        rows = [r for r in rows if r["run_id"] == latest]
        run_id = latest
    stages, chapters = {}, {}
    active_stages, active_calls = {}, {}
    def bucket():
        return {"wall_s": 0., "request_s": 0., "calls": 0, "retries": 0, "failures": 0,
                "splits": 0, "degraded_segments": 0, "prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0,
                "settled_usd": 0., "reserved_usd": 0., "prefill": [], "decode": []}
    degraded = set()
    for row in rows:
        key = (row["stage"], row["chapter"], row["unit"], row["attempt"])
        if row["event"] == "stage_start":
            active_stages[key] = row
        elif row["event"] == "stage_end":
            active_stages.pop(key, None)
        elif row["event"] == "call_start":
            active_calls[key] = row
        elif row["event"] == "call_end":
            active_calls.pop(key, None)
        groups = []
        if row["stage"]:
            groups.append(stages.setdefault(row["stage"], bucket()))
        if row["chapter"] is not None:
            groups.append(chapters.setdefault(str(row["chapter"]), bucket()))
        if row["event"] == "p2_validation_degraded":
            identifier = (row["book"], row["chapter"], row["unit"])
            if identifier not in degraded:
                for group in groups:
                    group["degraded_segments"] += 1
                degraded.add(identifier)
        for group in groups:
            event = row["event"]
            if event == "stage_end":
                group["wall_s"] += row.get("duration_s", 0)
            elif event == "call_end":
                group["calls"] += 1
                group["request_s"] += row.get("duration_s", 0)
                for key in ("prompt_tokens", "cached_tokens", "completion_tokens", "reserved_usd"):
                    group[key] += row.get(key) or 0
                group["settled_usd"] += row.get("cost_usd") or 0
                for source, key in (("prefill_tok_s", "prefill"), ("decode_tok_s", "decode")):
                    if row.get(source) is not None:
                        group[key].append(row[source])
            elif event in ("retry", "failure", "split"):
                if event != "failure" or row.get("error_class") != "CancelledWork":
                    group[{"retry": "retries", "failure": "failures", "split": "splits"}[event]] += 1
    for group in [*stages.values(), *chapters.values()]:
        for key in ("prefill", "decode"):
            values = group.pop(key)
            group[key+"_median_tok_s"] = statistics.median(values) if values else None
    completed = {r["chapter"]: r for r in rows if r["event"] == "chapter_end" and r.get("status") == "done"}
    done = sum(row.get("segments", 0) for row in completed.values())
    starts = [r for r in rows if r["event"] == "run_start"]
    total = starts[-1].get("total_segments", 0) if starts else 0
    # End-to-end chapter rate includes P2-P7, excludes whole-volume E1 bootstrap.
    duration = sum(row.get("duration_s", 0) for row in completed.values())
    seconds_per_segment = duration / done if done else None
    remaining = max(0, total-done) * seconds_per_segment if seconds_per_segment is not None else None
    # Anchor to a persisted checkpoint, not "now": CLI and the saved Markdown
    # must show the SAME ETA between chapter checkpoints and across pause/resume.
    anchors = [r for r in rows if r["event"] in {"run_start", "chapter_end"}]
    anchor = datetime.fromisoformat(anchors[-1]["ts_utc"]) if anchors else None
    eta = anchor + timedelta(seconds=remaining) if anchor and remaining is not None else None
    ends = [r for r in rows if r["event"] == "run_end"]
    status = "running" if starts else "unknown"
    if ends and (not starts or ends[-1]["ts_utc"] >= starts[-1]["ts_utc"]):
        status = ends[-1].get("status")
    if status == "done":
        remaining, eta = 0, datetime.fromisoformat(ends[-1]["ts_utc"])
    elif status in {"failed", "paused"}:
        eta = None
    return {"run_id": run_id, "book": book, "stages": stages, "chapters": chapters,
            "segments_done": done, "segments_total": total, "completed_chapters": sorted(completed),
            "start_time_utc": starts[0]["ts_utc"] if starts else None,
            "start_time_local": starts[0]["ts_local"] if starts else None,
            "seconds_per_segment": seconds_per_segment, "eta_seconds": remaining,
            "status": status, "degraded_segments": len(degraded),
            "eta_anchor_utc": anchor.isoformat(timespec="milliseconds") if anchor else None,
            "eta_local": eta.astimezone(LOCAL).isoformat(timespec="milliseconds") if eta else None,
            "eta_scope": ("Remaining P3-P6 at completed-chapter rate; T1/G1 excluded."
                          if "t1_discovery" in stages else
                          "Remaining P2-P7 at completed-chapter rate; E1/E1b bootstrap excluded."),
            "active_stages": list(active_stages.values()), "active_calls": list(active_calls.values()),
            "last_event": rows[-1] if rows else None}


def watchdog_status(work, run_id):
    """Optional visible supervisor status written by the detached watchdog."""
    path = work/"runs"/run_id/"status.json"
    if not path.is_file():
        return None
    try:
        import json as _json
        data = _json.loads(path.read_text())
    except (ValueError, OSError):
        return None
    return f"{data.get('status', 'UNKNOWN')} — {data.get('reason', '')[:200]}"


def write_progress(work, run_id, destination, *, book):
    report = timings(work, run_id=run_id, book=book)
    atomic_write(destination.with_suffix(".json"), json_text(report))
    supervisor = watchdog_status(work, run_id)
    lines = ["# Production progress", "", f"Run: {run_id}", f"Status: {report['status']}",
             *([f"STATUS: {supervisor}"] if supervisor else []),
             f"Start: {report['start_time_local']}", f"Segments: {report['segments_done']}/{report['segments_total']}",
             f"ETA (Asia/Bangkok): {report['eta_local'] or 'unavailable while stopped or before first completed chapter'}", "",
             "| Stage | Wall min | Request min | Calls | Retries | Failures | Splits | Degraded segments | Output tokens | Decode tok/s |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for stage, r in report["stages"].items():
        lines.append(f"| {stage} | {r['wall_s']/60:.2f} | {r['request_s']/60:.2f} | {r['calls']} | "
            f"{r['retries']} | {r['failures']} | {r['splits']} | {r['degraded_segments']} | {r['completion_tokens']} | {r['decode_median_tok_s']} |")
    if any(r["settled_usd"] or r["reserved_usd"] for r in report["stages"].values()):
        lines += ["", "## Tokens and USD (settled = priced from provider usage; reserved = uncertain, kept at the upper bound)", "",
                  "| Scope | Input tokens | Cached input | Output tokens | Settled USD | Reserved USD |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for scope, rows in (("stage", report["stages"]), ("chapter", report["chapters"])):
            lines += [f"| {scope} {name} | {r['prompt_tokens']} | {r['cached_tokens']} | {r['completion_tokens']} | "
                      f"{r['settled_usd']:.4f} | {r['reserved_usd']:.4f} |" for name, r in rows.items()]
    lines += ["", "## P2 degraded segments by chapter", ""]
    lines += [f"- Chapter {chapter}: {r['degraded_segments']}" for chapter, r in report["chapters"].items()]
    failures = read_events(work/"runs"/run_id/"failures.jsonl")
    if failures:
        failure = failures[-1]
        heading = "FAILED" if report["status"] == "failed" else "Previous failure (retained)"
        lines += ["", f"## {heading}", "", *[f"- {key}: {failure.get(key)}" for key in
            ("ts_utc", "ts_local", "chapter", "stage", "unit", "error_class", "message")]]
    lines += ["", report["eta_scope"], ""]
    atomic_write(destination, "\n".join(lines))
    return report


def record_failure(work, run_id, *, book, chapter, stage, unit, error_class, message):
    """Private failure detail sidecar; free-text messages never enter events.jsonl."""
    now = datetime.now(timezone.utc)
    row = {"ts_utc": now.isoformat(timespec="milliseconds"),
           "ts_local": now.astimezone(LOCAL).isoformat(timespec="milliseconds"),
           "book": book, "chapter": chapter, "stage": stage, "unit": unit,
           "error_class": error_class, "message": message}
    path = work/"runs"/validate_id(run_id)/"failures.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        fcntl.flock(stream, fcntl.LOCK_UN)
