"""Persistent jobs outside UI scripts. One worker and one claimed job per library."""
from contextlib import contextmanager
import fcntl
import json
import signal
import threading
import uuid

from lnab.cache import CancelledWork
from lnab.config import Settings
from lnab.queue import Queue
from lnab.services.factory import ServicePool
from lnab import tracing


@contextmanager
def worker_lock(work):
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".worker.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another worker owns this library") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def run_worker(work, *, once=False, drain=False, execute=None, pool_factory=ServicePool,
               heartbeat_seconds=2, idle_seconds=1, run_id=None):
    from pathlib import Path
    from lnab.application import process_book, validate_queued_inputs

    work = work.expanduser().resolve()
    tracing.timestamp_logs()
    queue = Queue(work)
    selected_job = None
    if run_id:
        from lnab.storage import validate_id
        validate_id(run_id)
        selected_job = json.loads((work/"runs"/run_id/"job.json").read_text())["id"]
    owner = uuid.uuid4().hex
    stopping = threading.Event()
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for signum in (signal.SIGINT, signal.SIGTERM):
            previous[signum] = signal.signal(signum, lambda *_: stopping.set())
    count, outcomes, pool, pool_key = 0, [], None, None
    try:
        with worker_lock(work):
            queue.recover()
            while not stopping.is_set():
                job = queue.claim(owner, selected_job) if selected_job else queue.claim(owner)
                if job is None:
                    if pool:
                        pool.close()
                        pool = None
                    if once or drain:
                        break
                    stopping.wait(idle_seconds)
                    continue
                done = threading.Event()
                heartbeat_error = []

                def beat(identifier=job["id"]):
                    while not done.wait(heartbeat_seconds):
                        try:
                            queue.heartbeat(identifier, owner)
                        except Exception as exc:
                            heartbeat_error.append(str(exc))

                thread = threading.Thread(target=beat, daemon=True)
                thread.start()

                def check_cancel(identifier=job["id"]):
                    if stopping.is_set():
                        raise CancelledWork("Worker shutdown requested")
                    if heartbeat_error:
                        raise RuntimeError("Worker heartbeat failed: " + heartbeat_error[-1])
                    current = queue.get(identifier)
                    if current["owner"] != owner:
                        raise RuntimeError("Worker ownership lost")
                    if current["cancel_requested"]:
                        raise CancelledWork("Job cancelled by user")
                    request = json.loads(current["request"])
                    if request.get("run_id"):
                        pause = work/"runs"/request["run_id"]/"pause"
                        if pause.is_file() and pause.read_text().strip() == "requested":
                            raise CancelledWork("Run paused at a safe request boundary")

                try:
                    request = json.loads(job["request"])
                    settings = Settings.model_validate(request["settings"])
                    root = Path(request["root"])
                    validate_queued_inputs(job["book"], settings, root, work, request)
                    key = (request["settings"], request["root"])
                    if pool is None or pool_key != key:
                        if pool:
                            pool.close()
                        pool = pool_factory(settings, root, work)
                        pool_key = key
                    desired = {"translate": "llm", "tts": "tts", "export": None}.get(request["action"])
                    if request["action"] in ("translate", "tts", "export") and (
                            getattr(pool, "kind", None) != desired):
                        pool.close()
                    check_cancel()
                    if request["action"] == "volume_text" and execute is None:
                        from lnab.volume_run import run
                        result = run(job["book"], settings, root, work, run_id=request["run_id"],
                            explicit=request["explicit"], services=pool, cancel_check=check_cancel,
                            chapters=request.get("chapters"), model_roles=request.get("model_roles", ()),
                            model_run_id=request.get("model_run_id"), model_cost_cap=request.get("model_cost_cap"))
                    else:
                        function = execute or process_book
                        result = function(
                            job["book"], settings, root, work,
                            chapters=request["chapters"], action=request["action"],
                            explicit=request["explicit"], services=pool, cancel_check=check_cancel)
                    check_cancel()
                    queue.finish(job["id"], owner, "DONE", result=result)
                except CancelledWork as exc:
                    status = "QUEUED" if stopping.is_set() and not queue.get(job["id"])["cancel_requested"] else "CANCELLED"
                    queue.finish(job["id"], owner, status, error=str(exc))
                except Exception as exc:
                    # Leave a real traceback in the private worker log so the
                    # watchdog can distinguish a code error from a crash.
                    import traceback
                    traceback.print_exc()
                    queue.finish(job["id"], owner, "FAILED", error=f"{type(exc).__name__}: {exc}")
                finally:
                    done.set()
                    thread.join(timeout=10)
                count += 1
                outcome = queue.get(job["id"])
                outcomes.append({"id": job["id"], "status": outcome["status"], "error": outcome["error"]})
                print(f"Job {job['id']}: {outcome['status']}", flush=True)
                if once:
                    break
    finally:
        if pool:
            pool.close()
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    return {"processed": count, "outcomes": outcomes}
