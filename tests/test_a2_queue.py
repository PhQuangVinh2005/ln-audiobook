from concurrent.futures import ThreadPoolExecutor
import os
import shutil
import subprocess
import sys
import threading
import time

import pytest
from typer.testing import CliRunner

from lnab.application import cancel_job, submit_job, process_book, get_status
from lnab.catalog import connect
from lnab.cli import app
from lnab.queue import Queue, process_start
from lnab.worker import run_worker, worker_lock
from test_a2_translation import FakePool, setup


def test_transactional_claim_and_idempotency(tmp_path):
    queue = Queue(tmp_path)
    first = queue.submit("one", {"action": "synthetic"}, "key")
    assert queue.submit("one", {"action": "synthetic"}, "key")["duplicate"]
    with pytest.raises(ValueError, match="different request"):
        queue.submit("one", {"action": "different"}, "key")
    queue.submit("two", {"action": "other"})
    with ThreadPoolExecutor(max_workers=2) as threads:
        results = list(threads.map(queue.claim, ("owner1", "owner2")))
    assert sum(result is not None for result in results) == 1
    winner = next(result for result in results if result)
    assert winner["id"] == first["id"]
    assert queue.get(winner["id"])["status"] == "RUNNING"


def test_dead_worker_recovery_and_live_owner_protection(tmp_path):
    queue = Queue(tmp_path)
    job = queue.submit("one", {"action": "test"})
    queue.claim("old")
    with connect(queue.path) as db:
        db.execute("UPDATE queue_jobs SET heartbeat=? WHERE id=?", (time.time() - 999, job["id"]))
    assert queue.recover() == []  # Old heartbeat alone cannot steal a live owner.
    with connect(queue.path) as db:
        db.execute("UPDATE queue_jobs SET pid=99999999,process_start='dead' WHERE id=?", (job["id"],))
    assert queue.recover() == [job["id"]]
    assert queue.claim("new")["attempt"] == 2
    assert process_start(os.getpid())


def test_actual_dead_claimant_is_recovered(tmp_path):
    queue = Queue(tmp_path)
    job = queue.submit("one", {"action": "synthetic"})
    child = subprocess.run([
        sys.executable, "-c",
        "from pathlib import Path; from lnab.queue import Queue; import os,sys; "
        "Queue(Path(sys.argv[1])).claim('crashed-child'); os._exit(9)", str(tmp_path)],
        check=False, timeout=15)
    assert child.returncode == 9
    assert queue.get(job["id"])["status"] == "RUNNING"
    assert queue.recover() == [job["id"]]
    assert queue.get(job["id"])["status"] == "QUEUED"


def test_worker_real_application_flow_and_no_model_calls_on_repeat(tmp_path):
    settings, root, work = setup(tmp_path)
    pool = FakePool()
    first = submit_job("fixture", settings, root, work, action="translate", explicit=True,
                       idempotency_key="translation-click")
    result = run_worker(work, once=True, pool_factory=lambda *args: pool)
    assert result["outcomes"][0]["status"] == "DONE"
    assert pool.client.calls
    calls = len(pool.client.calls)
    assert submit_job("fixture", settings, root, work, action="translate", explicit=True,
                      idempotency_key="translation-click")["id"] == first["id"]
    submit_job("fixture", settings, root, work, action="run", idempotency_key="run-click")
    run_worker(work, once=True, pool_factory=lambda *args: pool)
    assert len(pool.client.calls) == calls


def test_running_cancel_heartbeat_and_queued_cancel(tmp_path):
    settings, root, work = setup(tmp_path)
    queue = Queue(work)
    submitted = submit_job("fixture", settings, root, work, action="translate", explicit=True)
    queued = queue.submit("fixture", {"action": "not-run"}, "second")
    assert cancel_job(work, queued["id"])["status"] == "CANCELLED"
    started, release = threading.Event(), threading.Event()

    def execute(*args, cancel_check, **kwargs):
        started.set()
        assert release.wait(5)
        cancel_check()
        pytest.fail("Cancelled job continued past safe checkpoint")

    outcomes = []
    def worker():
        outcomes.append(run_worker(work, once=True, execute=execute,
                                  pool_factory=lambda *args: FakePool(), heartbeat_seconds=.02))
    thread = threading.Thread(target=worker)
    thread.start()
    assert started.wait(5)
    # Test the heartbeat thread, not tool-side waiting for background commands.
    threading.Event().wait(.08)
    assert queue.get(submitted["id"])["heartbeat"] >= queue.get(submitted["id"])["created_at"]
    assert cancel_job(work, submitted["id"])["cancel_requested"]
    release.set()
    thread.join(timeout=10)
    assert not thread.is_alive()
    assert outcomes[0]["outcomes"][0]["status"] == "CANCELLED"


def test_worker_lock_exclusive_and_cli_help(tmp_path):
    with worker_lock(tmp_path):
        with pytest.raises(RuntimeError, match="Another worker"):
            with worker_lock(tmp_path):
                pass
    runner = CliRunner()
    for command in ("run", "resume", "translate", "review", "approve", "tts", "export", "worker", "cancel"):
        result = runner.invoke(app, [command, "--help"])
        assert result.exit_code == 0, result.output


def test_queued_prompt_change_cannot_auto_regenerate(tmp_path):
    settings, root, work = setup(tmp_path)
    pool = FakePool()
    process_book("fixture", settings, root, work, services=pool, explicit=True)
    local = tmp_path / "project"
    shutil.copytree(root / "config", local / "config")
    job = submit_job("fixture", settings, local, work, action="translate", explicit=True)
    prompt = local / "config/prompts/translate.md"
    prompt.write_text(prompt.read_text() + "\nChanged after submission.\n")
    count = len(pool.client.calls)
    result = run_worker(work, once=True, pool_factory=lambda *args: pool)
    assert result["outcomes"][0]["status"] == "FAILED"
    assert "changed" in result["outcomes"][0]["error"]
    assert len(pool.client.calls) == count
    status = get_status(work, "fixture", settings=settings, root=local)
    assert next(j for j in status["jobs"] if j["stage"] == "translate")["status"] == "STALE"
    assert Queue(work).get(job["id"])["status"] == "FAILED"
