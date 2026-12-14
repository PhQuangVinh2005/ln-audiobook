"""Durable single-user queue: transactional claim, leases and idempotent submission."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
import uuid

from lnab.catalog import connect
from lnab.storage import data_hash


def process_start(pid: int) -> str | None:
    try:
        # /proc stat's comm field may contain spaces; fields after ')' start at #3.
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return None if fields[0] == "Z" else fields[19]
    except (OSError, IndexError):
        return None


class Queue:
    def __init__(self, work: Path):
        self.path = work / "library.db"
        with connect(self.path) as db:
            if db.execute("PRAGMA user_version").fetchone()[0] > 2:
                raise RuntimeError("Queue schema is newer than this application")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS queue_jobs (
                    id TEXT PRIMARY KEY, idempotency_key TEXT NOT NULL UNIQUE,
                    book TEXT NOT NULL, request TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'QUEUED', owner TEXT, pid INTEGER,
                    process_start TEXT, heartbeat REAL, cancel_requested INTEGER NOT NULL DEFAULT 0,
                    attempt INTEGER NOT NULL DEFAULT 0, result TEXT, error TEXT,
                    created_at REAL NOT NULL, updated_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS queue_status_created ON queue_jobs(status,created_at);
                PRAGMA user_version=2;
            """)

    def submit(self, book: str, request: dict, idempotency_key: str | None = None) -> dict:
        key = idempotency_key or data_hash(request)
        now = time.time()
        with connect(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT * FROM queue_jobs WHERE idempotency_key=?", (key,)).fetchone()
            if old:
                def meaningful(value):
                    return {k: v for k, v in value.items() if k != "submission_inputs"}
                if meaningful(json.loads(old["request"])) != meaningful(request):
                    raise ValueError("Idempotency key belongs to a different request")
                return dict(old) | {"duplicate": True}
            identifier = uuid.uuid4().hex
            db.execute("""INSERT INTO queue_jobs(id,idempotency_key,book,request,created_at,updated_at)
                          VALUES (?,?,?,?,?,?)""",
                       (identifier, key, book, json.dumps(request, sort_keys=True), now, now))
        return self.get(identifier) | {"duplicate": False}

    def get(self, identifier: str) -> dict:
        with connect(self.path) as db:
            row = db.execute("SELECT * FROM queue_jobs WHERE id=?", (identifier,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown queue job: {identifier}")
        return dict(row)

    def list(self, book: str | None = None) -> list[dict]:
        with connect(self.path) as db:
            return [dict(r) for r in db.execute("SELECT * FROM queue_jobs" +
                    (" WHERE book=?" if book else "") + " ORDER BY created_at",
                    (book,) if book else ())]

    def recover(self, lease_seconds=30) -> list[str]:
        """Never steal a live local process; PID start ticks defend against reuse."""
        recovered = []
        with connect(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            for row in db.execute("SELECT * FROM queue_jobs WHERE status='RUNNING'").fetchall():
                current_start = process_start(row["pid"]) if row["pid"] else None
                alive = bool(current_start and current_start == row["process_start"])
                if alive:
                    continue
                # Local process death is stronger evidence than waiting for its lease.
                if row["pid"] is None and row["heartbeat"] and time.time() - row["heartbeat"] < lease_seconds:
                    continue
                status = "CANCELLED" if row["cancel_requested"] else "QUEUED"
                db.execute("""UPDATE queue_jobs SET status=?,owner=NULL,pid=NULL,process_start=NULL,
                              heartbeat=NULL,error='Recovered dead worker',updated_at=? WHERE id=?""",
                           (status, time.time(), row["id"]))
                recovered.append(row["id"])
        return recovered

    def claim(self, owner: str, identifier: str | None = None) -> dict | None:
        self.recover()
        with connect(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM queue_jobs WHERE status='RUNNING' LIMIT 1").fetchone():
                return None
            row = db.execute("""SELECT * FROM queue_jobs WHERE status='QUEUED'
                                AND cancel_requested=0""" + (" AND id=?" if identifier else "") +
                             " ORDER BY created_at LIMIT 1", (identifier,) if identifier else ()).fetchone()
            if not row:
                return None
            db.execute("""UPDATE queue_jobs SET status='RUNNING',owner=?,pid=?,process_start=?,
                          heartbeat=?,attempt=attempt+1,updated_at=? WHERE id=?""",
                       (owner, os.getpid(), process_start(os.getpid()), time.time(), time.time(), row["id"]))
            return dict(db.execute("SELECT * FROM queue_jobs WHERE id=?", (row["id"],)).fetchone())

    def heartbeat(self, identifier: str, owner: str) -> None:
        with connect(self.path) as db:
            db.execute("""UPDATE queue_jobs SET heartbeat=?,updated_at=? WHERE id=?
                          AND owner=? AND status='RUNNING'""", (time.time(), time.time(), identifier, owner))

    def cancel(self, identifier: str) -> dict:
        with connect(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM queue_jobs WHERE id=?", (identifier,)).fetchone()
            if row is None:
                raise ValueError(f"Unknown queue job: {identifier}")
            if row["status"] in ("QUEUED", "RUNNING"):
                db.execute("""UPDATE queue_jobs SET cancel_requested=1,
                              status=CASE WHEN status='QUEUED' THEN 'CANCELLED' ELSE status END,
                              updated_at=? WHERE id=?""", (time.time(), identifier))
        return self.get(identifier)

    def finish(self, identifier: str, owner: str, status: str, *, result=None, error=None):
        if status not in ("DONE", "FAILED", "CANCELLED", "QUEUED"):
            raise ValueError("Invalid terminal/requeue status")
        with connect(self.path) as db:
            row = db.execute("SELECT cancel_requested FROM queue_jobs WHERE id=? AND owner=?",
                             (identifier, owner)).fetchone()
            if not row:
                raise RuntimeError("Worker no longer owns job")
            if row["cancel_requested"]:
                status = "CANCELLED"
            db.execute("""UPDATE queue_jobs SET status=?,result=?,error=?,owner=NULL,pid=NULL,
                          process_start=NULL,heartbeat=NULL,updated_at=? WHERE id=? AND owner=?""",
                       (status, json.dumps(result, ensure_ascii=False) if result else None,
                        error, time.time(), identifier, owner))
