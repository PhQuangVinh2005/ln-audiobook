"""Per-book checkpoints and artifact ownership; no existence-only cache hits."""
import json
from typing import Literal

from lnab.catalog import connect
from lnab.models import StageResult
from lnab.storage import ArtifactConflict, BookPaths, file_hash

Status = Literal["PENDING", "RUNNING", "DONE", "FAILED", "STALE", "BLOCKED"]


class StateStore:
    def __init__(self, paths: BookPaths):
        self.paths = paths
        self.path = paths.path("state.db")
        with connect(self.path) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                    unit TEXT NOT NULL, stage TEXT NOT NULL, book TEXT NOT NULL,
                    chapter INTEGER, status TEXT NOT NULL,
                    input_hash TEXT NOT NULL, config_hash TEXT NOT NULL,
                    result_json TEXT, error TEXT, attempt INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY(unit,stage)
                );
                CREATE TABLE IF NOT EXISTS artifacts (
                    path TEXT PRIMARY KEY, unit TEXT NOT NULL, stage TEXT NOT NULL,
                    hash TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pending_writes (
                    path TEXT PRIMARY KEY, unit TEXT NOT NULL, stage TEXT NOT NULL,
                    hash TEXT NOT NULL, previous_hash TEXT
                );
                PRAGMA user_version=1;
            """)

    def jobs(self) -> list[dict]:
        with connect(self.path) as db:
            return [dict(row) for row in db.execute("SELECT * FROM jobs ORDER BY stage,unit")]

    def verify_artifacts(self) -> None:
        # A crash between atomic replacement and checkpointing is distinguishable
        # from a manual edit because the intended digest was committed first.
        with connect(self.path) as db:
            pending = db.execute("SELECT * FROM pending_writes").fetchall()
        for row in pending:
            path = self.paths.path(row["path"])
            if path.is_file():
                digest = file_hash(path)
                if digest == row["hash"]:
                    self.record_artifact(row["path"], row["unit"], row["stage"], digest)
                elif digest != row["previous_hash"]:
                    raise ArtifactConflict(f"Edited interrupted output: {row['path']}")
        with connect(self.path) as db:
            rows = db.execute("SELECT path,hash FROM artifacts").fetchall()
        for row in rows:
            path = self.paths.path(row["path"])
            if path.exists() and file_hash(path) != row["hash"]:
                raise ArtifactConflict(
                    f"Edited artifact: {row['path']}. Nothing overwritten; "
                    "review/import with revisions is deferred to A2.")

    def cached(self, unit: str, stage: str, input_hash: str,
               config_hash: str) -> StageResult | None:
        with connect(self.path) as db:
            row = db.execute("SELECT * FROM jobs WHERE unit=? AND stage=?",
                             (unit, stage)).fetchone()
        if not row or row["status"] != "DONE" or row["input_hash"] != input_hash \
                or row["config_hash"] != config_hash or not row["result_json"]:
            return None
        result = StageResult.model_validate_json(row["result_json"])
        if not result.outputs:
            return None
        for relative, digest in result.outputs.items():
            path = self.paths.path(relative)
            if not path.is_file() or file_hash(path) != digest:
                return None
        return result.model_copy(update={"cached": True})

    def start(self, unit: str, stage: str, input_hash: str, config_hash: str) -> None:
        with connect(self.path) as db:
            db.execute("""
                INSERT INTO jobs (unit,stage,book,status,input_hash,config_hash,attempt)
                VALUES (?,?,?,'RUNNING',?,?,1)
                ON CONFLICT(unit,stage) DO UPDATE SET status='RUNNING',
                input_hash=excluded.input_hash,config_hash=excluded.config_hash,
                error=NULL,attempt=jobs.attempt+1,updated_at=CURRENT_TIMESTAMP
            """, (unit, stage, self.paths.root.name, input_hash, config_hash))

    def finish(self, unit: str, stage: str, result: StageResult) -> None:
        with connect(self.path) as db:
            db.execute("""UPDATE jobs SET status='DONE',result_json=?,error=NULL,
                          updated_at=CURRENT_TIMESTAMP WHERE unit=? AND stage=?""",
                       (result.model_dump_json(), unit, stage))

    def fail(self, unit: str, stage: str, error: str) -> None:
        with connect(self.path) as db:
            db.execute("""UPDATE jobs SET status='FAILED',error=?,
                          updated_at=CURRENT_TIMESTAMP WHERE unit=? AND stage=?""",
                       (error, unit, stage))

    def artifact(self, relative: str) -> dict | None:
        with connect(self.path) as db:
            row = db.execute("SELECT * FROM artifacts WHERE path=?", (relative,)).fetchone()
        return dict(row) if row else None

    def record_artifact(self, relative: str, unit: str, stage: str, digest: str) -> None:
        with connect(self.path) as db:
            db.execute("""INSERT INTO artifacts VALUES (?,?,?,?)
                          ON CONFLICT(path) DO UPDATE SET hash=excluded.hash""",
                       (relative, unit, stage, digest))
            db.execute("DELETE FROM pending_writes WHERE path=?", (relative,))

    def prepare_write(self, relative: str, unit: str, stage: str,
                      digest: str, previous_hash: str | None) -> None:
        with connect(self.path) as db:
            db.execute("""INSERT INTO pending_writes VALUES (?,?,?,?,?)
                          ON CONFLICT(path) DO UPDATE SET hash=excluded.hash,
                          previous_hash=excluded.previous_hash""",
                       (relative, unit, stage, digest, previous_hash))

    def missing_artifacts(self) -> list[str]:
        with connect(self.path) as db:
            return [row["path"] for row in db.execute("SELECT path FROM artifacts")
                    if not self.paths.path(row["path"]).is_file()]

    def result(self, stage: str) -> dict:
        for row in self.jobs():
            if row["stage"] == stage and row["result_json"]:
                return json.loads(row["result_json"])
        return {}
