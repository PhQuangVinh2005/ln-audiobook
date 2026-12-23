"""Per-book checkpoints and artifact ownership; no existence-only cache hits."""
import json
from typing import Literal

from lnab.catalog import connect
from lnab.models import StageResult
from lnab.storage import ArtifactConflict, BookPaths, file_hash
from lnab.tracing import utc_now

Status = Literal["PENDING", "RUNNING", "DONE", "FAILED", "STALE", "BLOCKED", "CANCELLED"]


class StateStore:
    def __init__(self, paths: BookPaths):
        self.paths = paths
        self.path = paths.path("state.db")
        with connect(self.path) as db:
            if db.execute("PRAGMA user_version").fetchone()[0] > 2:
                raise RuntimeError("Book schema is newer than this application")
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
                CREATE TABLE IF NOT EXISTS identities (
                    unit TEXT NOT NULL, stage TEXT NOT NULL, payload TEXT NOT NULL,
                    PRIMARY KEY(unit,stage)
                );
                CREATE TABLE IF NOT EXISTS unit_progress (
                    unit TEXT NOT NULL, stage TEXT NOT NULL, counts TEXT NOT NULL,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY(unit,stage)
                );
                CREATE TABLE IF NOT EXISTS chapter_revisions (
                    chapter INTEGER NOT NULL, revision TEXT NOT NULL,
                    snapshot TEXT NOT NULL, reason TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    PRIMARY KEY(chapter,revision)
                );
                CREATE TABLE IF NOT EXISTS chapter_heads (
                    chapter INTEGER PRIMARY KEY, revision TEXT NOT NULL,
                    approved TEXT, pending INTEGER NOT NULL DEFAULT 0
                );
                PRAGMA user_version=2;
            """)
            columns = {r[1] for r in db.execute("PRAGMA table_info(jobs)")}
            for name in ("started_at", "finished_at"):
                if name not in columns:
                    db.execute(f"ALTER TABLE jobs ADD COLUMN {name} TEXT")

    def jobs(self) -> list[dict]:
        with connect(self.path) as db:
            return [dict(row) for row in db.execute("""
                SELECT jobs.*, unit_progress.counts AS progress_json FROM jobs
                LEFT JOIN unit_progress USING(unit,stage) ORDER BY jobs.stage,jobs.unit
            """)]

    def verify_artifacts(self, unit: str | None = None) -> None:
        # A crash between atomic replacement and checkpointing is distinguishable
        # from a manual edit because the intended digest was committed first.
        with connect(self.path) as db:
            pending = db.execute("SELECT * FROM pending_writes" +
                                 (" WHERE unit=?" if unit else ""), (unit,) if unit else ()).fetchall()
        for row in pending:
            path = self.paths.path(row["path"])
            if path.is_file():
                digest = file_hash(path)
                if digest == row["hash"]:
                    self.record_artifact(row["path"], row["unit"], row["stage"], digest)
                elif digest != row["previous_hash"]:
                    raise ArtifactConflict(f"Edited interrupted output: {row['path']}")
        with connect(self.path) as db:
            rows = db.execute("SELECT path,hash FROM artifacts" +
                              (" WHERE unit=?" if unit else ""), (unit,) if unit else ()).fetchall()
        for row in rows:
            path = self.paths.path(row["path"])
            if path.exists() and file_hash(path) != row["hash"]:
                raise ArtifactConflict(
                    f"Edited artifact: {row['path']}. Nothing overwritten; "
                    "Use lnab review import for marked chapter edits.")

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
            if unit.startswith("ch") and unit[2:].isdigit():
                db.execute("UPDATE jobs SET chapter=? WHERE unit=? AND stage=?",
                            (int(unit[2:]), unit, stage))
            db.execute("UPDATE jobs SET started_at=?,finished_at=NULL WHERE unit=? AND stage=?",
                       (utc_now(), unit, stage))
        self.progress(unit, stage, {})

    def progress(self, unit: str, stage: str, counts: dict) -> None:
        with connect(self.path) as db:
            db.execute("""INSERT INTO unit_progress(unit,stage,counts) VALUES (?,?,?)
                          ON CONFLICT(unit,stage) DO UPDATE SET counts=excluded.counts,
                          updated_at=CURRENT_TIMESTAMP""", (unit, stage, json.dumps(counts)))

    def finish(self, unit: str, stage: str, result: StageResult) -> None:
        with connect(self.path) as db:
            db.execute("""UPDATE jobs SET status='DONE',result_json=?,error=NULL,
                          updated_at=CURRENT_TIMESTAMP,finished_at=? WHERE unit=? AND stage=?""",
                       (result.model_dump_json(), utc_now(), unit, stage))

    def fail(self, unit: str, stage: str, error: str) -> None:
        with connect(self.path) as db:
            status = "CANCELLED" if error.startswith("CancelledWork:") else "FAILED"
            db.execute("""UPDATE jobs SET status=?,error=?,
                          updated_at=CURRENT_TIMESTAMP,finished_at=? WHERE unit=? AND stage=?""",
                       (status, error, utc_now(), unit, stage))

    def artifact(self, relative: str) -> dict | None:
        with connect(self.path) as db:
            row = db.execute("SELECT * FROM artifacts WHERE path=?", (relative,)).fetchone()
        return dict(row) if row else None

    def verify_file(self, relative: str) -> None:
        """Check/recover one tracked file without inspecting unrelated chapters."""
        with connect(self.path) as db:
            pending = db.execute("SELECT * FROM pending_writes WHERE path=?", (relative,)).fetchone()
        path = self.paths.path(relative)
        if pending and path.is_file():
            current = file_hash(path)
            if current == pending["hash"]:
                self.record_artifact(relative, pending["unit"], pending["stage"], current)
            elif current != pending["previous_hash"]:
                raise ArtifactConflict(f"Edited interrupted output: {relative}")
        record = self.artifact(relative)
        if not record or not path.is_file() or file_hash(path) != record["hash"]:
            raise ArtifactConflict(f"Missing/untracked/edited artifact: {relative}")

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

    def job(self, unit: str, stage: str) -> dict | None:
        with connect(self.path) as db:
            row = db.execute("SELECT * FROM jobs WHERE unit=? AND stage=?", (unit, stage)).fetchone()
        return dict(row) if row else None

    def set_status(self, unit: str, stage: str, status: Status, reason: str) -> None:
        if self.job(unit, stage) is None:
            self.start(unit, stage, "", "")
        with connect(self.path) as db:
            db.execute("""UPDATE jobs SET status=?,error=?,updated_at=CURRENT_TIMESTAMP
                          WHERE unit=? AND stage=?""", (status, reason, unit, stage))

    def identity(self, unit: str, stage: str, identity, *, explicit: bool = False) -> None:
        from lnab.cache import StaleWork
        with connect(self.path) as db:
            old = db.execute("SELECT payload FROM identities WHERE unit=? AND stage=?",
                             (unit, stage)).fetchone()
        job = self.job(unit, stage)
        changed = identity.changes(json.loads(old["payload"])) if old else []
        if old and changed:
            reason = "Changed inference identity: " + ", ".join(changed)
            self.set_status(unit, stage, "STALE", reason)
            job = self.job(unit, stage)
        if job and job["status"] == "STALE" and not explicit:
            raise StaleWork(job["error"] or "STALE; explicit regeneration required")
        with connect(self.path) as db:
            db.execute("""INSERT INTO identities VALUES (?,?,?)
                          ON CONFLICT(unit,stage) DO UPDATE SET payload=excluded.payload""",
                       (unit, stage, json.dumps(identity.payload(), sort_keys=True)))

    def require_explicit_repair(self, unit: str, stage: str, *, explicit: bool) -> None:
        from lnab.cache import StaleWork
        job = self.job(unit, stage)
        if job and job["status"] == "DONE":
            reason = "Completed inference cache is incomplete; explicit regeneration required"
            self.set_status(unit, stage, "STALE", reason)
            if not explicit:
                raise StaleWork(reason)

    def adopt_chapter(self, chapter: int) -> None:
        """Transfer mutable chapter views out of the A1 book-level stage."""
        unit = f"ch{chapter:03d}"
        names = (f"segments/{unit}.json", f"text/{unit}.en.md")
        with connect(self.path) as db:
            for name in names:
                db.execute("UPDATE artifacts SET unit=?,stage='chapter' WHERE path=?", (unit, name))
            row = db.execute("SELECT result_json FROM jobs WHERE unit='book' AND stage='s4_structure'").fetchone()
            if row and row["result_json"]:
                result = json.loads(row["result_json"])
                for name in names:
                    result["outputs"].pop(name, None)
                db.execute("UPDATE jobs SET result_json=? WHERE unit='book' AND stage='s4_structure'",
                           (json.dumps(result),))

    def head(self, chapter: int) -> dict | None:
        with connect(self.path) as db:
            row = db.execute("SELECT * FROM chapter_heads WHERE chapter=?", (chapter,)).fetchone()
        return dict(row) if row else None

    def has_revisions(self) -> bool:
        with connect(self.path) as db:
            return db.execute("SELECT 1 FROM chapter_heads LIMIT 1").fetchone() is not None

    def stale_after(self, chapter: int, reason: str, *, independent=()) -> list[int]:
        affected = set()
        stages = {"translate", "summary", "speech", "tts", "export", "approval"}
        for job in self.jobs():
            if (job["chapter"] and job["chapter"] > chapter and job["chapter"] not in independent
                    and job["stage"] in stages):
                self.set_status(job["unit"], job["stage"], "STALE", reason)
                affected.add(job["chapter"])
        return sorted(affected)

    def stale_migration(self, chapters: list[int], reason: str) -> list[dict]:
        """Invalidate only existing dependent work; never manufacture translation jobs."""
        affected = []
        stages = {"translate", "summary", "speech", "tts", "export", "approval"}
        for job in self.jobs():
            if job["chapter"] and job["chapter"] >= min(chapters) and job["stage"] in stages:
                self.set_status(job["unit"], job["stage"], "STALE", reason)
                affected.append({"chapter": job["chapter"], "stage": job["stage"]})
        return affected
