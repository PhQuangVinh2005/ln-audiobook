"""Read-only saved-book access: no schema initializers, WAL settings or recovery."""
from contextlib import closing
import sqlite3

from lnab.models import StageResult
from lnab.runner import StageContext
from lnab.storage import ArtifactConflict, BookPaths, file_hash, validate_id


def query(path, sql, args=()):
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        return [dict(row) for row in db.execute(sql, args)]


class SavedState:
    def __init__(self, paths):
        self.paths, self.path = paths, paths.path("state.db")

    def job(self, unit, stage):
        rows = query(self.path, "SELECT * FROM jobs WHERE unit=? AND stage=?", (unit, stage))
        return rows[0] if rows else None

    def cached(self, unit, stage, input_hash, config_hash):
        row = self.job(unit, stage)
        if not row or row["status"] != "DONE" or row["input_hash"] != input_hash or row["config_hash"] != config_hash:
            return None
        result = StageResult.model_validate_json(row["result_json"])
        if not result.outputs or any(not self.paths.path(name).is_file() or
                file_hash(self.paths.path(name)) != digest for name, digest in result.outputs.items()):
            return None
        return result.model_copy(update={"cached": True})

    def verify_file(self, name):
        if query(self.path, "SELECT path FROM pending_writes WHERE path=?", (name,)):
            raise ArtifactConflict("Pending production write; read-only evaluation cannot recover it")
        rows = query(self.path, "SELECT hash FROM artifacts WHERE path=?", (name,))
        if not rows or not self.paths.path(name).is_file() or file_hash(self.paths.path(name)) != rows[0]["hash"]:
            raise ArtifactConflict("Saved production artifact is missing or edited: " + name)


def book_context(book_id, settings, root, work):
    validate_id(book_id)
    rows = query(work/"library.db", "SELECT * FROM books WHERE book_id=?", (book_id,))
    if not rows:
        raise ValueError("Unknown saved book")
    book = rows[0]
    paths = BookPaths(work, book_id)
    source = paths.path("source/book." + book["source_type"])
    if not source.is_file() or file_hash(source) != book["source_hash"]:
        raise ArtifactConflict("Saved source is missing or edited")
    ctx = StageContext(settings, paths, SavedState(paths), source, book["source_hash"],
                       book["title"], book["series_id"], book["volume"])
    ctx.root = root
    return ctx
