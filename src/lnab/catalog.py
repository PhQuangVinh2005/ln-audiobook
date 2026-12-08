"""Small SQLite catalog. The durable background queue is deferred to A2."""
from contextlib import contextmanager
from pathlib import Path
import sqlite3

from lnab.storage import validate_id


@contextmanager
def connect(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA foreign_keys=ON")
    try:
        with db:
            yield db
    finally:
        db.close()


class Catalog:
    def __init__(self, work: Path):
        self.path = work / "library.db"
        with connect(self.path) as db:
            if db.execute("PRAGMA user_version").fetchone()[0] > 2:
                raise RuntimeError("Library schema is newer than this application")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS books (
                    book_id TEXT PRIMARY KEY, title TEXT NOT NULL,
                    source_hash TEXT NOT NULL, source_type TEXT NOT NULL,
                    series_id TEXT, volume INTEGER,
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                PRAGMA user_version=2;
            """)

    def register(self, book_id: str, title: str, source_hash: str, source_type: str,
                 series_id: str | None = None, volume: int | None = None) -> None:
        validate_id(book_id)
        if series_id:
            validate_id(series_id)
        with connect(self.path) as db:
            old = db.execute("SELECT * FROM books WHERE book_id=?", (book_id,)).fetchone()
            if old and old["source_hash"] != source_hash:
                raise ValueError("Book ID already belongs to another source; choose a new --book ID")
            db.execute("""
                INSERT INTO books (book_id,title,source_hash,source_type,series_id,volume)
                VALUES (?,?,?,?,?,?) ON CONFLICT(book_id) DO UPDATE SET
                title=excluded.title, updated_at=CURRENT_TIMESTAMP
            """, (book_id, title, source_hash, source_type, series_id, volume))

    def get(self, book_id: str) -> dict:
        validate_id(book_id)
        with connect(self.path) as db:
            row = db.execute("SELECT * FROM books WHERE book_id=?", (book_id,)).fetchone()
        if row is None:
            raise ValueError(f"Unknown book: {book_id}")
        return dict(row)

    def list_books(self) -> list[dict]:
        with connect(self.path) as db:
            return [dict(row) for row in db.execute("SELECT * FROM books ORDER BY book_id")]
