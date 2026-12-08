"""Private library paths, content hashes and atomic writes (no model/UI imports)."""
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import uuid


class ArtifactConflict(RuntimeError):
    """An artifact changed outside the runner; never choose a side silently."""


def validate_id(value: str) -> str:
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", value):
        raise ValueError("IDs must be 1–80 ASCII letters, digits, underscores or hyphens")
    return value


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def data_hash(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def json_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n"


def atomic_write(path: Path, data: str | bytes) -> None:
    """Replace only a caller-validated destination; retain interrupted temp files."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.partial")
    with temp.open("xb") as stream:
        stream.write(data.encode("utf-8") if isinstance(data, str) else data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.partial")
    with source.open("rb") as reader, temp.open("xb") as writer:
        shutil.copyfileobj(reader, writer)
        writer.flush()
        os.fsync(writer.fileno())
    os.replace(temp, destination)


@contextmanager
def library_lock(work: Path):
    """Serialize local writers, including imports of different books."""
    work.mkdir(parents=True, exist_ok=True)
    with (work / ".library.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process is updating this library; retry later") from exc
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


class BookPaths:
    DIRECTORIES = ("source", "metadata", "pages", "ocr", "text", "segments",
                   "speech", "summaries", "revisions", "tts", "reports", "out")

    def __init__(self, work: Path, book_id: str):
        self.root = work.resolve() / "books" / validate_id(book_id)

    def initialize(self) -> None:
        for name in self.DIRECTORIES:
            self.path(name).mkdir(parents=True, exist_ok=True)

    def path(self, relative: str) -> Path:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Artifact path escapes book storage")
        return path
