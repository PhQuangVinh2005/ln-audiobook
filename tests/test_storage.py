"""Original fixtures; no books, models or GPU required."""
import pytest

from lnab.catalog import Catalog
from lnab.models import StageResult
from lnab.state import StateStore
from lnab.storage import (ArtifactConflict, BookPaths, atomic_write, file_hash,
                          library_lock, validate_id)


def test_paths_and_lock(tmp_path):
    paths = BookPaths(tmp_path, "sample")
    paths.initialize()
    assert paths.path("text").is_dir()
    with pytest.raises(ValueError):
        paths.path("../../escape")
    for value in ("../x", "", "a/b", "book name"):
        with pytest.raises(ValueError):
            validate_id(value)
    with library_lock(tmp_path):
        with pytest.raises(RuntimeError, match="Another process"):
            with library_lock(tmp_path):
                pass


def test_catalog_conflicting_source(tmp_path):
    catalog = Catalog(tmp_path)
    catalog.register("one", "One", "aaa", "pdf")
    catalog.register("one", "One", "aaa", "pdf")
    assert len(catalog.list_books()) == 1
    with pytest.raises(ValueError, match="another source"):
        catalog.register("one", "Two", "bbb", "pdf")
    assert catalog.get("one")["source_hash"] == "aaa"


def test_checkpoints_verify_content(tmp_path):
    paths = BookPaths(tmp_path, "one")
    paths.initialize()
    state = StateStore(paths)
    state.start("book", "s1", "input", "config")
    assert state.cached("book", "s1", "input", "config") is None
    target = paths.path("text/example.md")
    atomic_write(target, "original\n")
    digest = file_hash(target)
    state.record_artifact("text/example.md", "book", "s1", digest)
    result = StageResult(outputs={"text/example.md": digest})
    state.finish("book", "s1", result)
    assert state.cached("book", "s1", "input", "config").cached
    assert state.cached("book", "s1", "changed", "config") is None
    atomic_write(target, "manual edit\n")
    assert state.cached("book", "s1", "input", "config") is None
    with pytest.raises(ArtifactConflict, match="Edited artifact"):
        state.verify_artifacts()
    assert target.read_text() == "manual edit\n"


def test_interrupted_and_failed_attempts_are_not_cached(tmp_path):
    paths = BookPaths(tmp_path, "one")
    state = StateStore(paths)
    state.start("book", "s1", "input", "config")
    # A fresh process sees RUNNING rather than treating a partial write as done.
    recovered = StateStore(paths)
    assert recovered.cached("book", "s1", "input", "config") is None
    recovered.fail("book", "s1", "interrupted")
    recovered.start("book", "s1", "input", "config")
    assert recovered.jobs()[0]["attempt"] == 2
    assert recovered.jobs()[0]["status"] == "RUNNING"
