import json

import pytest

from lnab.cache import CacheIdentity, StaleWork
from lnab.config import load_config
from lnab.models import ChapterRecord, Segment, StageResult
from lnab.revisions import import_edits, markdown, parse_markdown, save_revision
from lnab.runner import StageContext
from lnab.state import StateStore
from lnab.storage import ArtifactConflict, BookPaths, atomic_write, file_hash
from pathlib import Path


def context(tmp_path):
    settings, root = load_config(Path(__file__).resolve().parents[1] / "config/default.yaml")
    paths = BookPaths(tmp_path, "book")
    paths.initialize()
    return StageContext(settings, paths, StateStore(paths), paths.path("source/book.pdf"),
                        "source", "Synthetic")


def identity(**kwargs):
    return CacheIdentity(**({"stage_version": 1, "model": {"id": "synthetic", "revision": "abc", "quant": "q4"},
                             "prompts": {"translate": "hash"}, "settings": {"seed": 42},
                             "glossary": "empty", "context": {"summary": "none"}, "inputs": "text"} | kwargs))


def test_semantic_cache_and_stale_policy(tmp_path):
    ctx = context(tmp_path)
    original = identity()
    assert "python" not in json.dumps(original.payload())
    ctx.state.identity("ch001", "translate", original)
    ctx.state.start("ch001", "translate", original.key, original.key)
    ctx.state.finish("ch001", "translate", StageResult(outputs={"fixture": "hash"}))
    ctx.state.identity("ch001", "translate", original)
    changed = identity(glossary="updated")
    with pytest.raises(StaleWork, match="glossary"):
        ctx.state.identity("ch001", "translate", changed)
    assert ctx.state.job("ch001", "translate")["status"] == "STALE"
    ctx.state.identity("ch001", "translate", changed, explicit=True)
    assert ctx.state.job("ch001", "translate")["chapter"] == 1


def test_marked_edit_revision_and_scoped_integrity(tmp_path):
    ctx = context(tmp_path)
    for number in (1, 2):
        chapter = ChapterRecord(chapter=number, title_en=f"Chapter {number}", segments=[
            Segment(id=f"c{number:03d}-s0001", text_en="Mira waved.", text_vi="Mira vẫy tay.")])
        save_revision(ctx, chapter, "synthetic_translation")
    edited = ctx.paths.path("text/ch001.vi.md")
    edited.write_text(edited.read_text().replace("vẫy tay", "mỉm cười"))
    ctx.state.verify_artifacts(unit="ch002")  # Chapter 1 cannot block chapter 2.
    result = import_edits(ctx, 1)
    assert result["changed"]
    chapter = ChapterRecord.model_validate_json(ctx.paths.path("segments/ch001.json").read_text())
    assert chapter.segments[0].text_vi == "Mira mỉm cười."
    assert len(list(ctx.paths.path("revisions/ch001").glob("*.json"))) == 2
    ctx.state.verify_artifacts(unit="ch001")


@pytest.mark.parametrize("change", ["missing", "duplicate", "unknown", "json"])
def test_invalid_import_writes_nothing(tmp_path, change):
    ctx = context(tmp_path)
    chapter = ChapterRecord(chapter=1, title_en="Chapter 1", segments=[
        Segment(id="c001-s0001", text_en="Mira waved.", text_vi="Mira vẫy tay.")])
    save_revision(ctx, chapter, "synthetic")
    path = ctx.paths.path("text/ch001.vi.md")
    text = markdown(chapter, "vi")
    if change == "missing":
        text = text.replace("<!-- c001-s0001 -->", "")
    elif change == "duplicate":
        text += "\n<!-- c001-s0001 -->\nExtra\n"
    elif change == "unknown":
        text = text.replace("c001-s0001", "c001-s9999")
    else:
        atomic_write(ctx.paths.path("segments/ch001.json"), chapter.model_dump_json() + "\n ")
    path.write_text(text)
    before = {p: file_hash(p) for p in ctx.paths.root.rglob("*") if p.is_file()
              and ".db" not in p.name}
    with pytest.raises(ArtifactConflict):
        import_edits(ctx, 1)
    assert before == {p: file_hash(p) for p in before}
    assert len(list(ctx.paths.path("revisions/ch001").glob("*.json"))) == 1


def test_marker_parser_rejects_unmarked_content():
    chapter = ChapterRecord(chapter=1, title_en="Chapter 1",
                            segments=[Segment(id="c001-s0001", text_en="Original")])
    with pytest.raises(ArtifactConflict):
        parse_markdown("Unmarked preface\n" + markdown(chapter, "en"), chapter)


def test_gpu_lock_is_independent_of_library(tmp_path):
    from lnab.services.manager import gpu_lock
    with gpu_lock(tmp_path / "library-one"):
        with pytest.raises(RuntimeError, match="owns"):
            with gpu_lock(tmp_path / "library-two"):
                pass


def test_inherited_gpu_lock_survives_dead_owner():
    import os
    import subprocess
    import sys
    from lnab.services.manager import gpu_lock
    read, write = os.pipe()
    script = (
        "import os,subprocess,sys; from lnab.services.manager import gpu_lock; "
        "context=gpu_lock(); fd=context.__enter__(); "
        "child=subprocess.Popen([sys.executable,'-c',"
        "'import os,sys; os.read(int(sys.argv[1]),1)',sys.argv[1]],"
        "pass_fds=(fd,int(sys.argv[1]))); print(child.pid,flush=True); os._exit(9)"
    )
    helper = subprocess.Popen([sys.executable, "-u", "-c", script, str(read)],
                              pass_fds=(read,), stdout=subprocess.PIPE, text=True)
    os.close(read)
    try:
        assert int(helper.stdout.readline()) > 0
        assert helper.wait(timeout=10) == 9
        with pytest.raises(RuntimeError, match="owns"):
            with gpu_lock():
                pass
    finally:
        os.write(write, b"x")
        os.close(write)
        helper.communicate(timeout=10)
