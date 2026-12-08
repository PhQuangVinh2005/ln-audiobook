import shutil

import pytest

from lnab.application import book_context, get_status, process_book, review_book
from lnab.cache import BlockedWork
from lnab.revisions import require_approval
from test_a2_translation import FakePool, setup


def test_review_approval_and_later_stale_range(tmp_path):
    settings, root, work = setup(tmp_path)
    pool = FakePool()
    process_book("fixture", settings, root, work, chapters="1-2", services=pool, explicit=True)
    ctx = book_context("fixture", settings, root, work)
    with pytest.raises(BlockedWork):
        require_approval(ctx, 1)
    review_book("fixture", 1, settings, root, work, operation="approve")
    current = ctx.state.head(1)
    vi = ctx.paths.path("text/ch001.vi.md")
    en = ctx.paths.path("text/ch001.en.md")
    vi.write_text(vi.read_text().replace("chiếc chìa khóa", "một chiếc chìa khóa"))
    en.write_text(en.read_text().replace("silver", "small silver"))
    imported = review_book("fixture", 1, settings, root, work, operation="import")
    assert imported["changed"]
    assert ctx.state.head(1)["revision"] != current["revision"]
    with pytest.raises(BlockedWork):
        require_approval(ctx, 1)
    approved = review_book("fixture", 1, settings, root, work, operation="approve")
    assert approved["stale_range"] == "2-2"
    assert ctx.state.job("ch002", "translate")["status"] == "STALE"
    assert ctx.state.job("ch002", "summary")["status"] == "STALE"
    assert ctx.state.job("ch001", "summary")["status"] == "STALE"
    assert require_approval(ctx, 1) == imported["revision"]
    attempts = ctx.state.job("ch001", "approval")["attempt"]
    review_book("fixture", 1, settings, root, work, operation="approve")
    assert ctx.state.job("ch001", "approval")["attempt"] == attempts


def test_reverting_text_creates_another_revision(tmp_path):
    settings, root, work = setup(tmp_path)
    process_book("fixture", settings, root, work, services=FakePool(), explicit=True)
    ctx = book_context("fixture", settings, root, work)
    path = ctx.paths.path("text/ch001.vi.md")
    original = path.read_text()
    path.write_text(original.replace("chiếc chìa khóa", "bông hoa"))
    changed = review_book("fixture", 1, settings, root, work, operation="import")
    path.write_text(original)
    restored = review_book("fixture", 1, settings, root, work, operation="import")
    assert changed["revision"] != restored["revision"]
    assert len(list(ctx.paths.path("revisions/ch001").glob("*.json"))) == 3


def test_status_marks_prompt_changes_stale_without_inference(tmp_path):
    settings, root, work = setup(tmp_path)
    pool = FakePool()
    process_book("fixture", settings, root, work, services=pool, explicit=True)
    count = len(pool.client.calls)
    local_root = tmp_path / "project"
    shutil.copytree(root / "config", local_root / "config")
    prompt = local_root / "config/prompts/translate.md"
    prompt.write_text(prompt.read_text() + "\nChanged test instruction.\n")
    status = get_status(work, "fixture", settings=settings, root=local_root)
    translated = next(job for job in status["jobs"] if job["stage"] == "translate")
    assert translated["status"] == "STALE"
    assert "prompts" in translated["error"]
    assert len(pool.client.calls) == count
