import json
from pathlib import Path
import re
import shutil
import yaml

import pytest

from lnab.application import import_book, process_book
from lnab.cache import BlockedWork, CancelledWork, StaleWork
from lnab.config import load_config
from lnab.models import ChapterRecord
from lnab.storage import BookPaths
from test_a1 import make_epub


class FakeLLM:
    def __init__(self):
        self.calls = []
        self.bad_ids_once = False

    def token_count(self, text):
        return max(1, len(text) // 4)

    def prompt_tokens(self, prompt, text):
        return self.token_count(prompt + text) + 30

    def chat(self, prompt, text, **kwargs):
        self.calls.append((prompt, text, kwargs))
        request = json.loads(text)
        if "excerpts" in request:
            result = {"summary": "Mira found a key and spoke to the clockmaker in a quiet garden."}
        else:
            result = {key: "Mira tìm thấy chiếc chìa khóa. " + re.sub(r"[^\d]", "", source)
                      for key, source in request["segments"].items()}
            if self.bad_ids_once:
                result["unexpected"] = "extra"
                self.bad_ids_once = False
        return {"output": result, "seconds": .1, "usage": {"completion_tokens": 30},
                "timings": {"predicted_per_second": 300}, "decode_tokens_per_second": 300}


class FakePool:
    def __init__(self):
        self.client = FakeLLM()
        self.ensures = []

    def ensure(self, kind):
        self.ensures.append(kind)
        assert kind == "llm"
        return self.client

    def close(self):
        pass


def setup(tmp_path):
    settings, root = load_config(Path(__file__).resolve().parents[1] / "config/default.yaml")
    isolated = tmp_path/"fixture-project"
    shutil.copytree(root/"config", isolated/"config")
    path = isolated/"config/models.yaml"
    data = yaml.safe_load(path.read_text())
    for role in data["roles"].values():
        role["model"] = "qwen-local"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    root = isolated
    source = make_epub(tmp_path / "fixture.epub")
    work = tmp_path / "work"
    import_book(source, settings, work, book_id="fixture")
    settings.translate.chunk_tokens = 100
    return settings, root, work


def test_translation_summary_and_zero_calls_on_repeat(tmp_path):
    settings, root, work = setup(tmp_path)
    pool = FakePool()
    pool.client.bad_ids_once = True
    result = process_book("fixture", settings, root, work, action="translate", explicit=True, services=pool)
    assert result["chapters"][1]["translation"]["chunks"] >= 1
    paths = BookPaths(work, "fixture")
    assert paths.path("text/ch001.vi.md").is_file()
    assert paths.path("text/ch001.vi.txt").is_file()
    assert paths.path("summaries/ch001.md").is_file()
    calls, ensures = len(pool.client.calls), len(pool.ensures)
    again = process_book("fixture", settings, root, work, action="translate", explicit=True, services=pool)
    assert again["chapters"][1]["cached"]
    assert len(pool.client.calls) == calls
    assert len(pool.ensures) == ensures
    report = json.loads(paths.path("reports/translate.ch001.json").read_text())
    assert all(b["prompt_tokens"] + b["max_output_tokens"] + b["safety_tokens"] <= 8192
               for b in report["budgets"])


def test_changed_settings_stale_and_explicit_only(tmp_path):
    settings, root, work = setup(tmp_path)
    pool = FakePool()
    process_book("fixture", settings, root, work, services=pool, explicit=True)
    calls = len(pool.client.calls)
    settings.llm.temperature = .3
    with pytest.raises(StaleWork, match="settings"):
        process_book("fixture", settings, root, work, services=pool, action="resume")
    assert len(pool.client.calls) == calls
    process_book("fixture", settings, root, work, services=pool, explicit=True)
    assert len(pool.client.calls) > calls


def test_order_and_scoped_manual_edits(tmp_path):
    settings, root, work = setup(tmp_path)
    pool = FakePool()
    with pytest.raises(BlockedWork, match="ch001/translate"):
        process_book("fixture", settings, root, work, chapters="2", services=pool, explicit=True)
    # An untouched chapter-2 English file with a manual edit must not block chapter 1.
    path = BookPaths(work, "fixture").path("text/ch002.en.md")
    path.write_text(path.read_text() + "\nManual note.\n")
    process_book("fixture", settings, root, work, chapters="1", services=pool, explicit=True)


def test_unimported_previous_markdown_does_not_block_next_chapter(tmp_path):
    settings, root, work = setup(tmp_path)
    pool = FakePool()
    process_book("fixture", settings, root, work, chapters="1", services=pool, explicit=True)
    path = BookPaths(work, "fixture").path("text/ch001.vi.md")
    path.write_text(path.read_text().replace("chìa khóa", "bông hoa"))
    process_book("fixture", settings, root, work, chapters="2", services=pool, explicit=True)


def test_chunk_resume_keeps_finished_chunks(tmp_path):
    settings, root, work = setup(tmp_path)
    paths = BookPaths(work, "fixture")
    # Enlarge original synthetic text before any translation/revision exists.
    chapter_path = paths.path("segments/ch001.json")
    chapter = ChapterRecord.model_validate_json(chapter_path.read_text())
    for segment in chapter.segments:
        segment.text_en *= 25
    chapter_path.write_text(chapter.model_dump_json())
    from lnab.state import StateStore
    from lnab.storage import file_hash
    state = StateStore(paths)
    state.record_artifact("segments/ch001.json", "book", "s4_structure", file_hash(chapter_path))
    pool = FakePool()

    def cancel():
        if list(paths.path("translation/ch001").glob("*/chunk0001.json")):
            raise CancelledWork("synthetic interruption")

    with pytest.raises(CancelledWork):
        process_book("fixture", settings, root, work, services=pool, explicit=True, cancel_check=cancel)
    checkpoints = list(paths.path("translation/ch001").glob("*/chunk0001.json"))
    assert len(checkpoints) == 1
    progress = json.loads(next(j for j in StateStore(paths).jobs()
                               if j["stage"] == "translate")["progress_json"])
    assert progress["chunks_done"] == 1
    assert progress["segments_done"] < progress["segments_total"]
    before = checkpoints[0].stat().st_mtime_ns
    process_book("fixture", settings, root, work, services=pool, action="resume")
    assert checkpoints[0].stat().st_mtime_ns == before


def test_missing_completed_cache_needs_explicit_repair(tmp_path):
    settings, root, work = setup(tmp_path)
    pool = FakePool()
    process_book("fixture", settings, root, work, services=pool, explicit=True)
    path = next(BookPaths(work, "fixture").path("translation/ch001").glob("*/chunk0001.json"))
    path.rename(path.with_suffix(".lost"))
    calls = len(pool.client.calls)
    with pytest.raises(StaleWork, match="incomplete"):
        process_book("fixture", settings, root, work, services=pool, action="resume")
    assert len(pool.client.calls) == calls
