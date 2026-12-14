import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from lnab.config import load_config
from lnab.context_benchmark import BenchStore
from lnab.providers.registry import load_registry
from lnab.storage import ArtifactConflict
from lnab.translation import fixed_eval, formatting

ROOT = Path(__file__).resolve().parents[1]


def inputs():
    row = {"id": "synthetic-s0001", "text": 'Mira said, “I can help you.”', "styles": [], "chapter": 1}
    ctx = {"id": row["id"], "en": formatting.tagged(row), "plain": row["text"], "pov": "unknown",
           "cards": [], "units": [], "personas": [], "protected_titles": []}
    payload = {"segments": [ctx], "story_memory": {"frozen": "preceding"},
               "recent_bilingual_sentences": [{"id": "prior", "en": "Earlier.", "vi": "Trước đó."}]}
    return {"rows": [row], "targets": {row["id"]: ["control"]}, "contexts": {row["id"]: ctx},
            "chunks": [{"ids": [row["id"]], "name": "synthetic-window", "payload": payload}],
            "glossary": [], "calques": [], "all_cards": [], "policy_files": {},
            "prompts": {"draft": "DRAFT", "refine": "REFINE"}}


def test_metrics_exclude_quotes_and_report_missing_alignment():
    data = inputs()
    sid = data["rows"][0]["id"]
    result = fixed_eval.score(data, {sid: 'Anh ấy đi qua. “Mình thấy anh ta tăng tốc.” 加速'})
    assert result["counts"]["L1_occurrences"] == 1
    assert result["counts"]["L2_quotes_with_minh"] == 1
    assert result["counts"]["L4_tang_toc"] == 1
    assert result["counts"]["L5_cjk_segments"] == 1
    assert result["coverage"]["quotes_unmapped"] == 1
    assert result["coverage"]["quotes_anchor_mapped"] == 0


def test_fixed_runs_never_feed_generated_history_and_resume_without_calls(tmp_path, monkeypatch):
    settings, root = load_config(ROOT/"config/default.yaml")
    frozen, run = tmp_path/"frozen", tmp_path/"run"
    data = inputs()
    BenchStore(frozen).save("inputs.json", data)
    BenchStore(frozen).save("reference.json", {"segments": {"DO_NOT_FEED": "future answer"}})
    monkeypatch.setattr("lnab.providers.registry.file_hash", lambda p: "1"*64)
    monkeypatch.setattr("lnab.storage.file_hash", lambda p: "2"*64)
    requests = []
    class Client:
        def prompt_tokens(self, *args):
            return 100
        def request(self, prompt, text, **kwargs):
            payload = json.loads(text)
            requests.append((prompt, payload, kwargs))
            assert payload["story_memory"] == {"frozen": "preceding"}
            assert payload["recent_bilingual_sentences"] == data["chunks"][0]["payload"]["recent_bilingual_sentences"]
            value = payload.get("draft") or {s["id"]: s["en"] for s in payload["segments"]}
            return {"content": json.dumps(value), "finish_reason": "stop", "reasoning": "",
                    "seconds": .1, "usage": {}, "timings": {}}
    client = Client()
    pool = SimpleNamespace(ensure_model=lambda m: client)
    registry = load_registry(root/"config/models.yaml")
    result = fixed_eval.run(settings, root, tmp_path, frozen, run, registry, "qwen-local", pool)
    assert len(requests) == 2
    assert "DO_NOT_FEED" not in json.dumps(requests)
    assert result["p7_calls"] == result["review_calls"] == result["production_writes"] == 0
    assert all(kwargs["temperature"] == 0 and kwargs["seed"] == 42 for _, _, kwargs in requests)
    assert result["passes"]["p4_draft"]["schema_valid"] == 1
    assert fixed_eval.run(settings, root, tmp_path, frozen, run, registry, "qwen-local", pool) == result
    assert len(requests) == 2
    assert fixed_eval.adapter_gate(result, copy.deepcopy(result))["passed"]
    other = copy.deepcopy(result)
    other["scores"]["final"]["coverage"]["quotes_unmapped"] += 1
    assert not fixed_eval.adapter_gate(result, other)["passed"]
    other = copy.deepcopy(result)
    other["passes"]["p4_draft"]["transport_errors"] = 1
    assert not fixed_eval.adapter_gate(result, other)["passed"]
    changed = registry.model_copy(deep=True)
    changed.entry("qwen-local").context_size = 16384
    with pytest.raises(ArtifactConflict, match="identity changed"):
        fixed_eval.run(settings, root, tmp_path, frozen, run, changed, "qwen-local", pool)


def test_r1_cannot_bypass_missing_controls_and_r2_is_rejected(tmp_path):
    from lnab.application import run_fixed_evaluation
    settings, root = load_config(ROOT/"config/default.yaml")
    with pytest.raises(ValueError, match="Complete R0"):
        run_fixed_evaluation(settings, root, tmp_path, run_id="R1", model_id="qwen38-27b-q3", context=32768)
    with pytest.raises(ValueError, match="approved"):
        run_fixed_evaluation(settings, root, tmp_path, run_id="R2", model_id="qwen38-27b-q3", context=32768)
    with pytest.raises(ValueError, match="Measure"):
        run_fixed_evaluation(settings, root, tmp_path, run_id="R0", model_id="qwen-local", context=32768)


def test_blind_passages_have_separate_key_and_blank_ratings(tmp_path):
    data = inputs()
    template = data["chunks"][0]
    data["chunks"], data["rows"] = [], []
    outputs = {}
    for n in range(15):
        sid = f"synthetic-{n:04d}"
        row = {**inputs()["rows"][0], "id": sid, "chapter": n % 3 + 1}
        data["rows"].append(row)
        data["chunks"].append({**template, "ids": [sid]})
        outputs[sid] = "Một câu tổng hợp."
    frozen, folder = tmp_path/"frozen", tmp_path/"review"
    BenchStore(frozen).save("inputs.json", data)
    result = {"outputs": {"final": outputs}}
    review = fixed_eval.blind_review(frozen, result, result, folder)
    assert review["passages"] == 15 and review["ratings_filled"] == 0
    assert "R0" not in (folder/"passages.md").read_text()
    ratings = json.loads((folder/"ratings.json").read_text())
    assert all(row["preferred"] is None and row["fluency_A"] is None for row in ratings["passages"])
    assert fixed_eval.blind_review(frozen, result, result, folder) == review


def test_saved_book_reads_do_not_initialize_or_rewrite_databases(tmp_path, monkeypatch):
    from test_v2 import setup, execute
    from lnab.storage import file_hash
    from lnab.translation import literary
    from lnab.translation.frozen_source import book_context
    settings, root, work, _, pool = setup(tmp_path, monkeypatch)
    execute(settings, root, work, pool)
    files = [work/"library.db", work/"books/school/state.db"]
    before = {p: (file_hash(p), p.stat().st_mtime_ns) for p in files}
    ctx = book_context("school", settings, root, work)
    assert literary.saved(ctx, "v2_source", "v2-source")["segments"]
    assert literary.saved(ctx, "p2_analysis", "ch001")["segments"]
    assert {p: (file_hash(p), p.stat().st_mtime_ns) for p in files} == before
