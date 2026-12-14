"""Original synthetic school-story fixtures. No models, private books or network."""
import json
from pathlib import Path
from zipfile import ZipFile

import pytest
import yaml
from typer.testing import CliRunner

from lnab.application import analyze_book, book_context, import_book
from lnab.cache import StaleWork
from lnab.cli import app
from lnab.config import load_config
from lnab.glossary.store import KnowledgeStore
from lnab.services.profiles import LLMProfile
from lnab.storage import ArtifactConflict, file_hash
from lnab.translation import analysis, enrichment, pipeline, scenes
from lnab.translation.evidence import bind, visible

ROOT = Path(__file__).resolve().parents[1]


def fixture_epub(path):
    with ZipFile(path, "w") as z:
        z.writestr("META-INF/container.xml",
                   '<container><rootfiles><rootfile full-path="book.opf"/></rootfiles></container>')
        z.writestr("book.opf", '<package><manifest>' + "".join(
            f'<item id="c{n}" href="c{n}.xhtml"/>' for n in range(1, 5)) +
            '</manifest><spine>' + "".join(f'<itemref idref="c{n}"/>' for n in range(1, 5)) +
            '</spine></package>')
        for n in range(1, 5):
            paragraphs = ["Mira, a schoolgirl, entered the classroom.",
                          "Ivo, the teacher, greeted Mira.",
                          "Mira was a 13-year-old student.",
                          '"Good morning, sir," Mira said to Ivo.',
                          '"Who left the window open?" a voice asked.',
                          "Ivo pointed at a blue notebook.",
                          "Mira took a <em>small</em> key from her pocket.",
                          "Ivo opened the garden door."]
            paragraphs += ["Mira was secretly called Night Finch."] if n == 3 else ["Mira watched the clouds."]
            paragraphs += ["The next morning, Mira returned to the classroom.",
                           "Ivo waved to Mira.", "Mira smiled."]
            z.writestr(f"c{n}.xhtml", f"<html><body><h1>Chapter {n}</h1>" +
                       "".join(f"<p>{p}</p>" for p in paragraphs[:9]) +
                       "<hr/>" + "".join(f"<p>{p}</p>" for p in paragraphs[9:]) + "</body></html>")
    return path


class Client:
    def __init__(self):
        self.calls = []
        self.fail_once = False
        self.force_small = False

    def prompt_tokens(self, prompt, text):
        return len(prompt + text) // 4

    def request(self, prompt, text, *, schema, **kwargs):
        payload = json.loads(text)
        self.calls.append(payload)
        if self.fail_once:
            self.fail_once = False
            return {"finish_reason": "stop", "content": "not JSON", "reasoning": "", "seconds": .5}
        if "characters" in schema["properties"]:
            if self.force_small and len(payload["segments"]) > 4:
                return {"finish_reason": "length", "content": "{}", "reasoning": "", "seconds": .5}
            data = self.enrich(payload)
        elif "proposals" in schema["properties"]:
            data = {"proposals": []}
        else:
            data = self.analyze(payload)
        return {"content": json.dumps(data), "reasoning": "", "finish_reason": "stop", "seconds": 1,
                "usage": {"completion_tokens": 100}, "timings": {"cache_n": 0}}

    @staticmethod
    def enrich(payload):
        rows = payload["segments"]
        characters = []
        for name in ("Mira", "Ivo"):
            mentions = [{"segment": r["id"], "surface": name} for r in rows if name in r["en"]][:12]
            if not mentions:
                continue
            facts = []
            for row in rows:
                for field, value, quote in (
                        ("gender", "female", "schoolgirl") if name == "Mira" else ("role", "teacher", "teacher"),
                        ("narration_default", "cô", "schoolgirl") if name == "Mira" else
                        ("narration_default", "thầy", "teacher"),
                        ("age", "13", "13-year-old") if name == "Mira" else ("role", "teacher", "teacher")):
                    if quote in row["en"]:
                        facts.append({"field": field, "value": value, "evidence": [row["id"]],
                                      "quote": quote, "confidence": "high"})
                if name == "Mira" and "Night Finch" in row["en"]:
                    facts.append({"field": "alias", "value": "Night Finch", "evidence": [row["id"]],
                                  "quote": row["en"], "confidence": "high"})
            ref = next((c["id"] for c in payload["earlier_characters"] if c["name"] == name), "new")
            characters.append({"ref": ref, "name": name, "entity_kind": "person", "persona_kind": "unknown",
                               "mentions": mentions, "facts": [
                                   {**f, "alias_kind": "explicit", "reveal": "no"} for f in facts[:6]]})
        pair = next((row for row in rows if "teacher" in row["en"]), None)
        relations, address = [], []
        if pair and len(characters) == 2:
            claim = {"from_name": "Mira", "to_name": "Ivo", "kind": "student_to_teacher",
                     "evidence": [pair["id"]], "quote": "the teacher", "confidence": "high"}
            relations = [claim]
            address = [{**claim, "self_term": "em", "other_term": "thầy",
                        "condition": "school", "basis": "evidenced school roles"}]
        pov = []
        for scene_id in dict.fromkeys(r.get("scene_id", "") for r in rows):
            first = next((r for r in rows if r.get("scene_id", "") == scene_id and "Mira" in r["plain"]), None)
            if first:
                pov.append({"scene_id": scene_id, "person_name": "Mira", "narration": "third_person_limited",
                            "evidence": [first["id"]], "quote": "Mira", "confidence": "high"})
        return {"characters": characters, "relations": relations, "address": address,
                "scene_pov": pov, "personas": []}

    @staticmethod
    def analyze(payload):
        cards = payload["knowledge"]["characters"]
        mira = next((c["id"] for c in cards if any(n["value"] == "Mira" for n in c["names"])), "unknown")
        ivo = next((c["id"] for c in cards if any(n["value"] == "Ivo" for n in c["names"])), "unknown")
        rows = {r["id"]: r for r in payload["segments"]}
        segments = {}
        for sid in payload["target_ids"]:
            text = rows[sid]["plain"]
            dialogue = text.startswith('"')
            unknown = "a voice asked" in text
            if not dialogue:
                segments[sid] = {"kind": "scene_break" if rows[sid]["kind_hint"] == "scene_break" else "narration",
                                 "span_labels": {s["id"]: "emphasis" for s in rows[sid]["italic_spans"]}}
                continue
            segments[sid] = {"kind": "dialogue",
                "speaker": "unknown" if unknown else mira if dialogue else "narrator",
                "addressee": "unknown" if unknown else ivo if dialogue else "none",
                "confidence": "low" if unknown else "high", "attitude": "neutral",
                "register": "neutral", "emotion": "calm", "evidence": [sid], "notes": [],
                "cue_type": "context" if unknown else "speech_tag",
                "cue_quote": "" if unknown else "Mira said", "channel": "spoken",
                "span_labels": {s["id"]: "emphasis" for s in rows[sid]["italic_spans"]}}
            segments[sid]["quote_attribution"] = {q["id"]: {
                "type": "speech",
                "speaker": segments[sid]["speaker"], "addressee": segments[sid]["addressee"],
                "channel": "spoken", "confidence": "medium", "cue_type": "context"}
                for q in rows[sid].get("quoted_spans", [])}
        return {"segments": segments, "pov": "narrator"}


class Pool:
    def __init__(self):
        self.client = Client()
        self.profiles = []

    def ensure(self, kind, *, profile):
        assert kind == "llm" and profile.context == 32768 and not profile.thinking
        self.profiles.append(profile)
        return self.client


def setup(tmp_path, monkeypatch):
    settings, root = load_config(ROOT / "config/default.yaml")
    local = tmp_path / "project"
    import shutil
    shutil.copytree(root / "config", local / "config")
    registry_path = local/"config/models.yaml"
    registry_data = yaml.safe_load(registry_path.read_text())
    for role in registry_data["roles"].values():
        role["model"] = "qwen-local"
    registry_path.write_text(yaml.safe_dump(registry_data, sort_keys=False))
    work = tmp_path / "work"
    import_book(fixture_epub(tmp_path / "school.epub"), settings, work,
                book_id="school", series_id="school-series", volume=1)
    monkeypatch.setattr("lnab.application.selected_context_profile", lambda work: {})

    def model(ctx, selection, work):
        ctx.v2_model = {"id": "qwen3.5-9b", "quant": "Q4_K_M", "synthetic": True}
        return LLMProfile(context=32768)
    monkeypatch.setattr(pipeline, "accepted_model", model)
    return settings, local, work, book_context("school", settings, local, work), Pool()


def execute(s, root, work, pool, **kwargs):
    return analyze_book("school", s, root, work, services=pool, **kwargs)


def test_full_v2_scope_identity_coverage_and_zero_call_repeat(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    protected = {p: file_hash(p) for p in ctx.paths.root.rglob("*") if p.is_file() and ".db" not in p.name}
    result = execute(s, root, work, pool)
    assert result["source_segments"] == 52  # 12 paragraphs + explicit break per chapter
    assert result["model_calls_this_run"] > 0
    assert result["e1"]["coverage_segments"] == 52
    assert result["e1"]["characters"] == 2 and result["e1"]["address_pairs"] >= 1
    assert set(result["p2"]) == {"1", "2", "3"}
    assert all(r["coverage"] == 13 for r in result["p2"].values())
    assert all(r["unknown_speaker"] == 1 for r in result["p2"].values())
    assert result["p2_audit_samples"] == 20
    assert all(ctx.state.head(n) is None for n in range(1, 5))
    assert not list(ctx.paths.path("text").glob("*.vi.*"))
    assert protected == {p: file_hash(p) for p in protected}
    old_count = len(pool.client.calls)
    times = {p: p.stat().st_mtime_ns for p in ctx.paths.path("analysis").rglob("*.json")}
    repeated = execute(s, root, work, pool)
    assert repeated["model_calls_this_run"] == 0 and len(pool.client.calls) == old_count
    assert times == {p: p.stat().st_mtime_ns for p in times}
    assert s.llm.context == 8192 and all(not p.thinking for p in pool.profiles)


def test_per_fact_visibility_and_no_retroactive_alias(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    result = execute(s, root, work, pool, action="enrich")
    source = pipeline.source_and_scenes(ctx, [1, 2, 3], explicit=False)[0]
    index = {r["id"]: r for r in source["segments"]}
    store = KnowledgeStore(work / "series/school-series")
    first = store.visible(index, "c001-s0001", book="school", volume=1)
    assert first["characters"]
    assert not any(f["field"] == "gender" for c in first["characters"] for f in c["facts"])
    late = store.visible(index, "c001-s0013", book="school", volume=1)
    assert any(f["field"] == "gender" for c in late["characters"] for f in c["facts"])
    assert "Night Finch" not in json.dumps(late)
    end = store.visible(index, "c003-s0013", book="school", volume=1)
    assert "Night Finch" in json.dumps(end)
    assert result["e1"]["window_count"] >= 4


def test_explicit_scenes_and_processing_windows_are_distinct():
    rows = [{"id": f"c001-s{i:04d}", "chapter": 1, "ordinal": i,
             "kind": "scene_break" if i == 40 else "narration",
             "text": "The next morning, Mira returned." if i == 70 else "Mira walked."}
            for i in range(100)]
    result = scenes.split_scenes(rows)
    assert len(result) == 3
    assert result[1]["boundary"]["reason"] == "explicit_scene_break"
    assert result[2]["boundary"]["confidence"] == "medium"
    windows = analysis.plan_windows(result)
    assert len(windows) > len(result)
    assert {w["scene"] for w in windows} == {s["id"] for s in result}
    assert [sid for w in windows for sid in w["targets"]] == [r["id"] for r in rows]


def test_auxiliary_emphasis_without_later_chapter_migration(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    inputs = scenes.source_inputs(ctx)
    for segment in inputs[3]["segments"]:
        segment["styles"] = []
    before = file_hash(ctx.paths.path("segments/ch004.json"))
    source = scenes.rich_index(ctx, inputs)
    assert any(r["styles"] for r in source["segments"] if r["chapter"] == 4)
    assert file_hash(ctx.paths.path("segments/ch004.json")) == before


def test_approved_edited_yaml_preserved_and_p2_becomes_stale(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool)
    series = work / "series/school-series"
    path = series / "address.yaml"
    data = yaml.safe_load(path.read_text())
    data[0]["status"] = "approved"
    data[0]["self_term"] = "tôi"
    path.write_text("# User review comment\n" + yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
    edited = path.read_bytes()
    count = len(pool.client.calls)
    execute(s, root, work, pool, action="enrich")
    assert path.read_bytes() == edited and len(pool.client.calls) == count
    with pytest.raises(StaleWork, match="affected chapters"):
        execute(s, root, work, pool)
    assert len(pool.client.calls) == count and path.read_bytes() == edited
    execute(s, root, work, pool, explicit=True)
    assert path.read_bytes() == edited


def test_changed_rubric_requires_explicit_regeneration(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, action="enrich")
    count = len(pool.client.calls)
    path = root / "config/prompts/address_rubric.md"
    path.write_text(path.read_text() + "\nA synthetic revised rule.\n")
    with pytest.raises(StaleWork, match="1-3"):
        execute(s, root, work, pool, action="enrich")
    assert len(pool.client.calls) == count
    execute(s, root, work, pool, action="enrich", explicit=True)
    assert len(pool.client.calls) > count


def test_retry_and_small_window_fallback_are_checkpointed(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    pool.client.fail_once = True
    pool.client.force_small = True
    result = execute(s, root, work, pool, action="enrich")
    assert result["e1"]["failures"] > 0 and result["e1"]["retries"] == 1
    assert result["e1"]["split_count"] > 0 and result["e1"]["coverage_segments"] == 52
    count = len(pool.client.calls)
    execute(s, root, work, pool, action="enrich")
    assert len(pool.client.calls) == count


def test_interruption_after_call_does_not_repeat_saved_inference(tmp_path, monkeypatch):
    from lnab.translation.pass_state import PassState
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    original = PassState.save
    crashed = False

    def crash(self, name, data):
        nonlocal crashed
        original(self, name, data)
        if self.stage == "e1_extract" and name.startswith("calls/") and not crashed:
            crashed = True
            raise KeyboardInterrupt("synthetic checkpoint interruption")
    with monkeypatch.context() as m:
        m.setattr(PassState, "save", crash)
        with pytest.raises(KeyboardInterrupt):
            execute(s, root, work, pool, action="enrich")
    assert len(pool.client.calls) == 1
    execute(s, root, work, pool, action="enrich")
    first = pool.client.calls[0]
    assert sum(payload == first for payload in pool.client.calls) == 1


def test_note_support_and_late_evidence_never_silently_backdate():
    index = {"c001-s0001": {"id": "c001-s0001", "chapter": 1, "ordinal": 0,
                           "text": "Mira entered."},
             "c001-s0002": {"id": "c001-s0002", "chapter": 1, "ordinal": 1,
                           "text": "Mira was a captain."}}
    record = bind({"evidence": ["c001-s0002"], "quote": "captain", "confidence": "high"},
                  index, book="synthetic", volume=1)
    assert not visible(record, index, "c001-s0001", book="synthetic", volume=1)
    record["known_at"] = "c001-s0001"
    assert not visible(record, index, "c001-s0001", book="synthetic", volume=1)
    record["known_at"] = "c001-s0002"
    record["evidence_hashes"] = {}
    assert not visible(record, index, "c001-s0002", book="synthetic", volume=1)
    with pytest.raises(ValueError, match="absent"):
        bind({"evidence": ["c001-s0001"], "quote": "captain", "confidence": "high"},
             index, book="synthetic", volume=1)


def test_future_user_fact_does_not_stale_earlier_p2_context(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool)
    path = work / "series/school-series/characters.yaml"
    cards = yaml.safe_load(path.read_text())
    future = next(f for c in cards for f in c["facts"] if f["value"] == "Night Finch")
    future["value"] = "A later reviewed alias"
    path.write_text(yaml.safe_dump(cards, allow_unicode=True, sort_keys=False))
    count = len(pool.client.calls)
    execute(s, root, work, pool, action="analyze", chapters="1")
    assert len(pool.client.calls) == count


def test_other_unimported_chapter_markdown_does_not_block_cached_p2(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool)
    path = ctx.paths.path("text/ch002.en.md")
    path.write_text(path.read_text() + "\nUnimported synthetic edit.\n")
    count = len(pool.client.calls)
    execute(s, root, work, pool, action="analyze", chapters="1")
    assert len(pool.client.calls) == count
    with pytest.raises(ArtifactConflict):
        execute(s, root, work, pool, action="enrich")


def test_unknown_evidence_rejected_and_stable_character_ids():
    rows = [{"id": "c001-s0001", "chapter": 1, "ordinal": 0, "text": "Mira smiled.",
             "styles": [], "kind": "narration"}]
    raw = {"characters": [{"ref": "new", "name": "Mira", "mentions": [{"segment": "c001-s0001", "surface": "Mira"}],
            "facts": [{"field": "age", "value": "99", "evidence": ["unknown"], "quote": "99",
                       "confidence": "high"}]}], "relations": [], "address": []}
    first = enrichment.convert(raw, rows, [], book="school", volume=1, series="school-series")
    second = enrichment.convert(raw, rows, [], book="school", volume=1, series="school-series")
    assert first["characters"][0]["id"] == second["characters"][0]["id"]
    assert first["rejected"] and all(f["field"] != "age" for f in first["characters"][0]["facts"])


def test_cli_and_scope_without_inference(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    result = execute(s, root, work, pool, action="scenes")
    assert result["model_calls_this_run"] == 0
    assert CliRunner().invoke(app, ["analyze", "--help"]).exit_code == 0
    with pytest.raises(ValueError, match="limited"):
        execute(s, root, work, pool, chapters="1-4")


def test_generic_rubric_and_stage_privacy_boundaries():
    rubric = (ROOT / "config/prompts/address_rubric.md").read_text()
    assert "senpai" in rubric and "romantic" in rubric.lower()
    assert "PROPOSALS" in rubric and "approved" in rubric
    assert all("import streamlit" not in p.read_text().lower()
               for p in (ROOT / "src/lnab/translation").glob("*.py"))


def test_publication_and_review_atomic_recovery(tmp_path, monkeypatch):
    import lnab.glossary.store as module
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, action="enrich")
    original_store = KnowledgeStore(work / "series/school-series")
    data = original_store.load()
    fresh = KnowledgeStore(work / "series/second-synthetic")
    original = module.atomic_write

    def crash(path, payload):
        original(path, payload)
        if path.name == "characters.yaml":
            raise RuntimeError("publication interrupted")
    with monkeypatch.context() as m:
        m.setattr(module, "atomic_write", crash)
        with pytest.raises(RuntimeError):
            fresh.publish(data, run_key="synthetic")
    fresh.publish(data, run_key="synthetic")
    assert fresh.load() == data
    source = pipeline.source_and_scenes(ctx, [1, 2, 3], explicit=False)[0]
    index = {r["id"]: r for r in source["segments"]}

    def review_crash(path, payload):
        original(path, payload)
        if path.name == "characters.md":
            raise RuntimeError("review interrupted")
    with monkeypatch.context() as m:
        m.setattr(module, "atomic_write", review_crash)
        with pytest.raises(RuntimeError):
            fresh.review(index, book="school", volume=1)
    review = fresh.review(index, book="school", volume=1)
    path = Path(review["path"])
    path.write_text(path.read_text() + "\nMy private review note.\n")
    edited = path.read_bytes()
    with pytest.raises(ArtifactConflict, match="review file was edited"):
        fresh.review(index, book="school", volume=1)
    assert path.read_bytes() == edited


def test_approved_pairs_cannot_be_overridden_and_graph_visibility(tmp_path, monkeypatch):
    from lnab.glossary.relationships import RelationshipStore
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, action="enrich")
    series = work / "series/school-series"
    store = KnowledgeStore(series)
    cards = store.load()
    pair = cards["address"][0]
    pair["status"] = "approved"
    (series / "address.yaml").write_text(yaml.safe_dump(cards["address"], allow_unicode=True, sort_keys=False))
    proposed = {**pair, "id": "addr_hostile_proposal", "status": "proposed",
                "self_term": "tao", "other_term": "mày"}
    candidates = {**cards, "address": [proposed]}
    store.publish(candidates, run_key="synthetic-new")
    source = pipeline.source_and_scenes(ctx, [1, 2, 3], explicit=False)[0]
    index = {r["id"]: r for r in source["segments"]}
    view = store.visible(index, "c001-s0008", book="school", volume=1)
    matching = [p for p in view["address"] if (p["from_id"], p["to_id"]) == (
        pair["from_id"], pair["to_id"])]
    assert matching and all(p["status"] == "approved" for p in matching)
    graph = RelationshipStore(series)
    assert not graph.visible_edges(index, "c001-s0001", book="school", volume=1)
    assert graph.visible_edges(index, "c001-s0013", book="school", volume=1)


def test_wrong_context_or_model_is_rejected_before_loading(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    # Restore the real guard; no weights are read for these invalid configurations.
    import importlib
    real = importlib.reload(pipeline).accepted_model
    with pytest.raises(ValueError, match="32k"):
        real(ctx, {"selection": {"profile": LLMProfile().model_dump(), "analysis_thinking": False}}, work)
    s.llm.quant = "Q6_K"
    with pytest.raises(ValueError, match="fixed"):
        real(ctx, {"selection": {"profile": LLMProfile(context=32768).model_dump(),
                                "analysis_thinking": False}}, work)


def test_empty_or_changed_evidence_is_not_eligible_even_if_approved():
    index = {"c001-s0001": {"id": "c001-s0001", "chapter": 1, "ordinal": 0,
                           "text": "Mira is a student."}}
    record = bind({"evidence": ["c001-s0001"], "quote": "student", "confidence": "high"},
                  index, book="school", volume=1)
    assert visible(record, index, "c001-s0001", book="school", volume=1)
    changed = {**index, "c001-s0001": {**index["c001-s0001"], "text": "Mira is a teacher."}}
    assert visible(record, changed, "c001-s0001", book="school", volume=1)
    assert not visible({**record, "evidence_hashes": {}}, index, "c001-s0001",
                       book="school", volume=1)


def test_publication_never_clears_unmentioned_user_entries(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, action="enrich")
    series = work / "series/school-series"
    store = KnowledgeStore(series)
    existing = {name: (series / name).read_bytes()
                for name in ("characters.yaml", "address.yaml", "graph/relations.json")}
    store.publish({"characters": [], "address": [], "relations": []}, run_key="empty-run")
    assert existing == {name: (series / name).read_bytes() for name in existing}


def test_review_has_named_directions_and_fact_evidence(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    result = execute(s, root, work, pool, action="enrich")
    text = Path(result["e1"]["path"]).read_text()
    assert "Mira → Ivo" in text
    assert "gender: female (c001-s0001)" in text
    assert "proposed" in text and "Open questions" in text


def test_edit_during_analysis_never_mixes_knowledge_snapshots(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool, action="enrich")
    path = work / "series/school-series/address.yaml"
    original = pool.client.request
    edited = False

    def edit_during_call(prompt, text, **kwargs):
        nonlocal edited
        result = original(prompt, text, **kwargs)
        if "target_ids" in json.loads(text) and not edited:
            data = yaml.safe_load(path.read_text())
            data[0]["status"] = "approved"
            data[0]["self_term"] = "tôi"
            path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
            edited = True
        return result

    monkeypatch.setattr(pool.client, "request", edit_during_call)
    with pytest.raises(StaleWork, match="edited during P2"):
        execute(s, root, work, pool, action="analyze", chapters="1")
    requests = [r for r in pool.client.calls if "target_ids" in r]
    assert requests and all(p["self_term"] == "em" for r in requests for p in r["knowledge"]["address"])
    assert ctx.state.job("ch001", "p2_analysis")["status"] == "STALE"
    execute(s, root, work, pool, action="analyze", chapters="1", explicit=True)
    assert ctx.state.job("ch001", "p2_analysis")["status"] == "DONE"
    assert ctx.state.head(1) is None


def test_failed_transport_batch_can_resume_without_erasing_failed_attempts(tmp_path, monkeypatch):
    import httpx
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    original = pool.client.request

    def disconnected(*args, **kwargs):
        raise httpx.ConnectError("synthetic local service exited")

    with monkeypatch.context() as m:
        m.setattr(pool.client, "request", disconnected)
        with pytest.raises(ValueError, match="failed after 3 attempts"):
            execute(s, root, work, pool, action="enrich")
    assert ctx.state.job("v2-e1", "e1_extract")["status"] == "FAILED"
    attempts = list(ctx.paths.path("analysis/v2/e1_extract").glob("**/attempts/*.json"))
    assert len(attempts) == 3
    saved = {p: (file_hash(p), p.stat().st_mtime_ns) for p in attempts}
    monkeypatch.setattr(pool.client, "request", original)
    result = execute(s, root, work, pool, action="enrich")
    assert result["e1"]["failures"] == 3 and result["e1"]["retries"] == 3
    assert saved == {p: (file_hash(p), p.stat().st_mtime_ns) for p in attempts}
    count = len(pool.client.calls)
    assert execute(s, root, work, pool, action="enrich")["model_calls_this_run"] == 0
    assert len(pool.client.calls) == count
