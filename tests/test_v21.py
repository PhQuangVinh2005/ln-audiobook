"""V2.1 synthetic semantic, manual-knowledge, scoring and preservation regressions."""
import copy
import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from lnab.application import preserve_analysis_before_regeneration, score_attribution
from lnab.cli import app
from lnab.glossary.store import KnowledgeStore
from lnab.storage import ArtifactConflict, file_hash
from lnab.translation import analysis, enrichment, pipeline
from lnab.translation.contracts import analysis_schema
from lnab.translation.evidence import bind, name_like, visible
from lnab.translation.inference import validate_schema
from test_v2 import execute, setup


def rows(*texts):
    return [{"id": f"c001-s{i:04d}", "chapter": 1, "ordinal": i, "text": text,
             "styles": [], "kind": "narration", "scene_id": "scene1"}
            for i, text in enumerate(texts, 1)]


def test_mentions_are_not_aliases_and_surfaces_are_counted():
    source = rows("Mira Vale is known as Night Finch.", "Mira walked home.")
    raw = {"characters": [{"ref": "new", "name": "Mira Vale", "mentions": [
        {"segment": source[0]["id"], "surface": "Mira Vale"},
        {"segment": source[1]["id"], "surface": "Mira"},
        {"segment": source[1]["id"], "surface": "Mira walked home."}],
        "facts": [{"field": "alias", "value": "Night Finch", "evidence": [source[0]["id"]],
                   "quote": source[0]["text"], "confidence": "high"},
                  {"field": "alias", "value": "Mira walked home.", "evidence": [source[1]["id"]],
                   "quote": source[1]["text"], "confidence": "high"}]}], "relations": [], "address": []}
    out = enrichment.convert(raw, source, [], book="school", volume=1, series="school-series")
    facts = out["characters"][0]["facts"]
    assert any(f["field"] == "mention" and f["value"] == "Mira" for f in facts)
    assert [f["value"] for f in facts if f["field"] == "alias"
            and f.get("alias_kind", "explicit") == "explicit"] == ["Night Finch"]
    assert out["rejected"].count("rejected_surface") == 2
    assert not name_like("She wore a dress") and not name_like("A very long five word name")
    assert not name_like("a" * 41)
    assert name_like("Night Finch") and name_like("math teacher")


def test_id_ref_required_and_high_alias_resolves_direction():
    source = rows("Night Finch greeted Ivo.")
    registry = [{"id": "mira", "name": "Mira", "aliases": ["Night Finch"]},
                {"id": "ivo", "name": "Ivo", "aliases": []}]
    raw = {"characters": [{"ref": "mira", "name": "Night Finch",
                           "mentions": [{"segment": source[0]["id"], "surface": "Night Finch"}],
                           "facts": []}], "relations": [], "address": [{
        "from_name": "Night Finch", "to_name": "Ivo", "kind": "student_to_teacher",
        "evidence": [source[0]["id"]], "quote": source[0]["text"], "confidence": "high",
        "self_term": "em", "other_term": "thầy", "condition": "", "basis": "school"}]}
    out = enrichment.convert(raw, source, registry, book="school", volume=1, series="school-series")
    assert out["characters"][0]["id"] == "mira"
    assert out["address"][0]["from_id"] == "mira"
    raw["characters"][0]["ref"] = "new"
    with pytest.raises(ValueError, match="must use registry ref"):
        enrichment.convert(raw, source, registry, book="school", volume=1, series="school-series")


def manual_store(tmp_path, cards, address=(), relations=()):
    tmp_path.mkdir(parents=True, exist_ok=True)
    (tmp_path / "characters.yaml").write_text(yaml.safe_dump(cards))
    (tmp_path / "address.yaml").write_text(yaml.safe_dump(list(address)))
    (tmp_path / "graph").mkdir(exist_ok=True)
    (tmp_path / "graph/relations.json").write_text(json.dumps(list(relations)))
    return KnowledgeStore(tmp_path)


def test_manual_minimal_approved_and_cross_volume_visibility(tmp_path):
    store = manual_store(tmp_path, [
        {"id": "mira", "label": "Mira", "status": "approved", "facts": [
            {"field": "pov", "value": "third_person"},
            {"field": "role", "value": "captain", "valid_from": {"volume": 3}}]},
        {"id": "ivo", "label": "Ivo"},
        {"id": "future", "label": "Future Person", "valid_from": {"volume": 3}}],
        address=[{"id": "pair", "from_id": "mira", "to_id": "ivo", "self_term": "em", "other_term": "thầy"}])
    source = rows("Mira entered.", "Ivo waved.")
    index = {r["id"]: r for r in source}
    view = store.visible(index, source[0]["id"], book="school-v2", volume=2)
    assert {c["id"] for c in view["characters"]} == {"mira", "ivo"}
    assert view["address"] and view["address"][0]["origin"] == "manual"
    assert "captain" not in json.dumps(view)
    assert next(c for c in view["characters"] if c["id"] == "mira")["context_label"] == "APPROVED"
    past = bind({"evidence": [source[1]["id"]], "quote": "Ivo", "confidence": "high"},
                index, book="school-v1", volume=1)
    assert visible(past, index, source[0]["id"], book="school-v2", volume=2)
    assert not visible(past, index, source[0]["id"], book="school-prequel", volume=0)
    engine_card = {"id": "prior", "label": "Ivo", "facts": [
        {"id": "pastname", "field": "name", "value": "Ivo", **past}]}
    other = manual_store(tmp_path / "past", [engine_card])
    card = other.visible(index, source[0]["id"], book="school-v2", volume=2)["characters"][0]
    assert card["context_label"] == "PROVISIONAL" and card["names"][0]["known_at"] == ""


def test_manual_errors_same_as_and_duplicate_evidence(tmp_path):
    store = manual_store(tmp_path, [
        {"id": "a", "label": "Mira", "mentions": ["c001-s0001"]},
        {"id": "b", "label": "Mira Vale", "mentions": ["c001-s0002"]}])
    assert store.duplicates()[0]["evidence"] == ["c001-s0001", "c001-s0002"]
    cards = store.load()["characters"]
    cards[1]["same_as"] = "a"
    (tmp_path / "characters.yaml").write_text(yaml.safe_dump(cards))
    source = rows("Mira smiled.")
    assert len(store.visible({r["id"]: r for r in source}, source[0]["id"], book="school", volume=1)[
        "characters"]) == 1
    cards[0]["same_as"] = "b"
    (tmp_path / "characters.yaml").write_text(yaml.safe_dump(cards))
    with pytest.raises(ArtifactConflict, match="cyclic same_as"):
        store.load()
    (tmp_path / "characters.yaml").write_text("- id: missing-label\n")
    with pytest.raises(ArtifactConflict, match="characters.yaml entry 1"):
        store.load()


def test_hash_mismatch_is_reported_not_silently_hidden(tmp_path):
    source = rows("Mira smiled.")
    index = {r["id"]: r for r in source}
    claim = bind({"evidence": [source[0]["id"]], "quote": "Mira", "confidence": "high"},
                 index, book="school", volume=1)
    store = manual_store(tmp_path, [{"id": "mira", "label": "Mira", "facts": [
        {"id": "factname", "field": "name", "value": "Mira", **claim}]}])
    index[source[0]["id"]]["text"] = "Mira entered."
    view = store.visible(index, source[0]["id"], book="school", volume=1)
    assert view["characters"][0]["facts"][0]["review_required"] == ["evidence_hash_mismatch"]
    assert store.hash_mismatches(index, book="school") == [
        {"id": "factname", "reason": "evidence_hash_mismatch"}]


def test_cast_pov_previous_scene_and_earlier_approved(tmp_path):
    store = manual_store(tmp_path, [
        {"id": "pov", "label": "Mira", "facts": [{"field": "pov", "value": "third_person"}]},
        {"id": "prior", "label": "Ivo"}, {"id": "approved", "label": "Lina", "status": "approved"},
        {"id": "distant", "label": "Sora"}, {"id": "future", "label": "Zed"}])
    source = rows("Lina met Sora.", "Ivo entered.", "Rain fell.", "Zed arrived.")
    for row, scene in zip(source, ("s1", "s2", "s3", "s4"), strict=True):
        row["scene_id"] = scene
    index = {r["id"]: r for r in source}
    view = analysis.context_for(store, index, [source[2]["id"]], [source[2]["id"]], book="school", volume=1)
    assert {c["id"] for c in view["characters"]} == {"pov", "prior", "approved"}
    assert view["cast_size"] == 3


def test_compact_rows_unlisted_and_cue_caps():
    source = rows('"Hello," a visitor said.')
    sid = source[0]["id"]
    speech = {"kind": "dialogue", "speaker": "unlisted", "addressee": "unknown",
              "cue_type": "context", "confidence": "high", "attitude": "neutral", "register": "casual",
              "emotion": "calm", "evidence": [sid], "channel": "spoken", "speaker_description": "visitor"}
    data = {"segments": {sid: speech}, "pov": "unknown"}
    schema = analysis_schema([sid], [sid], [])
    validate_schema(data, schema)
    clean, _ = analysis.sanitize(data, [sid], source, {"characters": []}, book="school", volume=1)
    assert clean[sid]["confidence"] == "medium" and "inferred_cue" in clean[sid]["warnings"]
    assert "unlisted_speaker" in clean[sid]["warnings"]
    speech["cue_type"], speech["cue_quote"] = "speech_tag", "a visitor said"
    clean, _ = analysis.sanitize(data, [sid], source, {"characters": []}, book="school", volume=1)
    assert clean[sid]["confidence"] == "high"
    speech["cue_quote"] = "Mira replied"
    clean, _ = analysis.sanitize(data, [sid], source, {"characters": []}, book="school", volume=1)
    assert "invalid_cue" in clean[sid]["warnings"] and clean[sid]["confidence"] == "medium"
    data["segments"][sid] = {"kind": "narration"}
    validate_schema(data, schema)
    data["segments"][sid]["speaker"] = "narrator"
    with pytest.raises(ValueError, match="No allowed row shape"):
        validate_schema(data, schema)


def test_retry_feedback_is_sent_and_only_first_attempt_is_greedy(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    pool.client.fail_once = True
    prompts, options = [], []
    original = pool.client.request
    def record(prompt, text, **kwargs):
        prompts.append(prompt)
        options.append(kwargs)
        return original(prompt, text, **kwargs)
    monkeypatch.setattr(pool.client, "request", record)
    execute(s, root, work, pool, action="enrich")
    assert "previous response failed validation" in prompts[1]
    assert "Expecting value" in prompts[1] and options[0]["temperature"] == 0
    assert options[1]["temperature"] == .15
    assert "validation_feedback" in pool.client.calls[1]


def test_generated_refresh_archives_old_but_preserves_approval_and_comments(tmp_path):
    store = manual_store(tmp_path, [])
    source = rows("Mira smiled.")
    claim = bind({"evidence": [source[0]["id"]], "quote": "Mira", "confidence": "high"},
                 {r["id"]: r for r in source}, book="school", volume=1)
    first = {"characters": [{"id": "mira", "label": "Mira", "facts": [
        {"id": "badalias", "field": "alias", "value": "Mira smiled.", **claim}]}],
        "address": [], "relations": []}
    store.publish(first, run_key="v2")
    old = (tmp_path / "characters.yaml").read_bytes()
    second = copy.deepcopy(first)
    second["characters"][0]["facts"][0].update(id="goodname", field="name", value="Mira")
    store.publish(second, run_key="v21", refresh=True)
    assert store.load()["characters"][0]["facts"][0]["value"] == "Mira"
    assert old in [p.read_bytes() for p in (tmp_path / "versions/files").iterdir()]
    cards = store.load()["characters"]
    cards[0]["status"] = "approved"
    path = tmp_path / "characters.yaml"
    path.write_text("# Human comment\n" + yaml.safe_dump(cards))
    edited = path.read_bytes()
    store.publish(first, run_key="v22")
    assert path.read_bytes() == edited
    assert (tmp_path / "review/proposed-updates-v22.yaml").exists()


def test_attribution_ticks_are_preserved_and_scoring_is_explicit(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    result = execute(s, root, work, pool)
    path = Path(result["attribution_check"]["path"])
    initial = score_attribution(path)
    assert initial["accuracy"] is None and initial["samples"] == 9
    path.write_text(path.read_text().replace("- [ ] correct", "- [x] correct", 2))
    ticked = path.read_bytes()
    assert score_attribution(path, complete=True)["accuracy"] == 2 / 9
    execute(s, root, work, pool)
    assert path.read_bytes() == ticked
    cli = CliRunner().invoke(app, ["attribution-score", str(path), "--complete"])
    assert cli.exit_code == 0 and json.loads(cli.stdout)["correct_ticks"] == 2
    path.write_text(path.read_text().replace("speaker:", "changed:", 1))
    with pytest.raises(ArtifactConflict, match="changed beyond ticks"):
        score_attribution(path)


def test_version_bump_retains_previous_result_files(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool)
    saved = {p: (file_hash(p), p.stat().st_mtime_ns)
             for p in ctx.paths.path("analysis/v2").rglob("*.json")}
    monkeypatch.setattr(enrichment, "STAGE_VERSION", enrichment.STAGE_VERSION + 1)
    monkeypatch.setattr(enrichment, "MERGE_VERSION", enrichment.MERGE_VERSION + 1)
    monkeypatch.setattr(analysis, "STAGE_VERSION", analysis.STAGE_VERSION + 1)
    execute(s, root, work, pool, explicit=True)
    assert saved == {p: (file_hash(p), p.stat().st_mtime_ns) for p in saved}
    source = pipeline.source_and_scenes(ctx, [1, 2, 3], explicit=False)[0]
    assert source["segments"]


def test_approved_engine_entries_need_no_evidence_and_obey_fact_dates(tmp_path):
    store = manual_store(tmp_path, [
        {"id": "mira", "label": "Mira", "origin": "engine", "status": "approved",
         "facts": [{"field": "role", "value": "student", "origin": "engine"},
                   {"field": "alias", "value": "Night Finch", "origin": "engine",
                    "valid_from": {"volume": 2, "chapter": 1}}]},
        {"id": "ivo", "label": "Ivo", "origin": "engine"}], address=[
        {"id": "pair", "from_id": "mira", "to_id": "ivo", "self_term": "em",
         "other_term": "thầy", "origin": "engine", "status": "approved"}])
    source = rows("Rain fell.")
    view = store.visible({r["id"]: r for r in source}, source[0]["id"], book="school", volume=1)
    assert {c["id"] for c in view["characters"]} == {"mira", "ivo"}
    assert view["address"] and "student" in json.dumps(view) and "Night Finch" not in json.dumps(view)


def test_explicit_alias_needs_identity_not_just_a_short_surface():
    source = rows("Mira watched Night Finch fly past.")
    raw = {"characters": [{"ref": "new", "name": "Mira", "mentions": [
        {"segment": source[0]["id"], "surface": "Mira"}], "facts": [
        {"field": "alias", "value": "Night Finch", "evidence": [source[0]["id"]],
         "quote": "Night Finch", "confidence": "high"}]}], "address": [], "relations": []}
    out = enrichment.convert(raw, source, [], book="school", volume=1, series="school-series")
    assert not any(f["field"] == "alias" for f in out["characters"][0]["facts"])
    assert any("identity/naming" in reason for reason in out["rejected"])


def test_snapshot_is_idempotent_and_engine_retirement_never_deletes_rows(tmp_path, monkeypatch):
    s, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    execute(s, root, work, pool)
    snapshot = Path(preserve_analysis_before_regeneration("school", s, root, work))
    before = snapshot.read_bytes()
    assert Path(preserve_analysis_before_regeneration("school", s, root, work)).read_bytes() == before
    series = work / "series/school-series"
    store = KnowledgeStore(series)
    old = {p: p.read_bytes() for p in series.glob("*.yaml")}
    store.publish({"characters": [], "address": [], "relations": []}, run_key="newempty", refresh=True)
    assert all(p.read_bytes() == content for p, content in old.items())
    assert not store.load()["characters"]
    cards = yaml.safe_load((series / "characters.yaml").read_text())
    cards[0]["status"] = "approved"
    (series / "characters.yaml").write_text(yaml.safe_dump(cards))
    assert store.load()["characters"] and store.load()["characters"][0]["status"] == "approved"


def test_forty_speech_samples_across_three_chapters(tmp_path):
    from lnab.translation.attribution import generate
    results, source = {}, {"segments": []}
    for number in (1, 2, 3):
        samples = []
        for i in range(20):
            sid = f"c{number:03d}-s{i:04d}"
            samples.append({"id": sid, "kind": "dialogue", "speaker": "unlisted", "addressee": "none",
                            "cue": "inferred", "confidence": "medium", "warnings": ["inferred_cue"]})
            source["segments"].append({"id": sid, "text": f'Original synthetic line {number}/{i}.'})
        results[number] = {"segments": samples}
    path = tmp_path / "attribution-check.md"
    out = generate(path, results, source, {}, "synthetic")
    assert out["samples"] == 40
    text = path.read_text()
    assert text.count("- [ ] correct") == 40
    assert all(f"## c{n:03d}-" in text for n in (1, 2, 3))
    assert score_attribution(path)["accuracy"] is None


def test_review_flags_short_names_and_typos_without_merging(tmp_path):
    store = manual_store(tmp_path, [
        {"id": "a", "label": "Mira", "mentions": ["c001-s0001"]},
        {"id": "b", "label": "Miro", "mentions": ["c001-s0002"]},
        {"id": "c", "label": "Mirabelle", "mentions": ["c001-s0003"]}])
    # Mira/Miro are too dissimilar at this conservative cutoff; Mira/Mirabelle
    # is a possible short form, with evidence but no automatic union.
    out = store.duplicates()
    assert any(set(p["ids"]) == {"a", "c"} for p in out)
    assert all(p["evidence"] for p in out)
    assert len(store.load()["characters"]) == 3


def test_explicit_link_retains_fact_status_and_never_reveals_future_label(tmp_path):
    source = rows("Mira smiled.")
    index = {r["id"]: r for r in source}
    store = manual_store(tmp_path, [
        {"id": "a", "label": "Mira", "status": "approved", "same_as": "b",
         "facts": [{"field": "role", "value": "student"}]},
        {"id": "b", "label": "Night Finch", "valid_from": {"volume": 2}}])
    early = store.visible(index, source[0]["id"], book="school", volume=1)
    assert early["characters"][0]["label"] == "Mira" and "Night Finch" not in json.dumps(early)
    later = store.visible(index, source[0]["id"], book="school-v2", volume=2)
    card = later["characters"][0]
    assert card["id"] == "b" and card["context_label"] == "PROVISIONAL"
    assert next(f for f in card["facts"] if f["field"] == "role")["context_label"] == "APPROVED"


def test_inline_comments_block_generated_record_refresh(tmp_path):
    store = manual_store(tmp_path, [])
    source = rows("Mira smiled.")
    claim = bind({"evidence": [source[0]["id"]], "quote": "Mira", "confidence": "high"},
                 {r["id"]: r for r in source}, book="school", volume=1)
    first = {"characters": [{"id": "mira", "label": "Mira", "facts": [
        {"id": "name", "field": "name", "value": "Mira", **claim}]}], "address": [], "relations": []}
    store.publish(first, run_key="first")
    path = tmp_path / "characters.yaml"
    path.write_text(path.read_text().replace("label: Mira", "label: Mira # Human note"))
    before = path.read_bytes()
    changed = copy.deepcopy(first)
    changed["characters"][0]["facts"][0]["value"] = "Mira Vale"
    store.publish(changed, run_key="second", refresh=True)
    assert path.read_bytes() == before
    assert (tmp_path / "review/proposed-updates-second.yaml").exists()


def test_duplicate_statement_excludes_possessives_and_finds_long_name_typos(tmp_path):
    source = rows("Mira was Ivo's guest.", "Marielle smiled.", "Meruelle waved.")
    store = manual_store(tmp_path, [
        {"id": "a", "label": "Mira"}, {"id": "b", "label": "Ivo"},
        {"id": "c", "label": "Marielle", "mentions": [source[1]["id"]]},
        {"id": "d", "label": "Meruelle", "mentions": [source[2]["id"]]}])
    candidates = store.duplicates({r["id"]: r for r in source})
    assert {tuple(p["ids"]) for p in candidates} == {("c", "d")}
