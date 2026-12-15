"""Original fake-series tests. No real book text, model loads or network."""
import copy
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import yaml

from lnab.cache import StaleWork
from lnab.config import load_config
from lnab.context_benchmark import BenchStore
from lnab.glossary import automatic as auto
from lnab.providers.registry import load_registry
from lnab.storage import file_hash
from lnab.translation import checks, context, fixed_eval, formatting, glossary_run, terminology
from lnab.translation.inference import validate_schema

ROOT = Path(__file__).resolve().parents[1]


def entry(**changes):
    return {"id": "term_fake", "source": ["phase", "phasing"], "category": "concept",
        "sense": "An imaginary prism ability, not ordinary physics", "vi": "chuyển pha",
        "keep_english": False, "match": "sense", "forbidden": ["biến tầng"],
        "first_seen": "c001-s0001", "evidence": ["c001-s0001"], "status": "auto",
        "version": 1, "history": [], **changes}


def test_lemma_and_literal_vs_sense_without_forcing_ordinary_meanings():
    term = entry()
    assert auto.matched_forms(term, "The prism phased and is phasing.")
    assert auto.matched_forms({"source": ["accelerate"]}, "acceleration accelerated accelerating")
    assert not auto.matched_forms({"source": ["grid"]}, "The griddle.")
    assert not auto.matched_forms({"source": ["Prism Gate"]}, "The prism. Gate opens.")
    assert auto.issues(term, "The physical light changed phase.", "Ánh sáng đổi pha.") == []
    assert auto.issues(term, "The prism is phasing.", "Nó biến tầng.") == ["forbidden_variant:biến tầng"]
    assert auto.issues(entry(match="literal"), "The prism is phasing.", "Không có từ đó.") == [
        "missing_rendering:chuyển pha"]
    screen = entry(source=["ACCESS DENIED"], category="screen_text", vi="ACCESS DENIED",
                   keep_english=True, match="literal")
    assert auto.issues(screen, "It said ACCESS DENIED.", "ACCESS DENIED") == []
    assert auto.issues(screen, "It said ACCESS DENIED.", "access denied") == ["missing_rendering:ACCESS DENIED"]
    assert not auto.matched_forms(screen, "They denied access.")
    assert auto.matched_forms({**screen, "source": ["ACCESS DENIED!"]}, "It said ACCESS DENIED!") == ["ACCESS DENIED!"]
    phrase = {"source": ["prism points"], "category": "concept"}
    assert auto.matched_forms(phrase, "Prism… points?") == ["Prism… points"]
    assert auto.matched_forms(phrase, "prism... points") == ["prism... points"]
    assert not auto.matched_forms(phrase, "Prism. Points are counted later.")
    assert not auto.matched_forms(phrase, "Prism, points")
    assert not auto.matched_forms({**phrase, "category": "screen_text"}, "Prism… points")


def test_auto_versions_history_and_only_related_segments_become_stale(tmp_path):
    store = auto.AutoGlossary(tmp_path)
    rows = [{"id": f"c001-s{n:04d}", "text": text} for n, text in enumerate(
        ["The prism is phasing.", "Nimbus Grid started.", "Mira rests."], 1)]
    assert store.publish([entry()]) == ["term_fake"]
    store.require_fresh(rows, book="fake")
    store.complete([r["id"] for r in rows], book="fake")
    assert store.publish([entry()]) == []
    store.publish([entry(vi="dịch pha")])
    assert store.reconcile() == ["fake/c001-s0001"]
    ledger = yaml.safe_load(store.dependencies.read_text())
    assert ledger["fake/c001-s0002"]["status"] == ledger["fake/c001-s0003"]["status"] == "DONE"
    with pytest.raises(StaleWork):
        store.require_fresh(rows, book="fake")
    store.require_fresh(rows[1:], book="fake")
    latest = store.load()[0]
    assert latest["version"] == 2 and latest["history"][0]["vi"] == "chuyển pha"
    assert latest["history"][0]["version"] == 1
    store.require_fresh(rows, book="fake", explicit=True)
    store.complete([rows[0]["id"]], book="fake")
    assert not store.reconcile()


def test_user_override_wins_over_auto_including_lemma_forms(tmp_path):
    store = auto.AutoGlossary(tmp_path)
    store.publish([entry()])
    user = entry(id="manual-term", status="user", source=["phase"], vi="lướt pha")
    (tmp_path/"glossary.user.yaml").write_text(yaml.safe_dump([user], allow_unicode=True))
    assert store.resolved() == [user]
    assert store.publish([entry(vi="một bản khác")]) == []
    assert auto.prompt_entries(store.resolved(), "The prism phased.")[0]["vi"] == "lướt pha"


def test_retired_entry_preserves_history_and_stales_only_form_users(tmp_path):
    store = auto.AutoGlossary(tmp_path)
    rows = [{"id": "a", "text": "The prism phases."}, {"id": "b", "text": "Mira rests."}]
    store.publish([entry()])
    store.require_fresh(rows, book="fake")
    store.complete(["a", "b"], book="fake")
    store.publish([entry(status="retired")])
    assert not store.resolved()
    assert store.load()[0]["history"][0]["status"] == "auto"
    assert store.reconcile() == ["fake/a"]


def test_separate_policy_does_not_hide_later_attribution_style_fields(tmp_path):
    (tmp_path/"config").mkdir()
    (tmp_path/"config/style.yaml").write_text(
        "names: preserve\nglossary_policy:\n  mode: automatic\nviewpoint: preserve_source\n")
    assert auto.attribution_style(tmp_path) == "names: preserve\nviewpoint: preserve_source\n"


def test_application_rejects_other_chapter_scope_and_other_volume(tmp_path, monkeypatch):
    from lnab.glossary_run import execute
    with pytest.raises(ValueError, match="exactly"):
        execute("fake", None, tmp_path, tmp_path/"work", run_id="fake", chapters="4-10")
    monkeypatch.setattr("lnab.glossary_run.book_context", lambda *args: SimpleNamespace(volume=2))
    with pytest.raises(ValueError, match="volume 1 only"):
        execute("fake", None, tmp_path, tmp_path/"work", run_id="fake", operation="prepare")


def test_discovery_schema_excludes_descriptions_and_validates_source_and_seed():
    sid = "c001-s0001"
    rows = [{"id": sid, "text": "Mira uses Nimbus Grid.", "styles": []}]
    baseline = {sid: "Mira sử dụng Nimbus Grid."}
    term = {"ref": "new", "source": ["Nimbus Grid"], "category": "software", "sense": "A fake program",
            "ordinary_meaning": "no", "first_seen": sid, "evidence": [sid],
            "observed": [{"segment": sid, "rendering": "Nimbus Grid"}]}
    schema = terminology.discovery_schema([sid], {})
    data = {"terms": [term]}
    validate_schema(data, schema)
    terminology.validate_discovery(data, rows, baseline, [], {})
    bad = copy.deepcopy(data)
    bad["terms"][0]["category"] = "plain_description"
    with pytest.raises(ValueError):
        validate_schema(bad, schema)
    bad = copy.deepcopy(data)
    bad["terms"][0]["source"] = ["Invented App"]
    with pytest.raises(ValueError, match="evidence"):
        terminology.validate_discovery(bad, rows, baseline, [], {})
    bad = copy.deepcopy(data)
    bad["terms"][0]["source"] = ["Mira"]
    with pytest.raises(ValueError, match="Character"):
        terminology.validate_discovery(bad, rows, baseline, [{"label": "Mira", "facts": []}], {})
    bad = copy.deepcopy(data)
    bad["terms"][0]["observed"][0]["rendering"] = "Chưa từng có"
    with pytest.raises(ValueError, match="Observed"):
        terminology.validate_discovery(bad, rows, baseline, [], {})


def test_discovery_allows_explanatory_evidence_but_requires_a_literal_anchor():
    rows = [{"id": "a", "text": "Nimbus Grid starts.", "styles": []},
            {"id": "b", "text": "It connects the imaginary library.", "styles": []}]
    baseline = {"a": "Nimbus Grid khởi động.", "b": "Nó kết nối thư viện giả tưởng."}
    term = {"ref": "new", "source": ["Nimbus Grid"], "category": "software", "sense": "A fake program",
            "ordinary_meaning": "no", "first_seen": "a", "evidence": ["a", "b"],
            "observed": [{"segment": "a", "rendering": "Nimbus Grid"}]}
    terminology.validate_discovery({"terms": [term]}, rows, baseline, [], {})
    term["first_seen"], term["evidence"] = "b", ["b"]
    with pytest.raises(ValueError, match="literal anchor"):
        terminology.validate_discovery({"terms": [term]}, rows, baseline, [], {})


def test_screen_source_artifacts_are_not_silently_normalized():
    rows = [{"id": "a", "text": "The screen read LINK CON- FIRM.", "styles": []}]
    baseline = {"a": "Màn hình hiện LINK CON- FIRM."}
    term = {"ref": "new", "source": ["LINK CONFIRM"], "category": "screen_text", "sense": "A fake screen label",
            "ordinary_meaning": "no", "first_seen": "a", "evidence": ["a"], "observed": []}
    with pytest.raises(ValueError, match="source hyphens and spaces"):
        terminology.validate_discovery({"terms": [term]}, rows, baseline, [], {})
    term["source"] = ["LINK CON- FIRM"]
    terminology.validate_discovery({"terms": [term]}, rows, baseline, [], {})
    assert any(value["surface"] == "LINK CON- FIRM" for value in terminology.helpers(rows))


def test_named_software_in_versioned_identifier_is_a_literal_source_occurrence():
    term = entry(source=["Nimbus Grid"], category="software", vi="Nimbus Grid",
                 keep_english=True, match="literal", forbidden=[])
    assert auto.matched_forms(term, "OPEN NIMBUS GRID2044.EXE?") == ["NIMBUS GRID"]
    assert auto.issues(term, "OPEN NIMBUS GRID2044.EXE?", "OPEN NIMBUS GRID2044.EXE?") == []
    assert auto.matched_forms(term, "Nimbus Gridiron") == []
    assert not auto.matched_forms({**term, "category": "concept"}, "Nimbus Grid2044.EXE")
    rows = [{"id": "a", "text": "OPEN NIMBUS GRID2044.EXE?", "styles": []}]
    discovery = {"ref": "new", "source": ["Nimbus Grid"], "category": "software",
        "sense": "A fake program", "ordinary_meaning": "no", "first_seen": "a",
        "evidence": ["a"], "observed": [{"segment": "a", "rendering": "NIMBUS GRID2044.EXE"}]}
    terminology.validate_discovery({"terms": [discovery]}, rows, {"a": "OPEN NIMBUS GRID2044.EXE?"}, [], {})
    screen = {**term, "source": ["OPEN NIMBUS GRID2044.EXE?"], "category": "screen_text"}
    assert auto.matched_forms(screen, rows[0]["text"]) == [rows[0]["text"]]
    assert not auto.matched_forms(screen, "OPEN NIMBUS GRID2044.EXE")


def test_import_only_revalidated_successes_preserves_negative_receipts(tmp_path):
    from lnab.translation.term_recovery import import_successes
    from lnab.storage import ArtifactConflict, data_hash
    old_phase, new_phase = tmp_path/"old", tmp_path/"new"
    frozen, baseline = synthetic_frozen(old_phase/"frozen")
    policy, models = auto.category_policy(ROOT), {"analysis": "synthetic"}
    root = BenchStore(old_phase)
    root.save("identity.json", {"frozen": data_hash(frozen), "policy": policy, "models": models,
                                "prompts": {"term_discovery": "old synthetic prompt"}})
    root.save("glossary-before.json", [])
    state = BenchStore(old_phase/"t1_discovery")
    row = frozen["rows"][0]
    term = {"ref": "new", "source": ["Nimbus Grid"], "category": "software", "sense": "A fake program",
            "ordinary_meaning": "no", "first_seen": row["id"], "evidence": [row["id"]],
            "observed": [{"segment": row["id"], "rendering": "Nimbus Grid"}]}
    request = {"payload": {"segments": [{"id": row["id"], "en": row["text"], "v32": baseline[row["id"]]}],
                           "registry": {}}}
    for attempt in (0, 1):
        state.save(f"requests/ch001-w001-{attempt}.json", request)
        state.save(f"attempts/ch001-w001-{attempt}.json", {"content": "historical response", "started_at": "ORIGINAL"})
        state.save(f"outcomes/ch001-w001-{attempt}.json",
                   {"passed": attempt == 1, "reason": "old rule failed" if attempt == 0 else ""})
    state.save("calls/ch001-w001.json", {"attempts": 2, "data": {"terms": [term]}})
    state.save("outcomes/ch002-w001-0.json", {"passed": False, "reason": "do not reinterpret"})
    before = {p: (file_hash(p), p.stat().st_mtime_ns) for p in old_phase.rglob("*") if p.is_file()}
    receipt = import_successes(old_phase, new_phase, frozen=frozen, baseline=baseline,
                               policy=policy, models=models, existing=[])
    assert list(receipt["successful_units"]) == ["ch001-w001"]
    imported = BenchStore(new_phase/"t1_discovery")
    assert imported.read("outcomes/ch001-w001-0.json")["passed"] is False
    assert imported.read("outcomes/ch002-w001-0.json") is None
    assert all((file_hash(p), p.stat().st_mtime_ns) == info for p, info in before.items())
    with pytest.raises(ArtifactConflict, match="mismatch"):
        import_successes(old_phase, tmp_path/"other", frozen=frozen, baseline=baseline,
                         policy=policy, models={"analysis": "wrong"}, existing=[])


@pytest.mark.parametrize("case", ["identifier", "ellipsis"])
def test_false_negative_recovery_is_separate_not_a_successful_call(tmp_path, case):
    from lnab.translation.term_recovery import recover_identifier_false_negatives, read_recovery
    from lnab.storage import ArtifactConflict, data_hash
    old_phase, new_phase = tmp_path/"old", tmp_path/"new"
    rows = [{"id": "c001-s0001", "text": "OPEN NIMBUS GRID2044.EXE?", "styles": [], "chapter": 1}]
    frozen, baseline = {"rows": rows, "all_cards": []}, {"c001-s0001": "OPEN NIMBUS GRID2044.EXE?"}
    policy, models = auto.category_policy(ROOT), {"analysis": "synthetic"}
    root = BenchStore(old_phase)
    root.save("glossary-before.json", [])
    term = {"ref": "new", "source": ["Nimbus Grid"], "category": "software", "sense": "A fake program",
        "ordinary_meaning": "no", "first_seen": rows[0]["id"], "evidence": [rows[0]["id"]],
        "observed": [{"segment": rows[0]["id"], "rendering": "NIMBUS GRID2044.EXE"}]}
    screen = {**term, "source": ["OPEN NIMBUS GRID2044.EXE?"], "category": "screen_text", "observed": []}
    if case == "ellipsis":
        rows[0]["text"] = "It said OPEN NIMBUS GRID2044.EXE? Then Prism… points?"
        baseline[rows[0]["id"]] = "OPEN NIMBUS GRID2044.EXE? Rồi điểm lăng kính?"
        term.update(source=["Prism points"], category="concept", sense="A fake score",
                    observed=[{"segment": rows[0]["id"], "rendering": "điểm lăng kính"}])
    root.save("identity.json", {"frozen": data_hash(frozen), "policy": policy, "models": models})
    payload = {"segments": [{"id": rows[0]["id"], "en": rows[0]["text"], "v32": baseline[rows[0]["id"]]}],
               "registry": {}}
    old = BenchStore(old_phase/"t1_discovery")
    for n in range(3):
        old.save(f"requests/ch001-w001-{n}.json", {"payload": payload,
            "schema": terminology.discovery_schema([rows[0]["id"]], {})})
        old.save(f"attempts/ch001-w001-{n}.json", {"content": json.dumps({"terms": [term, screen]}),
            "finish_reason": "stop", "reasoning": ""})
        old.save(f"outcomes/ch001-w001-{n}.json", {"passed": False,
            "reason": "c001-s0001.source/first_seen evidence: ['Nimbus Grid'] lacks a literal anchor"})
    protected = {p: (file_hash(p), p.stat().st_mtime_ns) for p in old_phase.rglob("*") if p.is_file()}
    result = recover_identifier_false_negatives(old_phase, new_phase, frozen=frozen, baseline=baseline,
                                               policy=policy, models=models, existing=[])
    assert result == ["ch001-w001"]
    new = BenchStore(new_phase/"t1_discovery")
    assert new.read("calls/ch001-w001.json") is None
    assert not (new_phase/"t1_discovery/outcomes").exists()
    receipt = read_recovery(new, "ch001-w001", [rows[0]["id"]])
    assert receipt["original_outcome_still_failed"] and receipt["data"]["terms"] == [term, screen]
    from lnab.translation.term_recovery import import_recoveries
    imported = tmp_path/"projection-next"
    assert import_recoveries(old_phase, imported, frozen=frozen, baseline=baseline,
                            policy=policy, models=models, existing=[]) == []
    root_new = BenchStore(new_phase)
    root_new.save("identity.json", root.read("identity.json"))
    root_new.save("glossary-before.json", [])
    assert import_recoveries(new_phase, imported, frozen=frozen, baseline=baseline,
                            policy=policy, models=models, existing=[]) == ["ch001-w001"]
    assert all((file_hash(p), p.stat().st_mtime_ns) == value for p, value in protected.items())
    with pytest.raises(ArtifactConflict, match="mismatch"):
        recover_identifier_false_negatives(old_phase, tmp_path/"bad", frozen=frozen, baseline=baseline,
                                           policy=policy, models={"bad": "model"}, existing=[])
    next(p for p in protected if "outcomes" in str(p)).write_text("edited")
    with pytest.raises(ArtifactConflict, match="Edited"):
        read_recovery(new, "ch001-w001", [rows[0]["id"]])


@pytest.mark.parametrize("category", auto.CATEGORIES)
def test_g1_routes_by_generic_policy_not_a_gold_list(category):
    policy = auto.category_policy(ROOT)
    term = {"id": "term_fake", "source": ["Nimbus Grid"], "category": category,
            "ordinary_meaning": "no"}
    keep = category in auto.KEEP
    value = {"vi": "Nimbus Grid" if keep else "lưới mây", "keep_english": "yes" if keep else "no",
             "match": "literal", "forbidden": [], "reason": "Follow this fake category."}
    data = {"decisions": {"term_fake": value}}
    validate_schema(data, terminology.decision_schema(["term_fake"]))
    constrained = terminology.decision_schema([term], policy)
    validate_schema(data, constrained)
    incorrect = copy.deepcopy(data)
    incorrect["decisions"]["term_fake"]["keep_english"] = "no" if keep else "yes"
    with pytest.raises(ValueError):
        validate_schema(incorrect, constrained)
    incorrect = copy.deepcopy(data)
    incorrect["decisions"]["term_fake"]["reason"] = "thinking\n"+"long "*200
    with pytest.raises(ValueError):
        validate_schema(incorrect, constrained)
    terminology.validate_decisions(data, [term], policy)
    if keep:
        value["vi"] = "Nimbus Grid (lưới mây)"
        with pytest.raises(ValueError):
            validate_schema(data, constrained)
        with pytest.raises(ValueError, match="without a Vietnamese gloss"):
            terminology.validate_decisions(data, [term], policy)
    else:
        term["ordinary_meaning"] = "yes"
        with pytest.raises(ValueError):
            validate_schema(data, terminology.decision_schema([term], policy))
        with pytest.raises(ValueError, match="sense matching"):
            terminology.validate_decisions(data, [term], policy)
        value["match"] = "sense"
        terminology.validate_decisions(data, [term], policy)


def test_g1_only_new_changed_terms_and_attested_majority():
    policy = auto.category_policy(ROOT)
    term = {"id": "term_fake", "source": ["phase"], "category": "concept", "sense": "Fake prism ability",
            "ordinary_meaning": "yes", "observed": [{"segment": "c001-s0001", "rendering": "chuyển pha"}]}
    existing = entry(discovery_hash=terminology.discovery_hash(term, policy))
    assert terminology.pending_decisions({term["id"]: term}, [existing], policy) == []
    changed = {**term, "sense": "A changed fake prism sense"}
    assert terminology.pending_decisions({term["id"]: changed}, [existing], policy) == [changed]
    assert not terminology.pending_decisions({term["id"]: changed}, [entry(status="user")], policy)
    rows = [{"id": f"c001-s{n:04d}", "text": "The prism phases."} for n in range(1, 4)]
    observed = terminology.observations(term, rows, {r["id"]: "Nó chuyển pha." for r in rows})
    assert observed[0]["rendering"] == "chuyển pha" and observed[0]["count"] == 3


@pytest.mark.parametrize("candidate", ["<b>câu</b>", "*câu*", "_câu_", "`câu`",
                                     "<i:synthetic>câu</i:synthetic>", "<!-- câu -->",
                                     "[câu](https://example.invalid)", "# câu"])
def test_repair_cannot_add_markup(candidate):
    with pytest.raises(ValueError, match="markup"):
        formatting.repair_guard("câu", candidate)
    formatting.repair_guard("<i:synthetic>câu</i:synthetic>", "<i:synthetic>từ</i:synthetic>")


def test_glossary_is_required_context_below_preserved_address_policy():
    class Budget:
        budget = SimpleNamespace(input=10)
        def prompt_tokens(self, prompt, payload, schema):
            return 100
    payload = {"segments": [{"units": [{"address": [{"status": "approved", "self_term": "em"}]}]}],
               "glossary": [entry()], "story_memory": {"old": "frozen"},
               "recent_bilingual_sentences": [], "retrieved_edit_examples": []}
    with pytest.raises(ValueError, match="required source"):
        context.fit(Budget(), "", payload, {})
    assert payload["glossary"] and payload["segments"][0]["units"][0]["address"]


def test_term_flags_are_p6_flags_not_human_approval():
    row = {"id": "c001-s0001", "text": "Nimbus Grid runs.", "styles": []}
    ctx = {"cards": [], "personas": [], "units": [], "pov": "unknown"}
    term = entry(source=["Nimbus Grid"], category="software", vi="Nimbus Grid", keep_english=True,
                 match="literal", forbidden=["lưới mây"])
    flagged = checks.evaluate([row], {row["id"]: ctx}, {row["id"]: "Lưới mây hoạt động."}, glossary=[term])
    assert flagged["counts"]["term"] == 2 and flagged["hard"] >= 2
    assert term["status"] == "auto"


def test_new_policy_and_auto_entries_do_not_change_e1_e1b_or_p2_cache(tmp_path, monkeypatch):
    from test_v2 import execute, setup
    settings, root, work, ctx, pool = setup(tmp_path, monkeypatch)
    path = root/"config/style.yaml"
    legacy = auto.attribution_style(root)
    path.write_text(legacy)
    execute(settings, root, work, pool)
    before = {p: (file_hash(p), p.stat().st_mtime_ns) for p in ctx.paths.path("analysis/v2").rglob("*.json")}
    calls = len(pool.client.calls)
    identities = [(j["unit"], j["stage"], j["input_hash"]) for j in ctx.state.jobs()]
    path.write_text(legacy+"glossary_policy:"+
                    (ROOT/"config/style.yaml").read_text().split("glossary_policy:", 1)[1])
    assert auto.attribution_style_hash(root) == hashlib.sha256(legacy.encode()).hexdigest()
    auto.AutoGlossary(work/"series/school-series").publish([entry()])
    assert execute(settings, root, work, pool)["model_calls_this_run"] == 0
    assert len(pool.client.calls) == calls
    assert identities == [(j["unit"], j["stage"], j["input_hash"]) for j in ctx.state.jobs()]
    assert all((file_hash(p), p.stat().st_mtime_ns) == v for p, v in before.items())


def synthetic_frozen(folder):
    rows, chunks, contexts, baseline = [], [], {}, {}
    for number in (1, 2, 3):
        for ordinal in range(1, 6):
            sid = f"c{number:03d}-s{ordinal:04d}"
            en = "Nimbus Grid runs." if ordinal == 1 else "The prism is phasing." if ordinal == 2 else "Mira rests."
            vi = "Nimbus Grid hoạt động." if ordinal == 1 else "Lăng kính chuyển pha." if ordinal == 2 else "Mira nghỉ."
            row = {"id": sid, "chapter": number, "text": en, "styles": []}
            ctx = {"id": sid, "en": en, "plain": en, "cards": [], "units": [], "personas": [], "pov": "unknown"}
            payload = {"segments": [ctx], "style": {"frozen": True}, "precedence_and_policy": "ADDRESS FIRST",
                       "story_memory": {"previous_chapter": "frozen P7"}, "glossary": [],
                       "recent_bilingual_sentences": [{"id": "prior", "en": "Before.", "vi": "Câu cũ."}]}
            rows.append(row)
            contexts[sid], baseline[sid] = ctx, vi
            chunks.append({"name": f"scene-c{number:03d}-s0001-w{ordinal:03d}", "ids": [sid], "payload": payload})
    inputs = {"rows": rows, "targets": list(baseline), "contexts": contexts, "chunks": chunks,
              "glossary": [], "all_cards": [], "calques": [], "policy_files": {},
              "prompts": {"draft": "FAKE DRAFT", "refine": "FAKE REFINE"}}
    store = BenchStore(folder)
    store.save("inputs.json", inputs)
    store.save("reference.json", {"segments": baseline, "metrics": fixed_eval.score(inputs, baseline)})
    protected = folder.parent/"protected.txt"
    protected.write_text("immutable fake original")
    store.save("preservation.json", {str(protected): {"sha256": file_hash(protected), "mtime_ns": protected.stat().st_mtime_ns}})
    return inputs, baseline


def test_isolated_end_to_end_uses_only_glossary_delta_and_zero_p7(tmp_path, monkeypatch):
    from lnab.providers.router import ModelRouter
    settings, _ = load_config(ROOT/"config/default.yaml")
    root, work = tmp_path/"root", tmp_path/"work"
    shutil.copytree(ROOT/"config", root/"config")
    path = root/"config/models.yaml"
    registry = yaml.safe_load(path.read_text())
    for role in registry["roles"].values():
        role["model"] = "qwen-local-openai"
    path.write_text(yaml.safe_dump(registry))
    monkeypatch.setattr(ModelRouter, "provenance", lambda self, m: {"id": m.id, "synthetic": True})
    phase = work/"v3.3"
    frozen, baseline = synthetic_frozen(phase/"frozen")
    requests = []
    class Client:
        def prompt_tokens(self, *args):
            return 100
        def request(self, prompt, text, *, schema, **kwargs):
            payload = json.loads(text)
            requests.append((prompt, payload))
            fields = schema["properties"]
            if "terms" in fields:
                rows = payload["segments"]
                registry = payload["registry"]
                terms = []
                for form, category, ordinary, rendered in (
                        ("Nimbus Grid", "software", "no", "Nimbus Grid"),
                        ("phase", "concept", "yes", "chuyển pha")):
                    sid = next(r["id"] for r in rows if auto.matched_forms({"source": [form]}, r["en"]))
                    ref = next((tid for tid, e in registry.items() if form in e["source"]), "new")
                    terms.append({"ref": ref, "source": [form], "category": category,
                        "sense": "A fake series program" if category == "software" else "A fake prism ability",
                        "ordinary_meaning": ordinary, "first_seen": sid, "evidence": [sid],
                        "observed": [{"segment": sid, "rendering": rendered}]})
                value = {"terms": terms}
            elif "decisions" in fields:
                value = {"decisions": {t["id"]: {"vi": "Nimbus Grid" if t["category"] == "software" else "chuyển pha",
                    "keep_english": "yes" if t["category"] == "software" else "no",
                    "match": "literal" if t["category"] == "software" else "sense", "forbidden": [],
                    "reason": "Matches the observed majority and fake category."} for t in payload["terms"]}}
            else:
                original = next(c["payload"] for c in frozen["chunks"]
                                if c["ids"] == [s["id"] for s in payload["segments"]])
                assert {k: v for k, v in payload.items() if k not in {"glossary", "draft"}} == {
                    k: v for k, v in original.items() if k != "glossary"}
                value = {s["id"]: baseline[s["id"]] for s in payload["segments"]}
            return {"content": json.dumps(value), "finish_reason": "stop", "reasoning": "",
                    "seconds": .1, "usage": {"completion_tokens": 10}}
    class Pool:
        def ensure_openai(self, model):
            return Client()
        def configure_registry(self, registry):
            pass
        def close(self):
            pass
    pool = Pool()
    result = glossary_run.run(settings, root, work, phase, book="fake-v01", series_id="fake-series",
                             run_id="synthetic-v33", pool=pool)
    assert result["segments"] == 15 and result["p7_calls"] == result["approvals"] == 0
    assert result["preservation"]["passed"] and not result["promotion"]
    assert result["glossary_counts"] == {"software": 1, "concept": 1}
    assert result["changed_segments"] == 0 and result["blind"]["passages"] == 15
    calls = len(requests)
    again = glossary_run.run(settings, root, work, phase, book="fake-v01", series_id="fake-series",
                            run_id="synthetic-v33", pool=pool)
    assert again["segments"] == 15 and len(requests) == calls
    assert not any("summary_en" in p for _, p in requests)


def test_markup_repair_is_one_attempt_and_failed_receipt_remains(tmp_path, monkeypatch):
    from test_fixed_eval import inputs
    from lnab.providers.router import ModelRouter
    settings, root = load_config(ROOT/"config/default.yaml")
    data = inputs()
    sid = data["rows"][0]["id"]
    data["rows"][0]["text"] = data["contexts"][sid]["plain"] = "Nimbus Grid runs."
    data["glossary"] = [entry(source=["Nimbus Grid"], vi="Nimbus Grid", category="software",
                              keep_english=True, match="literal", forbidden=[])]
    monkeypatch.setattr(ModelRouter, "provenance", lambda self, m: {"id": m.id, "synthetic": True})
    requests = []
    class Client:
        def prompt_tokens(self, *args):
            return 100
        def request(self, prompt, text, **kwargs):
            requests.append(json.loads(text))
            output = "<b>Nimbus Grid</b> hoạt động." if "targeted_violations" in requests[-1] else "Một câu."
            return {"content": json.dumps({sid: output}), "finish_reason": "stop", "reasoning": "",
                    "seconds": .1, "usage": {}}
    pool = SimpleNamespace(ensure_model=lambda model: Client())
    result = fixed_eval.run(settings, root, tmp_path, tmp_path/"unused", tmp_path/"trial",
        load_registry(root/"config/models.yaml"), "qwen-local", pool,
        frozen_inputs=data, adaptive_glossary=True)
    assert len(requests) == 3 and result["repairs"] == 1 and result["repairs_accepted"] == 0
    assert result["outputs"]["final"][sid] == "Một câu."
    outcomes = list((tmp_path/"trial/p6_checks/outcomes").glob("*.json"))
    assert len(outcomes) == 1 and not json.loads(outcomes[0].read_text())["passed"]
