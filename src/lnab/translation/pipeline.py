"""Shared V2 application backend. P1 -> whole-volume E1 -> chapter-scoped P2 only."""
from pathlib import Path
import json
from time import perf_counter

from lnab.catalog import connect
from lnab.cache import CacheIdentity, StaleWork
from lnab.glossary.store import KnowledgeStore
from lnab.glossary.automatic import attribution_style, attribution_style_hash
from lnab.storage import data_hash, file_hash, validate_id
from lnab.services.profiles import LLMProfile
from lnab.translation import analysis, attribution, consolidation, enrichment, scenes
from lnab.translation import overrides
from lnab.translation.contracts import Address, Character, Relation
from lnab.translation.pass_state import PassState, identity


def accepted_model(ctx, selection, work):
    """Verify the measured default, or use the explicitly selected registry profile."""
    import json
    from lnab.config import resolve
    if hasattr(ctx, "models"):
        selected = ctx.models.registry.entry(ctx.models.registry.roles["analysis"].model)
        if selected.id != "qwen-local":
            ctx.v2_model = ctx.models.fingerprint("analysis")
            return selected.runtime_profile()
    raw = selection["selection"]
    profile = LLMProfile.model_validate(raw["profile"])
    if profile.context != 32768 or profile.thinking or raw["analysis_thinking"]:
        raise ValueError("V2 requires accepted 32k text-only, thinking OFF")
    if ctx.settings.llm.model_id != "qwen3.5-9b" or ctx.settings.llm.quant != "Q4_K_M":
        raise ValueError("V2 model is fixed to Qwen3.5-9B Q4_K_M")
    manifest = work / "v5/context" / raw["run_id"] / "identity.json"
    measured = json.loads(manifest.read_text())
    model = file_hash(resolve(ctx.root, ctx.settings.llm.model))
    runtime = file_hash(resolve(ctx.root, ctx.settings.llm.executable))
    if model != measured["model_sha256"] or runtime != measured["binary_sha256"]:
        raise ValueError("Model/runtime differs from accepted V5 measurement; no automatic comparison")
    ctx.v2_model = {"id": ctx.settings.llm.model_id, "quant": ctx.settings.llm.quant,
                    "model_sha256": model, "runtime_sha256": runtime,
                    "revision": ctx.settings.llm.revision, "profile_key": profile.key}
    return profile


def changed_range(ctx, stage, unit, hashes, requested):
    import json
    with connect(ctx.state.path) as db:
        row = db.execute("SELECT payload FROM identities WHERE unit=? AND stage=?", (unit, stage)).fetchone()
    if row:
        old = json.loads(row["payload"]).get("inputs", {}).get("chapters", {})
        changed = [int(n) for n in set(old) | set(hashes) if old.get(n) != hashes.get(n)]
        if changed:
            return [n for n in requested if n >= min(changed)] or changed
    return requested


def _check_source_views(ctx, numbers):
    for number in numbers:
        for name in (f"segments/ch{number:03d}.json", f"text/ch{number:03d}.en.md"):
            ctx.state.verify_file(name)


def source_and_scenes(ctx, numbers, *, explicit, verify_all=True):
    inputs = scenes.source_inputs(ctx)
    hashes = scenes.source_fingerprint(inputs)
    _check_source_views(ctx, [c["chapter"] for c in inputs] if verify_all else numbers)
    source_id = identity(ctx, scenes.SOURCE_VERSION, prompts={},
                         inputs={"source": ctx.source_hash, "chapters": hashes},
                         options={"text": ctx.settings.text.model_dump()})
    source_state = PassState(ctx, "v2_source", "v2-source", source_id, explicit=explicit,
                             affected=changed_range(ctx, "v2_source", "v2-source", hashes, numbers))
    source = source_state.result() if source_state.cached else source_state.finish(
        scenes.rich_index(ctx, inputs), counts={"chapters": len(inputs)})
    scene_id = identity(ctx, scenes.STAGE_VERSION, prompts={},
                        inputs={"chapters": hashes, "source_index": data_hash(source)})
    scene_state = PassState(ctx, "p1_scenes", "v2-scenes", scene_id, explicit=explicit,
                            affected=changed_range(ctx, "p1_scenes", "v2-scenes", hashes, numbers))
    if scene_state.cached:
        manifest = scene_state.result()
    else:
        all_scenes = scenes.split_scenes(source["segments"])
        selected = [n for n in (1, 2, 3) if str(n) in hashes]
        manifest = {"scenes": all_scenes, "selected_chapters": selected, "processing_windows_are_scenes": False}
        for number in selected:
            scene_state.save(f"chapters/ch{number:03d}.json",
                             {"scenes": [s for s in all_scenes if s["chapter"] == number]})
        scene_state.finish(manifest, counts={"scenes": len(all_scenes)})
    membership = {sid: scene["id"] for scene in manifest["scenes"] for sid in scene["segments"]}
    source = {**source, "segments": [{**row, "scene_id": membership[row["id"]]} for row in source["segments"]]}
    return source, manifest["scenes"], hashes


def run(ctx, numbers, selection, work, *, action="run", explicit=False, generate_check=True, full_volume=False):
    available = {int(p.stem[2:]) for p in ctx.paths.path("segments").glob("ch*.json")}
    if not numbers or any(n not in (available if full_volume else {1, 2, 3}) for n in numbers):
        raise ValueError("V2 P1/P2 scope is limited to chapters 1-3")
    if not ctx.series_id or not ctx.volume:
        raise ValueError("V2 requires imported series ID and volume")
    validate_id(ctx.series_id)
    if action not in {"run", "scenes", "enrich", "analyze"}:
        raise ValueError("V2 action must be run, scenes, enrich or analyze")
    from lnab.migration import require_ready
    require_ready(ctx)
    source, all_scenes, hashes = source_and_scenes(ctx, numbers, explicit=explicit,
                                                 verify_all=action != "analyze")
    result = {"book_id": ctx.paths.root.name, "source_segments": len(source["segments"]),
              "scenes": {str(n): sum(s["chapter"] == n for s in all_scenes) for n in numbers},
              "auxiliary_scenes": len(all_scenes), "warnings": source["warnings"]}
    if action == "scenes":
        return result
    profile = accepted_model(ctx, selection, work)
    # Compatibility bridge: unchanged cached E1/E1b retain their exact V2.2
    # identity. They are only reused after normal source/prompt/profile validation.
    # P2 and all newly executed calls include complete provider provenance.
    legacy_model = ctx.v2_model
    routed_model = ctx.models.fingerprint("analysis") if hasattr(ctx, "models") else legacy_model
    bridge = False
    if action == "analyze" and hasattr(ctx, "models"):
        spec = ctx.models.registry.entry(ctx.models.registry.roles["analysis"].model)
        policy = ctx.models.registry.roles["analysis"].fallback
        with connect(ctx.state.path) as db:
            old = db.execute("SELECT payload FROM identities WHERE stage='e1_extract' AND unit='v2-e1'").fetchone()
        bridge = bool(old and json.loads(old["payload"])["model"] == legacy_model and
            spec.id == "qwen-local" and spec.provider == "llamacpp" and spec.model == ctx.settings.llm.model and
            spec.version == ctx.settings.llm.revision and spec.runtime_profile() == profile and
            spec.structured_output == "json_schema" and spec.max_output == selection.get(
                "selection", {}).get("budgets", {}).get("E1", {}).get("output") and
            spec.sampling.model_dump() == {"temperature": 0, "retry_temperature": .15, "seed": 42} and
            not spec.overlay and policy.mode == "off" and not ctx.models.window_overrides)
    ctx.v2_model = legacy_model if bridge else routed_model
    series = work / "series" / ctx.series_id
    store = KnowledgeStore(series)
    old_merge = ctx.state.job("v2-merge", "e1_merge")
    if old_merge and old_merge.get("result_json"):
        outputs = json.loads(old_merge["result_json"])["outputs"]
        old_path = next((p for p in outputs if p.endswith("/result.json")), None)
        if old_path:
            ctx.state.verify_file(old_path)
            old_result = json.loads(ctx.paths.path(old_path).read_text())
            store.remember_engine(old_result["candidates"], Path(old_path).parent.name)
    root = Path(ctx.root)
    style = attribution_style(root)
    rubric = (root / "config/prompts/address_rubric.md").read_text()
    extract_prompt = (root / "config/prompts/enrich.md").read_text() + "\n" + style + "\n" + rubric
    prompts = {name: file_hash(root / path) for name, path in {
        "extract": "config/prompts/enrich.md", "rubric": "config/prompts/address_rubric.md",
         "style": "config/style.yaml"}.items()}
    prompts["style"] = attribution_style_hash(root)
    first_sid = source["segments"][0]["id"]
    initial = store.visible({r["id"]: r for r in source["segments"]}, first_sid,
                            book=ctx.paths.root.name, volume=ctx.volume)
    raw_cards = {c["id"]: c for c in store.load()["characters"]}
    initial_registry = [{"id": c["id"], "name": c["label"],
                         "aliases": [n["value"] for n in c["names"] if n["value"] != c["label"]],
                         "facts": []} for c in initial["characters"] if
                        raw_cards[c["id"]]["origin"] == "manual" or
                        raw_cards[c["id"]]["status"] == "approved" or any(
                            f["valid_from"]["volume"] < ctx.volume for f in raw_cards[c["id"]]["facts"])]
    extract_id = identity(ctx, enrichment.STAGE_VERSION, prompts=prompts, profile=profile,
                          inputs={"chapters": hashes, "source": data_hash(source)},
                          options={"max_window_segments": enrichment.window_limit(ctx),
                                    "overlap": enrichment.OVERLAP, "bootstrap": enrichment.BOOTSTRAP,
                                     "initial_registry": initial_registry})
    if action == "analyze":
        with connect(ctx.state.path) as db:
            old = db.execute("SELECT payload FROM identities WHERE stage='e1_extract' AND unit='v2-e1'").fetchone()
        if not old:
            raise ValueError("P2-only analysis requires completed E1")
        frozen = CacheIdentity(**json.loads(old["payload"]))
        if (frozen.stage_version != extract_id.stage_version or frozen.model != extract_id.model or
                frozen.inputs != extract_id.inputs or frozen.settings["profile"] != extract_id.settings["profile"] or
                any(frozen.prompts[k] != prompts[k] for k in ("extract", "rubric"))):
            raise StaleWork("Cached E1 source/model/extraction prompt changed; refusing P2-only reuse")
        # P2-only mode deliberately keeps the immutable upstream style/bootstrap
        # used at extraction. New manual knowledge/style applies to P2, not E1.
        extract_id = frozen
    extract_state = PassState(ctx, "e1_extract", "v2-e1", extract_id, explicit=explicit,
                              affected=changed_range(ctx, "e1_extract", "v2-e1", hashes, numbers))
    if action == "analyze" and not extract_state.cached:
        raise ValueError("E1 must be completed before P2; run enrich first")
    extracted = enrichment.run(extract_state, source, profile, extract_prompt,
                                series=ctx.series_id, book=ctx.paths.root.name, volume=ctx.volume,
                                initial_registry=initial_registry)
    merge_id = identity(ctx, enrichment.MERGE_VERSION, prompts={}, inputs={"extraction": extract_state.key})
    merge_state = PassState(ctx, "e1_merge", "v2-merge", merge_id, explicit=explicit, affected=numbers)
    if merge_state.cached:
        merged = merge_state.result()
    else:
        start = perf_counter()
        candidates = enrichment.complete_scene_pov(enrichment.merge(extracted["windows"]), source)
        for kind, model in (("characters", Character), ("address", Address), ("relations", Relation)):
            candidates[kind] = [model.model_validate(item).model_dump() for item in candidates[kind]]
        merged = merge_state.finish({"candidates": candidates, "merge_seconds": perf_counter() - start})
    published = store.load() if action == "analyze" else store.publish(
        merged["candidates"], run_key=merge_state.key, refresh=explicit)
    consolidation_prompt = (root / "config/prompts/consolidate.md").read_text()
    consolidated_id = identity(ctx, consolidation.STAGE_VERSION, prompts={
        "consolidate": file_hash(root / "config/prompts/consolidate.md")}, profile=profile,
        inputs={"merge": merge_state.key})
    consolidated_state = PassState(ctx, "e1_consolidate", "v2-consolidate", consolidated_id,
                                   explicit=explicit, affected=numbers)
    consolidated = consolidation.run(consolidated_state, merged["candidates"], source, profile,
                                     consolidation_prompt, book=ctx.paths.root.name, volume=ctx.volume)
    result["e1b"] = {k: v for k, v in consolidated.items() if k != "proposals"}
    pov_map = {p["scene_id"]: p for p in merged["candidates"].get("scene_pov", [])}
    # Store the resolved E1 view separately from immutable P1 boundaries.
    resolved_scenes = []
    for scene in all_scenes:
        pov = pov_map.get(scene["id"], scene.get("pov", {"character_id": "unknown", "narration": "unknown"}))
        resolved_scenes.append({**scene, "pov": pov})
    all_scenes = resolved_scenes
    source = {**source, "segments": [{**row, "scene_pov": pov_map.get(
        row["scene_id"], {"character_id": "unknown", "narration": "unknown"})} for row in source["segments"]]}
    index = {row["id"]: row for row in source["segments"]}
    review = store.review(index, book=ctx.paths.root.name, volume=ctx.volume,
                          identity_proposals=consolidated["proposals"])
    result["e1"] = {key: value for key, value in extracted.items() if key not in {"windows", "candidates"}}
    result["e1"].update({"merge_seconds": merged["merge_seconds"], "cached": bool(extract_state.cached),
                          **review})
    result["approved_summary"] = store.approved_summary(ctx.volume)
    if action == "enrich":
        return result
    ctx.v2_model = routed_model
    p2_prompt = (root / "config/prompts/scene_analysis.md").read_text() + "\n" + style + "\n" + rubric
    manual_overrides = overrides.load(series / "p2-overrides.yaml", book=ctx.paths.root.name,
                                     volume=ctx.volume, index=index)
    results = {}
    for number in numbers:
        _check_source_views(ctx, [number])
        chapter_store = store.snapshot()
        selected_scenes = [scene for scene in all_scenes if scene["chapter"] == number]
        # Per-target context identity is independent of measured adaptive window
        # sizes and includes every visibility cutoff actually used by the pass.
        windows = [{"scene_ids": scene["segments"], "targets": [sid]}
                   for scene in selected_scenes for sid in scene["segments"]]
        contexts = [analysis.attribution_inputs(analysis.context_for(
            chapter_store, index, w["scene_ids"], w["targets"],
            book=ctx.paths.root.name, volume=ctx.volume)) for w in windows]
        p2_id = identity(ctx, analysis.STAGE_VERSION, prompts={**prompts, "analysis": file_hash(
            root / "config/prompts/scene_analysis.md")}, profile=profile,
            inputs={"chapter": hashes[str(number)], "scenes": selected_scenes},
                        context={"knowledge": data_hash(contexts), "manual_overrides": [
                            r for r in manual_overrides if r["id"].startswith(f"c{number:03d}-")]}, options={
                            "calibration_segments": analysis.WINDOW_SEGMENTS,
                            "window_policy": "local-scene-40-20-mentions-v4", "output_budget_fraction": .75})
        p2 = PassState(ctx, "p2_analysis", f"ch{number:03d}", p2_id, explicit=explicit, affected=[number])
        analyzed = analysis.run(p2, selected_scenes, source, chapter_store, profile, p2_prompt,
                                book=ctx.paths.root.name, volume=ctx.volume, manual_overrides=manual_overrides)
        latest = store.snapshot()
        latest_contexts = [analysis.attribution_inputs(analysis.context_for(
            latest, index, w["scene_ids"], w["targets"],
            book=ctx.paths.root.name, volume=ctx.volume)) for w in windows]
        if data_hash(latest_contexts) != data_hash(contexts):
            reason = (f"Knowledge edited during P2; affected chapters {number}-{number}; "
                      "saved outputs retained, explicit regeneration required")
            ctx.state.set_status(f"ch{number:03d}", "p2_analysis", "STALE", reason)
            raise StaleWork(reason)
        results[number] = analyzed
    audit, count = analysis.audit(results, source, {c["id"]: c["label"] for c in published["characters"]})
    audit_key = data_hash({n: data_hash(data) for n, data in results.items()})
    audit_writer = ctx.writer("p2_audit", "v2-audit")
    relative = f"analysis/v2/audits/{audit_key}/segments.md"
    audit_writer.write(relative, audit)
    result["p2"] = {str(n): {key: value for key, value in data.items()
                           if key not in {"segments", "windows", "unoverridden_segments"}}
                     for n, data in results.items()}
    result["p2_audit"] = str(ctx.paths.path(relative))
    result["p2_audit_samples"] = count
    result["attribution_check"] = attribution.generate(
        work / "v2/attribution-check.md", results, source,
        {c["id"]: c["label"] for c in published["characters"]}, audit_key,
        characters=published["characters"], stratified=True) if generate_check else {"generated": False}
    span_review = analysis.span_audit(results, source)
    span_relative = f"analysis/v2/audits/{audit_key}/italic-spans.md"
    audit_writer.write(span_relative, span_review)
    result["span_review"] = str(ctx.paths.path(span_relative))
    quote_relative = f"analysis/v2/audits/{audit_key}/quoted-spans.md"
    audit_writer.write(quote_relative, analysis.quote_audit(
        results, source, {c["id"]: c["label"] for c in published["characters"]}))
    result["quote_review"] = str(ctx.paths.path(quote_relative))
    result["knowledge_hash_mismatch_review"] = len(store.hash_mismatches(index, book=ctx.paths.root.name))
    return result
