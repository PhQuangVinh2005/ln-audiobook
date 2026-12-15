"""Isolated V3.3: frozen V3.2 inputs -> T1/G1 -> P3/P4/P5/P6. No P7/promotion."""
from collections import Counter
import copy
import json
import re
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from lnab import tracing
from lnab.cache import CancelledWork
from lnab.context_benchmark import BenchStore
from lnab.glossary.automatic import AutoGlossary, category_policy, matched_forms, prompt_entries, select, contains
from lnab.providers.router import ModelRouter
from lnab.services.hardware import preflight
from lnab.storage import ArtifactConflict, atomic_write, data_hash, file_hash, json_text
from lnab.translation import fixed_eval, formatting, terminology, rich, term_recovery
from lnab.translation.inference import OutputOverflow, call

VERSION = 1


def verify_preserved(frozen):
    base = fixed_eval.preservation(frozen)
    extra_path = frozen/"extra-preservation.json"
    extra = json.loads(extra_path.read_text()) if extra_path.exists() else {}
    changed = [name for name, row in extra.items() if not Path(name).is_file() or
               file_hash(Path(name)) != row["sha256"] or Path(name).stat().st_mtime_ns != row["mtime_ns"]]
    return {"passed": base["passed"] and not changed,
            "files": base["files"]+len(extra), "changed": [*base["changed"], *changed]}


def prepare(ctx, work, phase):
    if ctx.volume != 1:
        raise ValueError("V3.3 authorizes volume 1 chapters 1–3 only")
    from lnab.translation import literary
    frozen = phase/"frozen"
    if not (frozen/"inputs.json").is_file():
        source = literary.saved(ctx, "v2_source", "v2-source")["segments"]
        targets = [r["id"] for r in source if r["chapter"] in {1, 2, 3}]
        fixed_eval.freeze(ctx, work, frozen, targets, adaptive_glossary=True)
    inputs = BenchStore(frozen).read("inputs.json")
    if set(r["chapter"] for r in inputs["rows"]) != {1, 2, 3}:
        raise ValueError("Frozen glossary run must contain chapters 1–3 only")
    if not verify_preserved(frozen)["passed"]:
        raise ArtifactConflict("Frozen V3.2 inputs changed; no inference allowed")
    return {"segments": len(inputs["targets"]), "chunks": len(inputs["chunks"]),
            "frozen_hash": data_hash(inputs)}


def _discover(ctx, phase, inputs, baseline, policy, existing, prompt):
    state = fixed_eval.EvalState(ctx, phase, "t1_discovery", data_hash(
        [terminology.T1_VERSION, inputs, policy, existing, prompt]))
    old = state.read("result.json")
    if old:
        return old
    terms = {}
    positions = {r["id"]: i for i, r in enumerate(inputs["rows"])}
    registry = {e["id"]: {k: e[k] for k in ("id", "source", "category", "sense")} for e in existing}
    def discover(rows, name):
        nonlocal terms
        payload = {"category_policy": policy, "registry": {**registry, **{
            tid: {k: e[k] for k in ("id", "source", "category", "sense")} for tid, e in terms.items()}},
            "excluded_character_alias_persona_names": sorted(" ".join(n) for n in terminology.excluded_names(
                inputs["all_cards"])), "candidate_helpers": terminology.helpers(rows),
            "segments": [{"id": r["id"], "en": r["text"],
                          "italic_spans": [s["text"] for s in rich.spans(r)],
                          "v32": formatting.plain(baseline[r["id"]])} for r in rows]}
        schema = terminology.discovery_schema([r["id"] for r in rows], payload["registry"])
        try:
            recovered = term_recovery.read_recovery(state, name, [r["id"] for r in rows])
            if recovered:
                response = {"data": recovered["data"]}
                terminology.validate_discovery(response["data"], rows, baseline, inputs["all_cards"], payload["registry"])
                tracing.emit("discovery_recovered", stage="t1_discovery", unit=name, chapter=rows[0]["chapter"],
                             reason_code=recovered["reason"], cached=True, count=len(response["data"]["terms"]))
            else:
                response = call(state, name, prompt, payload, schema, profile=ctx.profile,
                    validator=lambda value: terminology.validate_discovery(
                        value, rows, baseline, inputs["all_cards"], payload["registry"]),
                    resume_validation_batch=False)
        except OutputOverflow:
            if len(rows) == 1:
                raise
            state.save(f"splits/{name}.json", {"targets": [r["id"] for r in rows], "reason": "budget"})
            middle = len(rows)//2
            discover(rows[:middle], name+"a")
            discover(rows[middle:], name+"b")
            return
        terms = terminology.merge_discovery(terms, response["data"], series=ctx.series_id, positions=positions)
        print(f"T1 {name}: {len(response['data']['terms'])} terms", flush=True)
        tracing.write_progress(ctx.work, ctx.run_id, phase/"progress.md", book=ctx.book)
    for number in (1, 2, 3):
        rows = [r for r in inputs["rows"] if r["chapter"] == number]
        for offset in range(0, len(rows), 40):
            discover(rows[offset:offset+40], f"ch{number:03d}-w{offset//40+1:03d}")
    result = {"terms": terms, "version": terminology.T1_VERSION}
    state.save("result.json", result)
    return result


def _decide(ctx, phase, inputs, baseline, policy, existing, discovered, prompt):
    terms = terminology.pending_decisions(discovered["terms"], existing, policy)
    state = fixed_eval.EvalState(ctx, phase, "g1_decision",
                                data_hash([terminology.G1_VERSION, terms, policy, existing, prompt]))
    if (old := state.read("result.json")) is not None:
        return old
    proposed = []
    def decide(selected, name):
        index = {r["id"]: r for r in inputs["rows"]}
        payload = {"category_policy": policy, "existing_glossary": [
            {k: e[k] for k in ("id", "source", "category", "sense", "vi", "match", "status")}
            for e in existing], "terms": []}
        for term in selected:
            samples = terminology.observations(term, inputs["rows"], baseline)
            payload["terms"].append({**term, "observed_v32_renderings": [
                {**s, "segments": s["segments"][:24]} for s in samples],
                "contexts": [{"id": sid, "en": index[sid]["text"],
                              "v32": formatting.plain(baseline[sid])} for sid in term["evidence"][:4]]})
        try:
            response = call(state, name, prompt, payload, terminology.decision_schema(selected, policy),
                profile=ctx.profile, validator=lambda data: terminology.validate_decisions(data, selected, policy),
                resume_validation_batch=False)
        except OutputOverflow:
            if len(selected) == 1:
                raise
            middle = len(selected)//2
            decide(selected[:middle], name+"a")
            decide(selected[middle:], name+"b")
            return
        proposed.extend(terminology.entries_from_decisions(
            response["data"], selected, inputs["rows"], baseline, policy))
        print(f"G1 {name}: {len(selected)} decisions", flush=True)
        tracing.write_progress(ctx.work, ctx.run_id, phase/"progress.md", book=ctx.book)
    for offset in range(0, len(terms), 6):
        decide(terms[offset:offset+6], f"terms-w{offset//6+1:03d}")
    result = {"entries": proposed, "new_or_changed": len(terms), "version": terminology.G1_VERSION}
    state.save("result.json", result)
    return result


def with_glossary(frozen, entries):
    """No refreezing/reassembly: the only changed model-input field is glossary."""
    inputs = copy.deepcopy(frozen)
    inputs["glossary"] = copy.deepcopy(entries)
    for chunk in inputs["chunks"]:
        text = " ".join(s["plain"] for s in chunk["payload"]["segments"])
        chunk["payload"]["glossary"] = prompt_entries(entries, text)
    return inputs


def consistency(entries, rows, before, after):
    result = []
    for entry in entries:
        ids = [r["id"] for r in rows if matched_forms(entry, r["text"])]
        candidates = list(dict.fromkeys([entry["vi"], *entry.get("forbidden", []),
            *[v["rendering"] for v in entry.get("seed_counts", [])]]))
        values = {}
        for label, output in (("v32", before), ("v33", after)):
            counts = {variant: sum(contains(formatting.plain(output[sid]), variant) for sid in ids)
                      for variant in candidates}
            values[label] = {"known_renderings": {v: count for v, count in counts.items() if count},
                "distinct_known_renderings": sum(count > 0 for count in counts.values()),
                "unresolved_segments": [sid for sid in ids if not any(
                    contains(formatting.plain(output[sid]), variant) for variant in candidates)],
                "forbidden_occurrences": {variant: sum(len(re.findall(
                    r"(?<!\w)"+re.escape(variant)+r"(?!\w)",
                    formatting.plain(output[sid]), re.I)) for sid in ids)
                    for variant in entry.get("forbidden", [])}}
        result.append({"id": entry["id"], "source": entry["source"], "vi": entry["vi"],
                       "category": entry["category"], "match": entry["match"], "segments": ids, **values})
    return result


def report(ctx, phase, frozen, entries, result):
    baseline = BenchStore(phase/"frozen").read("reference.json")["segments"]
    frozen_reference = fixed_eval.score(frozen, baseline)
    current = result["scores"]["final"]
    comparisons = {"baseline": frozen_reference, "new": current,
        "no_regression": {key: current["counts"][key] <= value for key, value in frozen_reference["counts"].items()
                          if key != "L4_tang_toc"},
        "coverage_delta": {key: current["coverage"][key]-value for key, value in frozen_reference["coverage"].items()}}
    preservation = verify_preserved(phase/"frozen")
    if not preservation["passed"]:
        raise ArtifactConflict("V3.2 preservation failed; outputs retained, no promotion")
    changed = [r for r in frozen["rows"] if baseline[r["id"]] != result["outputs"]["final"][r["id"]]]
    lines = ["# V3.2 vs V3.3 — changed segments only", "",
             "Unapproved candidates. Only glossary changed; previous knowledge/P7/history stayed frozen.", ""]
    for row in changed:
        sid = row["id"]
        lines += [f"## {sid}", "", "Matched glossary:", json_text(select(entries, row["text"])),
                  "### English", formatting.markdown(formatting.tagged(row)),
                  "### V3.2", formatting.markdown(baseline[sid]),
                  "### V3.3", formatting.markdown(result["outputs"]["final"][sid]), ""]
    from lnab.translation.comparison import _write
    _write(phase/"review/changed-side-by-side.md", "\n".join(lines))
    blind = fixed_eval.blind_review(phase/"frozen", {"outputs": {"final": baseline}},
                                   result, phase/"review/blind")
    timing = tracing.write_progress(ctx.work, ctx.run_id, phase/"progress.md", book=ctx.book)
    reused = BenchStore(phase).read("imports/t1-successes.json")
    prior_timing = [tracing.timings(ctx.work, run_id=run_id, book=ctx.book)
                   for run_id in reused.get("source_run_ids", [reused.get("source_run_id")]) if run_id] if reused else []
    repair_store = BenchStore(phase/"translation/p6_checks")
    term_repairs = []
    for name in repair_store.ledger["files"]:
        if name.startswith("requests/"):
            request = repair_store.read(name)
            term_flags = [f for f in request["payload"].get("targeted_violations", []) if f["kind"] == "term"]
            if term_flags:
                term_repairs.append({"request": name, "flags": term_flags})
    comparisons["structural_no_regression"] = {
        key: current["coverage"][key] >= frozen_reference["coverage"][key]
        for key in ("quotes_anchor_mapped", "italic_spans_mapped")}
    value = {"run_id": ctx.run_id, "status": "done", "segments": len(frozen["rows"]),
        "glossary_counts": dict(Counter(e["category"] for e in entries)), "entries": entries,
        "consistency": consistency(entries, frozen["rows"], baseline, result["outputs"]["final"]),
        "metrics": comparisons, "passes": result["passes"], "timings": timing,
        "p6": {"repairs": result["repairs"], "accepted": result["repairs_accepted"],
               "term_flags_before": result["scores"]["refined"]["checker"]["counts"].get("term", 0),
               "term_flags_final": current["checker"]["counts"].get("term", 0),
               "term_repair_requests": term_repairs,
               "markup_rejections": sum("markup" in r.get("error", "").lower() for r in result.get("repair_records", []))},
        "changed_segments": len(changed), "blind": blind, "preservation": preservation,
        "p7_calls": 0, "promotion": False, "approvals": 0,
        "reused_discovery": reused, "prior_attempt_timings": prior_timing,
        "limitations": ["Known rendering counts use T1/G1 attested variants; unresolved segments are explicit, not presumed consistent.",
            "Sense matches are supplied with sense notes; ordinary meanings are not required to use the series rendering.",
            "Lexical no-regression metrics do not certify meaning/prose or blind-review acceptance."]}
    atomic_write(phase/"report.json", json_text(value))
    table = ["| Term | Rendering | Category | Match | V3.2 seed majority | Reason |",
             "| --- | --- | --- | --- | --- | --- |"]
    table += ["| "+" | ".join(str(v).replace("|", "/").replace("\n", " ") for v in (
        "/".join(e["source"]), e["vi"], e["category"], e["match"], e.get("seed_majority"), e.get("reason", "user override")))+" |"
        for e in entries]
    atomic_write(phase/"report.md", "\n".join(["# V3.3 glossary-only experiment", "",
        "Status: done; stopped after chapters 1–3. No P7 or promotion.", "",
        f"Segments: {len(frozen['rows'])}; changed: {len(changed)}; blind passages: 15 (unrated).",
        "## Automatic glossary", "", *table, "", "## No-regression / structural metrics", "",
        json_text(comparisons), "## Term consistency (known variants; unresolved cases explicit)", "",
        json_text(value["consistency"]), "## P6 term checks/repairs", "", json_text(value["p6"]),
        "## Timings", "", (phase/"progress.md").read_text(),
        "## Prior attempt / reused discovery (historical, not new generation)", "",
        json_text(prior_timing), "## Preservation", "",
        json_text(preservation), "## Limitations", "", *value["limitations"], ""]))
    return value


def run(settings, root, work, phase, *, book, series_id, run_id, pool, cancel_check=lambda: None):
    store = BenchStore(phase)
    frozen = BenchStore(phase/"frozen").read("inputs.json")
    if not frozen or set(r["chapter"] for r in frozen["rows"]) != {1, 2, 3}:
        raise ValueError("Prepare frozen chapters 1–3 before the isolated run")
    if not verify_preserved(phase/"frozen")["passed"]:
        raise ArtifactConflict("V3.2 changed since freeze")
    router = ModelRouter(settings, root, work, pool)
    if any(router.registry.entry(r.model).provider not in {"llamacpp", "local_openai"} or
           router.registry.entry(r.model).thinking or r.fallback.mode != "off"
           for r in router.registry.roles.values()):
        raise ValueError("V3.3 requires local thinking-off roles without fallback")
    policy = category_policy(root)
    auto = AutoGlossary(work/"series"/series_id)
    existing = store.read("glossary-before.json")
    if existing is None:
        existing = auto.resolved()
        store.save("glossary-before.json", existing)
    prompts = {name: (root/f"config/prompts/{name}.md").read_text()
               for name in ("term_discovery", "term_decision")}
    identity = {"version": VERSION, "frozen": data_hash(frozen), "policy": policy, "prompts": prompts,
                "stage_versions": {"t1": terminology.T1_VERSION, "g1": terminology.G1_VERSION},
                "models": {role: router.fingerprint(role) for role in ("analysis", "translation", "refine")}}
    old = store.read("identity.json")
    if old and old != identity:
        raise ArtifactConflict("V3.3 identity changed; explicit new isolated run required")
    store.save("identity.json", identity)
    ctx = SimpleNamespace(models=router, profile=router.registry.entry(
        router.registry.roles["analysis"].model).runtime_profile(), work=work, run_id=run_id,
        book=book, series_id=series_id, cancel_check=cancel_check, v2_calls=0,
        state=SimpleNamespace(set_status=lambda *args: atomic_write(phase/"status.json", json_text(args))))
    baseline = BenchStore(phase/"frozen").read("reference.json")["segments"]
    trace = tracing.Trace(work, run_id, book=book)
    with trace.active():
        tracing.emit("run_start", total_segments=len(frozen["rows"]), total_chapters=3)
        def admission():
            record = preflight(root)
            atomic_write(phase/f"admission-{len(list(phase.glob('admission-*.json'))):03d}.json", json_text(record))
            gpu = record["gpu"]["gpus"][0]
            tracing.emit("admission", used_mib=gpu["used_mib"], free_mib=gpu["free_mib"])
        pool.launch_admission = admission
        try:
            cancel_check()
            discovered = _discover(ctx, phase, frozen, baseline, policy, existing, prompts["term_discovery"])
            decisions = _decide(ctx, phase, frozen, baseline, policy, existing, discovered, prompts["term_decision"])
            auto.publish(decisions["entries"])
            entries = auto.resolved()
            store.save("glossary-used.json", entries)
            glossary_hash = data_hash(entries)
            usage_book = book+"@"+run_id
            auto.require_fresh(frozen["rows"], book=usage_book)
            with tracing.span("p3_context", unit="glossary-only"):
                prepared = with_glossary(frozen, entries)
                store.save("prepared.json", prepared)
            chapters = {n: [r["id"] for r in frozen["rows"] if r["chapter"] == n] for n in (1, 2, 3)}
            completed, starts = set(), {}
            last = {n: next(c["name"] for c in reversed(frozen["chunks"]) if c["ids"][-1] in ids)
                    for n, ids in chapters.items()}
            def on_chunk(name, ids, status):
                cancel_check()
                number = int(ids[0][1:4])
                if number not in starts:
                    starts[number] = perf_counter()
                    tracing.emit("chapter_start", chapter=number)
                if status != "start" and name == last[number] and number not in completed:
                    completed.add(number)
                    tracing.emit("chapter_end", chapter=number, status="done", segments=len(chapters[number]),
                                 duration_s=perf_counter()-starts[number])
                if status != "start":
                    auto.complete(ids, book=usage_book)
                    tracing.write_progress(work, run_id, phase/"progress.md", book=book)
            result = fixed_eval.run(settings, root, work, phase/"frozen", phase/"translation",
                router.registry, router.registry.roles["translation"].model, pool,
                frozen_inputs=prepared, adaptive_glossary=True, on_chunk=on_chunk)
            if data_hash(auto.resolved()) != glossary_hash:
                raise ArtifactConflict("Glossary edited during the experiment; do not mix versions")
            pool.close()
            tracing.emit("run_end", status="done")
            return report(ctx, phase, frozen, entries, result)
        except BaseException as exc:
            failed = [r for r in tracing.read_events(trace.path) if r["event"] == "failure"]
            location = ({k: failed[-1][k] for k in ("chapter", "stage", "unit")} if failed else
                        {"chapter": None, "stage": "glossary_run", "unit": run_id})
            tracing.record_failure(work, run_id, book=book, **location, error_class=type(exc).__name__, message=str(exc))
            tracing.emit("run_end", status="paused" if isinstance(exc, CancelledWork) else "failed")
            tracing.write_progress(work, run_id, phase/"progress.md", book=book)
            atomic_write(phase/"report.json", json_text({"run_id": run_id, "status": "failed",
                "segments": len(frozen["rows"]), "changed_segments": None, "stage": location,
                "error_class": type(exc).__name__, "message": str(exc),
                "preservation": verify_preserved(phase/"frozen"), "p7_calls": 0, "promotion": False}))
            atomic_write(phase/"report.md", "# V3.3 stopped before completion\n\n"+
                (phase/"progress.md").read_text()+"\nSee report.json for the retained failure and preservation check.\n")
            raise
        finally:
            pool.close()
