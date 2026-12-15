"""Isolated fixed-input P3→P6 experiment. Never run P7 or write production state."""
from collections import Counter
import copy
import json
import re
import random
from time import perf_counter
from types import SimpleNamespace

from lnab.context_benchmark import BenchStore
from lnab.glossary.store import KnowledgeStore
from lnab.providers.registry import Budget
from lnab.providers.router import ModelRouter
from lnab.services.hardware import preflight
from lnab.storage import ArtifactConflict, data_hash, file_hash, json_text, atomic_write
from lnab.translation import checks, context, formatting, literary, rich
from lnab.translation.evidence import appears
from lnab.translation.inference import call
from lnab.stages.s6_translate import validate_output

VERSION = 1
CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+")
QUOTES = re.compile(r'“[^”]*”|"[^"]*"|‘[^’]*’', re.S)


def freeze(ctx, work, folder, targets, *, adaptive_glossary=False):
    store = BenchStore(folder)
    if store.read("inputs.json"):
        raise ArtifactConflict("Fixed set already exists; inspect/reuse it, never silently refreeze")
    source = literary.saved(ctx, "v2_source", "v2-source")["segments"]
    index = {r["id"]: r for r in source}
    if not targets or set(targets) - index.keys():
        raise ValueError("Targets must reference saved source IDs")
    series = work/"series"/ctx.series_id
    knowledge = KnowledgeStore(series).snapshot().load()
    _, _, glossary = context.load_policy(ctx.root, series, adaptive_glossary=adaptive_glossary)
    import yaml
    calques = yaml.safe_load((ctx.root/"config/calques.yaml").read_text()) or []
    inputs = {"version": VERSION, "targets": targets, "rows": [r for r in source if r["id"] in targets],
              "chunks": [], "contexts": {}, "all_cards": knowledge["characters"], "glossary": glossary,
              "calques": calques, "prompts": {n: (ctx.root/f"config/prompts/{n}_v2.md").read_text()
                                            for n in ("draft", "refine")}}
    upstream, reference = {}, {}
    for number in sorted({index[sid]["chapter"] for sid in targets}):
        p3 = literary.saved(ctx, "p3_context", f"ch{number:03d}")
        p2 = literary.saved(ctx, "p2_analysis", f"ch{number:03d}")
        upstream[str(number)] = {"effective_p2": data_hash(p2["segments"]), "p3": data_hash(p3)}
        inputs["contexts"].update({sid: c for sid, c in p3["contexts"].items() if sid in targets})
        reference.update({sid: text for sid, text in literary.checked_candidate(ctx, number).items() if sid in targets})
        job = ctx.state.job(f"ch{number:03d}", "p3_context")
        base = f"analysis/v2/p3_context/ch{number:03d}/{job['input_hash']}/chunks"
        for chunk in p3["chunks"]:
            ids = [sid for sid in chunk["ids"] if sid in targets]
            if not ids:
                continue
            path = f"{base}/{chunk['chunk']}.json"
            ctx.state.verify_file(path)
            payload = json.loads(ctx.paths.path(path).read_text())["context"]
            payload["segments"] = [s for s in payload["segments"] if s["id"] in ids]
            # Every run gets the same ORIGINAL V3 preceding context, never its own output.
            inputs["chunks"].append({"name": chunk["chunk"], "ids": ids, "payload": payload})
    protected = {}
    for base in (ctx.paths.root, series):
        for path in base.rglob("*"):
            if path.is_file() and not path.name.endswith(("-wal", "-shm", ".lock")):
                protected[str(path)] = {"sha256": file_hash(path), "mtime_ns": path.stat().st_mtime_ns}
    inputs["upstream"] = upstream
    inputs["policy_files"] = {str(path.relative_to(ctx.root)): file_hash(path)
        for path in (ctx.root/"config").rglob("*") if path.is_file() and path.name != "models.yaml"}
    if sorted(sid for c in inputs["chunks"] for sid in c["ids"]) != sorted(targets):
        raise ValueError("Frozen chunks do not exactly cover targets")
    store.save("inputs.json", inputs)
    store.save("reference.json", {"segments": reference, "metrics": score(inputs, reference)})
    store.save("preservation.json", protected)
    return {"targets": len(targets), "chunks": len(inputs["chunks"]), "input_hash": data_hash(inputs),
            "preserved_files": len(protected)}


def verify_frozen(root, folder):
    store = BenchStore(folder)
    inputs = store.read("inputs.json")
    if not inputs:
        raise ValueError("Freeze inputs before inference")
    for name, digest in inputs["policy_files"].items():
        if file_hash(root/name) != digest:
            raise ArtifactConflict("Frozen configuration changed: " + name)
    return inputs


def preservation(folder):
    from pathlib import Path
    files = BenchStore(folder).read("preservation.json")
    changed = [name for name, row in files.items() if not Path(name).is_file()
               or file_hash(Path(name)) != row["sha256"] or Path(name).stat().st_mtime_ns != row["mtime_ns"]]
    return {"files": len(files), "changed": changed, "passed": not changed}


def score(inputs, output):
    rows = inputs["rows"]
    evaluated = checks.evaluate(rows, inputs["contexts"], output, glossary=inputs["glossary"],
        calques=inputs["calques"], all_cards=inputs["all_cards"])
    totals, coverage, by_id = Counter(), Counter(), {}
    for row in rows:
        sid, text = row["id"], output[row["id"]]
        rendered = formatting.markdown(text)
        plain = formatting.plain(text)
        prose = text
        inventory = formatting.inventory(row)
        for span in inventory:
            if span["tag"] in {"q", "i"}:
                prose = re.sub(re.escape(f"<{span['tag']}:{span['id']}>") + r".*?" +
                    re.escape(f"</{span['tag']}:{span['id']}>"), " ", prose, flags=re.S)
        prose = QUOTES.sub(" ", formatting.plain(prose))
        prose = re.sub(r"\*[^*]+\*", " ", prose)
        quotes = QUOTES.findall(plain)
        if not quotes:
            quotes = [part for span in inventory if span["tag"] == "q"
                      if (part := formatting.region(text, span)) is not None]
        expected_quotes = rich.quotes(row)
        expected_italics = rich.spans(row)
        mapped_quotes = sum(formatting.region(text, {**q, "tag": "q"}) is not None for q in expected_quotes)
        mapped_italics = sum(formatting.region(text, {**s, "tag": "i"}) is not None for s in expected_italics)
        flags = [f for f in evaluated["flags"] if f["id"] == sid]
        narration = re.findall(r"\banh(?:\s+(?:ta|ấy))?\b", prose, re.I)
        leaked = re.findall(r"</?(?:i|q|b):[^>]*>|c\d{3}-s\d{4}-(?:i|q|b)\d{3}", rendered)
        counts = {"L1_occurrences": len(narration), "L1_segments": int(bool(narration)),
            "L2_quotes_with_minh": sum(bool(re.search(r"\bmình\b", q, re.I)) for q in quotes),
            "L3_leaked_anchors": len(leaked),
            "L3_italic_anchor_flags": sum(f["kind"] == "italics_or_quotes" for f in flags),
            "L4_gia_toc": len(re.findall(r"\bgia tốc\b", plain, re.I)),
            "L4_tang_toc": len(re.findall(r"\btăng tốc\b", plain, re.I)),
            "L5_cjk_segments": int(bool(CJK.search(plain))),
            "L5_cjk_runs": len(CJK.findall(plain)),
            "L6_address_flags": sum(f["kind"] == "address" for f in flags)}
        eligible = sum(any(p["status"] == "approved" for p in u.get("address", []))
                       and u["kind"] != "thought" for u in inputs["contexts"][sid]["units"])
        mapped_address = sum(any(p["status"] == "approved" for p in u.get("address", []))
                             and u["kind"] != "thought" and (not u["tag"] or
                             formatting.region(text, {"tag": u["tag"], "id": u["id"]}) is not None)
                             for u in inputs["contexts"][sid]["units"])
        cover = {"segments": 1, "quotes_expected": len(expected_quotes), "quotes_anchor_mapped": mapped_quotes,
            "quotes_unmapped": len(expected_quotes) - mapped_quotes, "target_quotes_detected": len(quotes),
            "italic_spans_expected": len(expected_italics), "italic_spans_mapped": mapped_italics,
            "italic_spans_unmapped": len(expected_italics) - mapped_italics,
            "address_units_expected": eligible, "address_units_mapped": mapped_address,
            "address_units_unmapped": eligible - mapped_address,
            "accelerate_source_segments": int(bool(re.search(r"\baccelerat\w*\b", row["text"], re.I)))}
        totals.update(counts)
        coverage.update(cover)
        by_id[sid] = {"counts": counts, "coverage": cover, "flags": flags}
    return {"counts": dict(totals), "coverage": dict(coverage), "by_id": by_id,
            "checker": evaluated, "limitations": [
                "Lexical occurrences, not semantic correctness; anh may be a legitimate third-person reference.",
                "Missing anchors are unmapped, never treated as passing address/italic checks.",
                "Quote detection is punctuation/anchor based; dropped punctuation can hide unaligned dialogue.",
                "gia tốc/tăng tốc and CJK counts need human interpretation. No automated quality acceptance."]}


class EvalState:
    def __init__(self, ctx, folder, stage, key):
        self.ctx, self.unit, self.stage, self.key = ctx, "fixed", stage, key
        self.explicit = False
        self.store = BenchStore(folder/stage)

    def read(self, name):
        return self.store.read(name)

    def save(self, name, value):
        self.store.save(name, value)

    def metrics(self):
        outcomes = [self.store.read(n) for n in self.store.ledger["files"] if n.startswith("outcomes/")]
        validity = Counter(json_valid=0, schema_valid=0, transport_errors=0, reasoning_errors=0)
        for name in self.store.ledger["files"]:
            if not name.startswith("attempts/"):
                continue
            response = self.store.read(name)
            if response.get("transport_error"):
                validity["transport_errors"] += 1
                validity["reasoning_errors"] += int("Reasoning" in response["transport_error"])
                continue
            try:
                value = json.loads(response["content"])
                validity["json_valid"] += 1
                request = self.store.read(name.replace("attempts/", "requests/", 1))
                from lnab.translation.inference import validate_schema
                validate_schema(value, request["schema"])
                validity["schema_valid"] += 1
            except (ValueError, KeyError, TypeError):
                pass
        return {"calls": len(outcomes), "failures": sum(not r["passed"] for r in outcomes),
                "retries": sum(r["retry"] for r in outcomes),
                "request_seconds": sum(r["seconds"] for r in outcomes), **validity}


def run(settings, root, work, frozen, folder, registry, model_id, pool, *,
        frozen_inputs=None, adaptive_glossary=False, on_chunk=None):
    p3_started = perf_counter()
    inputs = copy.deepcopy(frozen_inputs) if frozen_inputs is not None else verify_frozen(root, frozen)
    p3_seconds = perf_counter() - p3_started
    model = registry.entry(model_id)
    if model.provider not in {"llamacpp", "local_openai"}:
        raise ValueError("Fixed eval permits local models only")
    for role in ("translation", "refine"):
        registry.roles[role].model = model_id
        if registry.roles[role].fallback.mode != "off":
            raise ValueError("Fixed eval requires fallback off")
    states = BenchStore(folder)
    router = ModelRouter(settings, root, work, pool, registry=registry)
    identity = {"version": VERSION, "frozen_inputs": data_hash(inputs),
                "translation": router.fingerprint("translation"), "refine": router.fingerprint("refine"),
                 "budget": Budget.from_model(model).__dict__}
    if adaptive_glossary:
        identity["adaptive_glossary_version"] = 1
    existing = states.read("identity.json")
    if existing and existing != identity:
        raise ArtifactConflict("Evaluation identity changed; refuse regeneration")
    states.save("identity.json", identity)
    if states.read("result.json"):
        return states.read("result.json")
    def status(*args):
        atomic_write(folder/"status.json", json_text(list(args)))
    ctx = SimpleNamespace(models=router, cancel_check=lambda: None,
                          state=SimpleNamespace(set_status=status), v2_calls=0)
    key = data_hash(identity)
    passes = {name: EvalState(ctx, folder, name, key) for name in ("p4_draft", "p5_refine", "p6_checks")}
    def launch_admission():
        record = preflight(root)
        number = len(list(folder.glob("launch-*.json")))
        atomic_write(folder/f"launch-{number}.json", json_text(record))
    pool.launch_admission = launch_admission
    outputs = {"draft": {}, "refined": {}, "final": {}}
    repairs, selected_draft = [], []
    started = perf_counter()
    def evaluate(rows, output):
        return checks.evaluate(rows, inputs["contexts"], output, glossary=inputs["glossary"],
                               calques=inputs["calques"], all_cards=inputs["all_cards"])
    index = {r["id"]: r for r in inputs["rows"]}
    def invoke(stage, name, prompt, payload, ids, one=False, original=None):
        def validate(data):
            validate_output(data, ids)
            if adaptive_glossary and original is not None:
                for sid in ids:
                    formatting.repair_guard(original[sid], data[sid])
        return call(passes[stage], name, prompt, payload, literary.schema(ids), profile=model.runtime_profile(),
             role="translation" if stage == "p4_draft" else "refine", max_attempts=1 if one else None,
             validator=validate)["data"]
    for chunk in inputs["chunks"]:
        ids, name = chunk["ids"], chunk["name"]
        if on_chunk:
            on_chunk(name, ids, "start")
        old_chunk = states.read(f"chunks/{name}.json")
        if old_chunk:
            for candidate in outputs:
                outputs[candidate].update(old_chunk["outputs"][candidate])
            repairs.extend(old_chunk["repairs"])
            selected_draft.extend(old_chunk["draft_selections"])
            if on_chunk:
                on_chunk(name, ids, "cached")
            continue
        rows = [index[sid] for sid in ids]
        payload = copy.deepcopy(chunk["payload"])
        # Do not fit/drop/split differently by run; an overflow stops the fixed experiment.
        stage_start = perf_counter()
        d = invoke("p4_draft", name, inputs["prompts"]["draft"], payload, ids)
        p4_seconds = perf_counter() - stage_start
        stage_start = perf_counter()
        v = invoke("p5_refine", name, inputs["prompts"]["refine"], {**payload, "draft": d}, ids)
        p5_seconds = perf_counter() - stage_start
        stage_start = perf_counter()
        repair_start, selection_start = len(repairs), len(selected_draft)
        chosen = dict(v)
        before = evaluate(rows, v)
        for sid in sorted({f["id"] for f in before["flags"] if f["severity"] == "hard"}):
            target = [index[sid]]
            repair = copy.deepcopy(payload)
            repair["segments"] = [s for s in repair["segments"] if s["id"] == sid]
            repair.update(draft={sid: v[sid]},
                          targeted_violations=[f for f in before["flags"] if f["id"] == sid])
            # Match production repair payload: omit current-scene extract, keep frozen story.
            repair["story_memory"] = {k: val for k, val in repair["story_memory"].items()
                                      if k != "current_scene_so_far"}
            if adaptive_glossary:
                from lnab.glossary.automatic import prompt_entries
                repair["glossary"] = prompt_entries(inputs["glossary"], index[sid]["text"])
            else:
                repair["glossary"] = [g for g in inputs["glossary"] if any(
                    appears(term, index[sid]["text"]) for term in g["source"])]
            old = passes["p6_checks"].read(f"repairs/{sid}.json")
            if old is None:
                try:
                    value = invoke("p6_checks", "repair-" + sid, inputs["prompts"]["refine"], repair, [sid],
                                   one=True, original={sid: v[sid]})
                    old = {"id": sid, "accepted": checks.choose(evaluate(target, {sid: v[sid]}),
                           evaluate(target, value)), "output": value, "error": ""}
                except ValueError as exc:
                    old = {"id": sid, "accepted": False, "output": {}, "error": str(exc)}
                passes["p6_checks"].save(f"repairs/{sid}.json", old)
            if old["accepted"]:
                chosen[sid] = old["output"][sid]
            repairs.append(old)
        for sid in ids:
            if checks.choose(evaluate([index[sid]], {sid: chosen[sid]}), evaluate([index[sid]], {sid: d[sid]})):
                chosen[sid] = d[sid]
                selected_draft.append(sid)
        outputs["draft"].update(d)
        outputs["refined"].update(v)
        outputs["final"].update(chosen)
        states.save(f"chunks/{name}.json", {"outputs": {"draft": d, "refined": v, "final": chosen},
            "repairs": repairs[repair_start:], "draft_selections": selected_draft[selection_start:],
            "stage_seconds": {"p4_draft": p4_seconds, "p5_refine": p5_seconds,
                               "p6_checks": perf_counter() - stage_start}})
        if on_chunk:
            on_chunk(name, ids, "done")
    result = {"targets": len(inputs["targets"]), "budget": identity["budget"],
              "outputs": outputs, "scores": {n: score(inputs, value) for n, value in outputs.items()},
              "passes": {n: p.metrics() for n, p in passes.items()},
              "repairs": len(repairs), "repairs_accepted": sum(r["accepted"] for r in repairs),
              "draft_selections": selected_draft, "wall_seconds": perf_counter() - started,
              "stage_seconds": {"p3_context": p3_seconds, **{stage: sum(states.read(n)["stage_seconds"][stage]
                   for n in states.ledger["files"] if n.startswith("chunks/"))
                   for stage in passes}},
              "p3_timing_scope": "Frozen-payload load and policy verification, not original V3 context construction.",
               "p7_calls": 0, "review_calls": 0, "production_writes": 0}
    if adaptive_glossary:
        result["repair_records"] = repairs
    states.save("result.json", result)
    return result


def adapter_gate(left, right):
    a, b = left["scores"]["final"], right["scores"]["final"]
    failures = []
    for key in ("counts", "coverage"):
        if a[key] != b[key]:
            failures.append("L1-L6 " + key + " differ")
    for stage in left["passes"]:
        if any(left["passes"][stage][key] != right["passes"][stage][key]
               for key in ("calls", "failures", "json_valid", "schema_valid")):
            failures.append(stage + " validity counts differ")
        if any(run["passes"][stage][key] for run in (left, right)
               for key in ("transport_errors", "reasoning_errors")):
            failures.append(stage + " has transport/reasoning failures")
    return {"passed": not failures, "reasons": failures,
            "changed_ids": [sid for sid, value in left["outputs"]["final"].items()
                            if value != right["outputs"]["final"][sid]],
            "left_passes": left["passes"], "right_passes": right["passes"],
            "left_repairs": left["repairs"], "right_repairs": right["repairs"]}


def blind_review(frozen, left, right, folder):
    """Fifteen frozen passages, randomized labels; key is a separate private file."""
    inputs = BenchStore(frozen).read("inputs.json")
    index = {r["id"]: r for r in inputs["rows"]}
    groups = {}
    for chunk in inputs["chunks"]:
        groups.setdefault(index[chunk["ids"][0]]["chapter"], []).append(chunk)
    passages = []
    for position in range(max(map(len, groups.values()))):
        for chapter in sorted(groups):
            if position < len(groups[chapter]):
                passages.append(groups[chapter][position])
    passages = passages[:15]
    if len(passages) != 15:
        raise ValueError("Blind review requires 15 fixed passages")
    store = BenchStore(folder)
    key = store.read("key.json")
    if key is None:
        rng = random.SystemRandom()
        key = {"passages": [{"id": f"P{n:02d}", "ids": chunk["ids"],
                            "A": rng.choice(["R0", "R1"])} for n, chunk in enumerate(passages, 1)]}
        store.save("key.json", key)
    lines = ["# Blind literary review", "", "A/B identities are withheld. Ratings intentionally blank.",
             "Rate fidelity, voice/address, italics and Vietnamese fluency; flag omissions/added meaning.", ""]
    outputs = {"R0": left["outputs"]["final"], "R1": right["outputs"]["final"]}
    for item in key["passages"]:
        lines += [f"## {item['id']}", "", "Source", ""]
        lines += [formatting.markdown(formatting.tagged(index[sid])) for sid in item["ids"]]
        for label, run_id in (("A", item["A"]), ("B", "R1" if item["A"] == "R0" else "R0")):
            lines += ["", f"### {label}", ""]
            lines += [formatting.markdown(outputs[run_id][sid]) for sid in item["ids"]]
        lines += ["", "Fidelity A: ___ B: ___ | Voice A: ___ B: ___ | Italics A: ___ B: ___",
                  "Fluency A: ___ B: ___ | Preferred: ___ | Notes: ___", ""]
    store.save("ratings.json", {"passages": [{"id": p["id"], "fidelity_A": None, "fidelity_B": None,
        "voice_A": None, "voice_B": None, "italics_A": None, "italics_B": None,
        "fluency_A": None, "fluency_B": None, "preferred": None} for p in key["passages"]]})
    text = "\n".join(lines)
    # BenchStore is JSON-only; the text is still immutable via its content checkpoint.
    store.save("review-text.json", {"markdown": text})
    path = folder/"passages.md"
    if path.exists() and path.read_text() != text:
        raise ArtifactConflict("Edited blind review retained; nothing overwritten")
    atomic_write(path, text)
    return {"passages": 15, "ratings_filled": 0, "review": str(path), "key": str(folder/"key.json")}
