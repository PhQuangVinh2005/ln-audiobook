"""P2: scene-window analysis, conservative identities and a private sampled audit."""
import html
import json
import math
from statistics import mean
from time import perf_counter

from lnab.translation.contracts import analysis_schema
from lnab.translation.enrichment import segment_payload
from lnab.translation.evidence import appears, bind, normalized, position
from lnab.translation.inference import OutputOverflow, call, metrics

STAGE_VERSION = 2
WINDOW_SEGMENTS = 16  # Calibration sample, not an assumed output budget.
OVERLAP = 2
SPEECH = {"dialogue", "thought", "message"}


def context_for(store, index, scene_ids, target_ids, *, book, volume):
    start, stop = target_ids[0], target_ids[-1]
    visible = store.visible(index, start, book=book, volume=volume, names_until=stop)
    chapter = index[start]["chapter"]
    scene = index[start].get("scene_id")
    earlier = [r for r in index.values() if r["chapter"] == chapter and
               position(index, r["id"]) < position(index, scene_ids[0])]
    previous_scene = earlier[-1].get("scene_id") if earlier else None
    past = [index[sid]["text"] for sid in scene_ids if position(index, sid) <= position(index, stop)]
    previous = [r["text"] for r in earlier if r.get("scene_id") == previous_scene]
    chapter_past = [r["text"] for r in earlier]
    cast = []
    for card in visible["characters"]:
        def named(texts):
            return any(appears(n["value"], text) for n in card["names"] for text in texts)
        pov = any(f["field"] == "pov" for f in card["facts"])
        if pov or named(past) or (previous_scene != scene and named(previous)) or (
                card["status"] == "approved" and named(chapter_past)):
            cast.append(card)
    ids = {card["id"] for card in cast}
    return {"characters": cast,
            "address": [p for p in visible["address"] if p["from_id"] in ids and p["to_id"] in ids],
            "relations": [p for p in visible["relations"] if p["from_id"] in ids and p["to_id"] in ids],
             "cutoff": start, "names_visible_through": stop, "cast_size": len(cast),
            "policy": "PROVISIONAL unless approved. No approved pair overrides. No future aliases."}


def plan_windows(scenes, window_segments=WINDOW_SEGMENTS):
    result = []
    for scene in scenes:
        ids = scene["segments"]
        for start in range(0, len(ids), window_segments):
            result.append({"scene": scene["id"], "scene_ids": ids,
                            "targets": ids[start:start + window_segments],
                           "context_ids": ids[max(0, start - OVERLAP):start]})
    return result


def sanitize(data, target_ids, input_rows, knowledge, *, book, volume):
    index = {row["id"]: row for row in input_rows}
    full_rows, warnings = {}, []
    characters = {c["id"]: c for c in knowledge["characters"]}
    for sid in target_ids:
        raw = data["segments"][sid]
        speech = raw["kind"] in SPEECH
        row = {"speaker": "narrator", "addressee": "none", "confidence": "high",
               "attitude": "", "register": "neutral", "emotion": "", "cue": "",
               "evidence": [sid], **raw, "id": sid,
               "model_speaker": raw.get("speaker", "narrator"),
               "model_addressee": raw.get("addressee", "none"),
               "notes": [], "warnings": [], "scope": "scene_window_analysis_not_memory"}
        if any(e not in index for e in row["evidence"]):
            raise ValueError("Unknown P2 evidence")
        known = max([sid, *row["evidence"]], key=lambda key: position(index, key))
        row["available_from"] = known
        for field in ("speaker", "addressee"):
            character = characters.get(row[field])
            if character:
                names = [n for n in character["names"] if not n["known_at"] or n["known_at"] in index
                         and position(index, n["known_at"]) <= position(index, sid)]
                # A name may have been introduced in an earlier scene/chapter, not in this window.
                names += [n for n in character["names"] if n["known_at"] not in index
                           and n["known_at"] in knowledge.get("earlier_name_ids", [])]
                if not names:
                    row[field] = "unknown"
                    row["confidence"] = "low"
                    row["warnings"].append(f"{field}_identity_not_yet_visible")
        if position(index, known) > position(index, sid):
            row["warnings"].append("later_evidence_not_scene_so_far")
            row["confidence"] = "low"
        if speech:
            cue = raw["cue"]
            if normalized(cue) == "inferred" or not any(
                    normalized(cue) in normalized(index[e]["text"]) for e in row["evidence"]):
                if row["confidence"] == "high":
                    row["confidence"] = "medium"
                row["warnings"].append("inferred_cue" if normalized(cue) == "inferred" else "invalid_cue")
            for field in ("speaker", "addressee"):
                if row[field] == "unlisted":
                    row["warnings"].append(f"unlisted_{field}")
        for note in raw.get("notes", []):
            try:
                bound = bind(note, index, book=book, volume=volume)
                row["notes"].append({**note, "available_from": bound["known_at"]})
            except ValueError:
                row["warnings"].append("unsupported_note_rejected")
        warnings.extend(f"{sid}:{message}" for message in row["warnings"])
        full_rows[sid] = row
    return full_rows, warnings


def run(pass_state, scenes, source, store, profile, prompt, *, book, volume):
    if pass_state.cached:
        return pass_state.result()
    index = {r["id"]: r for r in source["segments"]}
    start = perf_counter()
    output, windows, warnings = {}, [], []
    split_count = 0
    measured_rates, speech_costs, plan = [], [], []

    def analyze(window, name):
        nonlocal split_count
        old = pass_state.read(f"windows/{name}.json")
        if old:
            output.update(old["segments"])
            windows.append(old["window"])
            warnings.extend(old["warnings"])
            observe(old)
            return
        targets = window["targets"]
        knowledge = context_for(store, index, window["scene_ids"], targets, book=book, volume=volume)
        knowledge["earlier_name_ids"] = [n["known_at"] for c in knowledge["characters"]
                                       for n in c["names"] if n["known_at"] not in index or
                                       position(index, n["known_at"]) <= position(index, targets[0])]
        ids = [*window["context_ids"], *targets]
        rows = [index[sid] for sid in ids]
        payload = {"scene_id": window["scene"], "target_ids": targets,
                   "prior_context_ids": window["context_ids"], "knowledge": knowledge,
                   "segments": [segment_payload(r) for r in rows]}
        try:
            called = call(pass_state, name, prompt, payload,
                          analysis_schema(targets, ids, [c["id"] for c in knowledge["characters"]]),
                           profile=profile, validator=lambda data: sanitize(
                               data, targets, rows, knowledge, book=book, volume=volume))
            segments, notes = sanitize(called["data"], targets, rows, knowledge, book=book, volume=volume)
            summary = {k: v for k, v in called["data"].items() if k != "segments"}
            record = {**window, "available_from": targets[-1], "analysis": summary,
                       "cast_size": knowledge["cast_size"],
                      "scope": "whole_scene_window_not_scene_so_far"}
            tokens = called["stats"].get("usage", {}).get("completion_tokens", 0)
            client = pass_state.ctx.services.ensure("llm", profile=profile)
            costs = [client.token_count(json.dumps(raw, ensure_ascii=False)) if hasattr(client, "token_count")
                     else math.ceil(len(json.dumps(raw, ensure_ascii=False)) / 3)
                     for raw in called["data"]["segments"].values() if raw["kind"] in SPEECH]
            saved = {"segments": segments, "window": record, "warnings": notes,
                     "output_tokens": tokens, "speech_tokens": max(costs, default=0)}
            pass_state.save(f"windows/{name}.json", saved)
            observe(saved)
            output.update(segments)
            windows.append(record)
            warnings.extend(notes)
            print(f"P2 {name}: {len(targets)} segments, {called['stats'].get('seconds', 0):.2f}s", flush=True)
        except OutputOverflow:
            if len(targets) <= 1:
                raise
            split_count += 1
            middle = len(targets) // 2
            analyze({**window, "targets": targets[:middle]}, name + "a")
            analyze({**window, "targets": targets[middle:],
                     "context_ids": targets[max(0, middle - OVERLAP):middle]}, name + "b")

    def observe(saved):
        if saved.get("output_tokens"):
            measured_rates.append(saved["output_tokens"] / len(saved["segments"]))
        if saved.get("speech_tokens"):
            speech_costs.append(saved["speech_tokens"])

    for scene in scenes:
        offset, ids = 0, scene["segments"]
        while offset < len(ids):
            # Budget every next segment as speech; narration-heavy calibration
            # must not select an unsafe huge window for the next conversation.
            cost = max(160, max(speech_costs, default=0) * 1.25,
                       max(measured_rates, default=0) * 1.25)
            size = max(8, min(48, int(7168 * .75 / cost))) if measured_rates else WINDOW_SEGMENTS
            stop = min(len(ids), offset + size)
            window = {"scene": scene["id"], "scene_ids": ids, "targets": ids[offset:stop],
                      "context_ids": ids[max(0, offset - OVERLAP):offset]}
            plan.append({"target_count": stop - offset, "estimated_tokens_per_segment": cost,
                         "observed_tokens_per_segment": max(measured_rates, default=0)})
            analyze(window, f"w{len(plan):04d}")
            offset = stop
            pass_state.ctx.state.progress(pass_state.unit, pass_state.stage,
                                            {"windows": len(windows), "segments": len(output)})
    expected = [sid for scene in scenes for sid in scene["segments"]]
    if set(output) != set(expected):
        raise ValueError("P2 segment coverage mismatch")
    rows = [output[sid] for sid in expected]
    measured = metrics(pass_state)
    addressed = [r for r in rows if r["kind"] in {"dialogue", "message"}]
    speakers = [r for r in rows if r["kind"] in {"dialogue", "message", "thought", "unknown"}]
    result = {"segments": rows, "windows": windows, "coverage": len(rows),
              "inference_seconds": measured["inference_seconds"],
              "wall_seconds_this_run": perf_counter() - start, "calls": measured["calls"],
              "failures": measured["failures"], "retries": measured["retries"], "split_count": split_count,
              "unknown_speaker": sum(r["speaker"] == "unknown" for r in rows),
              "unknown_addressee": sum(r["addressee"] == "unknown" for r in rows),
              "speaker_eligible": len(speakers), "addressed_eligible": len(addressed),
              "unknown_speaker_eligible": sum(r["speaker"] == "unknown" for r in speakers),
              "unknown_addressee_eligible": sum(r["addressee"] == "unknown" for r in addressed),
               "none_addressee_eligible": sum(r["addressee"] == "none" for r in addressed),
               "unlisted_speaker": sum(r["speaker"] == "unlisted" for r in rows),
               "unlisted_addressee": sum(r["addressee"] == "unlisted" for r in rows),
               "inferred_cue": sum("inferred_cue" in r["warnings"] for r in rows),
               "invalid_cue": sum("invalid_cue" in r["warnings"] for r in rows),
               "cast_sizes": [w["cast_size"] for w in windows],
               "cast_size_min": min(w["cast_size"] for w in windows),
               "cast_size_max": max(w["cast_size"] for w in windows),
               "cast_size_mean": mean(w["cast_size"] for w in windows),
               "window_plan": plan,
              "low_confidence": sum(r["confidence"] == "low" for r in rows), "warnings": warnings}
    return pass_state.finish(result, counts={"segments": len(rows), "low_confidence": result["low_confidence"]},
                              seconds=result["wall_seconds_this_run"])


def audit(results, source, labels):
    index = {r["id"]: r for r in source["segments"]}
    selected = []
    for number, result in sorted(results.items()):
        rows = result["segments"]
        buckets = [[r for r in rows if r["confidence"] == "low"],
                   [r for r in rows if r["speaker"] == "unknown" or r["addressee"] == "unknown"],
                   [r for r in rows if r["speaker"] not in {"narrator", "unknown"}], rows]
        picked = []
        for bucket in buckets:
            for row in bucket[::max(1, len(bucket) // 2)]:
                if row["id"] not in {p["id"] for p in picked}:
                    picked.append(row)
                if len(picked) >= 6:
                    break
            if len(picked) >= 6:
                break
        selected.extend(picked)
    for result in results.values():
        for row in result["segments"]:
            if len(selected) >= 20:
                break
            if row["id"] not in {p["id"] for p in selected}:
                selected.append(row)
    lines = ["# P2 sampled-label audit", "",
             "Private English excerpts; labels are proposals, not approval. "
             "Sample includes low-confidence/unknown/named cases, not a quality score.", ""]
    for row in selected:
        def name(cid):
            return html.escape(labels.get(cid, cid))
        lines += [f"## {row['id']}",
                  f"> {html.escape(index[row['id']]['text'][:280]).replace(chr(10), ' ')}", "",
                  f"- kind: **{row['kind']}**; confidence: **{row['confidence']}**",
                  f"- speaker: **{name(row['speaker'])}** (`{row['speaker']}`)",
                  f"- addressee: **{name(row['addressee'])}** (`{row['addressee']}`)",
                  f"- attitude/register/emotion: {html.escape(row['attitude'])} / "
                  f"{row['register']} / {html.escape(row['emotion'])}",
                  f"- evidence: {', '.join(row['evidence'])}; available from: {row['available_from']}",
                  f"- warnings: {', '.join(row['warnings']) or 'none'}", ""]
    return "\n".join(lines), len(selected)
