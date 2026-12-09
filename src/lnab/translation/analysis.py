"""P2: scene-window analysis, conservative identities and a private sampled audit."""
import html
from time import perf_counter

from lnab.translation.contracts import analysis_schema
from lnab.translation.enrichment import segment_payload
from lnab.translation.evidence import appears, bind, position
from lnab.translation.inference import OutputOverflow, call, metrics

STAGE_VERSION = 1
WINDOW_SEGMENTS = 24
OVERLAP = 2


def context_for(store, index, scene_ids, target_ids, *, book, volume):
    start, stop = target_ids[0], target_ids[-1]
    visible = store.visible(index, start, book=book, volume=volume, names_until=stop)
    # Keep scene-so-far cast, not whole-volume frequency or later aliases.
    past = [index[sid]["text"] for sid in scene_ids if position(index, sid) <= position(index, stop)]
    cast = [c for c in visible["characters"] if any(
        appears(name["value"], text) for name in c["names"] for text in past)]
    ids = {card["id"] for card in cast}
    return {"characters": cast,
            "address": [p for p in visible["address"] if p["from_id"] in ids and p["to_id"] in ids],
            "relations": [p for p in visible["relations"] if p["from_id"] in ids and p["to_id"] in ids],
            "cutoff": start, "names_visible_through": stop,
            "policy": "PROVISIONAL unless approved. No approved pair overrides. No future aliases."}


def plan_windows(scenes):
    result = []
    for scene in scenes:
        ids = scene["segments"]
        for start in range(0, len(ids), WINDOW_SEGMENTS):
            result.append({"scene": scene["id"], "scene_ids": ids,
                           "targets": ids[start:start + WINDOW_SEGMENTS],
                           "context_ids": ids[max(0, start - OVERLAP):start]})
    return result


def sanitize(data, target_ids, input_rows, knowledge, *, book, volume):
    index = {row["id"]: row for row in input_rows}
    full_rows, warnings = {}, []
    characters = {c["id"]: c for c in knowledge["characters"]}
    for sid in target_ids:
        raw = data["segments"][sid]
        row = {**raw, "id": sid, "model_speaker": raw["speaker"], "model_addressee": raw["addressee"],
               "notes": [], "warnings": [], "scope": "scene_window_analysis_not_memory"}
        if any(e not in index for e in raw["evidence"]):
            raise ValueError("Unknown P2 evidence")
        known = max([sid, *raw["evidence"]], key=lambda key: position(index, key))
        row["available_from"] = known
        for field in ("speaker", "addressee"):
            character = characters.get(row[field])
            if character:
                names = [n for n in character["names"] if n["known_at"] in index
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
        for note in raw["notes"]:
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

    def analyze(window, name):
        nonlocal split_count
        old = pass_state.read(f"windows/{name}.json")
        if old:
            output.update(old["segments"])
            windows.append(old["window"])
            warnings.extend(old["warnings"])
            return
        targets = window["targets"]
        knowledge = context_for(store, index, window["scene_ids"], targets, book=book, volume=volume)
        knowledge["earlier_name_ids"] = [n["known_at"] for c in knowledge["characters"]
                                       for n in c["names"] if position(index, n["known_at"]) <=
                                       position(index, targets[0])]
        ids = [*window["context_ids"], *targets]
        rows = [index[sid] for sid in ids]
        payload = {"scene_id": window["scene"], "target_ids": targets,
                   "prior_context_ids": window["context_ids"], "knowledge": knowledge,
                   "segments": [segment_payload(r) for r in rows]}
        try:
            called = call(pass_state, name, prompt, payload,
                          analysis_schema(targets, ids, [c["id"] for c in knowledge["characters"]]),
                          profile=profile)
            segments, notes = sanitize(called["data"], targets, rows, knowledge, book=book, volume=volume)
            summary = {k: v for k, v in called["data"].items() if k != "segments"}
            record = {**window, "available_from": targets[-1], "analysis": summary,
                      "scope": "whole_scene_window_not_scene_so_far"}
            pass_state.save(f"windows/{name}.json",
                            {"segments": segments, "window": record, "warnings": notes})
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

    for number, window in enumerate(plan_windows(scenes), 1):
        analyze(window, f"w{number:04d}")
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
