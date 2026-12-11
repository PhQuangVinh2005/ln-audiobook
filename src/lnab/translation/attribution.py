"""Private, deterministic human-scored attribution check; never an approval."""
import html
import json
import re

from lnab.storage import ArtifactConflict, atomic_write, data_hash, file_hash, json_text
from lnab.translation.analysis import SPEECH
from lnab.translation.rich import marked, spans

REVIEW_VERSION = 2  # Quote-aware strata; does not change any inference identity.


def untick(text):
    return re.sub(r"(?m)^- \[[xX ]\] correct$", "- [ ] correct", text)


def generate(path, results, source, labels, run_key, limit=40, *, characters=(), stratified=False):
    """Evenly spaced per-chapter speech samples; existing human ticks are retained."""
    index = {r["id"]: r for r in source["segments"]}
    manifest_path = path.with_suffix(".json")
    if path.exists() and manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing["run_key"] == run_key and existing.get("review_version", 1) == REVIEW_VERSION:
            score(path)
            return {"path": str(path), "samples": len(existing["ids"]), **existing.get("selection", {})}
    groups = {n: [r for r in data["segments"] if r["kind"] in SPEECH]
              for n, data in sorted(results.items())}
    chosen = []
    quotas = {n: limit // len(groups) + (i < limit % len(groups))
              for i, n in enumerate(groups)}
    for number, rows in groups.items():
        count = min(quotas[number], len(rows))
        chosen.extend(rows[i * len(rows) // count] for i in range(count))
    for rows in groups.values():
        for row in rows:
            if len(chosen) >= limit:
                break
            if row["id"] not in {r["id"] for r in chosen}:
                chosen.append(row)
    selection = {}
    excluded = set()
    if stratified:
        if manifest_path.exists():
            previous = json.loads(manifest_path.read_text())
            excluded = set(previous.get("excluded_ids", []) if previous["run_key"] == run_key else previous["ids"])
        candidates = [r for result in results.values() for r in result["segments"]
                       if r["id"] not in excluded and (
                           r["kind"] in SPEECH or spans(index[r["id"]]) or r.get("quote_attribution"))]
        personae = {c["id"] for c in characters if c["entity_kind"] == "persona"}
        def italic(row):
            return bool(spans(index[row["id"]]))
        def neuro(row):
            return row.get("channel") == "neurospeak" or "neurospeak" in row.get("span_labels", {}).values()
        def persona(row):
            return row["speaker"] in personae or row["addressee"] in personae or bool(re.search(
                r"\bavatar|masked|virtual|duel\b", index[row["id"]]["text"], re.I))
        def untagged(row):
            inferred = {"turn_taking", "context", "quote_boundary", "formatting"}
            return row["kind"] == "dialogue" and row.get("cue_type") in inferred or any(
                q.get("cue_type") in inferred for q in row.get("quote_attribution", {}).values())
        def mixed(row):
            quotes = row.get("quote_attribution", {})
            return bool(quotes) and (row["kind"] == "narration" or len(quotes) > 1)
        chosen = []
        def take(pool, count):
            for row in pool:
                if len(chosen) >= limit or count <= 0:
                    break
                if row["id"] not in {r["id"] for r in chosen}:
                    chosen.append(row)
                    count -= 1
        # Rarest required categories first; one italic example of every available type.
        take([r for r in candidates if neuro(r)], 5)
        take([r for r in candidates if persona(r)], max(0, 5 - sum(persona(r) for r in chosen)))
        take([r for r in candidates if mixed(r)], max(0, 5 - sum(mixed(r) for r in chosen)))
        for kind in sorted({v for r in candidates for v in r.get("span_labels", {}).values()}):
            take([r for r in candidates if kind in r.get("span_labels", {}).values()], 1)
        take([r for r in candidates if italic(r)], max(0, 10 - sum(italic(r) for r in chosen)))
        take([r for r in candidates if untagged(r)], max(0, 10 - sum(untagged(r) for r in chosen)))
        # Fill across chapters rather than silently recycling old review items.
        for number in sorted(results):
            chapter_rows = [r for r in candidates if index[r["id"]]["chapter"] == number]
            count = max(0, limit // len(results) - sum(index[r["id"]]["chapter"] == number for r in chosen))
            take(chapter_rows, count)
        take(candidates, limit - len(chosen))
        selection = {"stratified": True, "different_from_previous": True,
                     "italic_items": sum(italic(r) for r in chosen),
                     "italic_types": sorted({v for r in chosen for v in r.get("span_labels", {}).values()}),
                     "neurospeak_items": sum(neuro(r) for r in chosen),
                      "persona_items": sum(persona(r) for r in chosen),
                      "mixed_quote_items": sum(mixed(r) for r in chosen),
                      "quoted_items": sum(bool(r.get("quote_attribution")) for r in chosen),
                      "nonitalic_quoted_items": sum(bool(r.get("quote_attribution")) and not italic(r) for r in chosen),
                      "untagged_definition": "Segment dialogue or individual quoted speech with an inferred cue",
                      "untagged_segment_dialogue_items": sum(
                          r["kind"] == "dialogue" and r.get("cue_type") in {
                              "turn_taking", "context", "quote_boundary", "formatting"} for r in chosen),
                      "untagged_dialogue_items": sum(untagged(r) for r in chosen)}
        selection["requirements_met"] = (selection["italic_items"] >= 10 and
            selection["neurospeak_items"] >= 5 and selection["persona_items"] >= 5 and
            selection["untagged_dialogue_items"] >= 10 and len(chosen) == limit)
    lines = ["# Attribution check", "", f"Run: `{run_key}`", "",
             "Tick correct only when BOTH speaker and addressee are acceptable. "
             "Leave incorrect items blank. After reviewing EVERY item, score with "
             "`lnab attribution-score work/v2/attribution-check.md --complete`. "
             "Before --complete, no accuracy is claimed. This does not approve any chapter.", ""]
    for row in chosen:
        def label(cid):
            return html.escape(labels.get(cid, cid))
        lines += [f"## {row['id']}", "",
                  "> " + html.escape(marked(index[row["id"]])).replace("\n", "\n> "), "",
                  f"- kind: {row['kind']}; confidence: {row['confidence']}",
                  f"- speaker: {label(row['speaker'])} (`{row['speaker']}`)",
                  f"- addressee: {label(row['addressee'])} (`{row['addressee']}`)",
                  f"- channel: {row.get('channel', '')}; cue_type: {row.get('cue_type', '')}",
                  f"- cue: {html.escape(row.get('cue_quote', row.get('cue', '')))}",
                  f"- italic spans: {html.escape(json.dumps(row.get('span_labels', {})))}",
                  f"- span speakers: {html.escape(json.dumps(row.get('span_speakers', {})))}",
                  f"- quote attributions: {html.escape(json.dumps(row.get('quote_attribution', {})))}",
                  f"- warnings: {', '.join(row['warnings']) or 'none'}",
                  "- [ ] correct", ""]
    payload = "\n".join(lines)
    if path.exists():
        if manifest_path.exists():
            old = json.loads(manifest_path.read_text())
            if old["run_key"] == run_key and old.get("review_version", 1) == REVIEW_VERSION:
                score(path)  # Reject structural/text edits, retain valid ticks.
                return {"path": str(path), "samples": len(chosen)}
        archive = path.parent / "attribution-history" / file_hash(path)
        if not archive.with_suffix(".md").exists():
            atomic_write(archive.with_suffix(".md"), path.read_bytes())
            if manifest_path.exists():
                atomic_write(archive.with_suffix(".json"), manifest_path.read_bytes())
    atomic_write(path, payload)
    atomic_write(manifest_path, json_text({
        "run_key": run_key, "review_version": REVIEW_VERSION,
        "ids": [r["id"] for r in chosen], "unticked_hash": data_hash(payload),
        "excluded_ids": sorted(excluded), "selection": selection}))
    return {"path": str(path), "samples": len(chosen), **selection}


def score(path, *, complete=False):
    manifest = json.loads(path.with_suffix(".json").read_text())
    text = path.read_text()
    ids = re.findall(r"(?m)^## (c\d+-s\d+)$", text)
    if ids != manifest["ids"] or data_hash(untick(text)) != manifest["unticked_hash"]:
        raise ArtifactConflict("Attribution check changed beyond ticks; restore text/IDs from its saved run")
    ticks = re.findall(r"(?m)^- \[([xX ])\] correct$", text)
    if len(ticks) != len(ids):
        raise ArtifactConflict("Missing or duplicate attribution checkboxes")
    correct = sum(t.casefold() == "x" for t in ticks)
    return {"samples": len(ids), "correct_ticks": correct, "all_reviewed": complete,
            "accuracy": correct / len(ids) if complete and ids else None,
            "incorrect": len(ids) - correct if complete else None,
            "meaning": "Joint speaker AND addressee agreement on this sample, not a chapter approval"}
