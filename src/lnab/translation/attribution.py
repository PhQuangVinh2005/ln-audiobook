"""Private, deterministic human-scored attribution check; never an approval."""
import html
import json
import re

from lnab.storage import ArtifactConflict, atomic_write, data_hash, file_hash, json_text
from lnab.translation.analysis import SPEECH


def untick(text):
    return re.sub(r"(?m)^- \[[xX ]\] correct$", "- [ ] correct", text)


def generate(path, results, source, labels, run_key, limit=40):
    """Evenly spaced per-chapter speech samples; existing human ticks are retained."""
    index = {r["id"]: r for r in source["segments"]}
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
    lines = ["# Attribution check", "", f"Run: `{run_key}`", "",
             "Tick correct only when BOTH speaker and addressee are acceptable. "
             "Leave incorrect items blank. After reviewing EVERY item, score with "
             "`lnab attribution-score work/v2/attribution-check.md --complete`. "
             "Before --complete, no accuracy is claimed. This does not approve any chapter.", ""]
    for row in chosen:
        def label(cid):
            return html.escape(labels.get(cid, cid))
        lines += [f"## {row['id']}", "",
                  "> " + html.escape(index[row["id"]]["text"]).replace("\n", "\n> "), "",
                  f"- kind: {row['kind']}; confidence: {row['confidence']}",
                  f"- speaker: {label(row['speaker'])} (`{row['speaker']}`)",
                  f"- addressee: {label(row['addressee'])} (`{row['addressee']}`)",
                  f"- cue: {html.escape(row['cue'])}",
                  f"- warnings: {', '.join(row['warnings']) or 'none'}",
                  "- [ ] correct", ""]
    payload = "\n".join(lines)
    manifest_path = path.with_suffix(".json")
    if path.exists():
        if manifest_path.exists():
            old = json.loads(manifest_path.read_text())
            if old["run_key"] == run_key:
                score(path)  # Reject structural/text edits, retain valid ticks.
                return {"path": str(path), "samples": len(chosen)}
        archive = path.parent / "attribution-history" / file_hash(path)
        if not archive.with_suffix(".md").exists():
            atomic_write(archive.with_suffix(".md"), path.read_bytes())
            if manifest_path.exists():
                atomic_write(archive.with_suffix(".json"), manifest_path.read_bytes())
    atomic_write(path, payload)
    atomic_write(manifest_path, json_text({
        "run_key": run_key, "ids": [r["id"] for r in chosen], "unticked_hash": data_hash(payload)}))
    return {"path": str(path), "samples": len(chosen)}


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
