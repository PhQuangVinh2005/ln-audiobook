"""Offline private comparisons and reproducible unlabeled A/B, with separate key."""
import random

from lnab.storage import ArtifactConflict, atomic_write, json_text
from lnab.translation import formatting


def _write(path, text):
    if path.exists() and path.read_text() != text:
        raise ArtifactConflict(f"Edited/existing comparison retained: {path}")
    if not path.exists():
        atomic_write(path, text)


def export(destination, chapters, *, seed=42, per_chapter=10):
    """All inputs are already-produced private texts. No inference or approval."""
    rng = random.Random(seed)
    passages, key = [], {}
    for chapter in chapters:
        number, rows = chapter["chapter"], chapter["rows"]
        candidates = chapter["candidates"]
        expected = {r["id"] for r in rows}
        if any(set(data) != expected for data in candidates.values()):
            raise ValueError("Comparison candidates must have exact segment IDs")
        lines = [f"# Chapter {number} — private comparison", "",
                 chapter.get("baseline_note", ""), "",
                 "Candidates are unapproved. `refined` includes the single bounded P6 repair if accepted.", ""]
        for row in rows:
            sid = row["id"]
            lines += [f"## {sid}", "", "### English", "", row.get("markdown_en", row["text"]), ""]
            for label, output in candidates.items():
                lines += [f"### {label}", "", formatting.markdown(output[sid]), ""]
        _write(destination / f"ch{number:03d}-side-by-side.md", "\n".join(lines))
        # Weighted sampling WITHOUT replacement, independent of observed quality.
        # A blocked/partial baseline may still have valid immutable chunks.
        # Never put an unavailable placeholder into an A/B passage.
        remaining = [r for r in rows if r.get("review_eligible", True)]
        chosen = []
        for _ in range(min(per_chapter, len(remaining))):
            weights = [5 if r.get("review_priority") else 1 for r in remaining]
            selected = rng.choices(remaining, weights=weights, k=1)[0]
            remaining.remove(selected)
            chosen.append(selected)
        for row in chosen:
            alternatives = [("v1", candidates["v1"][row["id"]]),
                            ("v2-refined", candidates["refined"][row["id"]])]
            rng.shuffle(alternatives)
            passages.append((number, row, alternatives))
    rng.shuffle(passages)
    blind = ["# Private blind reading review", "",
             "Compare fidelity, natural prose, address, thought/message voice and italics. "
             "Tick A/B/tie; do not consult the separate answer key.", ""]
    for i, (number, row, alternatives) in enumerate(passages, 1):
        label = f"Passage {i:02d}"
        blind += [f"## {label}", "", "### English", "", row.get("markdown_en", row["text"]), ""]
        for choice, (_, text) in zip(("A", "B"), alternatives):
            blind += [f"### {choice}", "", formatting.markdown(text), ""]
        blind += ["- [ ] A", "- [ ] B", "- [ ] Tie", "", "Notes:", ""]
        key[label] = {"chapter": number, "segment": row["id"],
                      "A": alternatives[0][0], "B": alternatives[1][0]}
    _write(destination / "blind-ab.md", "\n".join(blind))
    _write(destination / "answer-key.json", json_text({"seed": seed, "passages": key}))
    return {"passages": len(passages), "blind": str(destination / "blind-ab.md"),
            "answer_key": str(destination / "answer-key.json")}
