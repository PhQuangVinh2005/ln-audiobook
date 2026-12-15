"""Deterministic term-drift observability for V3.4 production chapters.

This module only reads source/output text and writes a private report. It never
changes a prompt, payload, identity or checkpoint. Candidate renderings are
attested V3.2 snippets from the stopped V3.3 discovery receipt; they are
candidates, not decisions, and unresolved occurrences stay explicit.
"""
import json
import re
from collections import Counter
from pathlib import Path

from lnab.storage import atomic_write, json_text

DOMAIN = ("accelerate", "acceleration", "accelerated", "burst", "link", "dive",
          "avatar", "duel", "point", "points", "level", "zone")
CAPS = re.compile(r"\b[A-Z][A-Za-z0-9'’-]*(?:[ -][A-Z][A-Za-z0-9'’-]*){1,4}\b")
SHOUT = re.compile(r"^[A-Z][A-Z0-9 !?.'’-]{2,40}$")


def _quotes(row):
    return [text.strip() for text in re.findall(r"“[^”]*”|‘[^’]*’|\"[^\"]*\"", row["text"])]


def candidates(rows, t1_terms):
    """Recurring generic signals only; the T1 list adds candidates, never values."""
    scored = Counter()
    for row in rows:
        for match in CAPS.findall(row["text"]):
            if len(match) > 3:
                scored[match] += 1
        for text in _quotes(row):
            inner = text.strip("“”‘’\"")
            if SHOUT.match(inner):
                scored[inner] += 1
    for row in rows:
        words = re.findall(r"[A-Za-z][A-Za-z-]+", row["text"])
        for word in words:
            if word.casefold() in DOMAIN:
                scored[word.casefold()] += 1
    for term in t1_terms:
        for source in term.get("source", []):
            scored[source] = max(scored[source], 1)
    chosen = [surface for surface, count in scored.most_common(60) if count >= 2 or surface in {
        s for term in t1_terms for s in term.get("source", [])}]
    return chosen


def _t1_terms(work):
    path = Path(work)/"v3.3/t1_discovery/result.json"
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text())
    except (ValueError, OSError):
        return []
    terms = data.get("terms", [])
    # The stopped V3.3 discovery receipt stores terms by ID; older fixtures may
    # store a list. Normalise read-only, never write the receipt.
    return list(terms.values()) if isinstance(terms, dict) else terms


def _renderings(term):
    values = Counter()
    for observation in term.get("observed", []) if term else []:
        text = (observation.get("rendering") or "").strip()
        if text:
            values[text] += 1
    return list(values)


def _contains(text, value, *, exact):
    flags = 0 if exact else re.I
    return bool(re.search(r"(?<!\w)"+re.escape(value)+r"(?!\w)", text, flags))


def per_chapter(rows, outputs, numbers, work):
    terms = _t1_terms(work)
    by_source = {source.casefold(): term for term in terms for source in term.get("source", [])}
    result = []
    for surface in candidates([r for r in rows if r["chapter"] in numbers], terms):
        term = by_source.get(surface.casefold())
        renderings = [surface, *_renderings(term)]
        exact = any(char.isupper() for char in surface)
        chapters = {}
        for number in numbers:
            chapter_rows = [r for r in rows if r["chapter"] == number]
            hits = [r for r in chapter_rows if _contains(r["text"], surface, exact=exact)]
            counts = Counter()
            unresolved = []
            for row in hits:
                seen = False
                target = outputs.get(row["id"], "")
                for value in renderings:
                    occurrences = len(re.findall(r"(?<!\w)"+re.escape(value)+r"(?!\w)",
                                                target, 0 if exact else re.I))
                    if occurrences:
                        counts[value] += occurrences
                        seen = True
                if not seen:
                    unresolved.append(row["id"])
            if hits:
                chapters[str(number)] = {"source_segments": len(hits),
                                         "renderings": dict(counts), "unresolved": unresolved}
        if chapters:
            result.append({"term": surface, "renderings_considered": renderings, "chapters": chapters})
    return result


def write(work, book, rows, outputs, numbers):
    """Rewrite the private cumulative report. Pure observability; no state writes."""
    phase = Path(work)/"v3.4"
    phase.mkdir(parents=True, exist_ok=True)
    data = {"book": book, "chapters": list(numbers), "terms": per_chapter(rows, outputs, numbers, work),
            "note": ("Candidate renderings are attested V3.2 snippets from stopped V3.3 discovery, "
                     "not adopted decisions. Unresolved occurrences are explicit. This report never "
                     "changes prompts, payloads, identities or checkpoints.")}
    atomic_write(phase/"term-drift.json", json_text(data))
    lines = ["# V3.4 term drift (observability only)", "",
             f"Book: {book}; chapters: {list(numbers)}", "",
             "Source terms are deterministic signals (repeated capitalized phrases, shouted/quoted",
             "commands, standalone domain words) plus the stopped V3.3 T1 list as candidates only.",
             "Rendering counts include the literal source form and attested V3.2 candidate snippets;",
             "a segment where none appears is listed as unresolved, never presumed consistent.", ""]
    for item in data["terms"]:
        lines += [f"## {item['term']}", ""]
        lines += ["| Chapter | Source segments | Rendering counts | Unresolved |",
                  "| --- | ---: | --- | --- |"]
        for number, values in item["chapters"].items():
            counts = ", ".join(f"{name}: {count}" for name, count in values["renderings"].items()) or "none"
            lines.append(f"| {number} | {values['source_segments']} | {counts} | "
                         f"{len(values['unresolved'])} ({', '.join(values['unresolved'][:5])}) |")
        lines.append("")
    atomic_write(phase/"term-drift.md", "\n".join(lines))
    return data


def summary(work):
    path = Path(work)/"v3.4/term-drift.json"
    if not path.is_file():
        return {"terms": 0, "unresolved": 0}
    data = json.loads(path.read_text())
    return {"terms": len(data["terms"]),
            "unresolved": sum(len(v["unresolved"]) for t in data["terms"] for v in t["chapters"].values()),
            "path": str(path.with_suffix(".md"))}
