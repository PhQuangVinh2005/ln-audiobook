"""Story memory that outlives one chapter: recurring terms and the way into a new volume.

Everything here is reference for the translator, never policy. Terms are counted from
the saved translation, so the model only names a term once; it does not keep score.
"""
import copy
import json
import re

from lnab.glossary.automatic import contains, stem, words
from lnab.storage import atomic_write, json_text

TERM_LIMIT = 20       # Terms sent with one translation call.
OPENING_CHAPTERS = 12  # Latest chapters of the earlier volume summarized for a new one.
NOT_STORY = re.compile(r"\s*(?:afterword|commentary|author['’]s note)\b", re.I)


def _stem(word):
    """"king" is no inflected "k": an ending counts only if a vowel is left before it."""
    short = stem(word)
    if re.search("[aeiouy]", short) or not re.search("[aeiouy]", word.casefold()):
        return short
    return word.casefold()


def _key(text):
    return " ".join(_stem(w[0]) for w in words(text))


def _within(key, text_key):
    return bool(key) and f" {key} " in f" {text_key} "


def remember_terms(terms, records, rows, names=()):
    """Add evidence-checked renderings, then count what these translated rows really used."""
    result, people = copy.deepcopy(terms), {_key(n) for n in names}
    for record in records:
        record = {k: re.sub(r"^[\W_]+|[\W_]+$", "", record[k].replace("*", "")) for k in ("en", "vi")}
        key = _key(record["en"])
        if not key or not record["vi"] or key in people:
            continue  # Character names travel with their cards and keep their English form.
        term = result.setdefault(key, {"en": record["en"], "vi": {}})
        known = {v.casefold(): v for v in term["vi"]}.get(record["vi"].casefold())
        if term["en"].isupper() and not record["en"].isupper():
            term["en"] = record["en"]  # Screen text in capitals is not the usual spelling.
        if known is None:
            term["vi"][record["vi"]] = 0
        elif known.isupper() and not record["vi"].isupper():
            term["vi"] = {record["vi"] if v == known else v: n for v, n in term["vi"].items()}
    keyed = [(_key(r["text"]), r["vi"].replace("*", "")) for r in rows]
    for key, term in result.items():
        for text_key, translated in keyed:
            if not _within(key, text_key):
                continue
            used = [v for v in term["vi"] if contains(translated, v)]
            for value in used:
                if not any(value != other and contains(other, value) for other in used):
                    term["vi"][value] += 1
    return result


def used_terms(terms, text, glossary=(), names=()):
    """Most used rendering of each known term in this text; names and the glossary win."""
    settled = {_key(s) for g in glossary for s in g["source"]} | {_key(n) for n in names}
    rest, found = f" {_key(text)} ", []
    for key in sorted(terms, key=lambda k: -len(k.split())):
        if key in settled or not _within(key, rest.strip()) or not any(terms[key]["vi"].values()):
            continue
        # "full dive" must not also bring in the rendering of a lone "dive".
        while f" {key} " in rest:
            rest = rest.replace(f" {key} ", " | ")
        term = terms[key]
        best = max(term["vi"], key=term["vi"].get)  # The earliest rendering wins a tie.
        found.append((sum(term["vi"].values()),
                      term["en"] if best.casefold() == term["en"].casefold() else f"{term['en']} = {best}"))
    return [line for _, line in sorted(found, key=lambda x: -x[0])][:TERM_LIMIT]


def save_chapter(series, book, record):
    """Generated series copy of the latest finished chapter memory; safe to replace."""
    atomic_write(series / "story" / book / f"ch{record['chapter']:03d}.json", json_text(record))


def earlier_volume(series, volume):
    """Memory of the nearest earlier volume: how its chapters ended, terms, address examples."""
    records = [json.loads(p.read_text()) for p in sorted((series / "story").glob("*/ch*.json"))]
    records = [r for r in records if r["volume"] < volume]
    if not records:
        return {}
    nearest = max(r["volume"] for r in records)
    records = sorted((r for r in records if r["volume"] == nearest), key=lambda r: r["chapter"])
    chapters = [{"chapter": r["chapter"], "ended_with": r["summary_en"]} for r in records
                if r["summary_en"] and not NOT_STORY.match(r["title"])]
    return {"summary": {"volume": nearest, "chapters": chapters[-OPENING_CHAPTERS:]},
            "pair_lines": records[-1]["pair_lines"], "terms": records[-1]["terms"]}


def opening(ctx, series, *, explicit):
    """The first chapter keeps the memory it started with until it is translated again on request.

    Work on an earlier volume must not make every later volume STALE.
    """
    path = ctx.paths.path("analysis/v2/opening.json")
    if not explicit and ctx.state.job("ch001", "p3_context"):
        return json.loads(path.read_text()) if path.exists() else {}
    result = earlier_volume(series, ctx.volume)
    atomic_write(path, json_text(result))
    return result
