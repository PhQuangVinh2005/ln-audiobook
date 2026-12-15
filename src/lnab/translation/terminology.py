"""T1 discovery and G1 decisions. Source-backed terms, never character identity."""
from collections import Counter
import copy
import re

from lnab.glossary.automatic import CATEGORIES, KEEP, contains, forms_key, matched_forms
from lnab.storage import data_hash
from lnab.translation.contracts import STRING, array_schema, enum_schema, object_schema
from lnab.translation import formatting, rich

T1_VERSION, G1_VERSION = 4, 2


def discovery_schema(ids, registry):
    observation = object_schema({"segment": enum_schema(ids), "rendering": STRING})
    term = object_schema({"ref": enum_schema(["new", *registry]), "source": {
        **array_schema(STRING, 8), "minItems": 1}, "category": enum_schema(CATEGORIES),
        "sense": STRING, "ordinary_meaning": enum_schema(("yes", "no")),
        "first_seen": enum_schema(ids), "evidence": {**array_schema(enum_schema(ids), 8), "minItems": 1},
        "observed": array_schema(observation, 16)})
    return object_schema({"terms": array_schema(term, 32)})


def decision_schema(terms, policy=None):
    # Real G1 encodes generic category rules, never a human translation list.
    decisions = {}
    for term in terms:
        if isinstance(term, str):
            tid, keep, modes = term, None, ("literal", "sense")
        else:
            tid = term["id"]
            keep = policy["categories"][term["category"]] in {"keep_english", "keep_verbatim"}
            modes = ("literal",) if term["category"] == "screen_text" else (
                ("sense",) if term["ordinary_meaning"] == "yes" else ("literal", "sense"))
        decisions[tid] = object_schema({
            "vi": enum_schema(term["source"]) if keep else {**STRING, "minLength": 1, "maxLength": 240},
            "keep_english": enum_schema(("yes",) if keep else ("no",) if keep is False else ("yes", "no")),
            "match": enum_schema(modes), "forbidden": array_schema({**STRING, "maxLength": 180}, 8),
            "reason": {**STRING, "minLength": 1, "maxLength": 480, "pattern": r"[^\r\n]{1,480}"}})
    return object_schema({"decisions": object_schema(decisions)})


def helpers(rows):
    """Only candidates, not a gold list or a discovery acceptance rule."""
    found = Counter()
    for row in rows:
        found.update(re.findall(r"\b[A-Z][A-Za-z'-]+(?:[ -][A-Z][A-Za-z'-]+){1,4}\b", row["text"]))
        found.update(re.findall(r"\b[A-Z][A-Z0-9]+(?:[- ]+[A-Z][A-Z0-9]+){0,5}\b", row["text"]))
        found.update(s["text"] for s in rich.spans(row) if len(s["text"].split()) <= 3)
        found.update(q["text"] for q in rich.quotes(row) if len(q["text"].split()) <= 5)
    return [{"surface": value, "count": count} for value, count in found.most_common(40)]


def excluded_names(cards):
    return {tuple(w.casefold() for w in re.findall(r"\w+", name)) for c in cards
            for name in [c["label"], *[f["value"] for f in c["facts"]
                        if f["field"] in {"name", "alias", "mention"}]]}


def validate_discovery(data, rows, baseline, cards, registry):
    index = {r["id"]: r for r in rows}
    positions = {r["id"]: i for i, r in enumerate(rows)}
    excluded = excluded_names(cards)
    for term in data["terms"]:
        if not term["sense"].strip() or any(not s.strip() for s in term["source"]):
            raise ValueError("Terms require source forms and a one-line sense")
        if any(tuple(re.findall(r"\w+", s.casefold())) in excluded for s in term["source"]):
            raise ValueError("Character names/aliases/personas belong to knowledge cards, not terminology")
        if term["ref"] != "new" and term["ref"] not in registry:
            raise ValueError("Unknown term registry reference")
        if any(sid not in index for sid in term["evidence"]):
            raise ValueError("evidence: every ID must belong to the supplied source window")
        anchors = [sid for sid in term["evidence"] if matched_forms(term, index[sid]["text"])]
        if not anchors or term["first_seen"] not in anchors:
            instruction = ("Copy on-screen text exactly, including source hyphens and spaces; do not normalize it."
                           if term["category"] == "screen_text" else
                           "Cite at least one literal source occurrence; other evidence may explain its sense.")
            raise ValueError(f"{term['first_seen']}.source/first_seen evidence: {term['source']!r} lacks a literal anchor. {instruction}")
        if term["first_seen"] != min(anchors, key=positions.get):
            raise ValueError("first_seen must be the earliest cited literal occurrence, not explanatory context")
        if any(not any(matched_forms({**term, "source": [s]}, r["text"]) for r in rows) for s in term["source"]):
            raise ValueError("Invented/unattested term or lemma")
        for observed in term["observed"]:
            sid, value = observed["segment"], observed["rendering"]
            if sid not in index or not matched_forms(term, index[sid]["text"]) or not contains(
                    formatting.plain(baseline[sid]), value, verbatim=True):
                raise ValueError("Observed rendering must occur in the matching saved V3.2 segment")


def merge_discovery(terms, data, *, series, positions):
    terms = copy.deepcopy(terms)
    for proposed in data["terms"]:
        term = copy.deepcopy(proposed)
        ref = term.pop("ref")
        if ref == "new":
            # Model refs normally resolve repeats; same-form/category duplicates
            # within one response still combine without creating a second term.
            ref = next((tid for tid, old in terms.items() if old["category"] == term["category"] and
                        forms_key(old["source"]) & forms_key(term["source"])), None)
            ref = ref or "term_"+data_hash([series, term["source"][0].casefold(), term["category"]])[:16]
        if ref in terms:
            old = terms[ref]
            term["source"] = list(dict.fromkeys([*old["source"], *term["source"]]))
            term["evidence"] = sorted(set(old["evidence"]+term["evidence"]), key=positions.get)
            term["first_seen"] = term["evidence"][0]
            unique = {(o["segment"], o["rendering"]) for o in [*old["observed"], *term["observed"]]}
            term["observed"] = [{"segment": sid, "rendering": value} for sid, value in sorted(unique)]
        terms[ref] = {**term, "id": ref}
    return terms


def observations(term, rows, baseline):
    candidates = list(dict.fromkeys(o["rendering"] for o in term["observed"]))
    found = {}
    for value in candidates:
        ids = [r["id"] for r in rows if matched_forms(term, r["text"])
               and contains(formatting.plain(baseline[r["id"]]), value)]
        if ids:
            found[value] = ids
    return [{"rendering": v, "count": len(ids), "segments": ids}
            for v, ids in sorted(found.items(), key=lambda pair: (-len(pair[1]), pair[0]))]


def discovery_hash(term, policy):
    return data_hash([{k: term[k] for k in ("source", "category", "sense", "ordinary_meaning")}, policy])


def pending_decisions(terms, existing, policy):
    lookup = {e["id"]: e for e in existing}
    return [term for term in terms.values() if not any(
        e["status"] == "user" and (e["id"] == term["id"] or forms_key(e["source"]) & forms_key(term["source"]))
        for e in existing) and (term["id"] not in lookup or
        lookup[term["id"]].get("discovery_hash") != discovery_hash(term, policy))]


def validate_decisions(data, terms, policy):
    for term in terms:
        value = data["decisions"][term["id"]]
        keep = policy["categories"][term["category"]] in {"keep_english", "keep_verbatim"}
        if (value["keep_english"] == "yes") != keep or keep != (term["category"] in KEEP):
            raise ValueError(f"{term['id']}.keep_english: category {term['category']} requires "
                             f"{'yes' if keep else 'no'}; observed majority never overrides category policy")
        if not value["vi"].strip() or not value["reason"].strip():
            raise ValueError("Decision requires a rendering and reason")
        if keep and value["vi"] not in term["source"]:
            raise ValueError("Kept English must be an attested source form without a Vietnamese gloss")
        if not keep and re.search(r"<[^>]+>|[*`]|(?:^|\s)_[^_]+_", value["vi"]):
            raise ValueError("A glossary rendering must be plain text, not added markup")
        if not keep and value["vi"].casefold() in {s.casefold() for s in term["source"]}:
            raise ValueError(f"{term['id']}.vi: category {term['category']} requires Vietnamese, not unchanged source English")
        if term["ordinary_meaning"] == "yes" and term["category"] != "screen_text" and value["match"] != "sense":
            raise ValueError("Ordinary-word ambiguity requires sense matching")
        if term["category"] == "screen_text" and value["match"] != "literal":
            raise ValueError("On-screen text requires verbatim literal matching")
        if any(not v.strip() or v.casefold() == value["vi"].casefold() for v in value["forbidden"]):
            raise ValueError("Forbidden variants must be nonempty and differ from the chosen rendering")


def entries_from_decisions(data, terms, rows, baseline, policy):
    result = []
    for term in terms:
        decision = data["decisions"][term["id"]]
        seen = observations(term, rows, baseline)
        result.append({"id": term["id"], "source": term["source"], "category": term["category"],
            "sense": term["sense"], "vi": decision["vi"], "keep_english": decision["keep_english"] == "yes",
            "match": decision["match"], "forbidden": decision["forbidden"], "reason": decision["reason"],
            "first_seen": term["first_seen"], "evidence": term["evidence"], "status": "auto",
            "version": 1, "history": [], "seed_majority": seen[0]["rendering"] if seen else None,
            "seed_counts": seen, "ordinary_meaning": term["ordinary_meaning"],
            "discovery_hash": discovery_hash(term, policy)})
    return result
