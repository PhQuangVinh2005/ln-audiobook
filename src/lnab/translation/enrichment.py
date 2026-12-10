"""E1: bounded English windows and deterministic evidence-preserving merge."""
from collections import defaultdict
from time import perf_counter

from lnab.storage import data_hash
from lnab.translation.contracts import enrichment_schema
from lnab.translation.evidence import appears, bind, identity_alias, name_like, normalized, stable_id
from lnab.translation.inference import OutputOverflow, call, metrics

STAGE_VERSION = 2
MERGE_VERSION = 2
MAX_WINDOW_SEGMENTS = 128
OVERLAP = 2
BOOTSTRAP = 8
PRONOUNS = {"he", "she", "him", "her", "his", "hers", "i", "me", "you", "they", "it", "unknown"}


def segment_payload(row):
    return {"id": row["id"], "en": row["text"], "kind_hint": row["kind"],
            "emphasis_evidence": [{"start": s["start"], "end": s["end"], "style": s["style"]}
                                  for s in row["styles"]]}


def registry_from(windows, initial=()):
    merged = merge(windows)
    registry = {c["id"]: c for c in initial}
    for c in merged["characters"]:
        registry[c["id"]] = {"id": c["id"], "name": c["label"],
             "aliases": list(dict.fromkeys(f["value"] for f in c["facts"] if f["field"] == "alias"
                                          and f["confidence"] == "high" and name_like(f["value"])))[:8],
             "facts": list(dict.fromkeys(f"{f['field']}: {f['value']}" for f in c["facts"]
                                         if f["field"] not in {"name", "mention", "alias", "question"}))[:8]}
    return list(registry.values())


def convert(data, rows, registry, *, book, volume, series):
    index = {row["id"]: row for row in rows}
    floor = rows[-1]["id"]
    names = {normalized(c["name"]): c["id"] for c in registry}
    by_id = {c["id"]: c for c in registry}
    for card in registry:
        for alias in card.get("aliases", []):
            names.setdefault(normalized(alias), card["id"])
    characters, rejected = [], []
    for person in data["characters"]:
        label = person["name"].strip()
        if not name_like(label):
            rejected.append("rejected_surface")
            continue
        ref = person["ref"]
        if ref != "new" and ref not in by_id:
            raise ValueError("Unknown registry ref; use a visible ID or new")
        if ref == "new" and normalized(label) in names:
            raise ValueError(f"Existing person {label!r} must use registry ref {names[normalized(label)]}")
        valid_surfaces = []
        for mention in person["mentions"]:
            if not name_like(mention["surface"]):
                rejected.append("rejected_surface")
            else:
                valid_surfaces.append(mention)
        mentions = [m for m in valid_surfaces if m["segment"] in index
                    and normalized(m["surface"]) not in PRONOUNS
                    and appears(m["surface"], index[m["segment"]]["text"])]
        if not label or normalized(label) in PRONOUNS or not mentions:
            rejected.append("ungrounded_character")
            continue
        # Canonical labels are literal source names/descriptions, or earlier known names.
        if ref == "new" and not any(appears(label, index[m["segment"]]["text"])
                                                      for m in mentions):
            rejected.append("unsupported_canonical_name")
            continue
        cid = ref if ref != "new" else stable_id("char", series, label)
        names[normalized(label)] = cid
        if ref != "new":
            label = by_id[ref]["name"]
        facts = []
        for mention in mentions:
            surface = mention["surface"]
            field = "name" if normalized(surface) == normalized(label) else "mention"
            bound = bind({"evidence": [mention["segment"]], "quote": surface,
                          "confidence": "high" if field == "name" else "medium"},
                         index, book=book, volume=volume, floor=None if field == "name" else floor)
            facts.append({"id": stable_id("fact", cid, field, surface, bound["known_at"]),
                          "field": field, "value": surface, **bound})
        for raw in person["facts"]:
            try:
                if not raw["value"].strip() or normalized(raw["value"]) == "unknown":
                    continue
                if raw["field"] in {"alias", "possible_typo"} and not name_like(raw["value"]):
                    rejected.append("rejected_surface")
                    continue
                bound = bind(raw, index, book=book, volume=volume, floor=floor)
                if raw["field"] in {"alias", "possible_typo"} and not any(
                        appears(raw["value"], index[sid]["text"]) for sid in raw["evidence"]):
                    raise ValueError("Alias/typo does not occur in its evidence")
                if raw["field"] == "alias" and not identity_alias(raw["value"], label, raw, index):
                    raise ValueError("Alias requires literal identity/naming evidence")
                facts.append({"id": stable_id("fact", cid, raw["field"], raw["value"], bound["known_at"],
                                             data_hash([bound["evidence"], bound["quote"]])),
                               "field": raw["field"], "value": raw["value"], **bound})
                if raw["field"] == "alias" and raw["confidence"] == "high":
                    names[normalized(raw["value"])] = cid
            except ValueError as exc:
                rejected.append(f"rejected_fact:{exc}")
        characters.append({"id": cid, "label": label, "status": "proposed",
                            "origin": "engine", "same_as": None,
                            "facts": facts, "mentions": list(dict.fromkeys(m["segment"] for m in mentions))})
    relations, address = [], []
    for kind, target in (("relations", relations), ("address", address)):
        for raw in data[kind]:
            try:
                first, second = names.get(normalized(raw["from_name"])), names.get(normalized(raw["to_name"]))
                if not first or not second or first == second:
                    raise ValueError("Unresolved/distinct directional entity IDs required")
                bound = bind(raw, index, book=book, volume=volume, floor=floor)
                item = {"from_id": first, "to_id": second, "kind": raw["kind"], **bound, "status": "proposed"}
                if kind == "address":
                    for key in ("self_term", "other_term", "condition", "basis"):
                        item[key] = raw[key]
                    if not item["self_term"].strip() or not item["other_term"].strip():
                        raise ValueError("Empty directional address proposal")
                item["id"] = stable_id("addr" if kind == "address" else "rel",
                                       *[item[k] for k in item if k not in {"evidence_hashes", "evidence"}])
                target.append(item)
            except ValueError as exc:
                rejected.append(f"rejected_{kind}:{exc}")
    return {"characters": characters, "relations": relations, "address": address,
            "rejected": rejected, "first": rows[0]["id"], "last": floor,
            "coverage": [r["id"] for r in rows]}


def merge(windows):
    """No LLM rewriting, retroactive identity union or destructive deduplication."""
    cards, relations, address = {}, {}, {}
    for window in windows:
        for card in window["characters"]:
            previous = cards.setdefault(card["id"], {**card, "facts": [], "mentions": []})
            facts = {fact["id"]: fact for fact in previous["facts"]}
            for fact in card["facts"]:
                facts.setdefault(fact["id"], fact)
            previous["facts"] = list(facts.values())
            previous["mentions"] = list(dict.fromkeys([*previous["mentions"], *card["mentions"]]))
        for field, target in (("relations", relations), ("address", address)):
            for item in window[field]:
                target.setdefault(item["id"], item)
    return {"characters": list(cards.values()), "relations": list(relations.values()),
            "address": list(address.values())}


def run(pass_state, source, profile, prompt, *, series, book, volume, initial_registry=()):
    cached = pass_state.result() if pass_state.cached else None
    if cached:
        return cached
    rows = source["segments"]
    by_chapter = defaultdict(list)
    for row in rows:
        by_chapter[row["chapter"]].append(row)
    windows, stats, split_count = [], [], 0
    start = perf_counter()

    def extract(group, name):
        nonlocal split_count
        old = pass_state.read(f"windows/{name}.json")
        if old:
            windows.extend(old["windows"])
            stats.extend(old["stats"])
            return
        registry = registry_from(windows, initial_registry)
        payload = {"source_language": "English", "volume": volume,
                   "earlier_characters": registry, "segments": [segment_payload(r) for r in group]}
        try:
            result = call(pass_state, name, prompt, payload,
                           enrichment_schema([r["id"] for r in group], [c["id"] for c in registry]),
                           profile=profile, validator=lambda data: convert(
                               data, group, registry, book=book, volume=volume, series=series))
            converted = convert(result["data"], group, registry, book=book, volume=volume, series=series)
            windows.append(converted)
            stats.append({k: v for k, v in result.items() if k != "data"})
            pass_state.save(f"windows/{name}.json", {"windows": [converted], "stats": [stats[-1]]})
            print(f"E1 {name}: {len(group)} segments, {len(converted['characters'])} characters, "
                  f"{result['stats'].get('seconds', 0):.2f}s", flush=True)
        except OutputOverflow:
            if len(group) <= 2:
                raise
            split_count += 1
            middle = len(group) // 2
            overlap = min(OVERLAP, max(0, middle - 1))
            extract(group[:middle], name + "a")
            extract(group[middle - overlap:], name + "b")

    for chapter, group in by_chapter.items():
        offset, number = 0, 0
        while offset < len(group):
            number += 1
            stop = min(len(group), offset + (BOOTSTRAP if offset == 0 else MAX_WINDOW_SEGMENTS))
            selected = group[max(0, offset - OVERLAP):stop]
            extract(selected, f"ch{chapter:03d}-w{number:03d}")
            offset = stop
            pass_state.ctx.state.progress(pass_state.unit, pass_state.stage,
                                           {"windows": len(windows), "covered_through_chapter": chapter})
    extraction_wall = perf_counter() - start
    merge_start = perf_counter()
    candidates = merge(windows)
    merged_seconds = perf_counter() - merge_start
    covered = {sid for window in windows for sid in window["coverage"]}
    if covered != {r["id"] for r in rows}:
        raise ValueError("E1 coverage mismatch")
    measured = metrics(pass_state)
    result = {"candidates": candidates, "windows": windows, "window_count": len(windows), "split_count": split_count,
              "coverage_segments": len(covered),
              "extract_inference_seconds": measured["inference_seconds"],
              "extract_wall_seconds_this_run": extraction_wall,
              "merge_seconds": merged_seconds, "merge_method": "deterministic evidence-preserving union",
              "failures": measured["failures"], "retries": measured["retries"],
              "calls": measured["calls"],
               "rejected_claims": sum(len(w["rejected"]) for w in windows),
               "rejected_surfaces": sum(reason == "rejected_surface" for w in windows for reason in w["rejected"]),
              "warnings": source["warnings"], "unavailable_pages": source["unavailable_pages"]}
    return pass_state.finish(result, counts={"windows": len(windows), "characters": len(candidates["characters"]),
                                             "address_pairs": len(candidates["address"])},
                              seconds=extraction_wall + merged_seconds)
