"""E1: bounded English windows and deterministic evidence-preserving merge."""
from collections import defaultdict
import json
import re
from time import perf_counter

from lnab.storage import data_hash
from lnab.translation.contracts import enrichment_schema
from lnab.translation.evidence import appears, bind, identity_alias, name_like, normalized, stable_id
from lnab.translation.inference import OutputOverflow, call, metrics
from lnab.translation import rich
from lnab.translation.identities import address_error, deduplicate_addresses, derived_names
from lnab.providers.router import provider_for

STAGE_VERSION = 3
MERGE_VERSION = 3
OVERLAP = 2
BOOTSTRAP = 8
PRONOUNS = {"he", "she", "him", "her", "his", "hers", "i", "me", "you", "they", "it", "unknown"}


def window_limit(ctx):
    return ctx.settings.translate.e1_window_segments


def segment_payload(row):
    return rich.payload(row)


def registry_from(windows, initial=()):
    merged = merge(windows)
    registry = {c["id"]: c for c in initial}
    for c in merged["characters"]:
        registry[c["id"]] = {"id": c["id"], "name": c["label"],
             "entity_kind": c.get("entity_kind", "person"),
             "persona_kind": c.get("persona_kind", "unknown"),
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
        if ref == "new" and names.get(normalized(label)):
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
        entity_kind = person.get("entity_kind", by_id.get(ref, {}).get("entity_kind", "person"))
        facts = derived_names(cid, label, rows, book=book, volume=volume, entity_kind=entity_kind)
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
                bound = bind(raw, index, book=book, volume=volume,
                             floor=None if raw["field"] in {"alias", "possible_typo"} else floor)
                if raw["field"] in {"alias", "possible_typo"} and not any(
                        appears(raw["value"], index[sid]["text"]) for sid in raw["evidence"]):
                    raise ValueError("Alias/typo does not occur in its evidence")
                alias_kind = raw.get("alias_kind", "explicit")
                if raw["field"] == "alias" and alias_kind == "explicit" and not identity_alias(
                        raw["value"], label, raw, index):
                    raise ValueError("Alias requires literal identity/naming evidence")
                facts.append({"id": stable_id("fact", cid, raw["field"], raw["value"], bound["known_at"],
                                             data_hash([bound["evidence"], bound["quote"]])),
                                "field": raw["field"], "value": raw["value"], **bound,
                                "alias_kind": alias_kind, "reveal": raw.get("reveal") == "yes"})
                if raw["field"] == "alias" and raw["confidence"] == "high":
                    names[normalized(raw["value"])] = cid
            except ValueError as exc:
                rejected.append(f"rejected_fact:{exc}")
        characters.append({"id": cid, "label": label, "status": "proposed",
                            "origin": "engine", "same_as": None,
                            "entity_kind": entity_kind, "persona_kind": person.get("persona_kind", "unknown"),
                            "facts": facts, "mentions": list(dict.fromkeys(m["segment"] for m in mentions))})
    relations, address = [], []
    # Name parts are deterministic, not a model's invented full-sentence aliases.
    for card in characters:
        for f in card["facts"]:
            if f["field"] in {"name", "alias"} and f["confidence"] == "high":
                key = normalized(f["value"])
                if key not in names or names[key] == card["id"]:
                    names[key] = card["id"]
                else:
                    names[key] = None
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
                    item["persona_id"] = names.get(normalized(raw.get("persona_name", "")), "")
                    item["knowledge_condition"] = raw.get("knowledge_condition", "any")
                    reason = address_error(item, {c["id"]: c["label"] for c in characters})
                    if reason:
                        raise ValueError(reason)
                item["id"] = stable_id("addr" if kind == "address" else "rel",
                                       *[item[k] for k in item if k not in {"evidence_hashes", "evidence"}])
                target.append(item)
            except ValueError as exc:
                rejected.append(f"rejected_{kind}:{exc}")
    for raw in data.get("personas", []):
        try:
            persona, person = names.get(normalized(raw["persona_name"])), names.get(normalized(raw["person_name"]))
            card = next((c for c in characters if c["id"] == persona), None)
            if card is None and persona in by_id:
                card = {"id": persona, "label": by_id[persona]["name"], "status": "proposed",
                        "origin": "engine", "same_as": None, "entity_kind": "persona",
                        "persona_kind": by_id[persona].get("persona_kind", "unknown"), "facts": [], "mentions": []}
                characters.append(card)
            if not card or not person or persona == person:
                raise ValueError("Unresolved/distinct persona and person required")
            bound = bind(raw, index, book=book, volume=volume)
            if not re.search(r"\bavatar|identity|real|called|nickname|was|is\b", raw["quote"], re.I):
                raise ValueError("Persona link lacks a literal identity cue")
            reveal = raw["revealed_at"]
            if reveal not in raw["evidence"]:
                raise ValueError("Persona revealed_at must be cited identity evidence")
            card["entity_kind"] = "persona"
            card["identity"] = {**bound, "persona_of": person, "revealed_at": reveal, "known_by": [
                {"character_id": names[normalized(k["name"])], "from_when": k["from_when"]}
                for k in raw["known_by"] if normalized(k["name"]) in names], "status": "proposed",
                "is_reveal": card["persona_kind"] in {"secret_identity", "duel_avatar"}}
        except ValueError as exc:
            rejected.append(f"rejected_persona:{exc}")
    pov = []
    for raw in data.get("scene_pov", []):
        try:
            cid = names.get(normalized(raw["person_name"]))
            if not cid:
                raise ValueError("Unknown POV person")
            bound = bind(raw, index, book=book, volume=volume)
            pov.append({**raw, **bound, "character_id": cid})
        except ValueError as exc:
            rejected.append(f"rejected_pov:{exc}")
    return {"characters": characters, "relations": relations, "address": address, "scene_pov": pov,
            "rejected": rejected, "first": rows[0]["id"], "last": floor,
            "coverage": [r["id"] for r in rows]}


def merge(windows):
    """No LLM rewriting, retroactive identity union or destructive deduplication."""
    cards, relations, address, pov = {}, {}, {}, {}
    for window in windows:
        for card in window["characters"]:
            previous = cards.setdefault(card["id"], {**card, "facts": [], "mentions": []})
            facts = {fact["id"]: fact for fact in previous["facts"]}
            for fact in card["facts"]:
                facts.setdefault(fact["id"], fact)
            previous["facts"] = list(facts.values())
            previous["mentions"] = list(dict.fromkeys([*previous["mentions"], *card["mentions"]]))
            if card.get("identity"):
                previous["identity"] = card["identity"]
                previous["entity_kind"] = "persona"
                previous["persona_kind"] = card.get("persona_kind", previous.get("persona_kind", "unknown"))
        for field, target in (("relations", relations), ("address", address)):
            for item in window[field]:
                target.setdefault(item["id"], item)
        for item in window.get("scene_pov", []):
            pov.setdefault(item["scene_id"], item)
    pairs, removed = deduplicate_addresses(list(address.values()))
    return {"characters": list(cards.values()), "relations": list(relations.values()),
            "address": pairs, "scene_pov": list(pov.values()), "address_deduplicated": len(removed)}


def complete_scene_pov(candidates, source):
    """Evidence-labelled fallback only when one focal person clearly dominates narration."""
    present = {p["scene_id"] for p in candidates["scene_pov"]}
    grouped = defaultdict(list)
    for row in source["segments"]:
        grouped[row["scene_id"]].append(row)
    for scene_id, rows in grouped.items():
        if scene_id in present:
            continue
        scores = []
        for card in candidates["characters"]:
            if card.get("entity_kind", "person") != "person":
                continue
            names = {card["label"], *(f["value"] for f in card["facts"] if f["field"] == "alias")}
            hits = [r["id"] for r in rows if any(appears(name, re.sub(
                r'“[^”]*”|"[^"]*"', "", r["text"])) for name in names)]
            scores.append((len(hits), card["id"], hits))
        scores.sort(reverse=True)
        if scores and scores[0][0] >= 2 and (len(scores) < 2 or scores[0][0] >= 2 * scores[1][0]):
            candidates["scene_pov"].append({
                "scene_id": scene_id, "character_id": scores[0][1], "narration": "third_person_limited",
                "confidence": "medium", "evidence": scores[0][2][:3],
                "source": "provisional_literal_narration_frequency_fallback"})
    return candidates


def run(pass_state, source, profile, prompt, *, series, book, volume, initial_registry=()):
    cached = pass_state.result() if pass_state.cached else None
    if cached:
        return cached
    rows = source["segments"]
    by_chapter = defaultdict(list)
    for row in rows:
        by_chapter[row["chapter"]].append(row)
    windows, stats, split_count = [], [], 0
    limit = window_limit(pass_state.ctx)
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
                           enrichment_schema([r["id"] for r in group], [c["id"] for c in registry],
                                             list(dict.fromkeys(r.get("scene_id", "") for r in group))),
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
            from lnab import tracing
            tracing.emit("split", **tracing.coordinates(pass_state, name))
            middle = len(group) // 2
            overlap = min(OVERLAP, max(0, middle - 1))
            extract(group[:middle], name + "a")
            extract(group[middle - overlap:], name + "b")

    for chapter, group in by_chapter.items():
        offset, number = 0, 0
        while offset < len(group):
            number += 1
            # Up to `limit` new segments per window, fewer when native token measurement
            # says it cannot fit; output exhaustion remains a saved split fallback.
            registry = registry_from(windows, initial_registry)
            client = provider_for(pass_state.ctx, profile)
            lo, hi, stop = offset + 1, min(len(group), offset + limit), offset
            while lo <= hi:
                middle = (lo + hi) // 2
                trial = {"source_language": "English", "volume": volume, "earlier_characters": registry,
                         "segments": [segment_payload(r) for r in group[max(0, offset - OVERLAP):middle]]}
                if client.prompt_tokens(prompt, json.dumps(
                        trial, ensure_ascii=False, separators=(",", ":"))) <= client.budget.input:
                    stop, lo = middle, middle + 1
                else:
                    hi = middle - 1
            if stop == offset:
                raise OutputOverflow("Even one E1 segment exceeds the accepted input ceiling")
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
                "rejected_address_pairs": sum(reason.startswith("rejected_address:") for w in windows
                                              for reason in w["rejected"]),
                "address_deduplicated": candidates["address_deduplicated"],
              "warnings": source["warnings"], "unavailable_pages": source["unavailable_pages"]}
    return pass_state.finish(result, counts={"windows": len(windows), "characters": len(candidates["characters"]),
                                             "address_pairs": len(candidates["address"])},
                              seconds=extraction_wall + merged_seconds)
