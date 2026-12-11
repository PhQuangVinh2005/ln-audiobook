"""Private user-authored attribution gold. Never imported by inference stages."""
import json

import yaml

from lnab.storage import ArtifactConflict, atomic_write, data_hash, json_text
from lnab.translation.evidence import normalized


def create(path, baseline, sample_ids, corrections, exclusions=(), *, equivalences=None):
    """Remaining sample items retain the user's accepted baseline predictions."""
    items = []
    for sid in sample_ids:
        if sid in exclusions:
            continue
        if sid not in baseline:
            raise ArtifactConflict(f"Gold references missing baseline segment {sid}")
        row = baseline[sid]
        expected = {k: row[k] for k in ("kind", "speaker", "addressee")}
        expected.update(corrections.get(sid, {}))
        items.append({"id": sid, **expected, "source": "user_correction" if sid in corrections
                      else "user_accepted_baseline"})
    if set(corrections) - set(sample_ids):
        raise ArtifactConflict("Corrections contain IDs outside the original review sample")
    payload = {"version": 1, "scope": "private user regression; not a promotion threshold",
               "excluded": list(exclusions), "items": items,
               "equivalences": equivalences or {}, "baseline_hash": data_hash(baseline)}
    if path.exists():
        if yaml.safe_load(path.read_text()) != payload:
            raise ArtifactConflict("Existing user gold differs; retained without overwrite")
    else:
        atomic_write(path, yaml.safe_dump(payload, allow_unicode=True, sort_keys=False))
    return payload


def evaluate(gold_path, predictions, characters=()):
    gold = yaml.safe_load(gold_path.read_text())
    cards = {c["id"]: c for c in characters}
    canonical, id_links = {}, []
    for cid, card in cards.items():
        seen, target = set(), cid
        while cards.get(target, {}).get("same_as"):
            if target in seen:
                raise ArtifactConflict("Cyclic same_as in evaluation knowledge")
            seen.add(target)
            target = cards[target]["same_as"]
        canonical[cid] = target
    # Evaluation-only recovery of retired short-name IDs. An unambiguous
    # evidence-backed high-confidence alias is needed; no fuzzy name matching.
    for cid, card in cards.items():
        matches = [other["id"] for other in characters if other["id"] != cid and any(
            f["field"] == "alias" and normalized(f["value"]) == normalized(card["label"]) and
            f.get("confidence") == "high" and f.get("evidence") for f in other["facts"])]
        roots = {canonical[m] for m in matches}
        if len(roots) == 1 and canonical[cid] == cid:
            target = next(iter(roots))
            if not any(normalized(f["value"]) == normalized(cards[target]["label"]) and f["field"] == "alias"
                       for f in card["facts"]):
                canonical[cid] = target
                id_links.append({"from": cid, "to": target, "basis": "unique_high_confidence_alias"})

    def canon(cid):
        seen = set()
        while cid in canonical and canonical[cid] != cid:
            if cid in seen:
                return cid
            seen.add(cid)
            cid = canonical[cid]
        return cid

    def matches(expected, actual, row, field):
        if expected == actual:
            return True
        if expected and actual and canon(expected) == canon(actual):
            return True
        equivalence = gold.get("equivalences", {}).get(expected, {})
        if actual in equivalence.get("ids", []):
            return True
        card = cards.get(actual)
        labels = [card["label"]] if card else []
        if card:
            labels += [f["value"] for f in card["facts"] if f["field"] in {"name", "alias"}]
        if any(normalized(label) in {normalized(v) for v in equivalence.get("labels", [])} for label in labels):
            return True
        if actual == "unlisted":
            detail = normalized(row.get(f"{field}_description", ""))
            return any(normalized(v) in detail for v in equivalence.get("unlisted_contains", []))
        if card and card.get("identity") and card["identity"]["persona_of"] == expected:
            return any(normalized(v) in normalized(card["label"])
                       for v in equivalence.get("persona_contains", []))
        return False

    outcomes = []
    for item in gold["items"]:
        row = predictions.get(item["id"], {})
        speaker = matches(item["speaker"], row.get("speaker"), row, "speaker")
        addressee = matches(item["addressee"], row.get("addressee"), row, "addressee")
        kind = item["kind"] == row.get("kind")
        channel = "channel" not in item or item["channel"] == row.get("channel")
        outcomes.append({"id": item["id"], "attribution_correct": speaker and addressee,
                         "kind_correct": kind, "channel_correct": channel,
                         "fully_correct": speaker and addressee and kind and channel})
    correct = sum(o["attribution_correct"] for o in outcomes)
    full = sum(o["fully_correct"] for o in outcomes)
    by_chapter = {}
    for chapter in sorted({r["id"].split("-")[0] for r in outcomes}):
        rows = [r for r in outcomes if r["id"].startswith(chapter + "-")]
        by_chapter[chapter] = {"correct": sum(r["attribution_correct"] for r in rows), "total": len(rows)}
    return {"gold_sha256": data_hash(gold), "correct": correct, "total": len(outcomes),
            "accuracy": correct / len(outcomes) if outcomes else None,
            "fully_correct": full, "full_accuracy": full / len(outcomes) if outcomes else None,
            "by_chapter": by_chapter, "outcomes": outcomes,
            "evaluation_id_links": id_links,
            "meaning": "Fixed user-regression agreement, not held-out accuracy or approval"}


def load_predictions(book):
    import sqlite3
    result = {}
    with sqlite3.connect(book / "state.db") as db:
        for (raw,) in db.execute("SELECT result_json FROM jobs WHERE stage='p2_analysis' AND status='DONE'"):
            paths = json.loads(raw)["outputs"]
            relative = next(p for p in paths if p.endswith("/result.json"))
            saved = json.loads((book / relative).read_text())
            for row in saved.get("unoverridden_segments", saved["segments"]):
                result[row["id"]] = row
    return result


def save_comparison(path, value):
    atomic_write(path, json_text(value))
