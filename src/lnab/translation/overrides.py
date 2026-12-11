"""Explicit private manual P2 edits, never model input or model-score credit."""
import copy
import yaml

from lnab.storage import ArtifactConflict, data_hash
from lnab.translation.rich import SPAN_TYPES, spans


def load(path, *, book, volume, index):
    if not path.exists():
        return []
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("entries"), list):
        raise ArtifactConflict("Invalid manual P2 overrides file")
    result, seen = [], set()
    for row in data["entries"]:
        if row.get("book") != book or row.get("volume") != volume:
            continue
        if row.get("origin") != "manual" or row.get("status") != "approved":
            raise ArtifactConflict("P2 overrides require explicit manual approval")
        if row.get("id") not in index or row["id"] in seen:
            raise ArtifactConflict("Unknown/duplicate manual override segment")
        seen.add(row["id"])
        changes = row.get("set", {})
        if not changes or set(changes) - {"kind", "speaker", "addressee", "channel", "span_type"}:
            raise ArtifactConflict("Unsupported manual override fields")
        if changes.get("span_type") and changes["span_type"] not in SPAN_TYPES:
            raise ArtifactConflict("Unknown manual span type")
        result.append(row)
    return result


def apply(rows, entries, index, knowledge):
    from lnab.translation.analysis import validate_participants
    result = copy.deepcopy(rows)
    by_id = {r["id"]: r for r in result}
    for entry in entries:
        if entry["id"] not in by_id:
            continue
        row = by_id[entry["id"]]
        changes = dict(entry["set"])
        span_type = changes.pop("span_type", None)
        row.update(changes)
        if span_type:
            row["span_labels"] = {s["id"]: span_type for s in spans(index[row["id"]])}
            row["span_speakers"] = {s["id"]: row["speaker"] for s in spans(index[row["id"]])}
        validate_participants(row, knowledge)
        row["manual_override"] = {"origin": "manual", "status": "approved", "sha256": data_hash(entry),
                                  "reason": entry.get("reason", ""), "model_score_credit": False}
        row["warnings"].append("approved_manual_override")
    return result
