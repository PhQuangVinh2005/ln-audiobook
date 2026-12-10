"""Editable private character/address knowledge, preserving every existing entry."""
import html
import hashlib
import copy
import json
import re

import yaml

from lnab.glossary.relationships import RelationshipStore
from lnab.storage import ArtifactConflict, atomic_write, file_hash, json_text
from lnab.translation.contracts import Address, Character, Relation
from lnab.translation.evidence import position, visible

FILES = {"characters": "characters.yaml", "address": "address.yaml", "relations": "graph/relations.json"}
MODELS = {"characters": Character, "address": Address, "relations": Relation}


def _hash(path):
    return file_hash(path) if path.is_file() else None


class KnowledgeStore:
    def __init__(self, series, *, snapshot=None):
        self.root = series
        self._snapshot = copy.deepcopy(snapshot)

    def snapshot(self):
        """One immutable read view for a chapter's identity and every model window."""
        return KnowledgeStore(self.root, snapshot=self.load())

    def load(self):
        if self._snapshot is not None:
            return copy.deepcopy(self._snapshot)
        result = {}
        for kind, name in FILES.items():
            path = self.root / name
            raw = path.read_text() if path.is_file() else ""
            data = json.loads(raw) if raw.strip() and name.endswith(".json") else yaml.safe_load(raw)
            data = data or []
            if not isinstance(data, list):
                raise ArtifactConflict(f"{name} must be a list; user file was not replaced")
            parsed = [MODELS[kind].model_validate(row).model_dump() for row in data]
            if len({row["id"] for row in parsed}) != len(parsed):
                raise ArtifactConflict(f"Duplicate IDs in {name}")
            result[kind] = parsed
        ids = {c["id"] for c in result["characters"]}
        for kind in ("relations", "address"):
            if any(r["from_id"] not in ids or r["to_id"] not in ids for r in result[kind]):
                raise ArtifactConflict(f"Unknown character IDs in {FILES[kind]}")
        return result

    def recover(self):
        path = self.root / "versions/publication.json"
        if not path.exists():
            return
        plan = json.loads(path.read_text())
        if plan["status"] == "done":
            return
        # Validate the entire batch before writing even one remaining file.
        for name, entry in plan["files"].items():
            current = _hash(self.root / name)
            if current not in (entry["before"], entry["after"]):
                raise ArtifactConflict(f"Edited during knowledge publication: {name}; nothing overwritten")
        for name, entry in plan["files"].items():
            destination = self.root / name
            if _hash(destination) == entry["after"]:
                continue
            if destination.exists():
                archive = self.root / "versions/files" / entry["before"]
                if not archive.exists():
                    atomic_write(archive, destination.read_bytes())
                elif _hash(archive) != entry["before"]:
                    raise ArtifactConflict("Knowledge archive was edited")
            atomic_write(destination, entry["payload"])
        plan["status"] = "done"
        atomic_write(path, json_text(plan))

    def publish(self, candidates, *, run_key):
        """Append new IDs only. Existing cards, approvals, comments and edits are untouched."""
        if self._snapshot is not None:
            raise ArtifactConflict("A frozen knowledge snapshot is read-only")
        self.recover()
        existing = self.load()
        updates, files = {}, {}
        tracker = self.root / "versions/last-engine.json"
        previous_run = json.loads(tracker.read_text())["run_key"] if tracker.exists() else None
        for kind, name in FILES.items():
            path = self.root / name
            rows = {r["id"]: r for r in existing[kind]}
            new = [r for r in candidates[kind] if r["id"] not in rows]
            updates[kind] = [r for r in candidates[kind] if r["id"] in rows
                             and {k: v for k, v in r.items() if k != "status"} != {
                                 k: v for k, v in rows[r["id"]].items() if k != "status"}]
            if not new and path.exists():
                continue
            raw = path.read_text() if path.is_file() else ""
            if name.endswith(".yaml"):
                # Preserve user comments and all original entries byte-for-byte.
                if not rows:
                    raw = "\n".join(line for line in raw.splitlines() if line.lstrip().startswith("#"))
                payload = raw.rstrip() + ("\n" if raw.strip() else "") + yaml.safe_dump(
                    new, allow_unicode=True, sort_keys=False, width=120)
            elif rows:
                end = raw.rfind("]")
                payload = raw[:end].rstrip() + ",\n" + ",\n".join(
                    json.dumps(r, ensure_ascii=False, indent=2) for r in new) + "\n]" + raw[end + 1:]
            else:
                payload = json_text(new)
            parsed = json.loads(payload) if name.endswith(".json") else yaml.safe_load(payload)
            # Reject unusual edited YAML layouts before preparing any publication.
            if not isinstance(parsed, list) or len(parsed) != len(rows) + len(new):
                raise ArtifactConflict(f"Cannot safely append to edited {name}; existing bytes retained")
            for item in parsed:
                MODELS[kind].model_validate(item)
            files[name] = {"before": _hash(path), "after": hashlib.sha256(payload.encode()).hexdigest(),
                           "payload": payload}
        if files:
            plan = {"status": "pending", "run_key": run_key, "files": files}
            atomic_write(self.root / "versions/publication.json", json_text(plan))
            self.recover()
        update_path = self.root / "review" / f"proposed-updates-{run_key}.yaml"
        if any(updates.values()) and previous_run != run_key:
            payload = yaml.safe_dump(updates, allow_unicode=True, sort_keys=False)
            if not update_path.exists():
                atomic_write(update_path, payload)
            # A review file may itself be user-edited; never replace it.
        final = self.load()
        RelationshipStore(self.root).sync(final["characters"], final["relations"])
        if previous_run != run_key:
            atomic_write(tracker, json_text({"run_key": run_key}))
        return final

    def visible(self, index, target, *, book, volume, names_until=None):
        knowledge = self.load()
        cards = []
        for card in knowledge["characters"]:
            facts = [f for f in card["facts"] if visible(f, index, target, book=book, volume=volume)]
            names = [f for f in card["facts"] if f["field"] in {"name", "alias"} and visible(
                f, index, names_until or target, book=book, volume=volume)]
            if not names:
                continue
            # Keep facts time-versioned; exact duplicates are omitted in compact prompts.
            compact, seen = [], set()
            for fact in sorted(facts, key=lambda f: position(index, f["known_at"])):
                key = (fact["field"], fact["value"])
                if key not in seen:
                    compact.append({k: fact[k] for k in ("field", "value", "evidence", "known_at", "confidence")})
                    seen.add(key)
            cards.append({"id": card["id"], "status": card["status"],
                          "context_label": "APPROVED" if card["status"] == "approved" else "PROVISIONAL",
                          "names": [{k: f[k] for k in ("value", "known_at", "evidence")} for f in names],
                          "facts": compact})
        ids = {card["id"] for card in cards}
        address = [r for r in knowledge["address"] if r["from_id"] in ids and r["to_id"] in ids
                   and visible(r, index, target, book=book, volume=volume)]
        approved = {(r["from_id"], r["to_id"]) for r in address if r["status"] == "approved"}
        address = [r for r in address if r["status"] == "approved" or (
            r["from_id"], r["to_id"]) not in approved]
        relations = [r for r in knowledge["relations"] if r["from_id"] in ids and r["to_id"] in ids
                     and visible(r, index, target, book=book, volume=volume)]
        return {"characters": cards, "address": address, "relations": relations}

    def review(self, index, *, book, volume):
        knowledge = self.load()
        lines = ["# Character review", "",
                 "Whole extracted-volume review; may contain later revelations. "
                 "Edit characters.yaml / address.yaml directly and set status: approved.",
                 "Existing entries are never overwritten on rerun. Proposed updates, if any, "
                 "are separate files in this directory.", ""]
        scored = []
        for card in knowledge["characters"]:
            names = {f["value"] for f in card["facts"] if f["field"] in {"name", "alias"}}
            count = 0
            for row in index.values():
                spans = sorted({(match.start(), match.end()) for name in names for match in re.finditer(
                    r"(?<!\w)" + re.escape(name) + r"(?!\w)", row["text"], re.I)},
                    key=lambda pair: (pair[0], -pair[1]))
                end = -1
                for begin, stop in spans:
                    if begin >= end:
                        count += 1
                        end = stop
            scored.append((count, card))
        labels = {card["id"]: card["label"] for card in knowledge["characters"]}
        def esc(value):
            return html.escape(str(value)).replace("\n", " ")
        for count, card in sorted(scored, key=lambda pair: (-pair[0], pair[1]["id"]))[:25]:
            facts = card["facts"]
            lines += [f"## {esc(card['label'])} — {count} name mentions",
                      f"`{card['id']}` · **{card['status']}**"]
            for label, fields in (
                    ("Aliases / possible typos", {"alias", "possible_typo"}),
                    ("Gender / age / role / POV", {"gender", "age", "role", "pov"}),
                    ("Narration proposal", {"narration_default", "narration_alternate", "narration_avoid"}),
                    ("Open questions", {"question"})):
                selected, seen = [], set()
                for fact in facts:
                    key = (fact["field"], fact["value"])
                    if fact["field"] in fields and key not in seen:
                        selected.append(f"{fact['field']}: {esc(fact['value'])} "
                                        f"({', '.join(fact['evidence'][:2])})")
                        seen.add(key)
                lines.append(f"- **{label}:** " + ("; ".join(selected[:8]) or "unknown / review needed"))
            pairs = [p for p in knowledge["address"] if card["id"] in (p["from_id"], p["to_id"])]
            lines.append("- **Directional address proposals:**")
            for pair in pairs[:8]:
                lines.append(f"  - `{pair['id']}` {esc(labels[pair['from_id']])} → "
                             f"{esc(labels[pair['to_id']])}: "
                             f"**{esc(pair['self_term'])} / {esc(pair['other_term'])}** "
                             f"({esc(pair['condition'])}; {pair['status']}; "
                             f"{', '.join(pair['evidence'][:2])})")
            if not pairs:
                lines.append("  - unresolved; no supported proposal")
            lines += [""]
        payload = "\n".join(lines)
        path = self.root / "review/characters.md"
        tracker = self.root / "versions/review-hash.json"
        tracking = json.loads(tracker.read_text()) if tracker.exists() else {}
        previous = tracking.get("hash")
        if tracking.get("pending") and _hash(path) == tracking["pending"]:
            previous = tracking["pending"]
            atomic_write(tracker, json_text({"hash": previous}))
        if path.exists() and _hash(path) != previous:
            raise ArtifactConflict("Character review file was edited; retained without overwrite")
        if not path.exists() or path.read_text() != payload:
            digest = hashlib.sha256(payload.encode()).hexdigest()
            atomic_write(tracker, json_text({"hash": previous, "pending": digest}))
            atomic_write(path, payload)
            atomic_write(tracker, json_text({"hash": _hash(path)}))
        return {"path": str(path), "characters": len(knowledge["characters"]),
                "address_pairs": len(knowledge["address"]),
                "proposed_characters": sum(c["status"] == "proposed" for c in knowledge["characters"]),
                "proposed_address_pairs": sum(c["status"] == "proposed" for c in knowledge["address"])}
