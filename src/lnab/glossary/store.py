"""Editable private character/address knowledge, preserving every existing entry."""
import html
import hashlib
import copy
import json
import re
from itertools import combinations

import yaml
from pydantic import ValidationError

from lnab.glossary.relationships import RelationshipStore
from lnab.storage import ArtifactConflict, atomic_write, file_hash, json_text
from lnab.translation.contracts import Address, Character, Relation
from lnab.translation.evidence import name_like, normalized, position, real_name_tokens, review_reasons, stable_id, visible
from lnab.translation.rich import marked

FILES = {"characters": "characters.yaml", "address": "address.yaml", "relations": "graph/relations.json"}
MODELS = {"characters": Character, "address": Address, "relations": Relation}


def _hash(path):
    return file_hash(path) if path.is_file() else None


class KnowledgeStore:
    def __init__(self, series, *, snapshot=None, proposed=None):
        self.root = series
        self._snapshot = copy.deepcopy(snapshot)
        self._proposed = proposed

    def snapshot(self):
        """One immutable read view for a chapter's identity and every model window."""
        return KnowledgeStore(self.root, snapshot=self.load(), proposed=self.proposed())

    def load(self, *, include_retired=False, include_rejected=False, overlay=False):
        """overlay=True adds deferred proposals at read time; the files and publish never see them."""
        result = self._load(include_retired=include_retired, include_rejected=include_rejected)
        return self._overlay(result, self.proposed()) if overlay else result

    def proposed(self):
        """Facts/links that publish deferred to review/proposed-updates-*.yaml, as PROPOSED overlay.

        Per source book only the newest file counts (older ones are superseded by a rerun); a book
        covered by the last published run counts only through that run's own file. Facts whose value
        is already on the card in any status (so rejected stays rejected, approved wins) are skipped.
        """
        if self._snapshot is not None:
            return copy.deepcopy(self._proposed or {"facts": {}, "identities": {}})
        plan = {"facts": {}, "identities": {}}
        files = sorted((self.root / "review").glob("proposed-updates-*.yaml"),
                       key=lambda p: (p.stat().st_mtime_ns, p.name))
        if not files:
            return plan
        tracker = self.root / "versions/last-engine.json"
        tracking = json.loads(tracker.read_text()) if tracker.exists() else {}
        loaded = []
        for path in files:
            try:
                data = yaml.safe_load(path.read_text()) or {}
                cards = [Character.model_validate(c).model_dump() for c in data.get("characters", [])]
            except (ValueError, AttributeError, TypeError, yaml.YAMLError) as exc:
                raise ArtifactConflict(f"{path.name}: invalid proposed updates: {exc}") from exc
            loaded.append((path.stem.removeprefix("proposed-updates-"), cards))
        current = {}
        for key, cards in loaded:
            for card in cards:
                for fact in card["facts"]:
                    current[fact["source_book"]] = key
        last = tracking.get("run_key")
        for card in tracking.get("candidates", {}).get("characters", []):
            for fact in card["facts"]:
                current[fact.get("source_book", "")] = last if any(
                    key == last for key, _ in loaded) else None
        raw = {c["id"]: c for c in self._load(include_retired=True, include_rejected=True)["characters"]}
        for key, cards in reversed(loaded):
            for card in cards:
                old = raw.get(card["id"])
                if old is None:
                    continue
                seen = {(f["field"], f["value"]) for f in old["facts"]} | {
                    (f["field"], f["value"]) for f in plan["facts"].get(card["id"], [])}
                for fact in card["facts"]:
                    if (current.get(fact["source_book"]) != key or fact["status"] == "rejected"
                            or (fact["field"], fact["value"]) in seen):
                        continue
                    fact = {**fact, "id": fact["id"] or stable_id("fact", card["id"], fact["field"], fact["value"]),
                            "status": "proposed", "overlay": True}
                    plan["facts"].setdefault(card["id"], []).append(fact)
                    seen.add((fact["field"], fact["value"]))
                link = card["identity"]
                if (link and link["status"] != "rejected" and current.get(link["source_book"]) == key
                        and card["id"] not in plan["identities"] and not old["identity"]
                        and not old["identity_history"] and raw.get(link["persona_of"], {}).get("status") not in {
                            None, "rejected"} and all(k["character_id"] in raw for k in link["known_by"])
                        and (old["entity_kind"] == "persona" or old["status"] != "approved"
                             and old["origin"] != "manual")):
                    plan["identities"][card["id"]] = {
                        "identity": {**link, "status": "proposed"},
                        "entity_kind": "persona", "persona_kind": card["persona_kind"]}
        return plan

    @staticmethod
    def _overlay(result, plan):
        cards = {c["id"]: c for c in result["characters"]}
        for cid, facts in plan["facts"].items():
            if cid in cards:
                have = {(f["field"], f["value"]) for f in cards[cid]["facts"]}
                cards[cid]["facts"] += [copy.deepcopy(f) for f in facts if (f["field"], f["value"]) not in have]
        for cid, link in plan["identities"].items():
            identity = link["identity"]
            if cid in cards and not cards[cid]["identity"] and identity["persona_of"] in cards and all(
                    k["character_id"] in cards for k in identity["known_by"]):
                cards[cid].update(identity=copy.deepcopy(identity), entity_kind=link["entity_kind"],
                                  persona_kind=link["persona_kind"])
        return result

    def _load(self, *, include_retired=False, include_rejected=False):
        if self._snapshot is not None:
            return copy.deepcopy(self._snapshot)
        result = {}
        for kind, name in FILES.items():
            path = self.root / name
            raw = path.read_text() if path.is_file() else ""
            try:
                data = json.loads(raw) if raw.strip() and name.endswith(".json") else yaml.safe_load(raw)
            except (ValueError, yaml.YAMLError) as exc:
                raise ArtifactConflict(f"{name}: invalid editable knowledge syntax: {exc}") from exc
            data = data or []
            if not isinstance(data, list):
                raise ArtifactConflict(f"{name} must be a list; user file was not replaced")
            parsed = []
            for number, row in enumerate(data, 1):
                try:
                    item = MODELS[kind].model_validate(row).model_dump()
                except ValidationError as exc:
                    raise ArtifactConflict(f"{name} entry {number}: {exc}") from exc
                if kind == "characters":
                    for fact in item["facts"]:
                        fact["id"] = fact["id"] or stable_id("fact", item["id"], fact["field"], fact["value"])
                parsed.append(item)
            if len({row["id"] for row in parsed}) != len(parsed):
                raise ArtifactConflict(f"Duplicate IDs in {name}")
            result[kind] = parsed
        ids = {c["id"] for c in result["characters"]}
        links = {c["id"]: c["same_as"] for c in result["characters"] if c["same_as"]}
        for cid in links:
            seen, current = set(), cid
            while current in links:
                if current in seen:
                    raise ArtifactConflict(f"characters.yaml: cyclic same_as at {cid}")
                seen.add(current)
                current = links[current]
                if current not in ids:
                    raise ArtifactConflict(f"characters.yaml: same_as {current!r} is not a character ID")
        for kind in ("relations", "address"):
            if any(r["from_id"] not in ids or r["to_id"] not in ids for r in result[kind]):
                raise ArtifactConflict(f"Unknown character IDs in {FILES[kind]}")
        for card in result["characters"]:
            if card["identity"] and (card["identity"]["persona_of"] not in ids or any(
                    k["character_id"] not in ids for k in card["identity"]["known_by"])):
                raise ArtifactConflict(f"Unknown persona/known_by IDs in characters.yaml: {card['id']}")
        tracker = self.root / "versions/last-engine.json"
        tracking = json.loads(tracker.read_text()) if tracker.exists() else {}
        if not include_retired and tracking.get("retired"):
            active = {}
            for kind, records in result.items():
                retired = {r["id"]: MODELS[kind].model_validate(r).model_dump()
                           for r in tracking["retired"].get(kind, [])}
                active[kind] = [r for r in records if retired.get(r["id"]) != r]
            # A user-directed same_as or retained edge keeps its referenced IDs usable.
            needed = {r[field] for kind in ("address", "relations") for r in active[kind]
                      for field in ("from_id", "to_id")}
            needed |= {r["same_as"] for r in active["characters"] if r["same_as"]}
            needed |= {r["identity"]["persona_of"] for r in active["characters"] if r["identity"]}
            needed |= {k["character_id"] for r in active["characters"] if r["identity"]
                       for k in r["identity"]["known_by"]}
            present = {r["id"] for r in active["characters"]}
            active["characters"] += [r for r in result["characters"] if r["id"] in needed - present]
            result = active
        if include_rejected:
            return result
        result["characters"] = [c for c in result["characters"] if c["status"] != "rejected"]
        ids = {c["id"] for c in result["characters"]}
        for card in result["characters"]:
            card["facts"] = [f for f in card["facts"] if f["status"] != "rejected"]
            if card["same_as"] not in ids:
                card["same_as"] = None
            if card["identity"] and (card["identity"]["status"] == "rejected"
                                     or card["identity"]["persona_of"] not in ids):
                card["identity"] = None
            if card["identity"]:
                card["identity"]["known_by"] = [
                    k for k in card["identity"]["known_by"] if k["character_id"] in ids]
            card["identity_history"] = []  # History is never prompt context.
        for kind in ("address", "relations"):
            result[kind] = [r for r in result[kind] if r["status"] != "rejected"
                            and r["from_id"] in ids and r["to_id"] in ids]
        return result

    def remember_engine(self, candidates, run_key):
        """Backfill the pre-V2.1 engine baseline, never overwrite a newer baseline."""
        path = self.root / "versions/last-engine.json"
        if path.exists():
            old = json.loads(path.read_text())
            if old.get("run_key") == run_key and "candidates" not in old:
                atomic_write(path, json_text({**old, "candidates": candidates}))

    @staticmethod
    def refresh_blocks(raw, name, kind, rows, candidates, baseline):
        """Replace only unchanged, unapproved engine-owned records; retain raw human edits."""
        replacements = {}
        old = {r["id"]: MODELS[kind].model_validate(r).model_dump() for r in baseline}
        fresh = {r["id"]: r for r in candidates}
        for row in rows:
            previous = old.get(row["id"])
            if previous == row and row["id"] in fresh and row.get("origin") == "engine" and (
                    row.get("status") != "approved" and not row.get("same_as")):
                if MODELS[kind].model_validate(fresh[row["id"]]).model_dump() != row:
                    replacements[row["id"]] = fresh[row["id"]]
        if not replacements:
            return raw, set()
        if name.endswith(".yaml"):
            nodes = yaml.compose(raw).value
            lines = raw.splitlines(keepends=True)
            offsets = [0]
            for line in lines:
                offsets.append(offsets[-1] + len(line))
            spans = [(offsets[node.start_mark.line],
                      offsets[nodes[i + 1].start_mark.line] if i + 1 < len(nodes) else len(raw))
                     for i, node in enumerate(nodes)]
        else:
            decoder, offset, spans = json.JSONDecoder(), raw.index("[") + 1, []
            for _ in rows:
                while raw[offset].isspace() or raw[offset] == ",":
                    offset += 1
                start = offset
                _, offset = decoder.raw_decode(raw, offset)
                spans.append((start, offset))
        refreshed = set()
        for row, (start, stop) in reversed(list(zip(rows, spans, strict=True))):
            if row["id"] not in replacements:
                continue
            if name.endswith(".yaml") and "#" in raw[start:stop]:
                continue  # A commented block may contain human work.
            item = replacements[row["id"]]
            text = (yaml.safe_dump([item], allow_unicode=True, sort_keys=False, width=120)
                    if name.endswith(".yaml") else json.dumps(item, ensure_ascii=False, indent=2))
            raw = raw[:start] + text + raw[stop:]
            refreshed.add(row["id"])
        return raw, refreshed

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

    def publish(self, candidates, *, run_key, refresh=False):
        """Append new IDs only. Existing cards, approvals, comments and edits are untouched."""
        if self._snapshot is not None:
            raise ArtifactConflict("A frozen knowledge snapshot is read-only")
        self.recover()
        existing = self.load(include_retired=True, include_rejected=True)
        updates, files = {}, {}
        tracker = self.root / "versions/last-engine.json"
        tracking = json.loads(tracker.read_text()) if tracker.exists() else {}
        previous_run = tracking.get("run_key")
        baseline = tracking.get("candidates", {})
        retired = copy.deepcopy(tracking.get("retired", {}))
        for kind, name in FILES.items():
            path = self.root / name
            rows = {r["id"]: r for r in existing[kind]}
            new = [r for r in candidates[kind] if r["id"] not in rows]
            raw = path.read_text() if path.is_file() else ""
            refreshed = set()
            if refresh and previous_run != run_key:
                raw, refreshed = self.refresh_blocks(
                    raw, name, kind, list(rows.values()), candidates[kind], baseline.get(kind, []))
                prior = {r["id"]: MODELS[kind].model_validate(r).model_dump()
                         for r in baseline.get(kind, [])}
                fresh_ids = {r["id"] for r in candidates[kind]}
                archived = {r["id"]: r for r in retired.get(kind, [])}
                for row in rows.values():
                    if row["id"] not in fresh_ids and row == prior.get(row["id"]) and (
                            row.get("origin") == "engine" and row.get("status") != "approved"
                            and not row.get("same_as")):
                        archived[row["id"]] = row
                for cid in fresh_ids:
                    archived.pop(cid, None)
                retired[kind] = list(archived.values())
            updates[kind] = [r for r in candidates[kind] if r["id"] in rows and r["id"] not in refreshed
                             and {k: v for k, v in r.items() if k != "status"} != {
                                 k: v for k, v in rows[r["id"]].items() if k != "status"}]
            if not new and path.exists() and not refreshed:
                continue
            if not new:
                payload = raw if raw.strip() else "[]\n"
            elif name.endswith(".yaml"):
                # Preserve user comments and all original entries byte-for-byte.
                if not rows:
                    raw = "\n".join(line for line in raw.splitlines() if line.lstrip().startswith("#"))
                payload = raw.rstrip() + ("\n" if raw.strip() else "") + yaml.safe_dump(
                    new, allow_unicode=True, sort_keys=False, width=120)
            elif rows and new:
                end = raw.rfind("]")
                payload = raw[:end].rstrip() + ",\n" + ",\n".join(
                    json.dumps(r, ensure_ascii=False, indent=2) for r in new) + "\n]" + raw[end + 1:]
            elif not rows:
                payload = json_text(new)
            else:
                payload = raw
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
        if previous_run != run_key:
            atomic_write(tracker, json_text({"run_key": run_key, "candidates": candidates, "retired": retired}))
        final = self.load()
        RelationshipStore(self.root).sync(final["characters"], final["relations"])
        return final

    def visible(self, index, target, *, book, volume, names_until=None, overlay=False):
        if names_until and (index[names_until]["chapter"] != index[target]["chapter"] or (
                index[names_until].get("scene_id") and index[target].get("scene_id") and
                index[names_until]["scene_id"] != index[target]["scene_id"])):
            names_until = target
        knowledge = self.load(overlay=overlay)
        by_id = {c["id"]: c for c in knowledge["characters"]}
        def canonical(cid):
            original = cid
            while by_id[cid]["same_as"]:
                cid = by_id[cid]["same_as"]
            if not visible(by_id[cid], index, names_until or target,
                           book=book, volume=volume, trusted=True):
                return original  # An explicit link must not reveal a later-volume label.
            return cid
        authorized_ids = {r[field] for kind in ("address", "relations") for r in knowledge[kind]
                          if (r["status"] == "approved" or r["origin"] == "manual")
                          and visible(r, index, names_until or target, book=book, volume=volume)
                          for field in ("from_id", "to_id")}
        cards = {}
        for card in knowledge["characters"]:
            if not visible(card, index, names_until or target, book=book, volume=volume, trusted=True):
                continue
            trusted = card["status"] == "approved"
            # An overlaid proposal never inherits a card's approval, so it stays reveal-gated.
            facts = [f for f in card["facts"] if visible(
                f, index, target, book=book, volume=volume, trusted=trusted and not f.get("overlay"))]
            names = [f for f in card["facts"] if f["field"] in {"name", "alias"}
                     and name_like(f["value"]) and (f["field"] == "name" or trusted and not f.get("overlay") or
                      f["origin"] == "manual" or f["confidence"] == "high" or
                      f["alias_kind"] in {"nickname", "vocative"}) and visible(
                          f, index, target if f["reveal"] else names_until or target,
                          book=book, volume=volume, trusted=trusted and not f.get("overlay"))]
            if (trusted or card["origin"] == "manual" or card["id"] in authorized_ids) and visible(
                    card, index, names_until or target, book=book, volume=volume, trusted=True):
                names = [{"value": card["label"], "known_at": "", "evidence": []}, *names]
            if not names:
                continue
            # Keep facts time-versioned; exact duplicates are omitted in compact prompts.
            compact, seen = [], set()
            for fact in sorted(facts, key=lambda f: (f["valid_from"]["volume"],
                                                   f["valid_from"]["chapter"], f["known_at"])):
                key = (fact["field"], fact["value"])
                if key not in seen:
                    compact.append({**{k: fact[k] for k in (
                        "field", "value", "evidence", "known_at", "confidence", "status", "valid_from")},
                        "review_required": review_reasons(fact, index, book=book)})
                    if canonical(card["id"]) != card["id"]:
                        compact[-1]["context_label"] = "APPROVED" if trusted else "PROVISIONAL"
                    seen.add(key)
            cid = canonical(card["id"])
            view = cards.setdefault(cid, {"id": cid, "label": by_id[cid]["label"], "status": by_id[cid]["status"],
                           "context_label": "APPROVED" if by_id[cid]["status"] == "approved" else "PROVISIONAL",
                           "entity_kind": by_id[cid]["entity_kind"], "persona_kind": by_id[cid]["persona_kind"],
                           "names": [], "facts": []})
            view["names"].extend({
                "value": f["value"], "evidence": f["evidence"],
                "known_at": "" if trusted and not f.get("overlay") or f.get("origin") == "manual" or
                f.get("valid_from", {}).get("volume", volume) < volume else f["known_at"],
                "reveal": f.get("reveal", False), "alias_kind": f.get("alias_kind", "explicit"),
                "confidence": f.get("confidence", "high")}
                for f in names)
            view["facts"].extend(compact)
            # A persona is distinct from its person. Reader revelations and
            # character knowledge are independently gated; neither auto-merges IDs.
            identity = card["identity"]
            identity_cutoff = target if not identity or identity["is_reveal"] else names_until or target
            if identity and visible(identity, index, identity_cutoff, book=book, volume=volume) and (
                    identity["valid_from"]["volume"] < volume or identity["revealed_at"] in index
                    and position(index, identity["revealed_at"]) <= position(index, identity_cutoff)):
                view["identity"] = {**identity, "known_by": [
                    k for k in identity["known_by"] if identity["valid_from"]["volume"] < volume or
                    k["from_when"] in index and (
                        index[k["from_when"]]["chapter"], index[k["from_when"]]["ordinal"]) <= (
                            index[target]["chapter"], index[target]["ordinal"])]}
        for card in cards.values():
            names = {}
            for name in sorted(card["names"], key=lambda n: position(index, n["known_at"])
                               if n["known_at"] in index else (-1, -1)):
                names.setdefault(normalized(name["value"]), name)
            card["names"] = list(names.values())
        ids = set(cards)
        def edges(kind):
            return [{**r, "from_id": canonical(r["from_id"]), "to_id": canonical(r["to_id"]),
                     "review_required": review_reasons(r, index, book=book)}
                    for r in knowledge[kind] if canonical(r["from_id"]) in ids and canonical(r["to_id"]) in ids
                    and visible(r, index, target, book=book, volume=volume)]
        address = edges("address")
        def pair_key(r):
            return (r["from_id"], r["to_id"], normalized(r["condition"]),
                    r["persona_id"], r["knowledge_condition"])
        approved = {pair_key(r) for r in address if r["status"] == "approved"}
        address = [r for r in address if r["status"] == "approved" or (
            pair_key(r)) not in approved]
        return {"characters": list(cards.values()), "address": address, "relations": edges("relations")}

    def hash_mismatches(self, index, *, book):
        knowledge = self.load()
        records = [f for c in knowledge["characters"] for f in c["facts"]]
        records += knowledge["address"] + knowledge["relations"]
        return [{"id": r["id"], "reason": "evidence_hash_mismatch"} for r in records
                if review_reasons(r, index, book=book)]

    def duplicates(self, index=None):
        cards = self.load()["characters"]
        result = []
        for first, second in combinations(cards, 2):
            a_identity, b_identity = first["identity"], second["identity"]
            if (a_identity and b_identity and a_identity["status"] == b_identity["status"] == "approved"
                    and a_identity["persona_of"] != b_identity["persona_of"]):
                continue  # Explicitly approved different owners cannot be duplicate personas.
            def surfaces(card):
                return {normalized(value) for value in [card["label"], *(f["value"] for f in card["facts"]
                        if f["field"] in {"name", "alias"})] if real_name_tokens(value)}
            a, b = surfaces(first), surfaces(second)
            shared = a & b
            tokens = any(real_name_tokens(x) & real_name_tokens(y)
                         for x in a for y in b)
            # A short form or one-letter typo is only a review candidate, never
            # an identity assertion or an automatically usable alias.
            identity_evidence = []
            if index is not None:
                for sid, row in index.items():
                    text = normalized(row["text"])
                    if any(re.search(r"(?<!\w)" + re.escape(x) + r"\s+(?:is|was|is actually|was actually|"
                                     r"is really|was really|is called|was called|is known as)\s+" +
                                     re.escape(y) + r"(?!\w|'s\b)", text)
                           for x, y in [*((x, y) for x in a for y in b),
                                        *((y, x) for x in a for y in b)]):
                        identity_evidence.append(sid)
            if not shared and not tokens:
                continue
            result.append({"ids": [first["id"], second["id"]],
                           "labels": [first["label"], second["label"]],
                            "reason": "shared name/alias" if shared else "overlapping name tokens",
                           "evidence": list(dict.fromkeys(
                               [*identity_evidence[:2], *first["mentions"][:2], *second["mentions"][:2],
                                *(sid for c in (first, second) for f in c["facts"]
                                  if f["field"] in {"name", "alias"} for sid in f["evidence"][:1])]))[:6]})
        return result

    def review(self, index, *, book, volume, identity_proposals=()):
        knowledge = self.load()
        lines = ["# Character review", "",
                 "Whole extracted-volume review; may contain later revelations. "
                  "Edit characters.yaml / address.yaml directly and set status: approved.",
                  "Human edits and approvals are never overwritten. Explicit regeneration refreshes "
                  "only unchanged engine proposals, preserving old bytes in versions/files/. "
                   "Other proposed updates are separate files in this directory.", ""]
        lines += ["## Approved entries first", ""]
        for card in knowledge["characters"]:
            if card["status"] == "approved":
                policy = "; ".join(f"{f['field']}: {f['value']}" for f in card["facts"]
                                   if f["status"] == "approved" and f["field"] in {
                                       "gender", "age", "role", "pov", "narration_default",
                                       "narration_avoid", "inner_self", "speech_cue"})
                lines += [f"- **{html.escape(card['label'])}** (`{card['id']}`) — {html.escape(policy)}"]
        lines.append("")
        duplicates = self.duplicates(index)
        mismatches = self.hash_mismatches(index, book=book)
        lines += ["## Possible duplicate IDs — review only",
                  "Set `same_as: target_id` on the duplicate card to explicitly link identities. "
                  "No candidate is merged automatically; source records and evidence are retained."]
        for pair in duplicates:
            lines.append(f"- `{pair['ids'][0]}` / `{pair['ids'][1]}`: "
                         f"{html.escape(' / '.join(pair['labels']))}; {pair['reason']}; "
                         f"evidence: {', '.join(pair['evidence']) or 'manual labels; no source evidence'}")
        if not duplicates:
            lines.append("- No duplicate candidates found by the conservative name-overlap check.")
        lines += ["", "## Source hash review flags"]
        lines += [f"- `{item['id']}`: {item['reason']}" for item in mismatches] or ["- None."]
        lines.append("")
        lines += ["## E1b volume consolidation — proposals only",
                   "These suggestions are NOT applied. Review evidence before editing same_as or aliases."]
        active_cards = {c["id"]: c for c in knowledge["characters"]}
        rejected_proposals = []
        for proposal in identity_proposals:
            first = active_cards.get(proposal["from_id"])
            second = active_cards.get(proposal["to_id"])
            reason = ""
            if not first or not second:
                reason = "references rejected or inactive knowledge"
            elif proposal["kind"] == "same_as" and first["entity_kind"] != second["entity_kind"]:
                reason = "person and persona are distinct records, not same_as"
            elif proposal["kind"] == "persona_of" and first["identity"] and first["identity"]["status"] == "approved":
                reason = ("contradicts approved persona owner" if first["identity"]["persona_of"] != second["id"]
                          else "superseded by the explicit approved manual link")
            if reason:
                rejected_proposals.append({**proposal, "status": "rejected", "rejection_reason": reason})
                continue
            lines.append(f"- {proposal['kind']}: `{proposal['from_id']}` → `{proposal['to_id']}` "
                         f"{html.escape(proposal['value'])}; {html.escape(proposal['reason'])}; "
                         f"evidence: {', '.join(proposal['evidence'])}")
        if not identity_proposals:
            lines.append("- No supported consolidation proposals.")
        if rejected_proposals:
            path = self.root / "review/rejected-consolidation.json"
            payload = json_text(rejected_proposals)
            if not path.exists() or path.read_text() != payload:
                atomic_write(path, payload)
            lines.append("- Rejected/superseded engine suggestions are retained separately in rejected-consolidation.json.")
        lines += ["", "## Personas — approved or provisional identity metadata"]
        for card in knowledge["characters"]:
            if card["entity_kind"] == "persona":
                identity = card["identity"] or {}
                lines.append(f"- `{card['id']}` {html.escape(card['label'])} "
                             f"({card['persona_kind']}; {card['status']}): "
                             f"persona_of `{identity.get('persona_of', 'unknown')}`; "
                             f"revealed_at {identity.get('revealed_at', 'unknown')}; "
                             f"known_by {html.escape(json.dumps(identity.get('known_by', [])))}; "
                             f"evidence {', '.join(identity.get('evidence', []))}")
        lines.append("")
        scored = []
        for card in knowledge["characters"]:
            names = {f["value"] for f in card["facts"] if f["field"] in {"name", "alias"}
                     and name_like(f["value"])}
            names.add(card["label"])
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
        for count, card in sorted(scored, key=lambda pair: (
                pair[1]["status"] != "approved", -pair[0], pair[1]["id"])):
            facts = card["facts"]
            lines += [f"## {esc(card['label'])} — {count} name mentions",
                       f"`{card['id']}` · **{card['status']}** · same_as: {card['same_as'] or 'null'}"]
            evidence_ids = list(dict.fromkeys([*card["mentions"],
                *(sid for fact in facts for sid in fact["evidence"])]))
            excerpts = [index[sid] for sid in evidence_ids if sid in index]
            if excerpts:
                excerpt = next((r for r in excerpts if r.get("styles")), excerpts[0])
                lines += [f"- **Inline source evidence ({excerpt['id']}):**",
                          "> " + html.escape(marked(excerpt)).replace("\n", "\n> ")]
            for label, fields in (
                    ("Aliases / possible typos", {"alias", "possible_typo"}),
                    ("Gender / age / role / POV", {"gender", "age", "role", "pov"}),
                    ("Narration proposal", {"narration_default", "narration_alternate", "narration_avoid"}),
                    ("Open questions", {"question"})):
                selected, seen = [], set()
                for fact in facts:
                    key = (fact["field"], fact["value"])
                    if fact["field"] in fields and key not in seen and (
                            fact["field"] not in {"alias", "possible_typo"} or name_like(fact["value"])):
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
                "duplicate_candidates": len(duplicates), "hash_mismatch_review": len(mismatches),
                "address_pairs": len(knowledge["address"]),
                "aliases": len({(c["id"], f["value"]) for c in knowledge["characters"]
                                for f in c["facts"] if f["field"] == "alias"}),
                "zero_alias_characters": sum(not any(f["field"] == "alias" for f in c["facts"])
                                              for c in knowledge["characters"]),
                "personas": sum(c["entity_kind"] == "persona" for c in knowledge["characters"]),
                "groups": sum(c["entity_kind"] == "group" for c in knowledge["characters"]),
                "persona_links": [{"id": c["id"], "label": c["label"], **c["identity"]}
                                  for c in knowledge["characters"] if c["identity"]],
                "proposed_characters": sum(c["status"] == "proposed" for c in knowledge["characters"]),
                         "proposed_address_pairs": sum(c["status"] == "proposed" for c in knowledge["address"])}

    def approved_summary(self, volume):
        """Private one-page policy summary; never translates source or grants approval."""
        data = self.load()
        cards = {c["id"]: c for c in data["characters"]}
        lines = ["# Approved address and narration", "", f"Volume: {volume}", "",
                 "Only explicit manual approvals; no chapter approval.", "",
                 "| Person | Narration / inner self | Avoid |", "| --- | --- | --- |"]
        for card in cards.values():
            if (card["entity_kind"] != "person" or card["status"] != "approved"
                    or card["valid_from"]["volume"] != volume):
                continue
            def values(fields):
                return "; ".join(dict.fromkeys(f["value"] for f in card["facts"] if f["field"] in fields
                                               and f["status"] == "approved"))
            lines.append(f"| {card['label']} | {values({'narration_default', 'inner_self'})} | "
                         f"{values({'narration_avoid'})} |")
        lines += ["", "| Speaker → addressee | Self / other |",
                  "| --- | --- |"]
        for pair in data["address"]:
            if pair["status"] == "approved" and pair["valid_from"]["volume"] == volume:
                lines.append(f"| {cards[pair['from_id']]['label']} → {cards[pair['to_id']]['label']} | "
                             f"{pair['self_term']} / {pair['other_term']} |")
        path = self.root / "review/approved-address-narration.md"
        text = "\n".join(lines) + "\n"
        if not path.exists() or path.read_text() != text:
            atomic_write(path, text)
        return str(path)
