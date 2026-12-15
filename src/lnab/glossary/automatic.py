"""Private adaptive terminology, precedence, lemma matching and segment dependencies."""
import copy
import hashlib
import re

import yaml

from lnab import tracing
from lnab.cache import StaleWork
from lnab.storage import ArtifactConflict, atomic_write, data_hash

CATEGORIES = ("software", "brand", "system", "command", "skill", "screen_text",
              "concept", "nickname", "insult")
KEEP = {"software", "brand", "system", "command", "skill", "screen_text"}
IDENTIFIER_CATEGORIES = {"software", "brand", "system"}
FIELDS = ("id", "source", "category", "sense", "vi", "keep_english", "match",
          "forbidden", "first_seen", "evidence", "status", "version", "history")


def attribution_style(root):
    """Terminology policy must not change the legacy E1/P2 style bytes/hash."""
    raw = (root/"config/style.yaml").read_text()
    return re.sub(r"(?m)^glossary_policy:[ \t]*\n(?:(?:[ \t].*|[ \t]*)\n?)*", "", raw, count=1)


def attribution_style_hash(root):
    return hashlib.sha256(attribution_style(root).encode()).hexdigest()


def category_policy(root):
    policy = yaml.safe_load((root/"config/style.yaml").read_text()).get("glossary_policy")
    if not policy or set(policy["categories"]) != set(CATEGORIES):
        raise ValueError("Complete generic glossary category policy is required")
    return policy


def stem(word):
    """Conservative English inflection/derivation key; never generates source text."""
    word = word.casefold()
    if len(word) <= 3:
        return word
    if word.endswith(("ies", "ied")):
        word = word[:-3]+"y"
    elif word.endswith("ion"):
        word = word[:-3]
    elif word.endswith(("ing", "ed")):
        word = re.sub(r"(?:ing|ed)$", "", word)
        if len(word) > 3 and word[-1:] == word[-2:-1] and word[-1:] not in "aeiou":
            word = word[:-1]
    elif word.endswith(("sses", "ches", "shes", "xes", "zes")):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith("ss"):
        word = word[:-1]
    return word[:-1] if len(word) > 3 and word.endswith("e") else word


def words(text):
    return list(re.finditer(r"[^\W_]+(?:['’-][^\W_]+)*", text, re.UNICODE))


def forms_key(forms):
    return {tuple(stem(w[0]) for w in words(form)) for form in forms}


def matched_forms(entry, text, *, speech_ellipsis=True):
    if entry.get("category") == "screen_text":
        return list(dict.fromkeys(m[0] for form in entry["source"] for m in re.finditer(
            r"(?<!\w)"+re.escape(form)+r"(?!\w)", text)))
    tokens = words(text)
    keys = forms_key(entry["source"])
    # A named program may be the literal stem of a versioned filename:
    # "Nimbus Grid2044.EXE" is a source occurrence of "Nimbus Grid", but
    # "Gridiron" is not an occurrence of "Grid". Do not normalize source text.
    found = list(dict.fromkeys(m[0] for form in entry["source"] for m in (
        re.finditer(r"(?<!\w)"+re.escape(form)+r"(?=\d[\w.-]*(?!\w))", text, re.I)
        if entry.get("category") in IDENTIFIER_CATEGORIES else ())))
    for size in sorted({len(k) for k in keys if k}):
        for i in range(len(tokens)-size+1):
            selected = tokens[i:i+size]
            if tuple(stem(w[0]) for w in selected) not in keys:
                continue
            value = text[selected[0].start():selected[-1].end()]
            separator = r"(?:[\s-]|…|\.\.\.)+" if speech_ellipsis else r"[\s-]+"
            if any(not re.fullmatch(separator, text[a.end():b.start()])
                   for a, b in zip(selected, selected[1:])):
                continue
            if value not in found:
                found.append(value)
    return found


def contains(text, value, *, verbatim=False):
    return bool(value and re.search(r"(?<!\w)"+re.escape(value)+r"(?!\w)", text, 0 if verbatim else re.I))


def select(entries, text):
    return [copy.deepcopy(e) for e in entries if e.get("status") != "retired" and matched_forms(e, text)]


def prompt_entries(entries, text):
    """Only matched entries; sense and English-only instructions remain explicit."""
    result = []
    for entry in select(entries, text):
        row = {k: entry[k] for k in ("id", "source", "category", "sense", "vi", "keep_english",
                                    "match", "forbidden") if k in entry}
        row["instruction"] = "Required terminology below approved address/persona policy. "
        row["instruction"] += ("Use only in the stated sense; ordinary meanings are not constrained. "
                              if entry.get("match") == "sense" else "")
        if entry.get("keep_english"):
            row["instruction"] += "Keep English, without a Vietnamese gloss, including first occurrence."
        if entry.get("category") == "screen_text":
            row["verbatim_sources"] = matched_forms(entry, text)
        result.append(row)
    return result


def issues(entry, source, target):
    matched = matched_forms(entry, source)
    if not matched:
        return []
    result = ["forbidden_variant:"+v for v in entry.get("forbidden", []) if contains(target, v)]
    if entry.get("match", "literal") == "literal":
        required = matched if entry.get("category") == "screen_text" else [entry["vi"]]
        def present(value):
            if contains(target, value, verbatim=entry.get("category") == "screen_text"):
                return True
            return bool(matched_forms({"source": [value], "category": entry["category"]}, target)) if (
                entry.get("keep_english") and entry.get("category") in IDENTIFIER_CATEGORIES) else False
        result += ["missing_rendering:"+v for v in required if not present(v)]
    return result


def validate_entry(entry):
    if set(FIELDS)-entry.keys() or entry["category"] not in CATEGORIES:
        raise ArtifactConflict("Invalid automatic glossary entry")
    if entry["status"] not in {"auto", "user", "retired"} or entry["match"] not in {"literal", "sense"}:
        raise ArtifactConflict("Invalid glossary status/match")
    if (not isinstance(entry["source"], list) or not entry["source"] or
            not all(isinstance(v, str) and v.strip() for v in entry["source"])
            or not entry["sense"].strip() or not entry["vi"].strip()
            or type(entry["keep_english"]) is not bool or type(entry["version"]) is not int
            or entry["version"] < 1 or not isinstance(entry["history"], list)
            or not isinstance(entry["forbidden"], list) or not isinstance(entry["evidence"], list)
            or not all(isinstance(v, str) and v for v in [*entry["forbidden"], *entry["evidence"]])):
        raise ArtifactConflict("Invalid glossary values")


def effective(auto, user=()):
    """A user entry shadows the whole equivalent auto term, including inflections."""
    users = [copy.deepcopy(e) for e in [*auto, *user] if e.get("status") == "user"]
    if len({e["id"] for e in users}) != len(users):
        raise ArtifactConflict("Duplicate user glossary IDs")
    result = [copy.deepcopy(e) for e in auto if e.get("status") == "auto" and not any(
        e["id"] == u["id"] or forms_key(e["source"]) & forms_key(u["source"]) for u in users)]
    return result+users


class AutoGlossary:
    def __init__(self, series):
        self.root = series
        self.path = series/"glossary.auto.yaml"
        self.dependencies = series/"glossary.dependencies.yaml"

    def load(self):
        data = yaml.safe_load(self.path.read_text()) if self.path.exists() else []
        if not isinstance(data, list):
            raise ArtifactConflict("glossary.auto.yaml must be a list")
        for entry in data:
            validate_entry(entry)
        if len({e["id"] for e in data}) != len(data):
            raise ArtifactConflict("Duplicate automatic glossary IDs")
        return data

    def users(self):
        path = self.root/"glossary.user.yaml"
        data = yaml.safe_load(path.read_text()) if path.exists() else []
        if not isinstance(data, list) or any(e.get("status") != "user" for e in data):
            raise ArtifactConflict("Manual glossary overrides require status user")
        for entry in data:
            validate_entry(entry)
        return data

    def resolved(self):
        return effective(self.load(), self.users())

    def publish(self, proposals):
        old = self.load()
        lookup, changed = {e["id"]: e for e in old}, []
        user_entries = [*self.users(), *[e for e in old if e["status"] == "user"]]
        for proposal in proposals:
            entry = copy.deepcopy(proposal)
            if any(entry["id"] == u["id"] or forms_key(entry["source"]) & forms_key(u["source"])
                   for u in user_entries):
                continue
            previous = lookup.get(entry["id"])
            if previous:
                entry["first_seen"] = previous["first_seen"]
            content = {k: v for k, v in entry.items() if k not in {"version", "history"}}
            if previous and content == {k: v for k, v in previous.items() if k not in {"version", "history"}}:
                continue
            entry["version"] = previous["version"]+1 if previous else 1
            entry["history"] = [*previous["history"], {k: v for k, v in previous.items() if k != "history"}] if previous else []
            validate_entry(entry)
            lookup[entry["id"]] = entry
            changed.append(entry["id"])
            tracing.emit("glossary_change", stage="g1_decision", unit=entry["id"],
                         count=entry["version"], status=entry["status"])
        if changed:
            updated = sorted(lookup.values(), key=lambda e: e["id"])
            text = yaml.safe_dump(updated, allow_unicode=True, sort_keys=False)
            version = self.root/"versions/glossary"/(data_hash(updated)+".yaml")
            if version.exists() and version.read_text() != text:
                raise ArtifactConflict("Edited glossary history retained")
            if not version.exists():
                atomic_write(version, text)
            atomic_write(self.path, text)
            self.reconcile()
        return changed

    def reconcile(self, rows=(), *, book=None):
        """Segment-only STALE ledger; never mutate chapter jobs, E1/P2 or reading heads."""
        ledger = yaml.safe_load(self.dependencies.read_text()) if self.dependencies.exists() else {}
        for row in rows:
            key = book+"/"+row["id"]
            if key not in ledger:
                ledger[key] = {"source": row["text"], "status": "NEW", "signature": None}
            elif ledger[key]["source"] != row["text"]:
                ledger[key].update(source=row["text"], status="STALE")
        entries, stale = self.resolved(), []
        for key, row in ledger.items():
            signature = data_hash(select(entries, row["source"]))
            if row["signature"] is not None and row["signature"] != signature and row["status"] != "STALE":
                row["status"] = "STALE"
                tracing.emit("segment_stale", stage="p3_context", unit=key, reason_code="glossary_version",
                             status="STALE")
            row["current_signature"] = signature
            if row["status"] == "STALE":
                stale.append(key)
        if rows or ledger:
            atomic_write(self.dependencies, yaml.safe_dump(ledger, allow_unicode=True, sort_keys=True))
        return stale

    def require_fresh(self, rows, *, book, explicit=False):
        stale = self.reconcile(rows, book=book)
        requested = {book+"/"+r["id"] for r in rows}
        if requested.intersection(stale) and not explicit:
            raise StaleWork("Glossary changed for selected segments; explicit regeneration required")

    def complete(self, ids, *, book):
        ledger = yaml.safe_load(self.dependencies.read_text())
        for sid in ids:
            row = ledger[book+"/"+sid]
            row.update(status="DONE", signature=row["current_signature"])
        atomic_write(self.dependencies, yaml.safe_dump(ledger, allow_unicode=True, sort_keys=True))
