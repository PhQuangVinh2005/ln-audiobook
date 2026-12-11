"""Deterministic evidence binding and conservative per-fact temporal visibility."""
import re
import unicodedata

from lnab.storage import data_hash


def normalized(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()
                  .replace("’", "'").replace("“", '"').replace("”", '"')).strip()


def appears(surface, text):
    surface, text = normalized(surface), normalized(text)
    return bool(surface) and re.search(r"(?<!\w)" + re.escape(surface) + r"(?!\w)", text) is not None


def name_like(surface):
    """Conservative short names/descriptions, not sentences or attribution clauses."""
    text = surface.strip()
    words = re.findall(r"[^\W_]+(?:['’.-][^\W_]+)*", text, re.UNICODE)
    clause_words = {"is", "was", "were", "are", "said", "asked", "replied", "he", "she",
                    "they", "you", "i", "it", "saw", "wore", "had", "has", "have",
                     "looked", "called", "went", "stood", "smiled", "cried", "shouted"}
    descriptions = {"female", "male", "middle-aged", "middle aged", "young", "old",
                    "woman", "man", "girl", "boy", "unnamed", "unknown"}
    role_words = {"nurse", "lawyer", "student", "council", "member", "newspaper", "club",
                  "teacher", "underling", "mother", "father", "middle", "aged", "adult"}
    return bool(text and words and len(text) <= 40 and len(words) <= 4
                and not re.search(r'[.!?。！？,;:…\n\r"“”]', text)
                and normalized(text) not in descriptions
                and normalized(words[0]) not in descriptions
                and not set(normalized(w) for w in words) <= descriptions | role_words
                and not (set(normalized(w) for w in words) & clause_words))


def real_name_tokens(surface):
    """Descriptors and family/role references are not person-name overlap."""
    tokens = set(re.findall(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", normalized(surface)))
    roles = {"mother", "father", "underling", "teacher", "nurse", "lawyer", "student",
             "council", "member", "newspaper", "club", "female", "male", "girl", "boy", "avatar"}
    return tokens - {"the"} if name_like(surface) and not tokens & roles else set()


def identity_alias(value, label, claim, index):
    """Require a literal naming/equivalence cue, not mere co-occurrence."""
    if not name_like(value):
        return False
    for sid in claim["evidence"]:
        text = index[sid]["text"]
        quote = normalized(claim["quote"])
        naming = re.search(r"\b(?:called|nickname|nicknamed|known as|alias|aka|real name|"
                           r"name is|name was|is actually|was actually|is really|was really)\b", quote)
        equivalent = any(re.search(re.escape(normalized(a)) + r"\s+(?:is|was)\s+" +
                                   re.escape(normalized(b)), quote) for a, b in (
                                       (label, value), (value, label)))
        if appears(value, text) and appears(label, text) and (naming or equivalent) and appears(value, quote):
            return True
    return False


def position(index, sid):
    return (index[sid]["chapter"], index[sid]["ordinal"])


def bind(claim, index, *, book, volume, floor=None):
    evidence = list(dict.fromkeys(claim["evidence"]))
    if not evidence or any(sid not in index for sid in evidence):
        raise ValueError("Unknown or empty evidence IDs")
    quote = normalized(claim["quote"])
    if len(quote) < 2 or not any(quote in normalized(index[sid]["text"]) for sid in evidence):
        raise ValueError("Literal support is absent from cited segments")
    known = max([*evidence, *([floor] if floor else [])], key=lambda sid: position(index, sid))
    return {"evidence": evidence, "quote": claim["quote"],
            "confidence": claim["confidence"],
            "valid_from": {"volume": volume, "chapter": index[known]["chapter"]},
            "known_at": known, "source_book": book,
            "evidence_hashes": {sid: data_hash(index[sid]["text"]) for sid in evidence},
            "origin": "engine"}


def review_reasons(record, index, *, book):
    if record.get("source_book") != book:
        return []
    hashes = record.get("evidence_hashes", {})
    return ["evidence_hash_mismatch"] if any(
        sid not in index or data_hash(index[sid]["text"]) != digest for sid, digest in hashes.items()) else []


def visible(record, index, target, *, book, volume, trusted=False):
    if record.get("status") == "rejected":
        return False
    valid = record.get("valid_from") or {"volume": 1, "chapter": 1}
    if valid["volume"] > volume:
        return False
    approved = trusted or record.get("status") == "approved"
    secret = record.get("reveal") or "persona_of" in record
    if valid["volume"] == volume and valid["chapter"] > index[target]["chapter"] and not (approved and not secret):
        return False
    if secret and record.get("source_book") == book and record.get("known_at") in index and (
            position(index, record["known_at"]) > position(index, target)):
        return False
    if trusted or record.get("origin", "engine") == "manual" or record.get("status") == "approved":
        return True
    if valid["volume"] < volume:
        return True  # This series' earlier-volume knowledge retains its status.
    if record.get("source_book") != book:
        return False
    known = record.get("known_at", "")
    if known not in index or position(index, known) > position(index, target):
        return False
    if valid["chapter"] != index[known]["chapter"] or any(
            sid not in index or position(index, sid) > position(index, known)
            for sid in record["evidence"]):
        return False
    hashes = record["evidence_hashes"]
    if not hashes or set(hashes) != set(record["evidence"]):
        return False
    if review_reasons(record, index, book=book):
        return True  # Explicitly marked for review by KnowledgeStore, not silently hidden.
    if not any(normalized(record["quote"]) in normalized(index[sid]["text"])
               for sid in record["evidence"]):
        return False
    return all(sid in index and data_hash(index[sid]["text"]) == digest
               for sid, digest in hashes.items())


def stable_id(prefix, *parts):
    return prefix + "_" + data_hash([normalized(str(part)) for part in parts])[:16]
