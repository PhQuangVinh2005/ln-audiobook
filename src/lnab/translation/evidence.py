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
            "evidence_hashes": {sid: data_hash(index[sid]["text"]) for sid in evidence}}


def visible(record, index, target, *, book, volume):
    valid = record["valid_from"]
    if record.get("source_book") != book or valid["volume"] != volume:
        return False  # Unresolved cross-volume evidence is not silently trusted.
    known = record["known_at"]
    if known not in index or position(index, known) > position(index, target):
        return False
    if valid["chapter"] != index[known]["chapter"] or any(
            sid not in index or position(index, sid) > position(index, known)
            for sid in record["evidence"]):
        return False
    hashes = record["evidence_hashes"]
    if not hashes or set(hashes) != set(record["evidence"]):
        return False
    if not any(normalized(record["quote"]) in normalized(index[sid]["text"])
               for sid in record["evidence"]):
        return False
    return all(sid in index and data_hash(index[sid]["text"]) == digest
               for sid, digest in hashes.items())


def stable_id(prefix, *parts):
    return prefix + "_" + data_hash([normalized(str(part)) for part in parts])[:16]
