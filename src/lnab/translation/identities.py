"""Provisional name parts/personas and deterministic direct-address validation."""
import re

from lnab.translation.evidence import appears, bind, name_like, normalized, stable_id


def name_parts(label, entity_kind="person"):
    words = label.split()
    if entity_kind != "person" or len(words) < 2 or not all(w[0].isupper() for w in words):
        return []
    generic = {"girl", "boy", "mother", "father", "teacher", "nurse", "student", "council",
               "member", "club", "newspaper", "black", "white", "silver", "red", "blue", "green",
               "female", "male", "middle-aged", "lawyer", "underling"}
    return list(dict.fromkeys(w for w in words if len(w) >= 3 and name_like(w)
                             and normalized(w) not in generic))


def derived_names(cid, label, rows, *, book, volume, entity_kind="person"):
    """Canonical label plus name parts, grounded at literal canonical-name evidence."""
    canonical = next((r for r in rows if appears(label, r["text"])), None)
    if canonical is None:
        return []
    facts = []
    for field, value in [("name", label), *(("alias", p) for p in name_parts(label, entity_kind))]:
        bound = bind({"evidence": [canonical["id"]], "quote": value, "confidence": "high"},
                     {r["id"]: r for r in rows}, book=book, volume=volume)
        facts.append({"id": stable_id("fact", cid, field, value, bound["known_at"]),
                      "field": field, "value": value, "alias_kind": "name_part", **bound})
    return facts


def address_error(pair, labels):
    if pair.get("from_id") == pair.get("to_id"):
        return "self_addressing_pair"
    terms = [normalized(s.strip()) for s in re.split(r"[/;|]", pair["other_term"])]
    reference_only = {"hắn", "gã", "cô ấy", "anh ấy", "anh ta"}
    direct = bool(re.search(r"direct address|trực tiếp|gọi.*nó", pair["condition"], re.I))
    if any(any(re.search(r"(?<!\w)" + re.escape(ref) + r"(?!\w)", t) for ref in reference_only)
           or re.search(r"(?<!\w)nó(?!\w)", t) and not direct for t in terms):
        return "third_person_only_other_term"
    self_term, other = normalized(pair["self_term"]), normalized(pair["other_term"])
    names = {normalized(v) for v in labels.values()}
    name_calling = re.search(r"name.call|calling.*name|gọi.*tên|xưng.*tên|own name",
                            pair["condition"], re.I)
    if self_term in names and not name_calling:
        return "name_only_placeholder"
    vietnamese_self = {"tôi", "ta", "tao", "tớ", "mình", "em", "anh", "chị", "con", "cháu",
                       "chú", "cô", "bác", "ông", "bà", "thầy", "cậu", "chúng tôi", "chúng ta",
                       "bọn tôi", "bọn tao", "tụi tôi", "ta đây"}
    vietnamese_other = vietnamese_self | {"bạn", "mày", "ngươi", "nàng", "mẹ", "cha", "bố",
        "các cậu", "các bạn", "các em", "các anh", "mọi người", "quý vị", "các ngươi"}
    honorifics = {"senpai", "sensei", "san", "sama", "kun", "chan"}
    if self_term not in vietnamese_self and not (name_calling and self_term in names):
        return "non_vietnamese_self_term"
    if other not in vietnamese_other | honorifics | names:
        return "non_vietnamese_other_term"
    return None


def deduplicate_addresses(pairs):
    selected, rejected = {}, []
    for pair in sorted(pairs, key=lambda p: (
            {"high": 0, "medium": 1, "low": 2}[p["confidence"]], p["known_at"], p["id"])):
        key = (pair["from_id"], pair["to_id"], normalized(pair["condition"]),
               pair.get("persona_id", ""), pair.get("knowledge_condition", "any"))
        if key in selected:
            rejected.append(pair["id"])
        else:
            selected[key] = pair
    return list(selected.values()), rejected
