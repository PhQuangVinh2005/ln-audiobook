"""P7 scene-local bilingual memory and evidence-bound proposals, never approval."""
from lnab.translation.contracts import STRING, array_schema, enum_schema, object_schema
from lnab.translation.evidence import bind, stable_id
from lnab.translation.evidence import appears

STAGE_VERSION = 2
FILTER_VERSION = 2


def schema(ids):
    evidence = {**array_schema(enum_schema(ids), 3), "minItems": 1}
    return object_schema({
        "summary_en": {**STRING, "maxLength": 1800},
        "summary_vi": {**STRING, "maxLength": 2200},
        "terms": array_schema(object_schema({"en": STRING, "vi": STRING, "evidence": evidence}), 20),
        "proposals": array_schema(object_schema({
            "kind": enum_schema(("character", "fact", "relationship", "address")),
            "description": STRING, "quote": STRING, "evidence": evidence}), 8)})


def validate(data, index, *, book, volume):
    for item in data["terms"]:
        if not item["en"].strip() or not item["vi"].strip() or not any(
                item["en"] in index[sid]["text"] for sid in item["evidence"]):
            raise ValueError("Term needs literal English evidence")
    for proposal in data["proposals"]:
        bind({**proposal, "confidence": "low"}, index, book=book, volume=volume)


def proposals(data, index, *, book, volume):
    return [{"id": stable_id("p7", p), **p, **bind({**p, "confidence": "low"}, index, book=book, volume=volume),
             "status": "proposed", "automatic_application": False} for p in data["proposals"]]


def filter_claims(data, index, *, book, volume):
    """Optional discoveries are evidence-filtered, not a translation blocker.

    Keep the raw response immutable. This versioned deterministic projection does
    not change any model prompt/schema/input, approve a claim or certify meaning.
    """
    accepted = {**data, "terms": [], "proposals": []}
    rejected = []
    for kind in ("terms", "proposals"):
        for item in data[kind]:
            try:
                if kind == "terms":
                    evidence = item["evidence"]
                    if not item["en"].strip() or not item["vi"].strip() or not evidence or any(
                            sid not in index for sid in evidence):
                        raise ValueError("empty/unknown term evidence")
                    if not any(appears(item["en"], index[sid]["text"]) for sid in evidence):
                        raise ValueError("term absent from cited English")
                    if any("vi" in index[sid] for sid in evidence) and not any(
                            appears(item["vi"], index[sid].get("vi", "")) for sid in evidence):
                        raise ValueError("term VI rendering absent from actual translation")
                else:
                    bind({**item, "confidence": "low"}, index, book=book, volume=volume)
                accepted[kind].append(item)
            except (ValueError, KeyError, TypeError) as exc:
                rejected.append({"kind": kind, "record": item, "status": "rejected", "reason": str(exc)})
    return accepted, rejected
