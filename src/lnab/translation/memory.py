"""P7 scene-local bilingual memory and evidence-bound proposals, never approval."""
from lnab.translation.contracts import STRING, array_schema, enum_schema, object_schema
from lnab.translation.evidence import bind, stable_id

STAGE_VERSION = 1


def schema(ids):
    evidence = {**array_schema(enum_schema(ids), 3), "minItems": 1}
    return object_schema({
        "summary_en": {**STRING, "maxLength": 1800},
        "summary_vi": {**STRING, "maxLength": 2200},
        "proper_nouns": array_schema(object_schema({"en": STRING, "vi": STRING, "evidence": evidence}), 20),
        "proposals": array_schema(object_schema({
            "kind": enum_schema(("character", "fact", "relationship", "address")),
            "description": STRING, "quote": STRING, "evidence": evidence}), 8)})


def validate(data, index, *, book, volume):
    for item in data["proper_nouns"]:
        if not item["en"].strip() or not item["vi"].strip() or not any(
                item["en"] in index[sid]["text"] for sid in item["evidence"]):
            raise ValueError("Proper noun needs literal English evidence")
    for proposal in data["proposals"]:
        bind({**proposal, "confidence": "low"}, index, book=book, volume=volume)


def proposals(data, index, *, book, volume):
    return [{"id": stable_id("p7", p), **p, **bind({**p, "confidence": "low"}, index, book=book, volume=volume),
             "status": "proposed", "automatic_application": False} for p in data["proposals"]]
