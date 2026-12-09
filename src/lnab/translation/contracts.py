"""V2 source, temporal evidence, editable knowledge and analysis contracts."""
from typing import Literal

from pydantic import Field

from lnab.config import StrictModel

Confidence = Literal["high", "medium", "low"]
Status = Literal["proposed", "approved"]
FactField = Literal["name", "alias", "possible_typo", "gender", "age", "role", "pov",
                    "narration_default", "narration_alternate", "narration_avoid", "question"]


class ValidFrom(StrictModel):
    volume: int = Field(ge=1)
    chapter: int = Field(ge=1)


class Fact(StrictModel):
    id: str
    field: FactField
    value: str
    evidence: list[str] = Field(min_length=1)
    quote: str
    confidence: Confidence
    valid_from: ValidFrom
    known_at: str
    source_book: str
    evidence_hashes: dict[str, str]


class Character(StrictModel):
    id: str
    label: str
    status: Status = "proposed"
    facts: list[Fact]
    mentions: list[str] = Field(default_factory=list)


class Relation(StrictModel):
    id: str
    from_id: str
    to_id: str
    kind: str
    evidence: list[str] = Field(min_length=1)
    quote: str
    confidence: Confidence
    valid_from: ValidFrom
    known_at: str
    source_book: str
    evidence_hashes: dict[str, str]
    status: Status = "proposed"


class Address(Relation):
    self_term: str
    other_term: str
    condition: str
    basis: str


def object_schema(properties, required=None):
    return {"type": "object", "properties": properties,
            "required": list(properties) if required is None else required,
            "additionalProperties": False}


def array_schema(items, limit=32):
    return {"type": "array", "items": items, "maxItems": limit}


def enum_schema(values):
    return {"type": "string", "enum": list(values)}


STRING = {"type": "string"}
CONFIDENCE = enum_schema(("high", "medium", "low"))


def claim_schema(ids):
    return {"evidence": {**array_schema(enum_schema(ids), 3), "minItems": 1},
            "quote": STRING, "confidence": CONFIDENCE}


def enrichment_schema(ids):
    claim = claim_schema(ids)
    fact = object_schema({"field": enum_schema(
        ("alias", "possible_typo", "gender", "age", "role", "pov", "narration_default",
         "narration_alternate", "narration_avoid", "question")), "value": STRING, **claim})
    person = object_schema({
        "name": STRING,
        "mentions": {**array_schema(object_schema({"segment": enum_schema(ids), "surface": STRING}), 12),
                     "minItems": 1},
        "facts": array_schema(fact, 8)})
    relation = {"from_name": STRING, "to_name": STRING, "kind": STRING, **claim}
    address = {**relation, "self_term": STRING, "other_term": STRING,
               "condition": STRING, "basis": STRING}
    return object_schema({"characters": array_schema(person, 24),
                          "relations": array_schema(object_schema(relation), 20),
                          "address": array_schema(object_schema(address), 20)})


def analysis_schema(targets, evidence_ids, character_ids):
    note = object_schema({"kind": enum_schema(("idiom", "wordplay", "culture", "sfx", "uncertainty")),
                          "text": STRING, "approach": STRING, **claim_schema(evidence_ids)})
    row = object_schema({
        "kind": enum_schema(("narration", "dialogue", "thought", "message", "sfx",
                             "heading", "scene_break", "unknown")),
        "speaker": enum_schema(["narrator", "unknown", *character_ids]),
        "addressee": enum_schema(["none", "unknown", *character_ids]),
        "confidence": CONFIDENCE, "attitude": STRING,
        "register": enum_schema(("rude", "casual", "neutral", "polite", "formal", "unknown")),
        "emotion": STRING, "evidence": {**array_schema(enum_schema(evidence_ids), 3), "minItems": 1},
        "notes": array_schema(note, 2)})
    return object_schema({
        "segments": object_schema({sid: row for sid in targets}),
        "pov": enum_schema(["narrator", "unknown", *character_ids]),
        "location": STRING, "mood": STRING, "summary": STRING})
