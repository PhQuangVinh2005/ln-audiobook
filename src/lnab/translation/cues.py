"""Literal speech-tag/vocative candidates; never learn from the evaluation gold."""
import re

from lnab.translation.evidence import normalized
from lnab.translation.rich import quotes

VERBS = (r"said|says|answered|replied|asked|asks|whispered|shouted|murmured|mumbled|"
         r"cried|thought|wondered|mused|called|hissed|yelled|exclaimed|added|continued|"
         r"growled|screamed|demanded|told|asserted|informed|repeated|muttered|responded|"
         r"inquired|urged|returned|snapped|insisted|admitted|explained|remarked|"
         r"announced|warned|suggested|continued|called out")
ADVERBS = r"(?:(?:quietly|softly|loudly|angrily|gently|suddenly|finally|then|again)\s+){0,2}"


def candidates(row, characters):
    text = row["text"]
    names = {}
    for card in characters:
        for name in card["names"]:
            names.setdefault(normalized(name["value"]), set()).add(card["id"])
    result, seen = [], set()
    for name, ids in names.items():
        escaped = re.escape(name)
        patterns = [
            rf"(?<!\w){escaped}\s+{ADVERBS}(?:{VERBS})\b",
            rf"\b(?:{VERBS})\s+{ADVERBS}{escaped}(?!\w)",
        ]
        for pattern in patterns:
            for match in re.finditer(pattern, text, re.I):
                for cid in ids:
                    key = ("speaker", cid, match.start(), match.end())
                    if key not in seen:
                        result.append({"field": "speaker", "character_id": cid, "cue_type": "speech_tag",
                                       "cue_quote": match.group(), "confidence": "high",
                                       "evidence": [row["id"]],
                                       "kind_hint": "thought" if re.search(
                                           r"\bthought|wondered|mused\b", match.group(), re.I) else "dialogue"})
                        seen.add(key)
        # A vocative is an addressee candidate, not evidence of the speaker.
        for match in re.finditer(rf'(?<!\w){escaped}\s*[,!]', text, re.I):
             if any(q["start"] < match.start() < q["end"] for q in quotes(row)):
                for cid in ids:
                    result.append({"field": "addressee", "character_id": cid, "cue_type": "vocative",
                                   "cue_quote": match.group(), "confidence": "high",
                                   "evidence": [row["id"]]})
    return result
