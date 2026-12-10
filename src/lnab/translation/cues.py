"""Literal speech-tag/vocative candidates; never learn from the evaluation gold."""
import re

from lnab.translation.evidence import normalized

VERBS = (r"said|says|answered|replied|asked|asks|whispered|shouted|murmured|mumbled|"
         r"cried|thought|wondered|mused|called|hissed|yelled|exclaimed|added|continued|"
         r"growled|screamed|demanded|told")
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
            before = text[:match.start()]
            if (before.count("“") > before.count("”") or before.count('"') % 2
                    or match.start() == 0):
                for cid in ids:
                    result.append({"field": "addressee", "character_id": cid, "cue_type": "vocative",
                                   "cue_quote": match.group(), "confidence": "high",
                                   "evidence": [row["id"]]})
    return result
