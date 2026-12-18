"""Audition-only source-aligned packing and dictionary-independent name spelling."""
from dataclasses import dataclass
import re
import unicodedata


@dataclass(frozen=True)
class Chunk:
    text: str
    paragraph: int
    paragraph_end: bool = False
    scene_end: bool = False


def pack(paragraphs, *, target_chars=200, sentence_limit=220):
    if not 1 <= target_chars <= sentence_limit:
        raise ValueError("Invalid character budgets")
    chunks, warnings = [], []
    for index, paragraph in enumerate(paragraphs):
        text = paragraph["text"].strip()
        if not text:
            if chunks and paragraph.get("scene_end"):
                previous = chunks[-1]
                chunks[-1] = Chunk(previous.text, previous.paragraph, True, True)
            continue
        # Preserve closing quotes and the exact word/punctuation sequence.
        sentences = re.findall(r".+?(?:[.!?…][”’\"]?(?=\s|$)|$)", text, flags=re.S)
        pieces = []
        for sentence in sentences:
            sentence = sentence.strip()
            while len(sentence) > sentence_limit:
                commas = [m.end() for m in re.finditer(r"[,;:—]\s+", sentence)
                          if 20 <= m.end() <= sentence_limit]
                if not commas:
                    warnings.append({"paragraph": index, "reason": "overlong_sentence_without_comma",
                                     "chars": len(sentence)})
                    break  # Preserve words; never cut a sentence at an arbitrary character.
                cut = max(commas)
                pieces.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                pieces.append(sentence)
        current = ""
        for piece in pieces:
            if current and len(current) + 1 + len(piece) > target_chars:
                chunks.append(Chunk(current, index))
                current = ""
            current = (current + " " + piece).strip()
        if current:
            chunks.append(Chunk(current, index, True, bool(paragraph.get("scene_end"))))
    return chunks, warnings


NUCLEI = set(("a ă â e ê i y o ô ơ u ư ai ao au ay âu ây eo êu ia iê iu iêu yê "
              "oa oă oai oao oay oe oeo oi ôi ơi ua uă uâ uê uơ ui uô uôi uây uay "
              "uơi uou ươ ươi ươu ưa ưi ưu uy uya uyê uyu").split())
ONSETS = ("ngh", "gh", "ch", "tr", "ph", "th", "kh", "nh", "ng", "gi", "qu",
          "b", "c", "d", "đ", "g", "h", "k", "l", "m", "n", "p", "r", "s", "t", "v", "x", "")
CODAS = ("ng", "nh", "ch", "n", "m", "c", "p", "t", "")
TONES = set("\u0300\u0301\u0303\u0309\u0323")


def vietnamese_orthography(syllable):
    text = unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize(
        "NFD", syllable.casefold()) if c not in TONES))
    for onset in ONSETS:
        if not text.startswith(onset):
            continue
        rest = text[len(onset):]
        if not rest:
            continue
        if onset in {"c", "g", "ng"} and rest[0] in "iêey":
            continue
        if onset in {"k", "gh", "ngh"} and rest[0] not in "iêey":
            continue
        for coda in CODAS:
            nucleus = rest[:-len(coda)] if coda and rest.endswith(coda) else rest if not coda else ""
            if nucleus in NUCLEI:
                return True
    return False


def render_names(text, lexicon, *, separator=" ", lowercase=False):
    """Only validated lexicon rows; no sea-g2p routing assumptions for F5."""
    effective = {}
    for name, row in lexicon.items():
        if isinstance(row, str):
            spelling = row
        elif row.get("status") == "validated" or row.get("override"):
            spelling = row["respelling"]
        else:
            continue
        if spelling.casefold() == name.casefold():
            continue  # Explicit keep-original override.
        syllables = re.split(r"[-\s]+", spelling.casefold())
        if not all(vietnamese_orthography(s) for s in syllables):
            raise ValueError("Invalid Vietnamese orthography in name lexicon")
        shown = re.split(r"[-\s]+", spelling)
        effective[name.casefold()] = separator.join(syllables if lowercase or separator == " " else shown)
    if not effective:
        return text.lower() if lowercase else text
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(
        re.escape(n) for n in sorted(effective, key=len, reverse=True)) + r")(?!\w)", re.I)
    text = pattern.sub(lambda m: effective[m.group().casefold()], text)
    return text.lower() if lowercase else text
