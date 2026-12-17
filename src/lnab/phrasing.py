"""Deterministic TTS phrasing helpers: cleanup, director contract, breathing groups.

No model calls here and no changes to reading text. Everything is private test
input under work/; production S7/S8/S9 never import this module.
"""
import re
from dataclasses import dataclass

PUNCT = " \t\n\r.,;:!?…—–-–\"'“”‘’()[]{}«»/\\|*_`~"
QUOTES = {'"': ("“", "”"), "'": ("‘", "’")}
STRONG = re.compile(r"(?<=[.!?…])\s+|\n{2,}")


def unify_quotes(text):
    """Alternate straight quotes into paired typographic quotes; leave balanced input."""
    for straight, (opening, closing) in QUOTES.items():
        if straight not in text:
            continue
        output, open_next = [], True
        for char in text:
            if char == straight:
                output.append(opening if open_next else closing)
                open_next = not open_next
            else:
                output.append(char)
        text = "".join(output)
        if not open_next:
            text += closing
    return text


def cleanup(text):
    """Deterministic shared cleanup; returns (text, notes)."""
    notes = []
    original = text
    text = text.replace("\u00a0", " ")
    if text != unify_quotes(text):
        notes.append("quote_unify")
        text = unify_quotes(text)
    stripped = re.sub(r"[*`]|~{2,}", "", text)
    stripped = re.sub(r"(?<!\w)_{1,2}(?!\w)", "", stripped)
    if stripped != text:
        notes.append("strip_emphasis")
        text = stripped
    if "..." in text:
        notes.append("ellipsis_unify")
        text = text.replace("...", "…")
    if re.search(r"[“„][^”]*$", text) or text.count("“") != text.count("”"):
        notes.append("quote_balance")
        if text.count("“") > text.count("”"):
            text += "”"
    if re.search(r"\s{2,}", text):
        notes.append("space_collapse")
        text = re.sub(r"\s{2,}", " ", text)
    text = text.strip()
    if text != original and not notes:
        notes.append("normalized")
    return text, notes


def words(text):
    return re.findall(r"[^\W_]+", text, re.UNICODE)


def _word_gaps(text):
    matches = list(re.finditer(r"[^\W_]+", text, re.UNICODE))
    ends = [0, *[match.end() for match in matches]]
    starts = [*[match.start() for match in matches], len(text)]
    return [text[end:start] for end, start in zip(ends, starts)]


def _compound_boundaries(text):
    # Segment the SOURCE, never the punctuated proposal. Tokenizing the latter
    # would hide "tăng, tốc" by turning a compound into two apparent words.
    from pyvi import ViTokenizer
    segmented = ViTokenizer.tokenize(text)
    if words(segmented) != words(text):
        raise ValueError("Director source segmentation changed words")
    protected, index = set(), 0
    for match in re.finditer(r"[^\W_]+(?:_[^\W_]+)*", segmented, re.UNICODE):
        length = len(match.group().split("_"))
        protected.update(range(index + 1, index + length))
        index += length
    return protected


def _fragments(gaps):
    breaks = [0, *[i for i, gap in enumerate(gaps[1:-1], 1)
                   if re.search(r"[,;:.!?…]|\n", gap)], len(gaps) - 1]
    return {(a, b) for a, b in zip(breaks, breaks[1:]) if b > a}


def validate_director(before, after):
    """Punctuation only, no broken Vietnamese compounds or new tiny fragments."""
    if re.search(r"<[^>]+>|\[[^\]]+\]|\{[^}]+\}", after):
        raise ValueError("Director added markup")
    if words(before) != words(after):
        raise ValueError("Director changed the word sequence")
    source, proposed = _word_gaps(before), _word_gaps(after)
    protected = _compound_boundaries(before)
    for index, (old, new) in enumerate(zip(source, proposed)):
        old_marks = re.findall(r"[,;:.!?…—–]", old)
        new_marks = re.findall(r"[,;:.!?…—–]", new)
        inserted = new_marks != old_marks or ("\n" in new and "\n" not in old)
        if index in protected and inserted and (new_marks or "\n" in new):
            raise ValueError("Director break_inside_vietnamese_word")
        if inserted and len(new_marks) > max(1, len(old_marks)):
            raise ValueError("Director punctuation_adjacent_to_existing_punctuation")
    existing = _fragments(source)
    if any(end - start < 3 and (start, end) not in existing
           for start, end in _fragments(proposed)):
        raise ValueError("Director new_fragment_under_three_words")
    return True


BREAKS = re.compile(r"(?<=[.,;:!?…])\s+")


def split_breaths(text, *, min_words=10, max_words=15):
    """Split a directed text into speakable groups of roughly 10-15 words."""
    pieces = [piece.strip() for piece in BREAKS.split(text) if piece.strip()]
    groups, current = [], []
    for piece in pieces:
        count = len(words(piece))
        if current and count > max_words:
            groups.append(" ".join(current))
            current = []
        current.append(piece)
        if len(words(" ".join(current))) >= min_words:
            groups.append(" ".join(current))
            current = []
    if current:
        groups.append(" ".join(current))
    # Merge one-word leftovers backwards so no orphan fragment is spoken alone.
    merged = []
    for group in groups:
        if merged and len(words(group)) < 3:
            merged[-1] = merged[-1] + " " + group
        else:
            merged.append(group)
    validate_director(text, " ".join(merged))
    return merged


def chunk_hard(text, max_chars=220):
    """Variant A: current production hard split by character budget."""
    chunks, current = [], ""
    for sentence in re.split(r"(?<=[.!?…])\s+", text):
        if len(current) + len(sentence) + 1 <= max_chars:
            current = (current + " " + sentence).strip()
        else:
            if current:
                chunks.append(current)
            while len(sentence) > max_chars:
                chunks.append(sentence[:max_chars])
                sentence = sentence[max_chars:]
            current = sentence
    if current:
        chunks.append(current)
    return chunks


def chunk_strong(text):
    """Variant B: split only at paragraph/sentence boundaries."""
    return [part.strip() for part in STRONG.split(text) if part.strip()]


@dataclass
class Sample:
    id: str
    text: str
    features: list


def segment_features(text):
    lowered = text.casefold()
    features = []
    if len(text) >= 240 and "“" not in text and '"' not in text:
        features.append("long_narration")
    if re.search(r"[“\"][^”\"]+[”\"]", text):
        features.append("dialogue")
    if re.search(r"\b(?:said|asked|replied|answered|shouted|whispered)\b", lowered):
        features.append("attribution")
    if re.search(r"\*[^*]+\*", text):
        features.append("italic_monologue")
    if re.search(r"\b[A-Za-z]{3,}\b", text):
        features.append("english_term")
    if re.search(r"\b[A-Z][A-Z0-9 !?.'-]{2,}\b", text):
        features.append("screen_text")
    if re.search(r"\b(?:haha|hihi|hừm|hmm|grr|vù|ầm|bịch|rầm|tách|soạt)\b", lowered):
        features.append("onomatopoeia")
    defects = []
    if text.count('"') % 2:
        defects.append("odd_straight_quotes")
    if "“" in text and text.count("“") != text.count("”"):
        defects.append("unbalanced_quotes")
    if re.search(r"\*{1,2}\S|\S\*{1,2}", text):
        defects.append("stray_emphasis")
    if "—" in text or "–" in text:
        defects.append("em_dash")
    if "..." in text:
        defects.append("ellipsis")
    if re.search(r"\b(\w+)\s+\1\b", lowered):
        defects.append("stutter")
    if re.search(r"\s{2,}", text):
        defects.append("double_space")
    features.extend(defects)
    return features


def select_sample(segments, *, chapters=(1, 2, 3), limit=60, target_words=1300):
    """Pick diverse segments from the exported candidate text, deterministically."""
    candidates = []
    for segment in segments:
        if segment.get("chapter") not in chapters:
            continue
        text = segment.get("text", "").strip()
        if len(text) < 40:
            continue
        features = segment_features(text)
        candidates.append(Sample(segment["id"], text, features))
    wanted = ["long_narration", "dialogue", "attribution", "italic_monologue",
              "english_term", "screen_text", "onomatopoeia", "odd_straight_quotes",
              "unbalanced_quotes", "stray_emphasis", "em_dash", "ellipsis", "stutter"]
    chosen, used, total = [], set(), 0
    for feature in wanted:
        for sample in candidates:
            if sample.id in used or feature not in sample.features:
                continue
            if total + len(words(sample.text)) > target_words:
                continue
            chosen.append(sample)
            used.add(sample.id)
            total += len(words(sample.text))
            break
    # Fill with shorter segments so the packet has 40-60 segments within the
    # same audio budget, not a handful of long paragraphs.
    for sample in sorted(candidates, key=lambda item: len(words(item.text))):
        if len(chosen) >= limit or total >= target_words:
            break
        if sample.id in used:
            continue
        chosen.append(sample)
        used.add(sample.id)
        total += len(words(sample.text))
    return chosen
