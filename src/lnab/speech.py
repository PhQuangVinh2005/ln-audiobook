"""Small, explicit Vietnamese normalization rules; originals are never modified."""
import html
import re

DIGITS = "không một hai ba bốn năm sáu bảy tám chín".split()


def triplet(number: int, full: bool = False) -> str:
    hundreds, rest = divmod(number, 100)
    tens, ones = divmod(rest, 10)
    words = []
    if hundreds or full:
        words.extend((DIGITS[hundreds], "trăm"))
    if tens >= 2:
        words.extend((DIGITS[tens], "mươi"))
    elif tens == 1:
        words.append("mười")
    elif ones and (hundreds or full):
        words.append("lẻ")
    if ones:
        words.append("mốt" if ones == 1 and tens >= 2 else "lăm" if ones == 5 and tens else DIGITS[ones])
    return " ".join(words)


def integer_vi(number: int) -> str:
    if number < 0:
        return "âm " + integer_vi(-number)
    if not number:
        return "không"
    if number >= 10**18:
        return " ".join(DIGITS[int(c)] for c in str(number))
    groups = []
    while number:
        number, remainder = divmod(number, 1000)
        groups.append(remainder)
    scales = ("", "nghìn", "triệu", "tỷ", "nghìn tỷ", "triệu tỷ")
    output = []
    for index in range(len(groups) - 1, -1, -1):
        if groups[index]:
            output.append(triplet(groups[index], bool(output) and groups[index] < 100))
            if scales[index]:
                output.append(scales[index])
    return " ".join(output)


def numeric_vi(value: str) -> str:
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", value):
        return integer_vi(int(value.replace(".", "")))
    if "," in value or "." in value:
        whole, fraction = re.split(r"[.,]", value, maxsplit=1)
        return integer_vi(int(whole)) + " phẩy " + " ".join(DIGITS[int(c)] for c in fraction if c.isdigit())
    return integer_vi(int(value))


def normalize(text: str, glossary: list[dict], *, pronunciation=None) -> tuple[str, list[str]]:
    flags = []
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"<[^>]*>", "", text)
    text = html.unescape(text)
    text = re.sub(r"(?m)^\s*#{1,6}\s+", "", text)
    text = text.replace("*", "").replace("`", "").replace("_", "")
    for entry in glossary:
        hint = entry.get("tts_hint")
        if hint:
            text = re.sub(r"(?<!\w)" + re.escape(entry["vi"]) + r"(?!\w)", hint, text)
    if pronunciation is not None:
        text = pronunciation.apply(text)

    def date(match):
        day, month, year = map(int, match.groups())
        if not (1 <= day <= 31 and 1 <= month <= 12):
            flags.append("invalid_or_ambiguous_date:" + match.group())
            return match.group()
        return f"ngày {integer_vi(day)} tháng {integer_vi(month)} năm {integer_vi(year)}"

    text = re.sub(r"(?:\bngày\s+)?\b(\d{1,2})/(\d{1,2})/(\d{4})\b", date, text, flags=re.I)
    text = re.sub(r"\b(\d{1,2}):(\d{2})\b",
                  lambda m: f"{integer_vi(int(m[1]))} giờ {integer_vi(int(m[2]))} phút", text)
    units = {"km/h": "ki lô mét trên giờ", "km": "ki lô mét", "cm": "xen ti mét",
             "mm": "mi li mét", "kg": "ki lô gam", "mg": "mi li gam", "m": "mét",
             "g": "gam", "%": "phần trăm", "°C": "độ xê", "USD": "đô la Mỹ"}
    pattern = r"(?<=\d)\s*(" + "|".join(re.escape(k) for k in units) + r")(?!\w)"
    text = re.sub(pattern, lambda m: " " + units[m[1]], text)
    text = re.sub(r"(?<!\w)-?\d+(?:[.,]\d+)*(?!\w)",
                  lambda m: "âm " + numeric_vi(m.group()[1:]) if m.group().startswith("-")
                  else numeric_vi(m.group()), text)
    text = re.sub(r"\bTP\.", "thành phố", text)
    return re.sub(r"\s+", " ", text).strip(), flags


def clean_display_text(raw):
    """Human-facing text: remove HTML comments/emphasis stars, preserve case/punctuation."""
    text = re.sub(r"<!--.*?-->", " ", raw, flags=re.S)
    text = re.sub(r"</?(?:em|strong|i|b|span|p|br)\b[^>]*>", "", text, flags=re.I)
    text = text.replace("*", "")
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def split_sentences(text):
    """Split at sentence-ending punctuation while preserving closing quotes."""
    pieces = [m.group(0).strip() for m in re.finditer(
        r".+?(?:[.!?…]+[”’\"')»]*(?=\s|$)|$)", text, flags=re.S) if m.group(0).strip()]
    # Never split common Vietnamese/English abbreviations into separate cues.
    abbreviations = ("tp.", "q.", "p.", "mr.", "mrs.", "ms.", "dr.", "st.")
    merged = []
    for piece in pieces:
        if merged and merged[-1].casefold().endswith(abbreviations):
            merged[-1] = merged[-1] + " " + piece
        else:
            merged.append(piece)
    return merged


def _clause_candidates(sentence):
    for match in re.finditer(r"([,;:—–])\s+", sentence):
        strength = {";": 3, ":": 2, "—": 2, "–": 2, ",": 1}.get(match.group(1), 0)
        if strength:
            yield match.end(), strength


def _split_long_sentence(sentence, normalize_fn, max_chars, warnings, segment_id):
    tts_text, flags = normalize_fn(sentence)
    if len(sentence) <= max_chars and len(tts_text) <= max_chars:
        return [{"display_text": sentence, "tts_text": tts_text, "clause_end": False,
                 "flags": flags}]
    candidates = []
    for end, strength in _clause_candidates(sentence):
        prefix, suffix = sentence[:end].strip(), sentence[end:].strip()
        if not prefix or not suffix:
            continue
        prefix_tts, prefix_flags = normalize_fn(prefix)
        if len(prefix) <= max_chars and len(prefix_tts) <= max_chars:
            candidates.append((strength, len(prefix), prefix, suffix, prefix_tts, prefix_flags))
    if not candidates:
        warnings.append(f"{segment_id}:overlong_sentence_word_boundary")
        for match in reversed(list(re.finditer(r"\s+", sentence[:max_chars + 1]))):
            prefix = sentence[:match.start()]
            suffix = sentence[match.end():].strip()
            prefix_tts, prefix_flags = normalize_fn(prefix)
            if prefix_tts and suffix and len(prefix_tts) <= max_chars:
                candidates.append((0, len(prefix), prefix, suffix, prefix_tts, prefix_flags))
                break
        if not candidates:
            raise ValueError(f"{segment_id}: a single speech token exceeds the chunk cap")
    _, _, prefix, suffix, prefix_tts, prefix_flags = max(
        candidates, key=lambda item: (item[0], item[1]))
    first = {"display_text": prefix, "tts_text": prefix_tts, "clause_end": True,
             "flags": prefix_flags}
    return [first, *_split_long_sentence(
        suffix, normalize_fn, max_chars, warnings, segment_id)]


def speech_chunks(chapter, settings, glossary, *, pronunciation=None):
    """Sentence-first S7 chunks with display/tts separation and 4-tier boundaries.

    Every ordinary sentence ends a chunk (short utterances may merge only with
    an adjacent sentence in the same paragraph). A sentence over max_chunk_chars
    is split only at clause punctuation and tagged ``gap_kind='clause'``.
    ``gap_kind`` describes the pause after the chunk. Stored revisions are never
    modified.
    """
    from lnab.speech_pron import normalize_caps_terms
    rhythm = settings.tts.rhythm
    min_chars, max_chars = rhythm.min_chunk_chars, rhythm.max_chunk_chars
    engine = getattr(settings.tts, "engine", None) or "f5"
    name_mode = getattr(settings.tts, "default_name_mode", "A")
    if name_mode != "B":
        pronunciation = None

    def normalize_fn(display):
        spoken, flags = normalize(normalize_caps_terms(display), glossary, pronunciation=pronunciation)
        if engine == "f5":
            spoken = spoken.lower()
        return spoken, flags

    chunks, warnings = [], []

    def paragraph_pieces(display, segment_id):
        sentences = split_sentences(display)
        merged = []
        for sentence in sentences:
            spoken, flags = normalize_fn(sentence)
            warnings.extend(f"{segment_id}:{flag}" for flag in flags)
            if not spoken:
                warnings.append(f"{segment_id}:no_speech_after_markup")
                continue
            if merged:
                previous = merged[-1]
                combined_display = previous["display_text"] + " " + sentence
                combined_tts = previous["tts_text"] + " " + spoken
                short = min(len(previous["display_text"]), len(sentence)) < min_chars
                if (short and len(combined_display) <= max_chars and
                        len(combined_tts) <= max_chars):
                    previous["display_text"] = combined_display
                    previous["tts_text"] = combined_tts
                    continue
            merged.append({"display_text": sentence, "tts_text": spoken})
        for row_index, row in enumerate(merged):
            boundary = "paragraph" if row_index == len(merged) - 1 else "sentence"
            if len(row["display_text"]) > max_chars or len(row["tts_text"]) > max_chars:
                pieces = _split_long_sentence(row["display_text"], normalize_fn, max_chars,
                                               warnings, segment_id)
                for piece in pieces:
                    yield {"display_text": piece["display_text"], "tts_text": piece["tts_text"],
                           "gap_kind": "clause" if piece["clause_end"] else boundary}
            else:
                yield row | {"gap_kind": boundary}

    for segment in chapter.segments:
        if segment.kind == "scene_break":
            if chunks:
                chunks[-1]["gap_kind"] = "scene_break"
            continue
        paragraphs = [clean_display_text(raw) for raw in re.split(r"\n[ \t]*\n", segment.text_vi)]
        if segment.text_vi.strip() and not any(paragraphs):
            warnings.append(f"{segment.id}:no_speech_after_markup")
        pieces = (piece for paragraph in paragraphs if paragraph
                  for piece in paragraph_pieces(paragraph, segment.id))
        for index, piece in enumerate(pieces, 1):
            chunks.append({
                "id": f"{segment.id}-p{index:03d}", "segment_ids": [segment.id],
                "display_text": piece["display_text"], "tts_text": piece["tts_text"],
                "gap_kind": piece["gap_kind"]})
    return {"schema_version": 2, "chapter": chapter.chapter, "chunks": chunks, "warnings": warnings,
            "chunking": {"min_chunk_chars": min_chars, "max_chunk_chars": max_chars,
                         "engine": engine, "name_mode": name_mode},
            "name_mode": name_mode, "engine": engine}
