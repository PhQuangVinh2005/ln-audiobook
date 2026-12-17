"""Small, explicit Vietnamese normalization rules; originals are never modified."""
import html
import re

from lnab.stages.s4_structure import split_text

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


def speech_chunks(chapter, settings, glossary, *, pronunciation=None):
    chunks, warnings = [], []
    for segment in chapter.segments:
        if segment.kind == "scene_break":
            chunks.append({"id": segment.id + "-p000", "segment_id": segment.id, "text": "",
                           "pause_ms": settings.audio.scene_pause_ms})
            continue
        text, flags = normalize(segment.text_vi, glossary, pronunciation=pronunciation)
        warnings.extend(f"{segment.id}:{flag}" for flag in flags)
        parts = split_text(text, settings.tts.max_chars)
        if any(not re.search(r'[.!?…]["”’]?\s*$', part) for part in parts[:-1]):
            warnings.append(f"{segment.id}:forced_split_before_sentence_end")
        if not parts and segment.text_vi.strip():
            warnings.append(f"{segment.id}:no_speech_after_markup")
        for index, part in enumerate(parts, 1):
            chunks.append({"id": f"{segment.id}-p{index:03d}", "segment_id": segment.id,
                           "text": part, "pause_ms": settings.audio.paragraph_pause_ms
                           if index == len(parts) else settings.audio.sentence_pause_ms})
    return {"schema_version": 1, "chapter": chapter.chapter, "chunks": chunks, "warnings": warnings}
