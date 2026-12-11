"""Lossless plain alignment plus explicit inline emphasis and stable style-span IDs."""
import re


SPAN_TYPES = ("thought", "neurospeak", "recorded_message", "recalled_speech",
              "dream_voice", "sfx", "emphasis", "term_or_title")
CHANNELS = ("spoken", "neurospeak", "message", "recalled")
CUE_TYPES = ("speech_tag", "vocative", "quote_boundary", "turn_taking",
             "pov_inner_voice", "formatting", "context")


def spans(row, style="italic"):
    selected = sorted({(s["start"], s["end"]) for s in row.get("styles", []) if s["style"] == style})
    result = []
    for number, (start, end) in enumerate(selected, 1):
        if not 0 <= start < end <= len(row["text"]):
            raise ValueError(f"Invalid {style} range in {row['id']}")
        result.append({"id": f"{row['id']}-{style[0]}{number:03d}", "start": start, "end": end,
                       "text": row["text"][start:end]})
    return result


def marked(row):
    text = row["text"]
    ranges = {style: spans(row, style) for style in ("bold", "italic")}
    boundaries = sorted({0, len(text), *(v for items in ranges.values()
                                       for s in items for v in (s["start"], s["end"]))})
    output, active = [], []
    for start, end in zip(boundaries, boundaries[1:]):
        wanted = [style for style in ("bold", "italic") if any(
            s["start"] <= start and end <= s["end"] for s in ranges[style])]
        if wanted != active:
            output.extend("**" if style == "bold" else "*" for style in reversed(active))
            output.extend("**" if style == "bold" else "*" for style in wanted)
            active = wanted
        output.append(text[start:end])
    output.extend("**" if style == "bold" else "*" for style in reversed(active))
    return "".join(output)


def payload(row):
    return {"id": row["id"], "scene_id": row.get("scene_id", ""), "en": marked(row),
            "plain": row["text"], "kind_hint": row["kind"],
            "italic_spans": spans(row)}


def quotes(row):
    """Stable segment-local quote inventory, including nested/unfinished quotations.

    Apostrophes inside words are not quote delimiters. An unmatched opening
    quote covers the rest of the segment, as PDF segmentation may cut a turn.
    """
    text, stack, ranges = row["text"], [], []
    opening = {"“": "”", "‘": "’", "«": "»", "「": "」", "『": "』"}
    for offset, char in enumerate(text):
        slashes = len(text[:offset]) - len(text[:offset].rstrip("\\"))
        if slashes % 2:
            continue
        if char in {"'", "’", "‘"}:
            before = text[offset - 1] if offset else ""
            after = text[offset + 1] if offset + 1 < len(text) else ""
            if before.isalnum() and (after.isalnum() or not stack or stack[-1][1] not in {"'", "’"}):
                continue
        if stack and char == stack[-1][1]:
            start, _ = stack.pop()
            if offset > start + 1:
                ranges.append((start, offset + 1, False, False))
        elif char in set(opening.values()) or (
                char == '"' and not stack and offset and not text[offset + 1:].strip()):
            # A PDF segment can contain only the end of a quoted turn.
            if offset:
                ranges.append((0, offset + 1, False, True))
        elif char in opening or char in {'"', "'"}:
            stack.append((offset, opening.get(char, char)))
    ranges += [(start, len(text), True, False) for start, _ in stack if start + 1 < len(text)]
    return [{"id": f"{row['id']}-q{number:03d}", "start": start, "end": end,
             "text": text[start:end], "open_ended": incomplete, "open_start": open_start}
            for number, (start, end, incomplete, open_start) in enumerate(sorted(ranges), 1)]


def cue_normalized(text):
    text = str(text).translate(str.maketrans({
        "“": '"', "”": '"', "‘": "'", "’": "'", "…": "...",
        "—": "-", "–": "-", "−": "-", "‐": "-"}))
    text = re.sub(r"\s*-\s*", "-", text)
    text = re.sub(r"\.\s*\.\s*\.", "...", text)
    return re.sub(r"\s+", " ", text).casefold().strip()


def literal_cue(quote, texts):
    if not quote:
        return True  # Structural/inference cues need no fabricated quotation.
    parts = [cue_normalized(p).strip() for p in re.split(r"(?:\.{3}|…)", quote)]
    parts = [p for p in parts if p]
    if not parts:
        return any(cue_normalized(quote) in cue_normalized(t) for t in texts)
    for text in texts:
        text, cursor = cue_normalized(text), 0
        for part in parts:
            found = text.find(part, cursor)
            if found < 0:
                break
            cursor = found + len(part)
        else:
            return True
    return False
