"""Small offset-preserving rich-text operations; no inferred thought/speaker labels."""
import re

from lnab.models import SourceAnchor, StyleRange
from lnab.storage import ArtifactConflict

STAGE_VERSION = 1


def slice_styles(styles, start, end):
    return [s.model_copy(update={"start": max(s.start, start) - start,
                                 "end": min(s.end, end) - start})
            for s in styles if s.start < end and s.end > start]


def shift_styles(styles, offset):
    return [s.model_copy(update={"start": s.start + offset, "end": s.end + offset})
            for s in styles]


def normalize(text, styles):
    """Apply the legacy reflow exactly, projecting ranges through deleted characters."""
    chars = [(c, i) for i, c in enumerate(text) if c != "\u00ad"]
    chars = [(" " if c == "\u00a0" else c, i) for c, i in chars]
    interim = "".join(c for c, _ in chars)
    deleted = {i for m in re.finditer(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", interim)
               for i in range(m.start(), m.end())}
    chars = [pair for i, pair in enumerate(chars) if i not in deleted]
    out, origins = [], []
    for char, origin in chars:
        if char.isspace():
            if out and out[-1] != " ":
                out.append(" ")
                origins.append(origin)
        else:
            out.append(char)
            origins.append(origin)
    if out and out[-1] == " ":
        out.pop()
        origins.pop()
    ranges = []
    for span in styles:
        indices = [i for i, origin in enumerate(origins) if span.start <= origin < span.end]
        if indices:
            start, end = indices[0], indices[-1] + 1
            while start < end and out[start].isspace():
                start += 1
            while end > start and out[end - 1].isspace():
                end -= 1
            if start < end:
                ranges.append(span.model_copy(update={"start": start, "end": end}))
    return "".join(out), ranges


def render(text, styles):
    """Render nested or crossing evidence ranges as balanced Markdown runs."""
    if not styles:
        return text
    points = sorted({0, len(text), *(s.start for s in styles), *(s.end for s in styles)})
    runs = []
    for start, end in zip(points, points[1:]):
        active = tuple(kind for kind in ("bold", "italic") if any(
            s.style == kind and s.start <= start and s.end >= end for s in styles))
        if runs and runs[-1][1] == active:
            runs[-1] = (runs[-1][0] + text[start:end], active)
        else:
            runs.append((text[start:end], active))
    result, opened = [], ()
    for chunk, active in runs:
        # Keep delimiters away from surrounding whitespace.
        left = len(chunk) - len(chunk.lstrip())
        right = len(chunk.rstrip())
        body = chunk[left:right]
        escaped = re.sub(r"([\\*_])", r"\\\1", body)
        if not body:
            result.append(chunk)
            continue
        common = 0
        while common < min(len(opened), len(active)) and opened[common] == active[common]:
            common += 1
        result.extend("**" if kind == "bold" else "*" for kind in reversed(opened[common:]))
        result.append(chunk[:left])
        result.extend("**" if kind == "bold" else "*" for kind in active[common:])
        result.append(escaped)
        if chunk[right:]:
            # Close before whitespace; reopen on the next nonempty run.
            result.extend("**" if kind == "bold" else "*" for kind in reversed(active))
            opened = ()
            result.append(chunk[right:])
        else:
            opened = active
    result.extend("**" if kind == "bold" else "*" for kind in reversed(opened))
    return "".join(result)


def parse_edited(text, anchor: SourceAnchor):
    """Read our emphasis dialect. Unbalanced edited markers are conflicts, not guesses."""
    out, spans, stack = [], [], []
    index = 0
    while index < len(text):
        if text[index] == "\\" and index + 1 < len(text) and text[index + 1] in "\\*_":
            out.append(text[index + 1])
            index += 2
            continue
        if text[index] != "*":
            out.append(text[index])
            index += 1
            continue
        end = index
        while end < len(text) and text[end] == "*":
            end += 1
        count = end - index
        if count > 3:
            raise ArtifactConflict("Unsupported emphasis markers; resolve English Markdown")
        while count:
            width = (2 if stack[-1][0] == "bold" else 1) if stack else 0
            if stack and (width == count or count == 3):
                kind, start = stack.pop()
                count -= 2 if kind == "bold" else 1
                if start == len(out):
                    raise ArtifactConflict("Empty emphasis range")
                spans.append(StyleRange(start=start, end=len(out), style=kind,
                                       anchor=anchor, evidence="human_markdown"))
            else:
                kind = "bold" if count >= 2 else "italic"
                stack.append((kind, len(out)))
                count -= 2 if kind == "bold" else 1
        index = end
    if stack:
        raise ArtifactConflict("Unbalanced emphasis markers; nothing imported")
    return "".join(out), spans
