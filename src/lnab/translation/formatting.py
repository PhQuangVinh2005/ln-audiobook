"""Stable inline translation anchors, independent of unreliable parent kinds.

Anchors may overlap (quotes and font ranges need not nest). They are not XML.
Only source-derived IDs are accepted; rendering never exposes anchor syntax.
"""
import re
from collections import Counter

from lnab.translation import rich

TAG = re.compile(r"</?(?:i|b|q):[^<>\s]+>")


def inventory(row):
    return [dict(s, tag=tag) for tag, items in (
        ("i", rich.spans(row)), ("b", rich.spans(row, "bold")), ("q", rich.quotes(row)))
        for s in items]


def tagged(row):
    events = {}
    for span in inventory(row):
        tag, sid = span["tag"], span["id"]
        events.setdefault(span["start"], []).append((1, f"<{tag}:{sid}>"))
        events.setdefault(span["end"], []).append((0, f"</{tag}:{sid}>"))
    text, out = row["text"], []
    for offset in range(len(text) + 1):
        out.extend(value for _, value in sorted(events.get(offset, [])))
        if offset < len(text):
            out.append(text[offset])
    return "".join(out)


def region(text, span):
    tag, sid = span["tag"], span["id"]
    opening, closing = f"<{tag}:{sid}>", f"</{tag}:{sid}>"
    if text.count(opening) != 1 or text.count(closing) != 1:
        return None
    start, end = text.index(opening) + len(opening), text.index(closing)
    return TAG.sub("", text[start:end]) if end >= start else None


def errors(row, text):
    expected = [token for span in inventory(row) for token in (
        f"<{span['tag']}:{span['id']}>", f"</{span['tag']}:{span['id']}>")]
    if sorted(TAG.findall(text)) != sorted(expected):
        return ["inline_anchor_ids"]
    if any(not (region(text, span) or "").strip() for span in inventory(row)):
        return ["inline_anchor_empty_or_order"]
    return []


def plain(text):
    return TAG.sub("", text)


def markdown(text):
    return TAG.sub(lambda m: "" if re.match(r"</?q:", m[0]) else
                    "**" if re.match(r"</?b:", m[0]) else "*", text)


def repair_guard(before, after):
    """A terminology repair cannot introduce HTML, anchors or emphasis markup."""
    if TAG.findall(before) != TAG.findall(after):
        raise ValueError("Repair changed inline markup; preserve existing anchors exactly")
    clean = TAG.sub("", after)
    if re.search(r"<(?:/?[A-Za-z][^>]*|!--.*?--|![A-Za-z][^>]*)>", clean, re.S):
        raise ValueError("Repair introduced HTML markup")
    def emphasis(text):
        return Counter(re.findall(r"\*+|(?<!\w)_+|_+(?!\w)|`+|~{2,}", TAG.sub("", text)))
    if emphasis(after)-emphasis(before):
        raise ValueError("Repair introduced emphasis markup")
    def other_markup(text):
        return Counter(re.findall(r"!?\[[^\]]*\]\([^)]*\)|(?m:^[ \t]{0,3}(?:#{1,6}|>|[-+*]) )",
                                  TAG.sub("", text)))
    if other_markup(after)-other_markup(before):
        raise ValueError("Repair introduced Markdown markup")
