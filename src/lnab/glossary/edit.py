"""Decisions made on the page, written into the same editable YAML a person can edit by hand.

Only the entry concerned is rewritten. Every other byte, including notes, stays, and the
previous file is kept under versions/files. Translated chapters are never touched.
"""
import hashlib
import re

import yaml

from lnab.storage import ArtifactConflict, atomic_write
from lnab.translation.contracts import Address, Character, Fact
from lnab.translation.evidence import stable_id

LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
TERM_CHARS = 40
RENDERING_CHARS = 120


def _read(path):
    """Raw text, parsed entries and the text span of each entry."""
    raw = path.read_text(encoding="utf-8") if path.is_file() else ""
    try:
        node, rows = yaml.compose(raw, Loader=LOADER), yaml.load(raw, Loader=LOADER) or []
    except yaml.YAMLError as exc:
        raise ArtifactConflict(f"{path.name}: lỗi cú pháp YAML, chưa sửa gì: {exc}") from exc
    if not isinstance(rows, list):
        raise ArtifactConflict(f"{path.name} phải là một danh sách, chưa sửa gì")
    if not rows:
        return raw, [], []
    lines = raw.splitlines(keepends=True)
    starts = [item.start_mark.line for item in node.value]
    if node.flow_style or len(set(starts)) != len(starts):
        raise ArtifactConflict(f"{path.name} viết theo dạng một dòng, hãy sửa bằng tay")
    spans = []
    for start, stop in zip(starts, [*starts[1:], len(lines)], strict=True):
        while stop > start + 1 and re.match(r"\s*(?:#.*)?$", lines[stop - 1]):
            stop -= 1  # Notes between two entries belong to neither.
        spans.append((start, stop))
    return raw, rows, spans


def _write(series, path, raw, changes, spans, added=()):
    """changes: {index: new entry, or None to remove it}."""
    lines = raw.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    for index in sorted(changes, reverse=True):
        start, stop = spans[index]
        if any(re.search(r"(?:^|\s)#", line) for line in lines[start:stop]):
            raise ArtifactConflict(f"{path.name}: mục này có ghi chú riêng của anh bên trong, hãy sửa bằng tay")
        lines[start:stop] = [] if changes[index] is None else [_dump(changes[index])]
    text = "".join(lines)
    if not spans:  # "[]" or an empty file; notes stay.
        text = "".join(line for line in lines if line.lstrip().startswith("#"))
    text += "".join(_dump(item) for item in added)
    expected = [i for i in range(len(spans)) if changes.get(i, True) is not None]
    if len(yaml.load(text, Loader=LOADER) or []) != len(expected) + len(added):
        raise ArtifactConflict(f"{path.name}: không ghi an toàn được, hãy sửa bằng tay")
    if raw:
        kept = series / "versions/files" / hashlib.sha256(raw.encode()).hexdigest()
        if not kept.exists():
            atomic_write(kept, raw)
    atomic_write(path, text)


def _dump(item):
    return yaml.safe_dump([item], allow_unicode=True, sort_keys=False, width=120)


def _term(value, label, limit=TERM_CHARS):
    value = value.strip()
    if not value or len(value) > limit or not re.fullmatch(r"[^\n\r<>/|]+", value):
        raise ValueError(f"{label}: cần đúng một cách gọi, tối đa {limit} ký tự")
    return value


def set_address(series, from_id, to_id, self_term="", other_term="", *, identifier=None, status="approved", volume):
    """Approve, change or reject how one person addresses another. One direction only."""
    if status not in {"approved", "rejected"}:
        raise ValueError("Trạng thái không hợp lệ")
    known = {c["id"] for c in _read(series / "characters.yaml")[1]}
    if not {from_id, to_id} <= known or from_id == to_id:
        raise ValueError("Không có nhân vật này")
    path = series / "address.yaml"
    raw, rows, spans = _read(path)
    models = [Address.model_validate(r) for r in rows]

    def same_case(a, b):
        return (a.from_id, a.to_id, a.persona_id, a.knowledge_condition) == (
            b.from_id, b.to_id, b.persona_id, b.knowledge_condition)
    fresh = Address(id=stable_id("addr", "manual", from_id, to_id), from_id=from_id, to_id=to_id, kind="user_decision",
                    self_term="-", other_term="-", basis="user decision", status="approved",
                    valid_from={"volume": volume, "chapter": 1})
    if identifier:
        index = next((i for i, m in enumerate(models) if m.id == identifier and
                      (m.from_id, m.to_id) == (from_id, to_id)), None)
        if index is None:
            raise ValueError("Không có mục xưng hô này")
    else:
        index = next((i for i, m in enumerate(models) if m.id == fresh.id or
                      m.status == "approved" and same_case(m, fresh)), None)
    if status == "rejected":
        if index is None:
            raise ValueError("Không có mục xưng hô này")
        changed = models[index].model_copy(update={"status": "rejected", "rejection_reason": "user_decision"})
        return _write(series, path, raw, {index: changed.model_dump()}, spans)
    update = {"self_term": _term(self_term, "Tự xưng"), "other_term": _term(other_term, "Gọi người kia"),
              "status": "approved", "rejection_reason": ""}
    changed = (models[index] if index is not None else fresh).model_copy(update=update)
    changes = {i: m.model_copy(update={"status": "rejected", "rejection_reason": "replaced_by_user"}).model_dump()
               for i, m in enumerate(models) if i != index and m.status == "approved" and same_case(m, changed)}
    if index is not None:
        changes[index] = changed.model_dump()
    _write(series, path, raw, changes, spans, [] if index is not None else [changed.model_dump()])


def set_character(series, identifier, *, status=None, narration=None, inner_self=None, volume):
    """Approve or reject a card; choose the word narration and thoughts use. "" clears a word."""
    path = series / "characters.yaml"
    raw, rows, spans = _read(path)
    index = next((i for i, r in enumerate(rows) if r.get("id") == identifier), None)
    if index is None:
        raise ValueError("Không có nhân vật này")
    card = Character.model_validate(rows[index])
    if status is not None:
        if status not in {"approved", "proposed", "rejected"}:
            raise ValueError("Trạng thái không hợp lệ")
        card.status, card.rejection_reason = status, "user_decision" if status == "rejected" else ""
    for field, value, label in (("narration_default", narration, "Lời kể gọi là"), ("inner_self", inner_self, "Tự xưng khi nghĩ")):
        if value is None:
            continue
        value = _term(value, label) if value.strip() else ""
        chosen = next((f for f in card.facts if f.field == field and f.value == value), None)
        for fact in card.facts:
            if fact.field == field and fact.status == "approved" and fact is not chosen:
                fact.status, fact.rejection_reason = "rejected", "replaced_by_user"
        if chosen:
            chosen.status, chosen.rejection_reason = "approved", ""
        elif value:
            card.facts.append(Fact(id=stable_id("fact", card.id, field, value), field=field, value=value,
                                   status="approved", valid_from={"volume": volume, "chapter": 1}))
    _write(series, path, raw, {index: card.model_dump()}, spans)


def glossary(series):
    return [{"source": r["source"], "vi": r["vi"]} for r in _read(series / "glossary.yaml")[1]]


def _find(rows, sources):
    wanted = {s.casefold() for s in sources}
    return [i for i, r in enumerate(rows) if wanted & {s.casefold() for s in r["source"]}]


def set_term(series, sources, rendering):
    """One required rendering for the listed English forms; replaces an entry sharing any of them."""
    sources = list(dict.fromkeys(_term(s, "Tiếng Anh", RENDERING_CHARS) for s in sources))
    if not sources:
        raise ValueError("Cần ít nhất một từ tiếng Anh")
    item = {"source": sources, "vi": _term(rendering, "Tiếng Việt", RENDERING_CHARS), "status": "approved"}
    path = series / "glossary.yaml"
    raw, rows, spans = _read(path)
    found = _find(rows, sources)
    changes = {i: None for i in found[1:]} | ({found[0]: item} if found else {})
    _write(series, path, raw, changes, spans, [] if found else [item])


def remove_term(series, source):
    path = series / "glossary.yaml"
    raw, rows, spans = _read(path)
    found = _find(rows, [source])
    if not found:
        raise ValueError("Không có thuật ngữ này")
    _write(series, path, raw, {i: None for i in found}, spans)
