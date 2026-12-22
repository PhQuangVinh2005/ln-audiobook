"""Bounded P2-only salvage. Failed receipts remain failures, never rewritten."""
import copy
import json
import re

from lnab import tracing
from lnab.translation import rich
from lnab.translation.inference import validate_schema

FLAG = "p2_validation_degraded"


def read_verified(state, path):
    file = state.ctx.paths.path(path)
    if not file.is_file():
        return None
    state.ctx.state.verify_file(path)
    return json.loads(file.read_text())


def inherited_failure(state, name, targets):
    """Reuse ONLY exhausted failures after a P2 prompt/schema-only correction."""
    base = getattr(state, "previous_base", None)
    old = getattr(state, "previous_identity", None)
    new = getattr(state, "identity_payload", None)
    if not base:
        ancestry = state.read("previous-identity.json")
        if ancestry:
            base, old = ancestry["base"], ancestry["identity"]
    if not base or not old or not new:
        return None
    from lnab.translation.analysis import STAGE_VERSION
    if old.get("stage_version") not in {5, 6, STAGE_VERSION} or new.get("stage_version") != STAGE_VERSION:
        return None
    if any(old.get(key) != new.get(key) for key in ("model", "inputs", "context", "settings", "glossary")):
        return None
    if {k: v for k, v in old["prompts"].items() if k != "analysis"} != {
            k: v for k, v in new["prompts"].items() if k != "analysis"}:
        return None
    sources = []
    for attempt in range(3):
        request = read_verified(state, f"{base}/requests/{name}-{attempt}.json")
        outcome = read_verified(state, f"{base}/outcomes/{name}-{attempt}.json")
        response_path = f"{base}/attempts/{name}-{attempt}.json"
        response = read_verified(state, response_path)
        if (not request or request["payload"].get("target_ids") != targets or not outcome or
                outcome["passed"] or outcome["reason"] == "length" or not response or
                response.get("transport_error") or response.get("reasoning") or
                response.get("finish_reason") != "stop"):
            return None
        sources.append(response_path)
    return {"targets": targets, "reason": "validation_exhausted",
            "policy_version": 1, "source_attempts": list(reversed(sources)), "inherited_from": base}


def attempted_sources(state, name):
    folder = state.ctx.paths.path(state.base+"/attempts")
    paths = [p for p in folder.glob(name+"-*.json")
             if re.fullmatch(re.escape(name)+r"-\d+\.json", p.name)]
    return [f"{state.base}/attempts/{p.name}" for p in sorted(
        paths, key=lambda p: int(p.stem.rsplit("-", 1)[1]), reverse=True)]


def reason_code(message):
    if "description" in message:
        return "missing_unlisted_description"
    if "person" in message or "as_persona" in message:
        return "invalid_participant"
    if "italic" in message or "span" in message or "quote" in message:
        return "span_contract"
    if "evidence" in message or "Look-ahead" in message:
        return "invalid_evidence"
    if message == "missing_segment":
        return "missing_segment"
    return "schema_or_semantic_contract"


def unknown_row(source, message, source_paths):
    """Unknown is explicit uncertainty, not a fabricated narration/voice label."""
    sid = source["id"]
    return {"id": sid, "kind": "unknown", "speaker": "unknown", "addressee": "unknown",
        "channel": "unknown", "model_speaker": "unknown", "model_addressee": "unknown",
        "confidence": "low", "attitude": "", "register": "unknown", "emotion": "",
        "cue_type": "context", "cue_quote": "", "cue": "context", "evidence": [sid],
        "available_from": sid, "notes": [], "warnings": [FLAG], "review_flags": [FLAG],
        "span_labels": {s["id"]: "unknown" for s in rich.spans(source)},
        "span_speakers": {s["id"]: "unknown" for s in rich.spans(source)},
        "quote_attribution": {q["id"]: {"type": "unknown", "speaker": "unknown", "addressee": "unknown",
            "channel": "unknown", "confidence": "low", "cue_type": "context"} for q in rich.quotes(source)},
        "scope": "p2_validation_recovery_not_approved",
        "degradation": {"reason": message, "reason_code": reason_code(message),
                        "source_attempts": source_paths, "policy_version": 1}}


def complete_segments(content):
    """Read complete segment values, even before a truncated trailing value.

    Follow the actual top-level JSON structure; never search arbitrary quoted
    text for IDs, repair JSON, or infer values for an incomplete segment.
    """
    decoder = json.JSONDecoder()
    result = {}
    def space(offset):
        while offset < len(content) and content[offset].isspace():
            offset += 1
        return offset
    def char(offset, expected):
        offset = space(offset)
        if content[offset:offset+1] != expected:
            raise ValueError("Incomplete JSON boundary")
        return space(offset+1)
    try:
        offset = char(0, "{")
        while content[offset:offset+1] != "}":
            key, offset = decoder.raw_decode(content, offset)
            offset = char(offset, ":")
            if key != "segments":
                _, offset = decoder.raw_decode(content, offset)
            else:
                offset = char(offset, "{")
                while content[offset:offset+1] != "}":
                    sid, offset = decoder.raw_decode(content, offset)
                    offset = char(offset, ":")
                    value, offset = decoder.raw_decode(content, offset)
                    if not isinstance(sid, str) or sid in result:
                        return {}  # Ambiguous duplicate keys cannot be trusted.
                    result[sid] = value
                    offset = space(offset)
                    if content[offset:offset+1] == "}":
                        return result
                    offset = char(offset, ",")
                return result
            offset = char(offset, ",")
    except (ValueError, TypeError):
        pass
    return result


def salvage(state, name, targets, rows, knowledge, schema, *, book, volume, source_paths=()):
    from lnab.translation.analysis import sanitize
    paths = [*attempted_sources(state, name), *source_paths]
    responses = []
    for path in paths:
        response = read_verified(state, path)
        if not response or response.get("transport_error") or response.get("reasoning"):
            continue
        segments = complete_segments(response.get("content", ""))
        if segments:
            responses.append((path, segments))
    index = {row["id"]: row for row in rows}
    result, degraded, notes, selected_sources = {}, [], [], {}
    for sid in targets:
        message = "missing_segment"
        for path, segments in responses:
            if sid not in segments:
                continue
            try:
                raw = copy.deepcopy(segments[sid])
                validate_schema(raw, schema["properties"]["segments"]["properties"][sid])
                accepted, warnings = sanitize({"segments": {sid: raw}}, [sid], rows, knowledge,
                                               book=book, volume=volume)
                result.update(accepted)
                notes.extend(warnings)
                selected_sources[sid] = path
                break
            except (ValueError, KeyError, TypeError) as exc:
                message = str(exc)
        if sid not in result:
            result[sid] = unknown_row(index[sid], message, paths)
            degraded.append(sid)
            notes.append(sid+":"+FLAG)
            tracing.emit(FLAG, **tracing.coordinates(state, sid), degraded_segments=1,
                         error_class="ValidationExhausted", reason_code=reason_code(message))
    recovery = {"segments": result, "degraded_ids": degraded, "selected_sources": selected_sources,
                "reason": "half_failed_validation", "source_attempts": paths, "policy_version": 1}
    state.save(f"recoveries/{name}.json", recovery)
    return result, notes, degraded
