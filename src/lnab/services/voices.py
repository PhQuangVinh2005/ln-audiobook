"""Per-request TTS voice specs: legacy narrator clone, preset, or reference clip.

The legacy narrator clone keeps the exact old request shape and cache context so
existing audio identities stay valid. Any other voice spec is explicit and
enters both the request and the audio cache identity.
"""
from pathlib import Path

LEGACY = "narrator"


def normalize_voice_spec(spec):
    """Return None for the legacy narrator clone, else a canonical spec dict."""
    if spec is None or spec == LEGACY:
        return None
    if isinstance(spec, str):
        name = spec.strip()
        if not name:
            raise ValueError("Preset voice name must be nonempty")
        return {"kind": "preset", "name": name}
    if isinstance(spec, dict):
        kind = spec.get("kind", "preset")
        if kind == "preset":
            name = spec.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Preset voice requires a nonempty name")
            return {"kind": "preset", "name": name.strip()}
        if kind == "clone":
            reference = spec.get("reference")
            if not isinstance(reference, str) or not reference.strip():
                raise ValueError("Clone voice requires a local reference path")
            if reference.startswith(("http://", "https://")):
                raise ValueError("Reference clip must be a local path")
            return {"kind": "clone", "reference": reference}
        raise ValueError("Unknown voice spec kind")
    raise ValueError("Invalid voice spec")


def request_voice_fields(spec):
    """JSON fields sent to /v1/audio/speech; legacy keeps the old payload."""
    canonical = normalize_voice_spec(spec)
    if canonical is None:
        return {"voice": LEGACY}
    if canonical["kind"] == "preset":
        return {"voice": canonical["name"]}
    return {"voice_spec": canonical}


def resolve_voice_request(voice, voice_spec, *, resolve_preset, default_reference):
    """Server-side resolution shared by the HTTP service and synthetic tests."""
    if voice_spec is not None:
        canonical = normalize_voice_spec(voice_spec)
        if canonical is None:
            return {"kind": "clone", "name": LEGACY, "reference": default_reference}
        if canonical["kind"] == "preset":
            name = resolve_preset(canonical["name"])
            if not name:
                raise ValueError(f"Unknown preset voice: {canonical['name']}")
            return {"kind": "preset", "name": name}
        reference = canonical["reference"]
        if not Path(reference).is_file():
            raise ValueError("Reference clip does not exist")
        if Path(reference).resolve() == Path(default_reference).resolve():
            return {"kind": "clone", "name": LEGACY, "reference": str(Path(reference).resolve())}
        return {"kind": "clone", "name": "reference", "reference": str(Path(reference).resolve())}
    if voice is None:
        voice = LEGACY
    if not isinstance(voice, str) or not voice.strip():
        raise ValueError("Invalid voice")
    if voice == LEGACY:
        return {"kind": "clone", "name": LEGACY, "reference": default_reference}
    name = resolve_preset(voice)
    if not name:
        raise ValueError(f"Unknown preset voice: {voice}")
    return {"kind": "preset", "name": name}


def cache_context(settings, root, *, file_hash, resolve):
    """Audio cache context: byte-identical to the legacy clone when unset."""
    default_reference = resolve(root, settings.reference)
    spec = getattr(settings, "voice_spec", None)
    canonical = normalize_voice_spec(spec)
    if canonical is None:
        return {"reference_hash": file_hash(default_reference)}
    if canonical["kind"] == "preset":
        return {"voice_spec": {"kind": "preset", "name": canonical["name"]}}
    clip = resolve(root, canonical["reference"])
    return {"voice_spec": {"kind": "clone", "reference": canonical["reference"]},
            "voice_clip_hash": file_hash(clip)}


def preset_catalog(tts):
    """Authoritative installed voice list plus metadata for GET /v1/voices."""
    presets = getattr(tts, "_preset_voices", {}) or {}
    entries = []
    for label, name in tts.list_preset_voices():
        data = presets.get(name, {})
        entries.append({
            "name": name, "label": label,
            "description": data.get("description", ""),
            "gender": data.get("gender", ""),
            "style": data.get("style", ""),
            "featured": data.get("featured"),
            "aliases": list(data.get("aliases") or []),
        })
    return {"default": getattr(tts, "_default_voice", None), "count": len(entries),
            "voices": entries}
