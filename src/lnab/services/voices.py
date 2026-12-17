"""Single-voice preset selection; local clone compatibility is explicit opt-in."""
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


def resolve_voice_request(voice, voice_spec, *, resolve_preset, default_reference="", allow_clone=False):
    """Server-side resolution shared by the HTTP service and synthetic tests."""
    if voice_spec is not None:
        canonical = normalize_voice_spec(voice_spec)
        if canonical is None:
            if not allow_clone:
                raise ValueError("Clone narrator is disabled; select an explicit preset voice")
            return {"kind": "clone", "name": LEGACY, "reference": default_reference}
        if canonical["kind"] == "preset":
            name = resolve_preset(canonical["name"])
            if not name:
                raise ValueError(f"Unknown preset voice: {canonical['name']}")
            return {"kind": "preset", "name": name}
        if not allow_clone:
            raise ValueError("Clone reference voices are disabled; select a preset voice")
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
        if not allow_clone:
            raise ValueError("No preset voice selected; clone narrator is disabled")
        return {"kind": "clone", "name": LEGACY, "reference": default_reference}
    name = resolve_preset(voice)
    if not name:
        raise ValueError(f"Unknown preset voice: {voice}")
    return {"kind": "preset", "name": name}


def configured_voice(settings):
    """Effective per-request voice: explicit voice_spec wins, then tts.voice."""
    spec = normalize_voice_spec(getattr(settings, "voice_spec", None))
    if spec is not None:
        return spec
    voice = getattr(settings, "voice", None)
    if voice:
        return normalize_voice_spec(voice)
    return None


def cache_context(settings, root, *, file_hash, resolve):
    """No implicit clone reference access or legacy cache fallback."""
    canonical = configured_voice(settings)
    if canonical is None:
        return {"voice": None}
    if canonical["kind"] == "preset":
        return {"voice_spec": {"kind": "preset", "name": canonical["name"]}}
    reference = getattr(settings, "reference", None)
    if not canonical.get("reference") and reference:
        clip = resolve(root, reference)
    else:
        clip = resolve(root, canonical["reference"])
    return {"voice_spec": {"kind": "clone", "reference": canonical["reference"] or reference},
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
