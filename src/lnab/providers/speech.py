"""Opt-in OpenAI speech transport: binary responses, fresh keys, durable per-attempt caps."""
from decimal import Decimal
import json
from pathlib import Path
import time
from urllib.parse import urlsplit

import httpx
from pydantic import Field, model_validator

from lnab.config import StrictModel
from lnab.providers.backends import ProviderCredentialMissing, ProviderRequestFailed
from lnab.providers.safety import CostCapExceeded, provider_key, require_consent
from lnab.storage import atomic_write, json_text, library_lock


class SpeechProfile(StrictModel):
    provider: str = "openai_speech"
    enabled: bool = False
    base_url: str
    model: str = Field(min_length=1)
    api_key_env: str = Field(pattern=r"^[A-Z_][A-Z0-9_]*$")
    default_voice: str = Field(min_length=1, max_length=128, pattern=r"^[^\s\x00-\x1f]+$")
    documented_voices: list[str] = Field(default_factory=list)
    response_format: str = Field(default="mp3", pattern=r"^(mp3|wav|opus|aac|flac|pcm)$")
    speed: float = Field(1, ge=.25, le=4, allow_inf_nan=False)
    timeout_s: float = Field(120, gt=0, le=600, allow_inf_nan=False)
    retries: int = Field(1, ge=0, le=1)
    backoff_s: float = Field(1, ge=0, le=30, allow_inf_nan=False)
    usd_per_million_characters: Decimal = Field(Decimal("16.50"), gt=0, allow_inf_nan=False)
    data_policy: str = Field(min_length=1)

    @model_validator(mode="after")
    def endpoint(self):
        url = urlsplit(self.base_url)
        local = url.scheme == "http" and url.hostname in {"127.0.0.1", "::1", "localhost"}
        if (url.scheme != "https" and not local) or not url.hostname or any(
                (url.username, url.password, url.query, url.fragment)):
            raise ValueError("Speech URL requires HTTPS (or loopback tests), without credentials/query")
        if self.provider != "openai_speech":
            raise ValueError("Unsupported speech provider")
        return self


class SpeechLedger:
    """No refunds/replay for uncertain or failed attempts, including retries.

    Call/character/USD limits are durable and cannot be reset by restarting.
    Independent instances/processes serialize each reservation on disk.
    """
    def __init__(self, path, *, max_calls, max_characters, usd_cap, rate=Decimal("16.50")):
        self.path = Path(path)
        cap, rate = Decimal(str(usd_cap)), Decimal(str(rate))
        if (type(max_calls) is not int or max_calls < 1 or type(max_characters) is not int or
                max_characters < 1 or not cap.is_finite() or cap <= 0 or not rate.is_finite() or rate <= 0):
            raise ValueError("Speech requires explicit positive call/character/USD limits and price")
        self.limits = {"max_calls": max_calls, "max_characters": max_characters,
                       "usd_cap": str(cap), "rate": str(rate)}

    def read(self):
        data = json.loads(self.path.read_text()) if self.path.exists() else {
            "limits": self.limits, "attempts": {}}
        if data["limits"] != self.limits:
            raise CostCapExceeded("Speech ledger limits changed; explicit reconciliation required")
        return data

    def reserve(self, call_id, characters):
        if type(characters) is not int or characters < 1:
            raise ValueError("Speech character reservation must be a positive integer")
        if not isinstance(call_id, str) or not call_id:
            raise ValueError("Speech attempt requires an explicit nonempty identity")
        with library_lock(self.path.parent):
            data = self.read()
            rows = data["attempts"]
            if call_id in rows:
                raise CostCapExceeded("Speech attempt already reserved; no automatic paid replay")
            amount = Decimal(self.limits["rate"]) * characters / 1_000_000
            if (len(rows) + 1 > self.limits["max_calls"] or
                    sum(r["characters"] for r in rows.values()) + characters > self.limits["max_characters"] or
                    sum(Decimal(r["estimated_usd"]) for r in rows.values()) + amount >
                    Decimal(self.limits["usd_cap"])):
                raise CostCapExceeded("Speech hard call/character/USD cap reached before sending")
            rows[call_id] = {"characters": characters, "estimated_usd": str(amount), "status": "reserved"}
            atomic_write(self.path, json_text(data))
        return amount

    def record(self, call_id, status, *, content_type=None, response_bytes=None):
        with library_lock(self.path.parent):
            data = self.read()
            data["attempts"][call_id].update(status="response", http_status=status)
            if content_type is not None:
                import re
                media = content_type.split(";")[0].lower()
                data["attempts"][call_id]["content_type"] = media if re.fullmatch(
                    r"[a-z0-9.+-]+/[a-z0-9.+-]+", media) else "unrecognized"
            if response_bytes is not None:
                data["attempts"][call_id]["response_bytes"] = int(response_bytes)
            atomic_write(self.path, json_text(data))


class OpenAISpeech:
    def __init__(self, profile, root, permissions, ledger, *, store=None, transport=None, sleep=time.sleep):
        self.profile, self.root = profile, Path(root)
        self.permissions, self.ledger = Path(permissions), ledger
        self.store, self.transport, self.sleep = store, transport, sleep

    def render(self, text, *, call_id, voice=None, response_format=None):
        profile = self.profile
        if not profile.enabled:
            raise ValueError("Speech provider is disabled; explicit opt-in required")
        require_consent(self.permissions, profile)
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Speech text is empty")
        if self.ledger is None:
            raise CostCapExceeded("Speech requires durable character/USD caps")
        if Decimal(self.ledger.limits["rate"]) != profile.usd_per_million_characters:
            raise CostCapExceeded("Speech price differs from budget reservation")
        # Validate arbitrary voice IDs without inventing an enum or probing them.
        selected = SpeechProfile.model_validate(profile.model_dump() | {
            "default_voice": voice if voice is not None else profile.default_voice,
            "response_format": response_format if response_format is not None else profile.response_format})
        base = profile.base_url.rstrip("/")
        url = base + ("/audio/speech" if base.endswith("/v1") else "/v1/audio/speech")
        body = {"model": profile.model, "input": text, "voice": selected.default_voice,
                "response_format": selected.response_format, "speed": profile.speed}
        start = time.perf_counter()
        for attempt in range(profile.retries + 1):
            key = provider_key(self.root, profile.api_key_env, store=self.store)
            if not key:
                raise ProviderCredentialMissing(f"Required credential {profile.api_key_env} is missing")
            entry = f"{call_id}-{attempt}"
            amount = self.ledger.reserve(entry, len(text))
            try:
                with httpx.Client(timeout=profile.timeout_s, trust_env=False, follow_redirects=False,
                                  transport=self.transport) as client:
                    reply = client.post(url, json=body, headers={"Authorization": "Bearer " + key})
            except httpx.HTTPError:
                # A transport failure has uncertain billing. Do not replay automatically.
                raise ProviderRequestFailed("Speech transport failed; details redacted; reservation retained") from None
            self.ledger.record(entry, reply.status_code, content_type=reply.headers.get("content-type", ""),
                               response_bytes=len(reply.content))
            if reply.status_code == 200 and reply.content and reply.headers.get("content-type", "").lower().startswith(
                    ("audio/", "application/octet-stream")):
                return {"audio": reply.content, "http_status": reply.status_code,
                        "content_type": reply.headers["content-type"].split(";")[0],
                        "response_format": selected.response_format, "characters": len(text),
                        "estimated_usd": str(amount), "attempts": attempt + 1,
                        "seconds": time.perf_counter() - start}
            transient = reply.status_code == 429 or 500 <= reply.status_code <= 599
            if transient and attempt < profile.retries:
                self.sleep(profile.backoff_s)
                continue
            raise ProviderRequestFailed(
                f"Speech HTTP {reply.status_code} or invalid audio response; details redacted; reservation retained")
