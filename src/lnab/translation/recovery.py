"""Bounded, never-invented degradation for unattended production chapters.

V3.4 may continue around a failed unit, but only by keeping already validated
text, keeping the previous memory, or exporting the English source behind a
visible marker. Nothing is paraphrased by the fallback itself.
"""
import re

from lnab import tracing
from lnab.translation import formatting

TRANSPORT = re.compile(
    r"ProviderRequestFailed|timed out|timeout|connection|connect|refused|broken pipe|"
    r"server (?:error|closed)|HTTP [45]\d\d|EOF occurred", re.I)
MARKER = "⚠ [UNTRANSLATED] "


def transport_error(exc):
    return isinstance(exc, ValueError) and bool(TRANSPORT.search(str(exc)))


def degraded(ctx, *, chapter, stage, unit, kind, identifiers=(), error="", count=None):
    """Record one degradation without changing any successful/cached identity."""
    numbers = [value for value in identifiers if value]
    tracing.emit("degraded", chapter=chapter, stage=stage, unit=unit, reason_code=kind,
                 degraded_segments=len(numbers) or count or 1, count=len(numbers) or count or 1)
    row = {"chapter": chapter, "stage": stage, "unit": unit, "kind": kind,
           "ids": numbers, "error": (error or "")[:400]}
    target = getattr(ctx, "degradations", None)
    if target is None:
        target = ctx.degradations = []
    target.append(row)
    return row


def restart_owned(ctx, *, chapter, stage, unit, exc, role=None):
    """Restart the owned local service at most once per chapter, then retry. Never for an API model."""
    models = getattr(ctx, "models", None)
    if role and models and models.registry.entry(models.registry.roles[role].model).provider not in {
            "llamacpp", "local_openai"}:
        return False
    used = getattr(ctx, "_transport_restarts", set())
    if chapter in used:
        return False
    used.add(chapter)
    ctx._transport_restarts = used
    tracing.emit("service_restart", chapter=chapter, stage=stage, unit=unit,
                 error_class=type(exc).__name__, status="owned_service")
    services = getattr(ctx, "services", None)
    closer = getattr(services, "close", None)
    if closer is not None:
        closer()
    return True


def untranslated(row):
    """English source kept verbatim behind a visible, non-silent marker."""
    return MARKER + formatting.plain(row["text"])
