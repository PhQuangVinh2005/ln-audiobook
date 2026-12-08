"""Explicit semantic identities for expensive work; NEVER hash Python sources."""
from dataclasses import dataclass
from typing import Any

from lnab.storage import data_hash


class StaleWork(RuntimeError):
    """Completed output needs an explicit regeneration request."""


class BlockedWork(RuntimeError):
    """An earlier dependency or approval is not valid."""


class CancelledWork(RuntimeError):
    """Cancellation acknowledged at a safe checkpoint."""


@dataclass(frozen=True)
class CacheIdentity:
    stage_version: int
    model: dict
    prompts: dict
    settings: dict
    glossary: str
    context: dict
    inputs: Any

    def payload(self) -> dict:
        return dict(self.__dict__)

    @property
    def key(self) -> str:
        return data_hash(self.payload())

    def changes(self, previous: dict) -> list[str]:
        changed = []
        for name, value in self.payload().items():
            before = previous.get(name)
            if data_hash(value) == data_hash(before):
                continue
            if isinstance(value, dict) and isinstance(before, dict):
                changed.extend(f"{name}.{key}" for key in sorted(set(value) | set(before))
                               if data_hash(value.get(key)) != data_hash(before.get(key)))
            else:
                changed.append(name)
        return changed
