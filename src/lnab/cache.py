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
        return [name for name, value in self.payload().items()
                if data_hash(value) != data_hash(previous.get(name))]
