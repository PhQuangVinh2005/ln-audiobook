"""Persistent private credentials. Neither repr, statuses nor errors expose values."""
from dataclasses import dataclass
import os
from pathlib import Path
import re
from typing import Literal

from lnab.local_config import LocalConfigError, atomic_yaml, read_mapping, yaml_lock


@dataclass(frozen=True)
class SecretStatus:
    name: str
    is_set: bool
    source: Literal["local_store", "env", "missing"]
    masked_hint: str


def check_name(name):
    if not isinstance(name, str) or not re.fullmatch(r"[A-Z_][A-Z0-9_]{0,127}", name):
        raise ValueError("Secret name must be an uppercase identifier")


class SecretStore:
    def __init__(self, secrets_path=Path("config/local.secrets.yaml"), *, environ=None):
        self.path = Path(secrets_path)
        self.environ = os.environ if environ is None else environ

    def _read(self):
        data = read_mapping(self.path, private=True)
        values = data.get("secrets", {})
        if set(data) - {"secrets"} or not isinstance(values, dict):
            raise LocalConfigError("Invalid secret store schema; details redacted")
        for name, value in values.items():
            check_name(name)
            if not isinstance(value, str) or "\n" in value or "\r" in value:
                raise LocalConfigError("Secret values must be single-line strings; details redacted")
        return values

    def _resolve(self, name):
        check_name(name)
        value = self._read().get(name)
        if value:
            return value, "local_store"
        value = self.environ.get(name)
        return (value, "env") if value else (None, "missing")

    def get_secret(self, name: str) -> str | None:
        return self._resolve(name)[0]

    def set_secret(self, name: str, value: str) -> None:
        check_name(name)
        if not isinstance(value, str) or not value.strip() or any(c in value for c in "\r\n"):
            raise ValueError("Secret must be a nonempty single-line string")
        with yaml_lock(self.path):
            values = self._read()
            values[name] = value
            atomic_yaml(self.path, {"secrets": values})

    def unset_secret(self, name: str) -> bool:
        check_name(name)
        with yaml_lock(self.path):
            values = self._read()
            if name not in values:
                return False
            del values[name]
            atomic_yaml(self.path, {"secrets": values})
        return True

    def list_secret_statuses(self, names: list[str]) -> list[SecretStatus]:
        result = []
        for name in names:
            value, source = self._resolve(name)
            result.append(SecretStatus(name, bool(value), source,
                                      "***" + value[-4:] if value and len(value) >= 8 else "***"))
        return result
