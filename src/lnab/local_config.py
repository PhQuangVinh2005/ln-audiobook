"""Reloadable private YAML overrides; locked read/modify/atomic-replace for UI/CLI."""
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import os
from pathlib import Path
import stat
import uuid

import yaml


class LocalConfigError(ValueError):
    """Intentionally redacted: YAML parser errors can contain secret values."""


def read_mapping(path: Path, *, private=False) -> dict:
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return {}
    except OSError:
        raise LocalConfigError("Cannot open local configuration safely") from None
    with os.fdopen(fd, encoding="utf-8") as stream:
        mode = os.fstat(stream.fileno())
        if not stat.S_ISREG(mode.st_mode):
            raise LocalConfigError("Local configuration must be a regular file")
        if private and (stat.S_IMODE(mode.st_mode) & 0o177 or mode.st_uid != os.getuid()):
            raise LocalConfigError("Secret store must be owned by this user with mode 0600 or stricter")
        try:
            loaded = yaml.safe_load(stream)
            data = {} if loaded is None else loaded
        except (yaml.YAMLError, UnicodeError):
            raise LocalConfigError("Invalid local YAML; details redacted") from None
    if not isinstance(data, dict) or any(not isinstance(k, str) for k in data):
        raise LocalConfigError("Local configuration must be a string-keyed mapping")
    return data


@contextmanager
def yaml_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = path.with_name(path.stem + ".lock.yaml")
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def atomic_yaml(path, data):
    """Create the temporary file with 0600 *before* writing any bytes.

    Failed temporaries are retained privately, not deleted; config/local*.yaml
    ignores cover both temporary and lock files.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise LocalConfigError("Refusing a symlink configuration destination")
    temp = path.with_name(f"{path.stem}.{uuid.uuid4().hex}.yaml")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        yaml.safe_dump(data, stream, allow_unicode=True, sort_keys=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def deep_merge(base, changes):
    result = deepcopy(base)
    for key, value in changes.items():
        result[key] = deep_merge(result[key], value) if (
            isinstance(value, dict) and isinstance(result.get(key), dict)) else deepcopy(value)
    return result


def nonsecret(data):
    if not isinstance(data, dict) or any(not isinstance(k, str) for k in data):
        raise LocalConfigError("Runtime overrides must be a string-keyed mapping")
    for key, value in data.items():
        name = str(key).lower()
        if name in {"secrets", "api_key", "token", "password", "authorization", "bearer"} or name.endswith(
                ("_api_key", "_token", "_password", "_secret")):
            raise LocalConfigError("Credentials belong in SecretStore, not runtime overrides")
        if isinstance(value, dict):
            nonsecret(value)
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    nonsecret(item)


class LocalOverrides:
    def __init__(self, path=Path("config/local.yaml")):
        self.path = Path(path)

    def read(self):
        data = read_mapping(self.path)
        nonsecret(data)
        return data

    def merged(self, defaults):
        return deep_merge(defaults, self.read())

    def update(self, changes, *, validate=None, normalize=lambda data: data):
        """Partial recursive merge; validator runs before committing any change."""
        nonsecret(changes)
        with yaml_lock(self.path):
            result = deep_merge(normalize(self.read()), normalize(changes))
            if validate:
                validate(result)
            atomic_yaml(self.path, result)
        return result
