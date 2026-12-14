"""Fail-closed admission for configured external services; never stop their owners."""
import errno
import socket

from lnab.services.openai_client import check_loopback


def external_running(spec):
    check_loopback(spec)
    try:
        addresses = socket.getaddrinfo(spec.host, spec.port, type=socket.SOCK_STREAM)
        if not addresses:
            raise OSError("No resolved service addresses")
        for address in {row[4][0] for row in addresses}:
            try:
                with socket.create_connection((address, spec.port), timeout=2):
                    return True  # Listening/loading/authenticated all count as UP.
            except OSError as exc:
                if exc.errno != errno.ECONNREFUSED:
                    raise
        return False  # Every resolved address explicitly refused.
    except OSError:
        raise RuntimeError("Cannot establish whether external service is stopped; refusing GPU launch") from None


def assert_external_stopped(root, services=None, *, registry_path="config/models.yaml", except_id=None):
    if services is None:
        path = root / registry_path
        if not path.is_file():
            return
        from lnab.providers.registry import load_registry
        services = load_registry(path).services
    for identifier, spec in services.items():
        if spec.lifecycle != "external" or identifier == except_id:
            continue
        if external_running(spec):
            raise RuntimeError(f"stop {identifier} first")
