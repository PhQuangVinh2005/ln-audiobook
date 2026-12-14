"""Local-only HTTP transport. No request bodies, headers or response bodies in logs/errors."""
import os
import re
import socket
import ipaddress
from time import perf_counter

import httpx

from lnab.cache import StaleWork
from lnab.services.dialects import Dialect, byte_bound, local_tokenizer


class LocalServiceError(RuntimeError):
    pass


def headers_for(key_env):
    if not key_env:
        return {}
    key = os.environ.get(key_env)
    if not key:
        raise LocalServiceError(f"Required local service environment variable {key_env} is unset")
    if not key.isascii() or any(ord(char) < 33 or ord(char) > 126 for char in key):
        raise LocalServiceError("Invalid local service credential; value withheld")
    return {"Authorization": "Bearer " + key}


def check_loopback(service):
    if not service.allow_network:
        # Literal localhost is allowed only when ALL resolutions are loopback.
        try:
            addresses = socket.getaddrinfo(service.host, service.port, type=socket.SOCK_STREAM)
            if not addresses or any(not ipaddress.ip_address(a[4][0]).is_loopback for a in addresses):
                raise LocalServiceError("Local service resolved to a non-loopback address")
        except socket.gaierror:
            raise LocalServiceError("Local service address could not be verified") from None


class OpenAIClient:
    def __init__(self, service, model, root, *, transport=None):
        self.spec, self.model, self.root = service, model, root
        check_loopback(service)
        self.dialect = Dialect(service)
        self.tokenizer = local_tokenizer(root / service.tokenizer) if service.tokenizer else None
        self.client = httpx.Client(base_url=service.base_url, timeout=600, trust_env=False,
            follow_redirects=False, headers=headers_for(model.key_env or service.key_env), transport=transport)
        self.server_version = None

    def close(self):
        self.client.close()

    def ready(self):
        try:
            return self.dialect.ready(self.client, self.model.model)
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
            raise LocalServiceError("Local readiness check failed; details redacted") from None

    def verify_version(self):
        try:
            actual = self.dialect.version(self.client)
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            raise LocalServiceError("Local runtime metadata unavailable; details redacted") from None
        expected = self.spec.runtime_manifest
        if self.spec.dialect != "generic" and expected is None:
            raise LocalServiceError("Pin runtime_manifest build_string before inference")
        if expected and actual is not None and actual != expected.build_string:
            raise StaleWork("Local server build differs from pinned runtime manifest; explicit reconciliation required")
        self.server_version = actual
        return actual

    def token_count(self, text):
        try:
            measured = self.dialect.token_count(self.client, text, self.model.model)
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            raise LocalServiceError("Local token measurement failed; details redacted") from None
        if measured is None:
            return len(self.tokenizer.encode(text, add_special_tokens=False)) if self.tokenizer else len(text.encode())
        if type(measured) is not int or measured < 0:
            raise LocalServiceError("Invalid local token count")
        return measured

    def prompt_tokens(self, prompt, text, schema=None):
        try:
            measured = self.dialect.prompt_tokens(
                self.client, prompt, text, self.model.model, self.model.thinking)
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            raise LocalServiceError("Local prompt measurement failed; details redacted") from None
        if measured is None and self.tokenizer:
            measured = len(self.tokenizer.apply_chat_template(
                [{"role": "system", "content": prompt}, {"role": "user", "content": text}],
                tokenize=True, add_generation_prompt=True, enable_thinking=self.model.thinking))
        if measured is None:
            return byte_bound(prompt, text, schema)
        if type(measured) is not int or measured < 0:
            raise LocalServiceError("Invalid local prompt count")
        return measured

    def request(self, prompt, text, *, schema, max_tokens, temperature=0, seed=42):
        body = self.dialect.body(self.model, prompt, text, schema, temperature=temperature,
                                 seed=seed, max_tokens=max_tokens)
        start = perf_counter()
        try:
            response = self.client.post("/v1/chat/completions", json=body)
            if response.status_code >= 300:
                raise LocalServiceError(f"Local service HTTP {response.status_code}; details redacted")
            result = self.dialect.fields(response.json())
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, AttributeError):
            raise LocalServiceError("Local completion failed; details redacted") from None
        if (not self.model.thinking and result["reasoning"] or
                re.search(r"</?think\s*>", result["content"], re.I)):
            raise LocalServiceError("Reasoning leaked while disabled; response withheld")
        key = os.environ.get(self.model.key_env or self.spec.key_env or "", "")
        if key:
            result["content"] = result["content"].replace(key, "[REDACTED]")
        elapsed = perf_counter() - start
        tokens = result["usage"].get("completion_tokens")
        return {**result, "seconds": elapsed,
                "output_tokens_per_wall_second": tokens / elapsed if tokens else None}
