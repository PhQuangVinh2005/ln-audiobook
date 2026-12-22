"""Common request(prompt,payload,schema,budget) adapters; no implicit API retries."""
import json
import random
from datetime import datetime, timezone
from decimal import Decimal
from email.utils import parsedate_to_datetime
from time import perf_counter, sleep

import httpx

from lnab.providers.schema_refs import with_refs
from lnab.providers.safety import CostCapExceeded, ProviderOutage, RunPaused, provider_key, require_consent

RETRYABLE = {408, 429, *range(500, 600)}
REFUSED = {401, 402, 403}  # Credential/payment/permission: waiting cannot fix it.


def read_stream(reply):
    """Collect an OpenAI-style SSE reply into the ordinary non-streamed shape."""
    content, reason, usage, done = [], None, {}, False
    for line in reply.iter_lines():
        if not line.startswith("data:"):
            continue
        line = line[5:].strip()
        if line == "[DONE]":
            done = True
            break
        event = json.loads(line)
        usage = event.get("usage") or usage
        for choice in event.get("choices") or []:
            content.append((choice.get("delta") or {}).get("content") or "")
            reason = choice.get("finish_reason") or reason
    if not done and reason is None:
        raise httpx.ReadError("stream ended without a terminal marker")  # Cut: a transport failure.
    # [DONE] without finish_reason is malformed and rejected by response_fields.
    return {"choices": [{"message": {"content": "".join(content)}, "finish_reason": reason}], "usage": usage}


def text_payload(payload):
    return payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def adapt_prompt(model, prompt, schema, root):
    if model.overlay:
        prompt += "\n" + (root / model.overlay).read_text()
    if model.structured_output != "json_schema":
        prompt += "\nReturn only JSON satisfying this schema:\n" + json.dumps(schema, separators=(",", ":"))
    return prompt


class LocalProvider:
    def __init__(self, model, pool, root, *, legacy=False):
        self.model, self.pool, self.root = model, pool, root
        self.legacy = legacy

    def client(self):
        if self.legacy:
            return self.pool.ensure("llm")
        if hasattr(self.pool, "ensure_model"):
            return self.pool.ensure_model(self.model)
        return self.pool.ensure("llm", profile=self.model.runtime_profile())

    def token_count(self, text):
        client = self.client()
        return client.token_count(text) if hasattr(client, "token_count") else len(text.encode())

    def prompt_tokens(self, prompt, payload, schema=None):
        return self.client().prompt_tokens(adapt_prompt(self.model, prompt, schema or {}, self.root),
                                           text_payload(payload))

    def request(self, prompt, payload, schema, budget, *, temperature=0, seed=42, **_):
        client = self.client()
        if not hasattr(client, "request"):
            result = client.chat(prompt, text_payload(payload), max_tokens=budget.output,
                                 temperature=temperature, seed=seed)
            return {**result, "content": json.dumps(result["output"]), "finish_reason": "stop",
                    "reasoning": "", "cost": "0", "provider": "llamacpp"}
        response = client.request(adapt_prompt(self.model, prompt, schema, self.root),
            text_payload(payload), schema=schema if self.model.structured_output == "json_schema" else None,
            max_tokens=budget.output, temperature=temperature, seed=seed)
        return {**response, "cost": "0", "provider": "llamacpp"}


class LocalOpenAIProvider:
    """Free local transport; paid-API credentials/consent/ledger are never bypassed."""
    def __init__(self, model, pool, root):
        self.model, self.pool, self.root = model, pool, root

    def client(self):
        return self.pool.ensure_openai(self.model)

    def token_count(self, text):
        return self.client().token_count(text)

    def prompt_tokens(self, prompt, payload, schema=None):
        prompt = adapt_prompt(self.model, prompt, schema or {}, self.root)
        return self.client().prompt_tokens(prompt, text_payload(payload), schema)

    def request(self, prompt, payload, schema, budget, *, temperature=0, seed=42, **_):
        result = self.client().request(adapt_prompt(self.model, prompt, schema, self.root),
            text_payload(payload), schema=schema, max_tokens=budget.output, temperature=temperature, seed=seed)
        return {**result, "cost": "0", "provider": "local_openai"}


class _Attempt(Exception):
    """One failed network attempt; never carries provider text."""
    def __init__(self, status=None, retry_after=None, unprocessed=False):
        self.status, self.retry_after, self.unprocessed = status, retry_after, unprocessed


def retry_after(value):
    """Seconds from a Retry-After header (delta or HTTP date); None if absent/invalid."""
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        try:
            return max(0.0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError):
            return None


class APIProvider:
    def __init__(self, model, root, work, ledger, *, transport=None, cancel_check=None, sleep=sleep):
        self.model, self.root, self.work, self.ledger, self.transport = model, root, work, ledger, transport
        self.cancel_check, self.sleep = cancel_check or (lambda: None), sleep

    def wait(self, seconds):
        """Sleep in short slices so cancel/pause is honoured during backoff."""
        while seconds > 0:
            self.cancel_check()
            self.sleep(min(seconds, 1))
            seconds -= 1

    def post(self, url, headers, body, call_id, maximum, fallback, fallback_cap):
        """Bounded retries of transport failures. Returns (data, ledger id of the answered attempt, retained USD).

        Ledger per network attempt: a 401/402/403/429 or a connection that never opened was provably not
        processed, so its reservation is released. A timeout, 408/5xx or cut stream may have been billed:
        its reservation stays at the upper bound. Each retry reserves again under its own ID."""
        model, retained = self.model, Decimal(0)
        for n in range(model.max_retries + 1):
            self.cancel_check()
            attempt = self.ledger.reserve(call_id if n == 0 else f"{call_id}#{n}", maximum,
                                          fallback=fallback, fallback_cap=fallback_cap)
            try:
                try:
                    with httpx.Client(timeout=model.timeout_s, trust_env=False, transport=self.transport) as client:
                        with client.stream("POST", url, json=body, headers=headers) as reply:
                            if reply.status_code >= 400:
                                raise _Attempt(reply.status_code, retry_after(reply.headers.get("retry-after")),
                                               reply.status_code in REFUSED | {429})
                            if model.stream:
                                data = read_stream(reply)
                            else:
                                reply.read()
                                data = reply.json()
                except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
                    raise _Attempt(unprocessed=True) from None
                except httpx.HTTPError:
                    raise _Attempt() from None
                except ValueError:
                    raise ProviderRequestFailed(
                        "Provider request failed; details redacted; reservation retained") from None
            except _Attempt as failure:
                if failure.unprocessed:
                    self.ledger.release(attempt)
                else:
                    retained += Decimal(str(maximum))
                if failure.status in REFUSED:
                    raise ProviderOutage(f"{model.provider} HTTP {failure.status}: credential, payment or "
                                         "permission refused; fix it and resume", retained) from None
                if failure.status is not None and failure.status not in RETRYABLE:
                    raise ProviderRequestFailed(
                        f"{model.provider} HTTP {failure.status}; cost reservation retained") from None
                delay = max(min(model.backoff_cap_s, model.backoff_s * 2 ** n) * random.uniform(.5, 1),
                            failure.retry_after or 0)
                if n == model.max_retries or delay > model.backoff_cap_s:
                    raise ProviderOutage(f"{model.provider} unavailable after {n + 1} attempt(s) "
                                         f"(HTTP {failure.status or 'transport'}); resume later", retained) from None
                self.wait(delay)
            else:
                return data, attempt, retained

    def token_count(self, text):
        # Conservative byte upper bound, no remote tokenization or data disclosure.
        return len(text.encode("utf-8"))

    def prompt_tokens(self, prompt, payload, schema=None):
        text = adapt_prompt(self.model, prompt, schema or {}, self.root) + text_payload(payload)
        counted = self.model.schema_counted or self.model.structured_output != "json_schema"
        return self.token_count(text) + (self.token_count(json.dumps(schema or {})) if counted else 0) + 4096

    def request(self, prompt, payload, schema, budget, *, temperature=0, seed=42, call_id,
                fallback=False, fallback_cap=None):
        model = self.model
        if not model.verified:
            raise ValueError("API model metadata/capabilities/prices must be verified before use")
        require_consent(self.work / "model-permissions.json", model)
        if self.ledger is None:
            raise CostCapExceeded("API inference requires --model-run-id and --model-cost-cap")
        key = provider_key(self.root, model.key_env)
        if not key:
            raise ProviderCredentialMissing(f"Required credential {model.key_env} is missing from SecretStore/env")
        if model.thinking and not model.request_extra:
            raise ValueError("API thinking needs its vendor fields in request_extra")
        prompt = adapt_prompt(model, prompt, schema, self.root)
        text = text_payload(payload)
        if model.provider == "openai_compatible":
            url, headers = model.base_url.rstrip("/") + "/chat/completions", {"Authorization": "Bearer " + key}
            body = {"model": model.model, "messages": [{"role": "system", "content": prompt},
                    {"role": "user", "content": text}], "max_tokens": budget.output,
                    "temperature": temperature, **model.request_extra}
            if model.stream:
                body.update(stream=True, stream_options={"include_usage": True})
            if model.structured_output == "json_schema":
                body["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": "result", "strict": True,
                    "schema": with_refs(schema) if model.schema_refs else schema}}
            elif model.structured_output == "json_mode":
                body["response_format"] = {"type": "json_object"}
        elif model.provider == "anthropic":
            url = model.base_url.rstrip("/") + "/messages"
            headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
            body = {"model": model.model, "system": prompt, "messages": [{"role": "user", "content": text}],
                    "max_tokens": budget.output, "temperature": temperature}
            if model.structured_output == "json_schema":
                body["tools"] = [{"name": "result", "description": "Return the structured result",
                                  "input_schema": schema}]
                body["tool_choice"] = {"type": "tool", "name": "result"}
        elif model.provider == "gemini":
            url = model.base_url.rstrip("/") + "/models/" + model.model + ":generateContent"
            headers = {"x-goog-api-key": key}
            body = {"systemInstruction": {"parts": [{"text": prompt}]},
                    "contents": [{"role": "user", "parts": [{"text": text}]}],
                    "generationConfig": {"maxOutputTokens": budget.output, "temperature": temperature}}
            if model.structured_output != "prompt_only":
                body["generationConfig"]["responseMimeType"] = "application/json"
            if model.structured_output == "json_schema":
                body["generationConfig"]["responseJsonSchema"] = schema
        else:
            raise ValueError("No adapter for provider")
        billed = {k: v for k, v in body.items() if k != "response_format" or model.schema_counted}
        bound = len(json.dumps(billed, ensure_ascii=False).encode()) + 4096
        if bound > budget.input:
            raise ValueError("Conservative API request bound exceeds selected model input budget")
        price = model.cost_per_million
        maximum = (price.input * bound + price.output * budget.output) / 1000000
        start = perf_counter()
        # Never log bodies/headers/URLs/exceptions from providers: SDK/HTTP errors
        # may contain credentials or echoed book data.
        data, attempt, retained = self.post(url, headers, body, call_id, maximum, fallback, fallback_cap)
        try:
            content, reason, inputs, outputs = response_fields(model.provider, data)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            raise ProviderRequestFailed("Malformed provider response; details redacted; reservation retained") from None
        cost, settled = maximum, False  # Missing usage never refunds a reservation optimistically.
        if inputs is not None and outputs is not None:
            cost, settled = (price.input * inputs + price.output * outputs) / 1000000, True
            self.ledger.settle(attempt, cost)
        content = content.replace(key, "[REDACTED]")
        return {"content": content, "finish_reason": reason, "reasoning": "", "seconds": perf_counter() - start,
                "usage": {"prompt_tokens": inputs, "completion_tokens": outputs, "cached_tokens": cached_tokens(data)},
                "cost": str(cost), "settled_usd": str(cost) if settled else "0",
                "retained_usd": str(retained + (0 if settled else Decimal(str(maximum)))),
                "provider": model.provider}


def cached_tokens(data):
    """Optional OpenAI-style cached input tokens. Still charged at the full input price (conservative)."""
    value = ((data.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    return value if type(value) is int and value >= 0 else None


def response_fields(provider, data):
    """Validate accounting and redact malformed provider data at the adapter boundary."""
    if provider == "openai_compatible":
        choice, usage = data["choices"][0], data.get("usage", {})
        content, reason = choice["message"].get("content", ""), choice["finish_reason"]
        inputs, outputs = usage.get("prompt_tokens"), usage.get("completion_tokens")
    elif provider == "anthropic":
        blocks, usage = data["content"], data.get("usage", {})
        tool = next((b for b in blocks if b["type"] == "tool_use"), None)
        content = json.dumps(tool["input"]) if tool else "".join(b.get("text", "") for b in blocks)
        reason = "stop" if data["stop_reason"] in {"end_turn", "tool_use"} else "length"
        inputs, outputs = usage.get("input_tokens"), usage.get("output_tokens")
    else:
        choice, usage = data["candidates"][0], data.get("usageMetadata", {})
        content = "".join(p.get("text", "") for p in choice["content"]["parts"])
        reason = "stop" if choice["finishReason"] == "STOP" else "length"
        inputs, outputs = usage.get("promptTokenCount"), usage.get("candidatesTokenCount")
    if not isinstance(content, str) or not isinstance(reason, str):
        raise ValueError("Invalid content")
    if any(value is not None and (type(value) is not int or value < 0) for value in (inputs, outputs)):
        raise ValueError("Invalid usage")
    return content, reason, inputs, outputs


class ProviderRequestFailed(RuntimeError):
    pass


class ProviderCredentialMissing(RunPaused):
    pass
