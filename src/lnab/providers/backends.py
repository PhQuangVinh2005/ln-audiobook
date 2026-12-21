"""Common request(prompt,payload,schema,budget) adapters; no implicit API retries."""
import json
from time import perf_counter

import httpx

from lnab.providers.safety import CostCapExceeded, provider_key, require_consent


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


class APIProvider:
    def __init__(self, model, root, work, ledger, *, transport=None):
        self.model, self.root, self.work, self.ledger, self.transport = model, root, work, ledger, transport

    def token_count(self, text):
        # Conservative byte upper bound, no remote tokenization or data disclosure.
        return len(text.encode("utf-8"))

    def prompt_tokens(self, prompt, payload, schema=None):
        text = adapt_prompt(self.model, prompt, schema or {}, self.root) + text_payload(payload)
        return self.token_count(text) + self.token_count(json.dumps(schema or {})) + 4096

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
        if model.thinking:
            raise ValueError("API thinking controls are not yet verified; disable thinking")
        prompt = adapt_prompt(model, prompt, schema, self.root)
        text = text_payload(payload)
        if model.provider == "openai_compatible":
            url, headers = model.base_url.rstrip("/") + "/chat/completions", {"Authorization": "Bearer " + key}
            body = {"model": model.model, "messages": [{"role": "system", "content": prompt},
                    {"role": "user", "content": text}], "max_tokens": budget.output,
                    "temperature": temperature}
            if model.structured_output == "json_schema":
                body["response_format"] = {"type": "json_schema", "json_schema": {
                    "name": "result", "strict": True, "schema": schema}}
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
        bound = len(json.dumps(body, ensure_ascii=False).encode()) + 4096
        if bound > budget.input:
            raise ValueError("Conservative API request bound exceeds selected model input budget")
        price = model.cost_per_million
        maximum = (price.input * bound + price.output * budget.output) / 1000000
        self.ledger.reserve(call_id, maximum, fallback=fallback, fallback_cap=fallback_cap)
        start = perf_counter()
        # Never log bodies/headers/URLs/exceptions from providers: SDK/HTTP errors
        # may contain credentials or echoed book data. No network retries here.
        try:
            with httpx.Client(timeout=600, trust_env=False, transport=self.transport) as client:
                reply = client.post(url, json=body, headers=headers)
            if reply.status_code >= 400:
                raise ProviderRequestFailed(f"{model.provider} HTTP {reply.status_code}; cost reservation retained")
            data = reply.json()
        except (httpx.HTTPError, ValueError):
            raise ProviderRequestFailed("Provider request failed; details redacted; reservation retained") from None
        try:
            content, reason, inputs, outputs = response_fields(model.provider, data)
        except (KeyError, IndexError, TypeError, ValueError, AttributeError):
            raise ProviderRequestFailed("Malformed provider response; details redacted; reservation retained") from None
        cost = maximum  # Missing usage never refunds a reservation optimistically.
        if inputs is not None and outputs is not None:
            cost = (price.input * inputs + price.output * outputs) / 1000000
            self.ledger.settle(call_id, cost)
        content = content.replace(key, "[REDACTED]")
        return {"content": content, "finish_reason": reason, "reasoning": "", "seconds": perf_counter() - start,
                "usage": {"prompt_tokens": inputs, "completion_tokens": outputs}, "cost": str(cost),
                "provider": model.provider}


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


class ProviderCredentialMissing(RuntimeError):
    pass
