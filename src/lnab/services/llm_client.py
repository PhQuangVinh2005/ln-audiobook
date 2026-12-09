"""OpenAI-compatible text/vision requests; no external inference endpoint."""
import base64
import json
from pathlib import Path
import time

import httpx


def read_json_object(text: str) -> dict:
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


class LLMClient:
    def __init__(self, url: str, model: str, *, thinking=False):
        self.model = model
        self.thinking = thinking
        self.client = httpx.Client(base_url=url, timeout=600, trust_env=False)

    def close(self):
        self.client.close()

    def token_count(self, text: str) -> int:
        response = self.client.post("/tokenize", json={"content": text, "add_special": False})
        response.raise_for_status()
        return len(response.json()["tokens"])

    def prompt_tokens(self, prompt: str, text: str) -> int:
        response = self.client.post("/apply-template", json={
            "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": text}],
            "chat_template_kwargs": {"enable_thinking": self.thinking}})
        response.raise_for_status()
        return self.token_count(response.json()["prompt"])

    def chat(self, prompt: str, text: str, *, image: Path | None = None,
              temperature: float = 0.25, max_tokens: int = 4096, seed: int = 42) -> dict:
        result = self.request(prompt, text, image=image, temperature=temperature,
                              max_tokens=max_tokens, seed=seed)
        if result["finish_reason"] != "stop":
            raise ValueError(f"Incomplete output: {result['finish_reason']}")
        if result["reasoning"] and not self.thinking:
            raise ValueError("Thinking was requested off but reasoning was generated")
        if "<think>" in result["content"] or "</think>" in result["content"]:
            raise ValueError("Reasoning tags leaked into content")
        output = read_json_object(result["content"])
        return {k: v for k, v in result.items() if k not in ("content", "finish_reason")} | {"output": output}

    def request(self, prompt: str, text: str, *, image: Path | None = None,
                temperature: float = 0.25, max_tokens: int = 4096, seed: int = 42,
                schema: dict | None = None) -> dict:
        """Raw completion plus timings, so diagnostics retain truncated/malformed results."""
        content: str | list = text
        if image:
            encoded = base64.b64encode(image.read_bytes()).decode("ascii")
            content = [{"type": "text", "text": text},
                       {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}]
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": content}],
            "temperature": temperature, "max_tokens": max_tokens, "seed": seed,
            "response_format": {"type": "json_object"},
            "chat_template_kwargs": {"enable_thinking": self.thinking},
            "cache_prompt": False,
        }
        if schema is not None:
            payload["response_format"]["schema"] = schema
        start = time.perf_counter()
        response = self.client.post("/v1/chat/completions", json=payload)
        elapsed = time.perf_counter() - start
        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]
        message = choice["message"]
        usage = data.get("usage", {})
        timings = data.get("timings", {})
        tokens = usage.get("completion_tokens")
        return {"content": message.get("content") or "", "reasoning": message.get("reasoning_content") or "",
                 "finish_reason": choice["finish_reason"], "seconds": elapsed, "usage": usage, "timings": timings,
                "output_tokens_per_wall_second": tokens / elapsed if tokens else None,
                "decode_tokens_per_second": timings.get("predicted_per_second"),
                "prompt_tokens_per_second": timings.get("prompt_per_second")}
