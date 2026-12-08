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
    def __init__(self, url: str, model: str):
        self.model = model
        self.client = httpx.Client(base_url=url, timeout=180, trust_env=False)

    def close(self):
        self.client.close()

    def token_count(self, text: str) -> int:
        response = self.client.post("/tokenize", json={"content": text, "add_special": False})
        response.raise_for_status()
        return len(response.json()["tokens"])

    def prompt_tokens(self, prompt: str, text: str) -> int:
        response = self.client.post("/apply-template", json={
            "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": text}],
            "chat_template_kwargs": {"enable_thinking": False}})
        response.raise_for_status()
        return self.token_count(response.json()["prompt"])

    def chat(self, prompt: str, text: str, *, image: Path | None = None,
             temperature: float = 0.25, max_tokens: int = 4096, seed: int = 42) -> dict:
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
            "chat_template_kwargs": {"enable_thinking": False},
            "cache_prompt": False,
        }
        start = time.perf_counter()
        response = self.client.post("/v1/chat/completions", json=payload)
        elapsed = time.perf_counter() - start
        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]
        if choice["finish_reason"] != "stop":
            raise ValueError(f"Incomplete output: {choice['finish_reason']}")
        message = choice["message"]
        if message.get("reasoning_content"):
            raise ValueError("Thinking was requested off but reasoning was generated")
        output = read_json_object(message["content"])
        usage = data.get("usage", {})
        timings = data.get("timings", {})
        tokens = usage.get("completion_tokens")
        return {"output": output, "seconds": elapsed, "usage": usage, "timings": timings,
                "output_tokens_per_wall_second": tokens / elapsed if tokens else None,
                "decode_tokens_per_second": timings.get("predicted_per_second"),
                "prompt_tokens_per_second": timings.get("prompt_per_second")}
