"""The ONLY server-specific code for the new local OpenAI path."""
import json


class Dialect:
    def __init__(self, service):
        self.spec = service

    def ready(self, client, model):
        if self.spec.dialect == "llamacpp":
            response = client.get("/health")
            return response.status_code == 200 and response.json().get("status") == "ok"
        if self.spec.dialect == "vllm":
            if client.get("/health").status_code != 200:
                return False
        response = client.get("/v1/models")
        return response.status_code == 200 and model in {
            row["id"] for row in response.json().get("data", [])}

    def version(self, client):
        if self.spec.dialect == "llamacpp":
            response = client.get("/props")
            response.raise_for_status()
            return response.json().get("build_info", "")
        if self.spec.dialect == "vllm":
            response = client.get("/version")
            response.raise_for_status()
            return response.json().get("version", "")
        return None  # OpenAI has no standard server-version endpoint.

    def token_count(self, client, text, model):
        if self.spec.dialect == "llamacpp":
            response = client.post("/tokenize", json={"content": text, "add_special": False})
        elif self.spec.dialect == "vllm":
            response = client.post("/tokenize", json={"model": model, "prompt": text, "add_special_tokens": False})
        else:
            return None
        response.raise_for_status()
        data = response.json()
        return len(data["tokens"]) if self.spec.dialect == "llamacpp" else data["count"]

    def prompt_tokens(self, client, prompt, text, model, thinking):
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content": text}]
        kwargs = {"enable_thinking": thinking}
        if self.spec.dialect == "llamacpp":
            response = client.post("/apply-template", json={"messages": messages, "chat_template_kwargs": kwargs})
            response.raise_for_status()
            return self.token_count(client, response.json()["prompt"], model)
        if self.spec.dialect == "vllm":
            response = client.post("/tokenize", json={
                "model": model, "messages": messages, "chat_template_kwargs": kwargs, "add_generation_prompt": True})
            response.raise_for_status()
            return response.json()["count"]
        return None

    def body(self, model, prompt, text, schema, *, temperature, seed, max_tokens):
        body = {"model": model.model, "messages": [{"role": "system", "content": prompt},
                {"role": "user", "content": text}], "temperature": temperature, "seed": seed,
                "max_tokens": max_tokens}
        if self.spec.thinking_control == "template":
            body["chat_template_kwargs"] = {"enable_thinking": model.thinking}
        elif model.thinking:
            raise ValueError("Thinking requires an explicit supported template control")
        if model.structured_output == "json_schema":
            body["response_format"] = ({"type": "json_object", "schema": schema}
                if self.spec.schema_format == "llama_legacy" else {"type": "json_schema", "json_schema": {
                    "name": "result", "strict": True, "schema": schema}})
        elif model.structured_output == "json_mode":
            body["response_format"] = {"type": "json_object"}
        if self.spec.dialect == "llamacpp":
            body["cache_prompt"] = False
        body.update(self.spec.extra_body)
        return body

    @staticmethod
    def fields(data):
        choice = data["choices"][0]
        message = choice["message"]
        content = message.get("content") or ""
        if not isinstance(content, str):
            raise ValueError("Invalid completion content")
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        return {"content": content, "reasoning": reasoning, "finish_reason": choice["finish_reason"],
                "usage": data.get("usage", {}), "timings": data.get("timings", {}),
                "decode_tokens_per_second": data.get("timings", {}).get("predicted_per_second"),
                "prompt_tokens_per_second": data.get("timings", {}).get("prompt_per_second")}


def local_tokenizer(path):
    """Optional, local-files-only HF tokenizer; never download or run remote code."""
    try:
        from transformers import AutoTokenizer
    except ImportError:
        raise ValueError("Configured local tokenizer requires the optional local-tokenizer dependency") from None
    return AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)


def byte_bound(prompt, text, schema):
    return len((prompt + text).encode("utf-8")) + len(json.dumps(schema or {}).encode("utf-8")) + 4096
