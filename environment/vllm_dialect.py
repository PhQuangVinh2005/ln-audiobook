"""Live dialect checks for an OpenAI-compatible local server (run in lnab-vllm)."""
import argparse
import json
import time

import httpx
from transformers import AutoTokenizer

PROBE = "Xin chào, đây là một câu kiểm tra tokenizer tiếng Việt: 12345."


def post(base, path, body, timeout=1800):
    response = httpx.post(base.rstrip("/") + path, json=body, timeout=timeout)
    response.raise_for_status()
    return response.json()


def check_tokenizer(base, model, tokenizer_dir):
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir)
    raw = len(tokenizer.encode(PROBE, add_special_tokens=False))
    server_raw = post(base, "/tokenize", {"model": model, "prompt": PROBE,
                                          "add_special_tokens": False})["count"]
    messages = [{"role": "user", "content": PROBE}]
    rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    templated = len(tokenizer.encode(rendered, add_special_tokens=False))
    server_templated = post(base, "/tokenize", {"model": model, "prompt": rendered,
                                                "add_special_tokens": False})["count"]
    return {"raw_local": raw, "raw_server": server_raw, "template_local": templated,
            "template_server": server_templated,
            "exact": raw == server_raw and templated == server_templated}


def chat(base, model, messages, *, temperature=0, seed=42, max_tokens=128,
         response_format=None, chat_template_kwargs=None):
    body = {"model": model, "messages": messages, "temperature": temperature, "seed": seed,
            "max_tokens": max_tokens}
    if response_format:
        body["response_format"] = response_format
    if chat_template_kwargs:
        body["chat_template_kwargs"] = chat_template_kwargs
    return post(base, "/v1/chat/completions", body)


def check_dialect(base, model, tokenizer_dir):
    started = time.perf_counter()
    health = httpx.get(base.rstrip("/") + "/health", timeout=10).status_code == 200
    tokenizer = check_tokenizer(base, model, tokenizer_dir)
    schema = {"type": "object", "properties": {
        "term": {"type": "string"}, "count": {"type": "integer"},
        "tags": {"type": "array", "items": {"type": "string"}}},
        "required": ["term", "count", "tags"], "additionalProperties": False}
    structured = chat(base, model, [{"role": "user", "content":
        "Return JSON: term='alpha', count=3, tags=['x','y']. No other text."}],
        response_format={"type": "json_schema",
                         "json_schema": {"name": "probe", "schema": schema, "strict": True}})
    content = structured["choices"][0]["message"].get("content") or ""
    try:
        parsed = json.loads(content)
        schema_ok = (isinstance(parsed.get("term"), str) and isinstance(parsed.get("count"), int)
                     and isinstance(parsed.get("tags"), list))
    except ValueError:
        parsed, schema_ok = None, False
    no_think = chat(base, model, [{"role": "user", "content": "Say only: OK"}],
                    chat_template_kwargs={"enable_thinking": False}, max_tokens=32)
    message = no_think["choices"][0]["message"]
    reasoning_leak = bool(message.get("reasoning_content") or message.get("reasoning")
                          or "Thinking Process" in (message.get("content") or ""))
    runs = [chat(base, model, [{"role": "user", "content": "Count: 1, 2, 3."}],
                 temperature=0, seed=42, max_tokens=32)["choices"][0]["message"]["content"]
            for _ in range(3)]
    return {"health": health, "tokenizer": tokenizer, "json_schema_valid": schema_ok,
            "json_schema_parsed": parsed, "thinking_off_no_leak": not reasoning_leak,
            "thinking_message": message, "determinism_three_repeats": len(set(runs)) == 1,
            "determinism_outputs": runs, "elapsed_s": time.perf_counter() - started}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    result = check_dialect(args.base_url, args.model, args.tokenizer)
    with open(args.out, "w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False)[:2000])


if __name__ == "__main__":
    main()
