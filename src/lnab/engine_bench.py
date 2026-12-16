"""Engine-neutral OpenAI-compatible benchmarking and dialect probes.

Works against the local llama.cpp and vLLM servers. Prompts are synthetic public
filler text; no book content is sent or stored. Results are private JSON.
"""
import json
import statistics
import threading
import time

import httpx

FILLER = (
    "The quick brown fox jumps over the lazy dog while the engineer measures tokens. "
    "A local model answers a deterministic question about counts, queues and memory. "
)


def health(base_url, timeout=5):
    try:
        response = httpx.get(base_url.rstrip("/") + "/health", timeout=timeout)
        return response.status_code == 200
    except httpx.HTTPError:
        return False


def wait_health(base_url, timeout=1800, interval=2):
    started = time.perf_counter()
    while time.perf_counter() - started < timeout:
        if health(base_url):
            return time.perf_counter() - started
        time.sleep(interval)
    raise TimeoutError(f"Server at {base_url} did not become healthy")


def tokenize(base_url, model, text, timeout=120):
    """vLLM uses `prompt`; llama.cpp uses `content` for /tokenize."""
    last = {}
    for key in ("prompt", "content"):
        response = httpx.post(base_url.rstrip("/") + "/tokenize",
                              json={"model": model, key: text}, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        last = data
        count = data.get("count")
        if count is None:
            count = data.get("n_tokens")
        if count is None:
            count = len(data.get("tokens") or [])
        if count:
            return count
    raise ValueError(f"Tokenizer returned no count: {str(last)[:200]}")


def exact_prompt(base_url, model, target_tokens):
    """Binary-search public filler repetitions to the requested token size."""
    unit = tokenize(base_url, model, FILLER)
    low, high = 0, max(1, 2*target_tokens//max(1, unit))
    best = (FILLER, unit)
    while low <= high:
        middle = (low + high)//2
        text = FILLER*middle
        tokens = tokenize(base_url, model, text)
        if tokens <= target_tokens:
            best = (text, tokens)
            low = middle + 1
        else:
            high = middle - 1
    return best


def _stream(base_url, model, prompt, *, max_tokens=128, temperature=0.0, seed=42,
            chat_template_kwargs=None, timeout=1800):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "temperature": temperature, "seed": seed, "stream": True,
            "stream_options": {"include_usage": True}}
    if chat_template_kwargs:
        body["chat_template_kwargs"] = chat_template_kwargs
    started = time.perf_counter()
    first = None
    text, usage = "", {}
    with httpx.stream("POST", base_url.rstrip("/") + "/v1/chat/completions",
                      json=body, timeout=timeout) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload.strip() == "[DONE]":
                break
            row = json.loads(payload)
            if row.get("usage"):
                usage = row["usage"]
            choices = row.get("choices") or []
            if not choices:
                continue
            delta = (choices[0].get("delta") or {}).get("content") or ""
            if delta and first is None:
                first = time.perf_counter()
            text += delta
    finished = time.perf_counter()
    prefill = (first - started) if first else None
    decode = (finished - first) if first else None
    tokens = usage.get("completion_tokens") or 0
    return {"prefill_s": prefill, "decode_s": decode, "completion_tokens": tokens,
            "decode_tok_s": tokens/decode if decode and tokens else None,
            "wall_s": finished - started, "text": text, "usage": usage}


def _vram_watcher(stop, samples):
    while not stop.is_set():
        try:
            import subprocess
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout
            samples.append(int(out.splitlines()[0]))
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            pass
        stop.wait(0.5)


def _median(rows, key):
    values = [row[key] for row in rows if row.get(key) is not None]
    return statistics.median(values) if values else None


def single_stream(base_url, model, target_tokens, *, repeats=3, max_tokens=128):
    prompt, tokens = exact_prompt(base_url, model, target_tokens)
    _stream(base_url, model, prompt, max_tokens=8, temperature=0, seed=42)  # warmup
    rows = [_stream(base_url, model, prompt, max_tokens=max_tokens, temperature=0, seed=42)
            for _ in range(repeats)]
    return {"target_tokens": target_tokens, "prompt_tokens": tokens, "max_tokens": max_tokens,
            "prefill_s": _median(rows, "prefill_s"), "decode_tok_s": _median(rows, "decode_tok_s"),
            "wall_s": _median(rows, "wall_s"), "repeats": repeats}


def concurrency(base_url, model, target_tokens, level, *, max_tokens=64, timeout=1800):
    prompt, tokens = exact_prompt(base_url, model, target_tokens)
    results = [None]*level
    started = time.perf_counter()

    def work(index):
        results[index] = _stream(base_url, model, prompt + f" Request {index}.",
                                 max_tokens=max_tokens, temperature=0, seed=42, timeout=timeout)

    threads = [threading.Thread(target=work, args=(index,)) for index in range(level)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    wall = time.perf_counter() - started
    completed = sum(row["completion_tokens"] for row in results if row)
    latencies = [row["wall_s"] for row in results if row]
    return {"level": level, "prompt_tokens": tokens, "aggregate_tok_s": completed/wall if wall else None,
            "mean_latency_s": statistics.mean(latencies) if latencies else None,
            "max_latency_s": max(latencies) if latencies else None,
            "wall_s": wall, "requests": level}


def benchmark(base_url, model, *, lengths=(8192, 16384, 32768), levels=(1, 2, 4),
              repeats=3, label="engine"):
    stop, samples = threading.Event(), []
    watcher = threading.Thread(target=_vram_watcher, args=(stop, samples), daemon=True)
    watcher.start()
    try:
        single = [single_stream(base_url, model, length, repeats=repeats) for length in lengths]
        concurrent = [concurrency(base_url, model, lengths[0], level) for level in levels]
    finally:
        stop.set()
        watcher.join(timeout=5)
    return {"label": label, "single_stream": single, "concurrency": concurrent,
            "vram_peak_mib": max(samples) if samples else None}


def compare_rows(llama, vllm):
    """Deterministic side-by-side of the two measured runs."""
    by_length = {row["target_tokens"]: row for row in llama["single_stream"]}
    rows = []
    for row in vllm["single_stream"]:
        old = by_length.get(row["target_tokens"]) or {}
        rows.append({"target_tokens": row["target_tokens"], "prompt_tokens": row["prompt_tokens"],
                     "llama_prefill_s": old.get("prefill_s"), "vllm_prefill_s": row["prefill_s"],
                     "llama_decode_tok_s": old.get("decode_tok_s"), "vllm_decode_tok_s": row["decode_tok_s"]})
    return rows


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))
    return path
