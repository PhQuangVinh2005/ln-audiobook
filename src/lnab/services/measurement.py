"""Private full-budget local-service measurements; no production/library writes."""
import json
import re
from time import perf_counter

from lnab.providers.registry import Budget, load_registry
from lnab.services.hardware import preflight
from lnab.services.manager import MemorySampler, Service, gpu_lock
from lnab.services.openai_client import OpenAIClient
from lnab.storage import atomic_write, json_text
from lnab.translation.contracts import object_schema
from lnab.translation.inference import validate_schema


def full_budget_schema():
    """Long literals exhaust 7168 tokens without exceeding native grammar bounds."""
    return object_schema({"lines": {"type": "array", "minItems": 64, "maxItems": 64,
        "items": {"type": "string", "enum": ["Hôm nay trời đẹp. " * 32]}}})


def configured_profile(registry, model_id, context):
    registry = registry.model_copy(deep=True)
    model = registry.entry(model_id)
    if model.provider != "local_openai":
        raise ValueError("Measurements accept only declared local OpenAI services")
    model.context_size = context
    # The committed 27B profile is authoritative; only legacy comparison entries
    # need the explicit experimental q8_0 override.
    if model.id != "qwen38-27b-q3":
        model.profile.update(cache_k="q8_0", cache_v="q8_0")
    spec = registry.services[model.service]
    if spec.lifecycle != "managed":
        raise ValueError("Profile measurement requires an owned managed service")
    for flag, value in (("--ctx-size", str(context)), ("--cache-type-k", "q8_0"),
                        ("--cache-type-v", "q8_0")):
        spec.launch.argv[spec.launch.argv.index(flag) + 1] = value
    return registry, model, spec


def measure(settings, root, folder, *, model_id, context):
    """One owned launch. Caller may retry once on desktop movement, never OOM-loop."""
    folder.mkdir(parents=True, exist_ok=False)
    registry, model, spec = configured_profile(load_registry(root/settings.models_registry), model_id, context)
    admission = preflight(root)
    atomic_write(folder/"baseline.json", json_text(admission))
    spec.provenance(root)
    # Full checksum validation precedes startup, independent of the eval fingerprint.
    model.provenance(root, service=spec)
    args, env = spec.launch.resolve(root)
    client = OpenAIClient(spec, model, root)
    service = Service(args, spec.port, root, folder/"suppressed.log", env,
                      ready=lambda c: client.dialect.ready(c, model.model),
                      ready_timeout_s=spec.ready_timeout_s, base_url=spec.base_url, log_output=False)
    report = {"context": context, "kv": "q8_0", "budget": Budget.from_model(model).__dict__,
              "argv": args, "baseline": admission, "smokes": [], "status": "failed"}
    started = perf_counter()
    try:
        with gpu_lock(), MemorySampler(lambda: service.process.pid if service.process else None) as sampler:
            try:
                with service:
                    build = client.dialect.version(client.client)
                    if not isinstance(build, str) or not build:
                        raise RuntimeError("Runtime build metadata missing")
                    if spec.runtime_manifest.build_string == "VERIFY_AT_BRINGUP":
                        spec.runtime_manifest.build_string = build
                    client.verify_version()
                    report["runtime_manifest"] = spec.runtime_manifest.model_dump()
                    report["load_seconds"] = service.load_seconds
                    schema = object_schema({"answer": {"type": "string", "minLength": 1}})
                    for mode in ("standard", "llama_legacy"):
                        spec.schema_format = mode
                        response = client.request("Return only the requested JSON object.",
                            "Write exactly one short Vietnamese sentence about today's weather.",
                            schema=schema, max_tokens=128)
                        value = json.loads(response["content"])
                        validate_schema(value, schema)
                        sentence = value["answer"]
                        if (response["finish_reason"] != "stop" or not re.search(
                                r"[ăâđêôơưáàảãạéèẻẽẹíìỉĩịóòỏõọúùủũụýỳỷỹỵ]", sentence, re.I)
                                or len(re.findall(r"[.!?](?:\s|$)", sentence)) != 1):
                            raise ValueError("Vietnamese one-sentence smoke failed")
                        report["smokes"].append({"mode": mode, "response": response, "passed": True})
                        atomic_write(folder/f"smoke-{mode}.json", json_text(response))
                    # Explicit legacy envelope isolates adapter change from schema-envelope change.
                    spec.schema_format = "llama_legacy"
                    budget = Budget.from_model(model)
                    prompt = "Return the supplied archive as the requested JSON array. No commentary."
                    stress_schema = full_budget_schema()
                    report["stress_fixture_version"] = 2
                    line = "Archive entry: The observer walked through the quiet garden and recorded the weather.\n"
                    lo, hi = 0, context
                    while lo + 1 < hi:
                        mid = (lo + hi) // 2
                        if client.prompt_tokens(prompt, line * mid, stress_schema) <= budget.input - 64:
                            lo = mid
                        else:
                            hi = mid
                    text = line * lo
                    prompt_tokens = client.prompt_tokens(prompt, text, stress_schema)
                    offset = len(sampler.samples)
                    response = client.request(prompt, text, schema=stress_schema, max_tokens=budget.output)
                    atomic_write(folder/"full-budget-response.json", json_text(response))
                    report["full_request"] = {"prompt_tokens": prompt_tokens,
                        "max_output": budget.output, "usage": response["usage"],
                        "finish_reason": response["finish_reason"], "seconds": response["seconds"],
                        "prefill_tok_s": response["prompt_tokens_per_second"],
                        "decode_tok_s": response["decode_tokens_per_second"],
                        "note": "Intentional grammar-constrained truncation to exercise full output budget; not a JSON smoke.",
                        "memory": sampler.report(service.process.pid, since=offset)}
                    if response["usage"].get("completion_tokens") != budget.output:
                        raise RuntimeError("Stress request did not exercise the full output allowance")
                report["memory"] = sampler.report(service.process.pid)
                report["released"] = service.after
                report["status"] = "pass" if report["full_request"]["memory"]["min_free_mib"] >= 700 and not sampler.errors else "headroom_failed"
            except Exception as exc:
                report["error"] = f"{type(exc).__name__}: {exc}"
                report["memory"] = sampler.report(service.process.pid if service.process else None)
                report["released"] = service.after
    finally:
        client.close()
        report["service_before"] = service.before
        report["wall_seconds"] = perf_counter() - started
        atomic_write(folder/"result.json", json_text(report))
    return report
