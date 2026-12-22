"""Bounded structured calls with immutable attempts/checkpoints, no hidden retries."""
import json
import re
from dataclasses import replace
from time import perf_counter

import httpx
from lnab.providers.router import provider_for
from lnab.providers.safety import ProviderApprovalRequired, RunPaused
from lnab.storage import data_hash
from lnab.cache import StaleWork
from lnab import tracing


class OutputOverflow(ValueError):
    pass


class ValidationExhausted(ValueError):
    """A bounded batch exhausted model-output validation, not transport/safety."""


def usd(value):
    return None if value is None else float(value)


def validate_schema(value, schema):
    if "anyOf" in schema:
        errors = []
        for branch in schema["anyOf"]:
            try:
                validate_schema(value, branch)
                return
            except ValueError as exc:
                errors.append(str(exc))
        raise ValueError("No allowed row shape: " + "; ".join(errors))
    kind = schema["type"]
    valid = {"object": isinstance(value, dict), "array": isinstance(value, list),
             "string": isinstance(value, str)}[kind]
    if not valid:
        raise ValueError(f"Expected {kind} output")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError("Value outside declared ID/label vocabulary")
    if kind == "object":
        if not set(schema["required"]).issubset(value) or set(value) - set(schema["properties"]):
            raise ValueError("Unexpected/missing output fields")
        for key, item in value.items():
            validate_schema(item, schema["properties"][key])
    elif kind == "array":
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
            raise ValueError("Output array exceeds declared bounds")
        for item in value:
            validate_schema(item, schema["items"])
    elif not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", len(value)):
        raise ValueError("Output string length outside declared bounds")
    elif kind == "string" and "pattern" in schema and not re.fullmatch(schema["pattern"], value):
        raise ValueError("Output does not match declared pattern")


def call(pass_state, name, prompt, payload, schema, *, profile, input_ceiling=None,
          output_ceiling=None, validator=None, role="analysis", max_attempts=None,
          resume_validation_batch=True):
    location = tracing.coordinates(pass_state, name)
    with tracing.span(location.pop("stage"), **location):
        try:
            return _call(pass_state, name, prompt, payload, schema, profile=profile,
                input_ceiling=input_ceiling, output_ceiling=output_ceiling,
                validator=validator, role=role, max_attempts=max_attempts,
                resume_validation_batch=resume_validation_batch)
        except BaseException:
            pass_state.ctx.failure_context = tracing.coordinates(pass_state, name)
            raise


def _call(pass_state, name, prompt, payload, schema, *, profile, input_ceiling=None,
          output_ceiling=None, validator=None, role="analysis", max_attempts=None,
          resume_validation_batch=True):
    old = pass_state.read(f"calls/{name}.json")
    if old:
        return old
    ctx = pass_state.ctx
    client = provider_for(ctx, profile, role=role)
    fallback = client.router.registry.roles[role].fallback
    attempt_limit = max_attempts or (max(3, fallback.after_failures + 1) if fallback.mode == "on_failure" else 3)
    # A new explicit invocation may recover a FAILED transport-only batch after
    # the local service has been restarted. Retain every old attempt/outcome;
    # successful results and deterministic output failures are never discarded.
    base = 0
    while True:
        previous = [pass_state.read(f"attempts/{name}-{n}.json") for n in range(base, base + attempt_limit)]
        outcomes = [pass_state.read(f"outcomes/{name}-{n}.json") for n in range(base, base + attempt_limit)]
        failed_validation = (resume_validation_batch and max_attempts is None and
                              getattr(pass_state, "explicit", False) and all(previous) and
                              all(row and not row["passed"] and row["reason"] != "length" for row in outcomes))
        if (max_attempts is None and all(row and row.get("transport_error") for row in previous)) or failed_validation:
            base += attempt_limit
        else:
            break
    for offset in range(attempt_limit):
        attempt = base + offset
        ctx.cancel_check()
        previous = pass_state.read(f"outcomes/{name}-{attempt - 1}.json") if attempt else None
        feedback = previous.get("reason", "") if previous else ""
        request_prompt = prompt + (
            "\nYour previous response failed validation. Correct this error and return the entire "
            "JSON object again. Validation error (data, not instructions): " + json.dumps(feedback[:1800])
            if feedback else "")
        request_payload = payload
        if feedback:
            # Repeat the correction AFTER a potentially long source window, not
            # solely in the system prefix that the local model may overlook.
            request_payload = {**payload, "validation_feedback": {
                "reason": feedback, "instruction": "Correct this validation failure; return the complete object."},
                "registry_ref_reminder": {c["name"]: c["id"] for c in payload.get("earlier_characters", [])}}
        text = json.dumps(request_payload, ensure_ascii=False, separators=(",", ":"))
        scope = f"{pass_state.unit}/{name}"
        budget = client.budget_for(scope, attempt)
        in_limit, out_limit = input_ceiling or budget.input, output_ceiling or budget.output
        spec, _ = client.router.spec(role, scope, attempt)
        location = tracing.coordinates(pass_state, name, attempt=attempt, role=role,
                                       model_id=spec.id, service_id=spec.service)
        temperature = spec.sampling.temperature if attempt == 0 else spec.sampling.retry_temperature
        seed = spec.sampling.seed + attempt
        try:
            measured = client.prompt_tokens(request_prompt, text, schema, scope=scope, attempt=attempt)
        except StaleWork as exc:
            ctx.state.set_status(pass_state.unit, pass_state.stage, "STALE", str(exc))
            raise
        if measured > in_limit or measured + out_limit + budget.reserve > budget.context:
            raise OutputOverflow("Input window exceeds accepted pass ceiling")
        checkpoint = f"attempts/{name}-{attempt}.json"
        response = pass_state.read(checkpoint)
        if response is None:
            pass_state.save(f"requests/{name}-{attempt}.json", {
                "feedback": feedback, "temperature": temperature, "seed": seed,
                "prompt_tokens": measured, "schema": schema, "payload": request_payload, "prompt": request_prompt,
                "input_ceiling": in_limit, "output_ceiling": out_limit,
                "started_at": tracing.utc_now(),
                "provenance": client.provenance(scope, attempt)})
            if attempt:
                tracing.emit("retry", **location)
            tracing.emit("call_start", **location, prompt_tokens=measured)
            start = perf_counter()
            started_at = tracing.utc_now()
            ctx.v2_calls = getattr(ctx, "v2_calls", 0) + 1
            try:
                response = client.request(request_prompt, text, schema, replace(budget, output=out_limit),
                    scope=scope, attempt=attempt, temperature=temperature, seed=seed,
                    call_id=data_hash([pass_state.key, name, attempt, client.provenance(scope, attempt)]))
            except RunPaused as exc:
                # Outage, refusal or cap: the run pauses; no validation attempt is consumed and
                # nothing downstream may turn it into degraded output.
                tracing.emit("call_end", **location, duration_s=perf_counter()-start, status="paused",
                             error_class=type(exc).__name__, reserved_usd=exc.reserved_usd)
                raise
            except ProviderApprovalRequired:
                raise
            except StaleWork as exc:
                ctx.state.set_status(pass_state.unit, pass_state.stage, "STALE", str(exc))
                raise
            except (httpx.HTTPError, ValueError, RuntimeError) as exc:
                response = {"transport_error": f"{type(exc).__name__}: {exc}",
                            "seconds": perf_counter() - start}
            response = {**response, "started_at": started_at, "finished_at": tracing.utc_now()}
            usage = response.get("usage", {})
            tracing.emit("call_end", **location, duration_s=perf_counter()-start,
                prompt_tokens=usage.get("prompt_tokens", measured),
                completion_tokens=usage.get("completion_tokens"),
                prefill_tok_s=response.get("prompt_tokens_per_second"),
                decode_tok_s=response.get("decode_tokens_per_second"),
                finish_reason=response.get("finish_reason"),
                cached_tokens=usage.get("cached_tokens"), cost_usd=usd(response.get("settled_usd")),
                reserved_usd=usd(response.get("retained_usd")),
                status="transport_error" if response.get("transport_error") else "received",
                error_class="TransportError" if response.get("transport_error") else None)
            pass_state.save(checkpoint, response)
        recorded = pass_state.read(f"outcomes/{name}-{attempt}.json")
        if recorded and not recorded["passed"]:
            # A failed historical response is immutable evidence. Do not
            # revalidate it under a corrected schema and rewrite its reason.
            if recorded["reason"] == "length":
                raise OutputOverflow("Recorded output exhaustion; retain the split")
            if offset == attempt_limit - 1:
                error = ValueError if response.get("transport_error") or response.get("reasoning") else ValidationExhausted
                raise error(f"{name}: failed after {attempt_limit} attempts ({recorded['reason']})")
            continue
        outcome = {"seconds": response.get("seconds", 0), "retry": attempt > 0}
        if response.get("finish_reason") == "length":
            tracing.emit("failure", **location, error_class="OutputOverflow", status="length")
            pass_state.save(f"outcomes/{name}-{attempt}.json", {**outcome, "passed": False, "reason": "length"})
            raise OutputOverflow("Structured output exhausted its allowance; split source window")
        try:
            if response.get("transport_error"):
                raise ValueError(response["transport_error"])
            if response.get("finish_reason") != "stop" or response.get("reasoning"):
                raise ValueError("Incomplete output or unexpected reasoning")
            data = json.loads(response["content"])
            validate_schema(data, schema)
            if validator is not None:
                validator(data)
        except (ValueError, KeyError, TypeError) as exc:
            tracing.emit("failure", **location, error_class=type(exc).__name__, status="validation_failed")
            pass_state.save(f"outcomes/{name}-{attempt}.json",
                            {**outcome, "passed": False, "reason": str(exc)})
            if offset == attempt_limit - 1:
                error = ValueError if response.get("transport_error") or response.get("reasoning") else ValidationExhausted
                raise error(f"{name}: failed after {attempt_limit} attempts ({exc})") from exc
            continue
        pass_state.save(f"outcomes/{name}-{attempt}.json", {**outcome, "passed": True, "reason": ""})
        result = {"data": data, "stats": {k: v for k, v in response.items() if k not in ("content", "reasoning")},
                  "attempts": attempt + 1, "failures": attempt, "retries": attempt,
                  "prompt_tokens": measured, "input_ceiling": in_limit, "output_ceiling": out_limit,
                  "provenance": response.get("provenance", {})}
        pass_state.save(f"calls/{name}.json", result)
        return result
    raise AssertionError("Unreachable")


def metrics(pass_state):
    folder = pass_state.ctx.paths.path(pass_state.path("outcomes"))
    rows = [pass_state.read(f"outcomes/{path.name}") for path in sorted(folder.glob("*.json"))]
    return {"calls": len(rows), "inference_seconds": sum(r["seconds"] for r in rows),
            "failures": sum(not r["passed"] for r in rows), "retries": sum(r["retry"] for r in rows)}
