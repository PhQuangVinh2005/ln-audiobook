"""Provider-neutral role routing. Fallback is OFF unless explicitly configured."""
import json
import re
from dataclasses import replace

from lnab.providers.backends import APIProvider, LocalProvider, LocalOpenAIProvider
from lnab.providers.registry import Budget, load_registry
from lnab.providers.safety import CostLedger
from lnab.storage import data_hash


class ModelRouter:
    def __init__(self, settings, root, work, pool, *, overrides=(), window_overrides=(),
                 run_id=None, cost_cap=None, registry=None, factory=None, legacy=False):
        self.root, self.work, self.pool = root, work, pool
        self.registry = registry or load_registry(root / settings.models_registry, overrides)
        if pool is not None and hasattr(pool, "configure_registry"):
            pool.configure_registry(self.registry)
        self.window_overrides = {}
        for value in window_overrides:
            scope, equals, model = value.partition("=")
            if not equals or model not in {m.id for m in self.registry.models}:
                raise ValueError("Window override must be UNIT/WINDOW=known-model-id")
            self.window_overrides[scope] = model
        self.ledger = CostLedger(work, run_id, cost_cap) if run_id and cost_cap is not None else None
        self.factory = factory
        self.cancel_check = lambda: None  # Set by the runner; backoff sleeps poll it.
        self.clients, self.provenances = {}, {}
        self.legacy, self.settings = legacy, settings

    def spec(self, role, scope="", attempt=0):
        mapping = self.registry.roles[role]
        manual = self.window_overrides.get(scope)
        if not manual:
            parent = re.sub(r"[ab]+$", "", scope)
            manual = self.window_overrides.get(parent) or self.window_overrides.get(scope.split("/")[0])
        fallback = mapping.fallback
        if manual and fallback.mode == "off":
            raise ValueError("Manual window routing requires fallback.mode: manual (default is off)")
        model_id = manual or (fallback.model if fallback.mode == "on_failure" and
                             attempt >= fallback.after_failures else mapping.model)
        model = self.registry.entry(model_id)
        if self.legacy and model.id == "qwen-local":
            model = model.model_copy(update={"context_size": self.settings.llm.context,
                "max_output": self.settings.translate.max_output_tokens})
        return model, model_id != mapping.model

    def fingerprint(self, role):
        mapping = self.registry.roles[role]
        values = [mapping.model]
        if mapping.fallback.mode != "off" and mapping.fallback.model:
            values.append(mapping.fallback.model)
        values += list(self.window_overrides.values())
        return {"models": {mid: self.provenance(self.spec(role)[0] if mid == mapping.model
                                               else self.registry.entry(mid)) for mid in sorted(set(values))},
                "role": role, "primary": mapping.model, "fallback": mapping.fallback.model_dump(mode="json"),
                "window_overrides": self.window_overrides}

    def provenance(self, model):
        payload = model.model_dump(mode="json")
        key = data_hash([payload, self.registry.services[model.service].model_dump(mode="json")]
                        if model.provider == "local_openai" else payload)
        if key not in self.provenances:
            self.provenances[key] = (model.provenance(self.root, service=self.registry.services[model.service])
                                    if model.provider == "local_openai" else model.provenance(self.root))
            if model.provider == "llamacpp":
                runtime = self.root / self.settings.llm.executable
                if runtime.is_file():
                    from lnab.storage import file_hash
                    self.provenances[key]["runtime_sha256"] = file_hash(runtime)
        return self.provenances[key]

    def client(self, model):
        key = data_hash(model.model_dump(mode="json"))
        if key not in self.clients:
            self.clients[key] = (self.factory(model) if self.factory else
                LocalProvider(model, self.pool, self.root, legacy=self.frozen_default(model))
                if model.provider == "llamacpp" else
                LocalOpenAIProvider(model, self.pool, self.root) if model.provider == "local_openai" else
                APIProvider(model, self.root, self.work, self.ledger, cancel_check=lambda: self.cancel_check()))
        return self.clients[key]

    def frozen_default(self, model):
        """A2's old service is valid only for the unchanged default model/profile."""
        from lnab.services.profiles import LLMProfile
        return (self.legacy and model.id == "qwen-local" and
                model.model == self.settings.llm.model and model.version == self.settings.llm.revision and
                not model.thinking and not model.overlay and model.structured_output == "json_schema" and
                model.sampling.model_dump() == {"temperature": 0, "retry_temperature": .15, "seed": 42} and
                model.runtime_profile() == LLMProfile(context=model.context_size))

    def role(self, role):
        if role not in self.registry.roles:
            raise ValueError("Unknown inference role")
        return RoleProvider(self, role)


class RoleProvider:
    """Common request interface plus token measurements used by all text passes."""
    def __init__(self, router, role):
        self.router, self.role_name = router, role

    @property
    def budget(self):
        return Budget.from_model(self.router.spec(self.role_name)[0])

    def budget_for(self, scope="", attempt=0):
        return Budget.from_model(self.router.spec(self.role_name, scope, attempt)[0])

    def provenance(self, scope="", attempt=0):
        model, _ = self.router.spec(self.role_name, scope, attempt)
        return self.router.provenance(model)

    def token_count(self, text):
        return self.router.client(self.router.spec(self.role_name)[0]).token_count(text)

    def prompt_tokens(self, prompt, payload, schema=None, *, scope="", attempt=0):
        model, _ = self.router.spec(self.role_name, scope, attempt)
        return self.router.client(model).prompt_tokens(prompt, payload, schema)

    def request(self, prompt, payload, schema, budget, *, scope="", attempt=0, call_id=None,
                temperature=None, seed=None):
        model, fallback = self.router.spec(self.role_name, scope, attempt)
        selected = Budget.from_model(model)
        actual = replace(selected, output=min(budget.output, selected.output))
        measured = self.prompt_tokens(prompt, payload, schema, scope=scope, attempt=attempt)
        if measured > actual.input or measured + actual.output + actual.reserve > actual.context:
            raise ValueError("Selected provider request exceeds derived token budget")
        sampling = model.sampling
        call_id = call_id or data_hash([self.role_name, self.router.provenance(model), scope,
                                       prompt, payload, schema, attempt, temperature, seed])
        result = self.router.client(model).request(prompt, payload, schema, actual,
            temperature=(sampling.temperature if attempt == 0 else sampling.retry_temperature)
            if temperature is None else temperature, seed=sampling.seed + attempt if seed is None else seed,
            call_id=call_id, fallback=fallback and self.router.registry.roles[self.role_name].fallback.mode == "on_failure",
            fallback_cap=self.router.registry.roles[self.role_name].fallback.cost_cap)
        return {**result, "provenance": self.router.provenance(model),
                "budget": actual.__dict__, "role": self.role_name, "fallback_used": fallback}

    def chat(self, prompt, text, *, temperature=0, max_tokens=4096, seed=42,
             scope="", attempt=0, call_id=None):
        """Frozen A2 compatibility; backend still uses the common request interface."""
        schema = {"type": "object", "additionalProperties": True}
        result = self.request(prompt, text, schema, replace(self.budget_for(scope, attempt), output=max_tokens),
                              scope=scope, attempt=attempt, call_id=call_id, temperature=temperature, seed=seed)
        if result["finish_reason"] != "stop" or result.get("reasoning"):
            raise ValueError("Incomplete structured response")
        value = json.loads(result["content"])
        if not isinstance(value, dict):
            raise ValueError("Expected a JSON object")
        return {**result, "output": value}


def provider_for(ctx, profile=None, role="analysis"):
    if not hasattr(ctx, "models"):
        ctx.models = ModelRouter(ctx.settings, ctx.root, ctx.paths.root.parent.parent, getattr(ctx, "services", None),
                                 legacy=profile is None)
    return ctx.models.role(role)
