"""Per-pass semantic identities/checkpoints; STALE is never an implicit model request."""
import json

from lnab.cache import StaleWork
from lnab.catalog import connect
from lnab.models import StageResult
from lnab.storage import data_hash
from lnab import tracing


class PassState:
    def __init__(self, ctx, stage, unit, identity, *, explicit=False, affected=None):
        self.ctx, self.stage, self.unit = ctx, stage, unit
        self.explicit = explicit
        self.key = identity.key
        self.identity_payload = identity.payload()
        self.base = f"analysis/v2/{stage}/{unit}/{identity.key}"
        self.writer = ctx.writer(stage, unit)
        with connect(ctx.state.path) as db:
            old = db.execute("SELECT payload FROM identities WHERE unit=? AND stage=?",
                              (unit, stage)).fetchone()
        self.previous_identity = json.loads(old["payload"]) if old else None
        previous_job = ctx.state.job(unit, stage)
        self.previous_base = (f"analysis/v2/{stage}/{unit}/{previous_job['input_hash']}"
                              if previous_job and previous_job["input_hash"] != self.key else None)
        changes = identity.changes(json.loads(old["payload"])) if old else []
        if changes:
            numbers = affected or [1, 2, 3]
            reason = f"{stage} changed ({', '.join(changes)}); affected chapters {min(numbers)}-{max(numbers)}"
            ctx.state.set_status(unit, stage, "STALE", reason)
            literary = ("p3_context", "p4_draft", "p5_refine", "p6_checks", "p7_memory")
            for job in ctx.state.jobs():
                if stage in literary:
                    downstream = job["stage"] in literary and (
                        job["chapter"] in numbers and literary.index(job["stage"]) > literary.index(stage)
                        or job["chapter"] is not None and job["chapter"] > min(numbers))
                    if downstream:
                        ctx.state.set_status(job["unit"], job["stage"], "STALE", reason)
                    continue
                if stage in {"v2_source", "p1_scenes"} and job["stage"] in {"e1_extract", "e1_merge"}:
                    ctx.state.set_status(job["unit"], job["stage"], "STALE", reason)
                if job["chapter"] in numbers and job["stage"] in {
                        "p2_analysis", *literary} and (
                            job["stage"] != stage or job["unit"] != unit):
                    ctx.state.set_status(job["unit"], job["stage"], "STALE", reason)
            if not explicit:
                raise StaleWork(reason)
        try:
            ctx.state.identity(unit, stage, identity, explicit=explicit)
        except StaleWork as exc:
            raise StaleWork(str(exc) + f"; range {affected or [1, 2, 3]}") from exc
        self.cached = ctx.state.cached(unit, stage, identity.key, identity.key)
        if self.cached:
            return
        ctx.state.require_explicit_repair(unit, stage, explicit=explicit)
        ctx.state.verify_artifacts(unit)
        ctx.state.start(unit, stage, identity.key, identity.key)
        ctx.v2_active = (unit, stage)
        ctx.failure_context = tracing.coordinates(self)
        if self.previous_base and stage == "p2_analysis":
            self.save("previous-identity.json", {"base": self.previous_base, "identity": self.previous_identity})

    def path(self, name):
        return f"{self.base}/{name}"

    def read(self, name):
        relative = self.path(name)
        path = self.ctx.paths.path(relative)
        if not path.exists():
            return None
        self.ctx.state.verify_file(relative)
        self.writer.outputs[relative] = self.ctx.state.artifact(relative)["hash"]
        return json.loads(path.read_text())

    def save(self, name, data):
        if name.startswith("splits/"):
            tracing.emit("split", **tracing.coordinates(self, name.rsplit("/", 1)[-1].removesuffix(".json")))
        self.writer.write_json(self.path(name), data)

    def finish(self, result, *, counts=None, seconds=0):
        location = tracing.coordinates(self)
        with tracing.span(location.pop("stage"), **location):
            return self._finish(result, counts=counts, seconds=seconds)

    def _finish(self, result, *, counts=None, seconds=0):
        if self.stage in {"p2_analysis", "e1_extract", "e1_consolidate"} and hasattr(self.ctx, "models"):
            result = {**result, "provenance": self.ctx.models.fingerprint("analysis")}
        self.save("result.json", result)
        self.ctx.state.finish(self.unit, self.stage, StageResult(
            outputs=dict(self.writer.outputs), counts=counts or {}, seconds=seconds))
        self.ctx.v2_active = None
        return result

    def result(self):
        return self.read("result.json")


def identity(ctx, version, *, prompts, inputs, profile=None, context=None, options=None):
    from lnab.cache import CacheIdentity
    return CacheIdentity(stage_version=version, model=getattr(ctx, "v2_model", {}) if profile else {},
                         prompts=prompts, settings={"profile": profile.model_dump() if profile else None,
                                                   **(options or {})}, glossary="",
                         context=context or {}, inputs=inputs)


def hash_inputs(value):
    return data_hash(value)
