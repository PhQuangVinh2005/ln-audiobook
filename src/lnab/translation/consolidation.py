"""E1b: volume-level identity proposals, evidence-preserving and never auto-applied."""
import json
import re
from time import perf_counter

from lnab.translation.contracts import array_schema, claim_schema, enum_schema, object_schema, STRING
from lnab.translation.evidence import appears, bind, normalized
from lnab.translation.inference import call, metrics, OutputOverflow
from lnab.translation.rich import marked
from lnab.providers.router import provider_for

STAGE_VERSION = 1
IDENTITY_CUES = re.compile(r"\b(?:was|real|avatar|true identity|all along|called|nickname|known as)\b", re.I)


def run(state, candidates, source, profile, prompt, *, book, volume):
    if state.cached:
        return state.result()
    start = perf_counter()
    cards = candidates["characters"]
    registry = [{"id": c["id"], "name": c["label"], "entity_kind": c["entity_kind"],
                 "aliases": list(dict.fromkeys(f["value"] for f in c["facts"] if f["field"] == "alias"))[:12],
                 "persona_of": (c.get("identity") or {}).get("persona_of", "")} for c in cards]
    index = {r["id"]: r for r in source["segments"]}
    evidence = []
    for row in source["segments"]:
        if not IDENTITY_CUES.search(row["text"]):
            continue
        present = [c["id"] for c in registry if any(appears(n, row["text"])
                   for n in (c["name"], *c["aliases"]))]
        if len(present) >= 2:
            evidence.append({"id": row["id"], "names": present, "en": marked(row), "plain": row["text"]})
    # All registry IDs are supplied on every bounded volume-level evidence shard.
    chunks, offset = [], 0
    client = provider_for(state.ctx, profile)
    while offset < len(evidence) or not chunks:
        end, selected = offset, []
        while end < len(evidence):
            trial = {"registry": registry, "identity_evidence": [*selected, evidence[end]]}
            if client.prompt_tokens(prompt, json.dumps(
                    trial, ensure_ascii=False, separators=(",", ":"))) > client.budget.input:
                break
            selected.append(evidence[end])
            end += 1
        if end == offset and evidence:
            raise OutputOverflow("E1b registry plus one identity excerpt exceeds ceiling")
        chunks.append(selected)
        offset = end
        if not evidence:
            break
    proposals, rejected, split_count = [], [], 0
    ids = [c["id"] for c in registry]
    def consolidate_chunk(chunk, name):
        nonlocal split_count
        eids = [r["id"] for r in chunk]
        if not eids:
            return
        claim = claim_schema(eids)
        proposal = object_schema({
            "kind": enum_schema(("same_as", "persona_of", "alias")), "from_id": enum_schema(ids),
            "to_id": enum_schema([*ids, "none"]), "value": STRING, "reason": STRING, **claim})
        schema = object_schema({"proposals": array_schema(proposal, 24)})
        try:
            response = call(state, name, prompt, {"registry": registry, "identity_evidence": chunk},
                            schema, profile=profile)
        except OutputOverflow:
            if len(chunk) <= 1:
                raise
            split_count += 1
            from lnab import tracing
            tracing.emit("split", **tracing.coordinates(state, name))
            middle = len(chunk) // 2
            consolidate_chunk(chunk[:middle], name + "a")
            consolidate_chunk(chunk[middle:], name + "b")
            return
        for raw in response["data"]["proposals"]:
            try:
                if raw["kind"] != "alias" and raw["from_id"] == raw["to_id"]:
                    raise ValueError("Identity proposal must join distinct IDs")
                bound = bind(raw, index, book=book, volume=volume)
                if raw["kind"] == "alias" and not any(
                        appears(raw["value"], index[sid]["text"]) for sid in raw["evidence"]):
                    raise ValueError("Proposed alias lacks literal support")
                proposals.append({**raw, **bound, "status": "proposed", "applied": False})
            except ValueError as exc:
                rejected.append(str(exc))
    for number, chunk in enumerate(chunks, 1):
        consolidate_chunk(chunk, f"w{number:04d}")
    unique = {normalized(json.dumps(p, sort_keys=True, ensure_ascii=False)): p for p in proposals}
    measured = metrics(state)
    return state.finish({"proposals": list(unique.values()), "rejected": rejected,
                         "evidence_segments": len(evidence), "windows": len(chunks),
                         "split_count": split_count,
                         "inference_seconds": measured["inference_seconds"],
                         "wall_seconds": perf_counter() - start, "calls": measured["calls"],
                         "failures": measured["failures"], "retries": measured["retries"],
                         "applied": 0}, counts={"proposals": len(unique)})
