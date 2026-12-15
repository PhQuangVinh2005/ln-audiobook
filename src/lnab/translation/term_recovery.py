"""Verified import of successful T1 receipts after a discovery-contract correction."""
import json
import re

from lnab.context_benchmark import BenchStore
from lnab.storage import ArtifactConflict, data_hash
from lnab.translation import formatting, terminology
from lnab.translation.inference import validate_schema


def import_successes(old_phase, new_phase, *, frozen, baseline, policy, models, existing):
    old_root = BenchStore(old_phase)
    old_identity = old_root.read("identity.json")
    if (not old_identity or old_identity["frozen"] != data_hash(frozen) or
            old_identity["policy"] != policy or old_identity["models"] != models or
            old_root.read("glossary-before.json") != existing):
        raise ArtifactConflict("Discovery import source/model/policy/glossary mismatch")
    old = BenchStore(old_phase/"t1_discovery")
    new = BenchStore(new_phase/"t1_discovery")
    index = {row["id"]: row for row in frozen["rows"]}
    imported = {}
    for name in sorted(old.ledger["files"]):
        if not name.startswith("calls/"):
            continue
        unit = name.removeprefix("calls/").removesuffix(".json")
        call = old.read(name)
        request = old.read(f"requests/{unit}-{call['attempts']-1}.json")
        source = request["payload"]["segments"]
        if any(row["id"] not in index or row["en"] != index[row["id"]]["text"] or
               row["v32"] != formatting.plain(baseline[row["id"]]) for row in source):
            raise ArtifactConflict("Discovery import source/rendering mismatch")
        rows = [index[row["id"]] for row in source]
        schema = terminology.discovery_schema([r["id"] for r in rows], request["payload"]["registry"])
        validate_schema(call["data"], schema)
        terminology.validate_discovery(call["data"], rows, baseline, frozen["all_cards"],
                                       request["payload"]["registry"])
        files = [path for path in old.ledger["files"] if path == name or re.fullmatch(
            r"(?:requests|attempts|outcomes)/"+re.escape(unit)+r"-\d+\.json", path)]
        for path in files:
            new.save(path, old.read(path))
            if new.ledger["files"][path] != old.ledger["files"][path]:
                raise ArtifactConflict("Imported historical receipt bytes differ")
        imported[unit] = {path: old.ledger["files"][path] for path in files}
    receipt = {"source_workspace": str(old_phase), "successful_units": imported,
               "source_prompt_hash": data_hash(old_identity["prompts"]["term_discovery"]),
               "new_t1_contract_version": terminology.T1_VERSION,
               "historical_requests_and_negative_outcomes_unchanged": True,
               "new_generation_calls": 0}
    metadata = old_phase/"run.json"
    receipt["source_run_id"] = json.loads(metadata.read_text())["run_id"] if metadata.exists() else None
    responses = [old.read(path) for paths in imported.values() for path in paths if path.startswith("attempts/")]
    receipt["historical_reused_request_s"] = sum(r.get("seconds", 0) for r in responses)
    receipt["historical_reused_prompt_tokens"] = sum(r.get("usage", {}).get("prompt_tokens", 0) for r in responses)
    receipt["historical_reused_completion_tokens"] = sum(r.get("usage", {}).get("completion_tokens", 0) for r in responses)
    BenchStore(new_phase).save("imports/t1-successes.json", receipt)
    return receipt
