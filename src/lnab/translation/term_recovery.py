"""Verified import of successful T1 receipts after a discovery-contract correction."""
import json
from pathlib import Path
import re

from lnab.context_benchmark import BenchStore
from lnab.glossary.automatic import matched_forms
from lnab.storage import ArtifactConflict, data_hash, file_hash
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
    previous_import = old_root.read("imports/t1-successes.json")
    receipt["source_run_ids"] = list(dict.fromkeys([
        *(previous_import.get("source_run_ids", [previous_import.get("source_run_id")]) if previous_import else []),
        receipt["source_run_id"]]))
    receipt["source_run_ids"] = [r for r in receipt["source_run_ids"] if r]
    receipt["previous_import"] = previous_import
    responses = [old.read(path) for paths in imported.values() for path in paths if path.startswith("attempts/")]
    receipt["historical_reused_request_s"] = sum(r.get("seconds", 0) for r in responses)
    receipt["historical_reused_prompt_tokens"] = sum(r.get("usage", {}).get("prompt_tokens", 0) for r in responses)
    receipt["historical_reused_completion_tokens"] = sum(r.get("usage", {}).get("completion_tokens", 0) for r in responses)
    BenchStore(new_phase).save("imports/t1-successes.json", receipt)
    return receipt


def recover_identifier_false_negatives(old_phase, new_phase, *, frozen, baseline, policy, models, existing):
    """Recover known numeric-identifier/speech-ellipsis grounding false negatives."""
    root = BenchStore(old_phase)
    identity = root.read("identity.json")
    if (not identity or identity["frozen"] != data_hash(frozen) or identity["policy"] != policy or
            identity["models"] != models or root.read("glossary-before.json") != existing):
        raise ArtifactConflict("Discovery recovery source/model/policy/glossary mismatch")
    old = BenchStore(old_phase/"t1_discovery")
    new = BenchStore(new_phase/"t1_discovery")
    index = {row["id"]: row for row in frozen["rows"]}
    units = sorted({name.removeprefix("outcomes/").rsplit("-", 1)[0]
                    for name in old.ledger["files"] if name.startswith("outcomes/")})
    recovered = []
    for unit in units:
        if old.read(f"calls/{unit}.json"):
            continue
        outcomes = [old.read(f"outcomes/{unit}-{n}.json") for n in range(3)]
        if not all(o and not o["passed"] and "source/first_seen evidence:" in o["reason"] and
                   "lacks a literal anchor" in o["reason"] for o in outcomes):
            continue
        for n in range(3):
            names = [f"{folder}/{unit}-{n}.json" for folder in ("requests", "attempts", "outcomes")]
            request, response = (old.read(name) for name in names[:2])
            if not request or not response or response.get("finish_reason") != "stop" or response.get("reasoning"):
                continue
            source = request["payload"]["segments"]
            if any(row["id"] not in index or row["en"] != index[row["id"]]["text"] or
                   row["v32"] != formatting.plain(baseline[row["id"]]) for row in source):
                raise ArtifactConflict("Discovery recovery source/rendering mismatch")
            rows = [index[row["id"]] for row in source]
            try:
                data = json.loads(response["content"])
                validate_schema(data, request["schema"])
                terminology.validate_discovery(data, rows, baseline, frozen["all_cards"],
                                               request["payload"]["registry"])
            except (ValueError, KeyError, TypeError):
                continue
            # Only the documented numeric-version and speech-ellipsis match
            # defects qualify. Screen/character policies are never relaxed.
            identifiers = [term for term in data["terms"] if not matched_forms(
                {**term, "category": "concept"} if term["category"] in {"software", "brand", "system"}
                else term, index[term["first_seen"]]["text"])]
            ellipses = [term for term in data["terms"] if term["category"] != "screen_text" and
                        not matched_forms(term, index[term["first_seen"]]["text"], speech_ellipsis=False)]
            if (not identifiers and not ellipses or
                    any(t["category"] not in {"software", "brand", "system"} for t in identifiers)):
                continue
            sources = {str(old_phase/"t1_discovery"/name): old.ledger["files"][name]
                       for attempt in range(3) for folder in ("requests", "attempts", "outcomes")
                       if (name := f"{folder}/{unit}-{attempt}.json") in old.ledger["files"]}
            new.save(f"recoveries/{unit}.json", {"data": data, "contract_version": terminology.T1_VERSION,
                "reason": "speech_ellipsis_false_negative" if ellipses else "literal_named_identifier_false_negative",
                "source_files": sources,
                "targets": [r["id"] for r in rows], "original_outcome_still_failed": True,
                "no_generation_or_historical_rewrite": True})
            recovered.append(unit)
            break
    return recovered


def import_recoveries(old_phase, new_phase, *, frozen, baseline, policy, models, existing):
    """Revalidate an earlier projection under a new contract without editing it."""
    root = BenchStore(old_phase)
    identity = root.read("identity.json")
    if (not identity or identity["frozen"] != data_hash(frozen) or identity["policy"] != policy or
            identity["models"] != models or root.read("glossary-before.json") != existing):
        raise ArtifactConflict("Discovery projection source/model/policy/glossary mismatch")
    old, new = BenchStore(old_phase/"t1_discovery"), BenchStore(new_phase/"t1_discovery")
    index = {r["id"]: r for r in frozen["rows"]}
    registry = {}
    recovered = []
    for name in sorted(old.ledger["files"]):
        if not name.startswith("recoveries/"):
            continue
        receipt = old.read(name)
        if any(not Path(p).is_file() or file_hash(Path(p)) != digest for p, digest in receipt["source_files"].items()):
            raise ArtifactConflict("Edited discovery recovery source retained")
        # Registry refs are validated against source requests by the original
        # projection; collect those refs for the unchanged data's semantic check.
        for path in receipt["source_files"]:
            if "/requests/" in path:
                request = json.loads(Path(path).read_text())
                registry.update(request["payload"]["registry"])
        rows = [index[sid] for sid in receipt["targets"]]
        validate_schema(receipt["data"], terminology.discovery_schema(receipt["targets"], registry))
        terminology.validate_discovery(receipt["data"], rows, baseline, frozen["all_cards"], registry)
        sources = {**receipt["source_files"], str(old_phase/"t1_discovery"/name): old.ledger["files"][name]}
        new.save(name, {**receipt, "contract_version": terminology.T1_VERSION, "source_files": sources})
        recovered.append(name.removeprefix("recoveries/").removesuffix(".json"))
    return recovered


def read_recovery(state, unit, targets):
    receipt = state.read(f"recoveries/{unit}.json")
    if receipt is None:
        return None
    if receipt["targets"] != targets or receipt["contract_version"] != terminology.T1_VERSION:
        raise ArtifactConflict("T1 recovery contract/target mismatch")
    if any(not Path(p).is_file() or file_hash(Path(p)) != digest for p, digest in receipt["source_files"].items()):
        raise ArtifactConflict("Edited discovery recovery source retained")
    return receipt
