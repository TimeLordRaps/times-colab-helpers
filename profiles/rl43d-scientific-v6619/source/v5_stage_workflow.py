"""V5.1.1 benchmarks and explicitly versioned reference-batch execution.

The original curation, learner, generation, renderer, judge and selection code
remain byte-for-byte unchanged. This controller schedules durable development
benchmarks between fully saved SFT epochs. Its code and evaluation protocol are
recorded separately from the recovered V5.1 training-data campaign identity.
Fresh reference judging can batch several independent scenes. Its execution
policy and actual batch provenance are explicit; numeric equivalence to older
singleton judgments is not claimed, and completed judgments are never rewritten.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import sys
import time
import traceback

import v5_notebook_support as support
import v5_recovery as recovery
from v5_selective_restore import RecoveryBudgetExceeded
from v5_hub_transport import HubTransportPause


SCHEMA = "rl43d-v5.1.1-stage-benchmark-workflow.v7"
DURABLE_SCHEMA = "rl43d-v5.1.1-durable-resume.v1"
EXTENSION_MODULES = frozenset({
    "v5_stage_workflow.py", "v5_stage_training.py", "v5_stage_benchmark.py",
    "v5_resume_guard.py", "v5_resume_cache.py", "v5_durable_training.py",
    "v5_resume_export.py",
    "v5_gradient_protocol.py", "v5_gradient_student.py", "v5_gradient_evaluation.py",
    "v5_gradient_study.py",
    "v5_selective_restore.py", "v5_selective_access.py", "v5_selective_identity.py",
    "v5_incremental_storage.py", "v5_storage_compaction.py", "v5_checkpoint_retention.py",
    "v5_reference_batch.py", "v5_reference_pipeline.py", "v5_reference_autotune.py",
    "v5_hub_transport.py",
})
ORIGINAL_MODULES = frozenset(recovery.BASELINE_SOURCE_HASHES) | {recovery.RECOVERY_MODULE}
PREPARATION_PHASES = ("prepare", "curate", "publish_dataset")
FINAL_PHASES = ("export", "verify_export", "generate_base", "generate_trained", "evaluate", "publish_dataset_final")
EXTRA_PHASES = ("benchmark_generate", "benchmark_judge", "train_stage")
from v5_gradient_study import PHASES as GRADIENT_PHASES
PHASES = PREPARATION_PHASES + EXTRA_PHASES + FINAL_PHASES + GRADIENT_PHASES
MONITOR_LABELS = {"benchmark_generate": "generate_base", "benchmark_judge": "evaluate", "train_stage": "train"}
MONITOR_LABELS.update({name: "train" if name in {"gradient_probes", "gradient_search", "gradient_arms"}
                      else "generate_base" if name.endswith("_generate") else "evaluate"
                      for name in GRADIENT_PHASES})


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def install_transport(config, output=None):
    """Bound Hub HTTP work without retrying a blocked or uncertain mutation."""
    if config.get("hub_transport", {}).get("schema") != "rl43d-v5.1.1-hub-transport.v1":
        return None
    from v5_hub_transport import install_hub_transport
    return install_hub_transport(config, output or config["output_dir"])


def _transport_pause(exc):
    record = getattr(exc, "record", None)
    if not isinstance(record, dict):
        raise RuntimeError("Hub pause lacks its explicit transport evidence.") from exc
    return copy.deepcopy(record)


def install_selective_restore(config):
    """Install separately identified transport/access fixes before any restore."""
    if config.get("selective_restore", {}).get("schema") != "rl43d-v5.1.1-selective-restore.v1":
        return
    from v5_selective_access import install
    from v5_selective_identity import install as install_identity
    install()
    if config.get("incremental_storage", {}).get("schema") == "rl43d-v5.1.1-incremental-storage.v1":
        from v5_incremental_storage import install as install_incremental
        install_incremental()
    if config.get("storage_maintenance", {}).get("schema") == "rl43d-v5.1.1-storage-compaction.v1":
        from v5_storage_compaction import install as install_maintenance
        install_maintenance()
    if config.get("checkpoint_retention", {}).get("schema") == "rl43d-v5.1.1-checkpoint-retention.v1":
        from v5_checkpoint_retention import install as install_retention
        install_retention()
    install_identity()


def resolve_campaign(defaults, source_hashes, hardware, root, session_id, started_at_unix):
    """Keep verified curation compatibility; identify new scheduling honestly."""
    if not isinstance(source_hashes, dict):
        raise recovery.RecoveryCompatibilityError("Stage benchmarks require the complete source-hash mapping.")
    actual = dict(sorted(source_hashes.items()))
    expected = ORIGINAL_MODULES | EXTENSION_MODULES
    if set(actual) != expected:
        raise recovery.RecoveryCompatibilityError("Stage benchmark source module set differs: missing=" +
            repr(sorted(expected - set(actual))) + "; unexpected=" + repr(sorted(set(actual) - expected)))
    if any(not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None for value in actual.values()):
        raise recovery.RecoveryCompatibilityError("Every extension source requires a lowercase SHA-256 digest.")
    derived = {"stage_benchmark_extension", "stage_benchmarks_enabled", "training_recovery_execution_hash", "durable_resume", "gradient_study", "selective_restore", "incremental_storage", "storage_maintenance", "checkpoint_retention", "reference_batch", "reference_autotune", "hub_transport"}
    if derived.intersection(defaults):
        raise recovery.RecoveryCompatibilityError("Defaults cannot supply derived benchmark provenance.")
    pinned_defaults = copy.deepcopy(dict(defaults))
    if pinned_defaults.get("judge_precision") not in {"auto", "nf4"}:
        raise recovery.RecoveryCompatibilityError("This recovery notebook retains the existing NF4 judge campaign.")
    pinned_defaults["judge_precision"] = "nf4"
    cfg = recovery.resolve_campaign(pinned_defaults, {name: actual[name] for name in sorted(ORIGINAL_MODULES)},
                                    hardware, root, session_id, started_at_unix)
    if cfg["campaign_hash"] != recovery.OBSERVED_FAILED_CAMPAIGN_HASH:
        raise recovery.RecoveryCompatibilityError(
            "Experiment settings differ from the established recovery campaign; refusing to silently start over.")
    cfg["durable_resume"] = {
        "schema": DURABLE_SCHEMA,
        "expected_campaign_hash": recovery.OBSERVED_FAILED_CAMPAIGN_HASH,
        "expected_cache_repo_id": "TimeLordRaps/rl43d-v5-cache-940d7e73054926d2",
        "anchor_commit_sha": "8018f68989e72027f396b8e2f16b96436ab1c598",
        "known_minimum": {"preview_attempts": 4146, "reference_decisions": 620, "accepted": 551, "repair_attempts": 16},
        "judge_precision_retained": "nf4",
        "completed_curation_substeps_require_verified_saves": True,
        "completed_optimizer_update_checkpoint_interval": 1,
        "pending_dev_evaluation_finishes_before_next_update": True,
        "stale_campaign_writers_are_rejected": True,
        "unfinished_or_unverified_operations_may_repeat": True,
        "runtime_setup_calibration_and_checksum_checks_may_repeat": True,
        "index_read_bound_bytes": 2 * 1024**3,
        "index_read_bound_previous_bytes": 512 * 1024**2,
    }
    cfg["checkpoint_every_steps"] = 1
    cfg["gradient_study"] = {"enabled": True, "schema": "rl43d-v5.1.1-post-sft-gradient-study.v1"}
    cfg["selective_restore"] = {
        "schema": "rl43d-v5.1.1-selective-restore.v1",
        "transport_revision": "v4",
        "startup": "latest_verified_state_and_required_indices_only",
        "curation_resume": "verified_decision_metadata_and_committed_payload_descriptors",
        "historical_curation_payloads": "verify_local_bytes_when_present_otherwise_hydrate_at_actual_consumer",
        "curation_metadata_capsule": "rl43d-v5.1.1-curation-metadata-capsule.v1",
        "archive_access": "immutable_revision_member_ranges_with_per_file_sha256",
        "archive_workers": 4,
        "large_member_read_ahead_bytes": 4 * 1024**2,
        "large_member_read_ahead_scope": "selected_member_compressed_payload_only",
        "batch_seconds": 7200,
        "large_archive_parallel_member_groups": True,
        "worker_limit_scope": "global_across_archives_and_member_groups",
        "partial_verified_members_retained": True,
        "progress_interval_seconds": 15,
        "training_resume": "latest_verified_adapter_optimizer_rng_cursor",
        "historical_checkpoints": "only_when_a_pending_consumer_requires_that_identity",
        "local_matching_bytes_reused": True,
        "remote_history_policy": "Retain the historical anchor and required artifact objects; separately receipted cleanup may remove redundant partial objects.",
        "scientific_sources_or_objectives_changed": False,
    }
    cfg["incremental_storage"] = {
        "schema": "rl43d-v5.1.1-incremental-storage.v1",
        "state_schema": "rl43d-campaign-state-v5.1-blocks",
        "block_bytes": 1024**2,
        "threshold_bytes": 1024**2,
        "logical_file_bytes_and_hashes_preserved": True,
        "new_blocks_require_verified_publication": True,
        "per_example_verified_durability_retained": True,
        "legacy_archives_readable": True,
        "older_notebooks_reject_new_storage_schema": True,
        "cleanup_requires_verified_retention_roots": True,
        "private_repository_visibility_retained": True,
    }
    cfg["storage_maintenance"] = {
        "schema": "rl43d-v5.1.1-storage-compaction.v1",
        "enabled": True,
        "authorized": True,
        "exclusive_writer_confirmed": True,
        "defer_until_resume_guard": True,
        "every_save_sequences": 32,
        "maximum_unmaintained_archive_bytes": 256 * 1024**2,
        "maximum_objects": 99,
        "maximum_batches": 4,
        "scope": "Only obsolete campaign archives after verified replacement; preserve current files, explicit historical anchors and required checkpoint artifacts.",
    }
    cfg["checkpoint_retention"] = {
        "schema": "rl43d-v5.1.1-checkpoint-retention.v1",
        "enabled": True,
        "authorized": True,
        "exclusive_writer_confirmed": True,
        "maximum_objects_per_pass": 512,
        "preserve_latest_best_selected_and_all_benchmark_milestones": True,
        "preserve_non_sft_and_unknown_dependencies": True,
        "original_receipts_unchanged": True,
        "retire_only_verified_superseded_regular_sft_steps": True,
    }
    from v5_reference_autotune import resolve_autotune_policy
    from v5_reference_batch import resolve_policy
    from v5_hub_transport import resolve_transport_policy
    cfg["reference_autotune"] = resolve_autotune_policy(cfg)
    cfg["reference_batch"] = resolve_policy(cfg)
    cfg["hub_transport"] = resolve_transport_policy(cfg)
    parent_execution = cfg["execution_hash"]
    identity = {
        "schema": SCHEMA,
        "training_campaign_hash": cfg["campaign_hash"],
        "training_recovery_execution_hash": parent_execution,
        "actual_source_hashes": actual,
        "extension_source_hashes": {name: actual[name] for name in sorted(EXTENSION_MODULES)},
        "schedule": ["base development baseline", "each completed SFT epoch", "terminal SFT checkpoint",
                     "development-loss-selected SFT checkpoint", "existing final full-model benchmark",
                     "separate post-SFT gradient-utility and backtracking comparison"],
        "progress_split": "dev",
        "progress_panel_size": cfg["dev_panel_size"],
        "visual_scores_select_checkpoints": False,
        "training_objective_or_data_filter_changed": False,
        "original_scientific_source_modules_unchanged": True,
        "generation_allowances_changed": False,
        "reference_judge_execution_changed": True,
        "reference_batch_capacity_selected_by_current_runtime_measurements": True,
        "reference_batch_outputs_bitwise_equivalent_to_serial": False,
        "existing_completed_judgments_recomputed": False,
        "context_ceiling": cfg["max_seq_length"],
        "resume_requires_verified_optimizer_rng_and_checkpoint": True,
        "pending_benchmarks_complete_before_next_training_epoch": True,
        "extra_evaluation_time_can_reduce_training_per_session": True,
        "gpu_reloads_are_not_a_bitwise_reproducibility_guarantee": True,
        "existing_running_workers_are_not_hot_patched": True,
        "durable_resume": copy.deepcopy(cfg["durable_resume"]),
        "selective_restore": copy.deepcopy(cfg["selective_restore"]),
        "incremental_storage": copy.deepcopy(cfg["incremental_storage"]),
        "storage_maintenance": copy.deepcopy(cfg["storage_maintenance"]),
        "checkpoint_retention": copy.deepcopy(cfg["checkpoint_retention"]),
        "reference_batch": copy.deepcopy(cfg["reference_batch"]),
        "reference_autotune": copy.deepcopy(cfg["reference_autotune"]),
        "hub_transport": copy.deepcopy(cfg["hub_transport"]),
        "reference_batch_scope": "Pending fresh-reference curation only; original admission rules, candidate order, rubric and prior evidence are retained. Actual batch execution is recorded per judgment.",
        "training_execution_change": "Persist each completed optimizer update and finish pending scheduled development evaluation on resume.",
        "post_sft_gradient_study": {**copy.deepcopy(cfg["gradient_study"]),
            "runs_after_regular_training_and_release": True,
            "new_study_namespace_preserves_parent_curation_and_training": True,
            "regular_full_model_is_not_automatically_replaced": True},
    }
    extension_hash = _hash(identity)
    cfg["training_recovery_execution_hash"] = parent_execution
    cfg["stage_benchmarks_enabled"] = True
    cfg["stage_benchmark_extension"] = {
        **identity, "extension_hash": extension_hash,
        "scope": "Separately identified reference-batch execution, development evaluation, epoch scheduling, durable execution and post-baseline gradient study; not a transport-only repair.",
        "recovery_patch_scope": "The nested recovery_patch describes only the original 22 recovery modules.",
    }
    cfg["source_hashes"] = copy.deepcopy(actual)
    cfg["execution_hash"] = _hash({"recovery_execution_hash": parent_execution,
                                    "stage_benchmark_extension_hash": extension_hash})
    return cfg


def snapshot_sources(config, source_dir):
    """Capture current notebook bytes before a restored archive can replace them."""
    hashes = config.get("source_hashes", {})
    if set(hashes) != ORIGINAL_MODULES | EXTENSION_MODULES:
        raise RuntimeError("Current execution source set is incomplete.")
    root = Path(source_dir).resolve()
    result = {}
    for name, expected in sorted(hashes.items()):
        path = root / name
        if path.is_symlink() or path.parent != root:
            raise RuntimeError("Execution source is not an owned flat file: " + name)
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise RuntimeError("Current execution source checksum mismatch: " + name)
        result[name] = data
    return result


def persist_current_execution(config, output, store, sources):
    """Record verified current code/config after restore without changing data."""
    output = Path(output).resolve()
    if set(sources) != set(config["source_hashes"]):
        raise RuntimeError("Execution source snapshot is incomplete.")
    artifacts = {
        "source_hashes.json": config["source_hashes"],
        "experiment_config.json": config,
        "recovery_patch.json": config["recovery_patch"],
        "stage_benchmark_extension.json": config["stage_benchmark_extension"],
        "durable_resume_extension.json": config["durable_resume"],
        "incremental_storage_extension.json": config["incremental_storage"],
        "storage_maintenance_extension.json": config["storage_maintenance"],
        "checkpoint_retention_extension.json": config["checkpoint_retention"],
        "reference_batch_extension.json": config["reference_batch"],
        "reference_autotune_extension.json": config["reference_autotune"],
        "hub_transport_extension.json": config["hub_transport"],
    }
    paths = []
    changed = False
    for name, value in artifacts.items():
        path = output / name
        support.write_json(path, value)
        paths.append(path)
    for name, data in sources.items():
        if hashlib.sha256(data).hexdigest() != config["source_hashes"][name]:
            raise RuntimeError("Execution source snapshot changed: " + name)
        path = output / "embedded_sources" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        paths.append(path)
    for path in paths:
        descriptor = store.state.get("files", {}).get(path.relative_to(output).as_posix(), {})
        if descriptor.get("sha256") != hashlib.sha256(path.read_bytes()).hexdigest() or descriptor.get("size") != path.stat().st_size:
            changed = True
    if changed:
        receipt = store.save(paths, {"current_execution": {
            "schema": SCHEMA, "execution_hash": config["execution_hash"],
            "extension_hash": config["stage_benchmark_extension"]["extension_hash"],
            "session_id": config["session_id"],
        }}, "current stage-benchmark execution sources and configuration")
        if not isinstance(receipt, dict) or receipt.get("verified") is not True:
            raise RuntimeError("Current benchmark execution provenance did not receive a verified save.")
    return changed


def finish_verified_resume(store, inventory):
    """Admit the read-only continuity proof before any cleanup or new work."""
    from v5_storage_compaction import admit_verified_resume
    from v5_checkpoint_retention import finish_resume_maintenance
    admission = admit_verified_resume(store, inventory)
    if not isinstance(admission, dict) or admission.get("verified") is not True or admission.get("remote_mutation") is not False:
        raise RuntimeError("Verified resume admission did not establish its read-only state binding.")
    maintenance = finish_resume_maintenance(store)
    if not isinstance(maintenance, dict) or maintenance.get("status") != "completed":
        raise RuntimeError("Pending storage maintenance must complete before new campaign work.")
    return {"admission": admission, "maintenance": maintenance}


def verify_resume_before_setup(config, output, source_dir):
    """Restore and prove the known campaign before expensive runtime setup."""
    install_selective_restore(config)
    transport = install_transport(config, output)
    from v5_storage import CampaignStore
    from v5_resume_guard import verified_resume_inventory
    sources = snapshot_sources(config, source_dir)
    store = CampaignStore(config, output)
    if transport is not None:
        transport.bind_store(store)
    inventory = verified_resume_inventory(config, output, store)
    inventory["storage_maintenance_after_guard"] = finish_verified_resume(store, inventory)
    inventory["session_id"] = config["session_id"]
    inventory["execution_hash"] = config["execution_hash"]
    support.write_json(Path(output) / "resume_inventory.json", inventory)
    persist_current_execution(config, output, store, sources)
    receipt = store.save([Path(output) / "resume_inventory.json"],
                         {"last_resume_inventory": inventory}, "verified recovery inventory before GPU work")
    if not isinstance(receipt, dict) or receipt.get("verified") is not True:
        raise RuntimeError("Recovery inventory did not receive a verified save.")
    print("[resume] Existing campaign verified. Completed judgments and reference decisions will be reused.", flush=True)
    print("[resume inventory] " + json.dumps(inventory, sort_keys=True), flush=True)
    return inventory


def mirror_stage_evidence(output, store):
    """Expose verified stage evidence to the unchanged dataset/ZIP exporters.

    The original publication code already includes evaluation/ evidence. A
    distinct subdirectory and an exact path map add progress reports without
    replacing the terminal benchmark's report or generation index.
    """
    from v5_campaign import VerifiedArtifacts
    from v5_storage import _owned_path
    output = Path(output).resolve()
    reader = VerifiedArtifacts(store, output)
    allowed = {".json", ".jsonl", ".txt", ".log", ".html", ".png", ".jpg", ".jpeg", ".webp", ".csv", ".md"}
    mapping = {}
    paths = []
    for name in sorted(store.state.get("files", {})):
        if not name.startswith("stage_benchmarks/") or "/restored_adapters/" in name:
            continue
        source = reader.file(name)
        if source.suffix.lower() not in allowed:
            continue
        remainder = name[len("stage_benchmarks/"):]
        destination = "evaluation/stage_progress/" + remainder
        if source.suffix == ".md":
            destination = destination[:-3] + ".txt"
        target = _owned_path(output, destination, create_parents=True)
        raw = source.read_bytes()
        target.write_bytes(raw)
        descriptor = {"path": destination, "sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw)}
        mapping[name] = descriptor
        prior = store.state.get("files", {}).get(destination, {})
        if prior.get("sha256") != descriptor["sha256"] or prior.get("size") != descriptor["size"]:
            paths.append(target)
    if not mapping:
        return {"status": "not_started", "file_count": 0}
    manifest = {"schema": SCHEMA, "source_to_public_evidence": mapping,
                "purpose": "Development progress evidence; separate from final full-model test results.",
                "verified_source_bytes_only": True, "model_weights_included": False,
                "optimizer_tensors_included": False}
    manifest_path = output / "evaluation/stage_progress/evidence_manifest.json"
    support.write_json(manifest_path, manifest)
    old = store.state.get("files", {}).get("evaluation/stage_progress/evidence_manifest.json", {})
    if old.get("sha256") != hashlib.sha256(manifest_path.read_bytes()).hexdigest():
        paths.append(manifest_path)
    if paths:
        receipt = store.save(paths, {"stage_benchmark_publication": {
            "status": "verified_evidence_ready_for_dataset_snapshot", "file_count": len(mapping),
            "manifest_path": "evaluation/stage_progress/evidence_manifest.json",
            "not_a_dataset_upload_receipt": True,
        }}, "stage benchmark evidence for reproducibility dataset and diagnostic archive")
        if not isinstance(receipt, dict) or receipt.get("verified") is not True:
            raise RuntimeError("Stage benchmark evidence mirror was not verified.")
    return {"status": "verified_evidence_ready_for_dataset_snapshot", "file_count": len(mapping)}


def mirror_resume_evidence(output, store):
    """Include verified resume/loss evidence in the existing dataset exporter."""
    from v5_campaign import VerifiedArtifacts
    from v5_storage import _owned_path
    output = Path(output).resolve()
    reader = VerifiedArtifacts(store, output)
    fixed = {"resume_inventory.json", "durable_resume_extension.json"}
    paths, mapping = [], {}
    for name in sorted(store.state.get("files", {})):
        if name not in fixed and not (name.startswith("training_durability/") and name.endswith(".json")):
            continue
        source = reader.file(name)
        target_name = "evaluation/durable_resume/" + name
        target = _owned_path(output, target_name, create_parents=True)
        raw = source.read_bytes()
        target.write_bytes(raw)
        checksum = hashlib.sha256(raw).hexdigest()
        mapping[name] = {"path": target_name, "sha256": checksum, "size": len(raw)}
        old = store.state["files"].get(target_name, {})
        if old.get("sha256") != checksum or old.get("size") != len(raw):
            paths.append(target)
    if not mapping:
        return {"status": "not_started", "file_count": 0}
    manifest = output / "evaluation/durable_resume/evidence_manifest.json"
    support.write_json(manifest, {"schema": DURABLE_SCHEMA, "source_to_public_evidence": mapping,
        "model_weights_included": False, "optimizer_tensors_included": False,
        "scope": "Verified recovery inventory and fixed-development-loss evidence; not new test results."})
    old = store.state["files"].get(manifest.relative_to(output).as_posix(), {})
    if old.get("sha256") != hashlib.sha256(manifest.read_bytes()).hexdigest():
        paths.append(manifest)
    if paths:
        receipt = store.save(paths, {"durable_resume_publication": {"file_count": len(mapping),
            "status": "verified_evidence_ready_for_dataset_snapshot"}}, "durable resume and development loss evidence")
        if not isinstance(receipt, dict) or receipt.get("verified") is not True:
            raise RuntimeError("Durable training evidence did not receive a verified save.")
    return {"status": "verified_evidence_ready_for_dataset_snapshot", "file_count": len(mapping)}


def mirror_reference_batch_evidence(output, store):
    """Publish verified capacity measurements, calibration and result journals."""
    from v5_campaign import VerifiedArtifacts
    from v5_storage import _owned_path
    output = Path(output).resolve()
    reader = VerifiedArtifacts(store, output)
    mapping, paths = {}, []
    for name in sorted(store.state.get("files", {})):
        policy_file = name in {"reference_batch_extension.json", "reference_autotune_extension.json"}
        journal_file = name.startswith("curation/reference_batches/v1/") and name.endswith(".json")
        calibration_file = re.fullmatch(
            r"calibration/curation_[A-Za-z0-9_-]+/reference_batch/.+\.(?:json|txt|jsonl)", name) is not None
        if not (policy_file or journal_file or calibration_file):
            continue
        source = reader.file(name)
        raw = source.read_bytes()
        target_name = "evaluation/reference_batching/" + name
        target = _owned_path(output, target_name, create_parents=True)
        target.write_bytes(raw)
        descriptor = {"path": target_name, "sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw)}
        mapping[name] = descriptor
        prior = store.state["files"].get(target_name, {})
        if prior.get("sha256") != descriptor["sha256"] or prior.get("size") != descriptor["size"]:
            paths.append(target)
    if not mapping:
        return {"status": "not_started", "file_count": 0}
    manifest = output / "evaluation/reference_batching/evidence_manifest.json"
    support.write_json(manifest, {
        "schema": "rl43d-v5.1.1-reference-batch-publication.v2",
        "source_to_public_evidence": mapping, "verified_source_bytes_only": True,
        "model_weights_included": False, "optimizer_tensors_included": False,
        "scope": "Pending fresh-reference inference execution; completed batch scores and ordered admissions are distinct events.",
        "bitwise_equivalence_to_serial_judging_claimed": False,
        "probe_outputs_are_training_examples": False,
        "capacity_measurements_scope": "Actual profiled inputs, runtime and completed probes; capped searches do not establish a global maximum.",
    })
    prior = store.state["files"].get(manifest.relative_to(output).as_posix(), {})
    if prior.get("sha256") != hashlib.sha256(manifest.read_bytes()).hexdigest():
        paths.append(manifest)
    if paths:
        receipt = store.save(paths, {"reference_batch_publication": {
            "file_count": len(mapping), "status": "verified_evidence_ready_for_dataset_snapshot"}},
            "reference batch policy and verified result journals for dataset evidence")
        if not isinstance(receipt, dict) or receipt.get("verified") is not True:
            raise RuntimeError("Reference batch evidence mirror did not receive a verified save.")
    return {"status": "verified_evidence_ready_for_dataset_snapshot", "file_count": len(mapping)}


def run_worker(config, output, source_dir, phase):
    """One process owns either learner, judge, or CPU work; never both models."""
    install_selective_restore(config)
    from v5_campaign import CampaignStore, atomic_json, safe_error
    import v5_campaign as campaign
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    sources = snapshot_sources(config, source_dir)
    store = None
    recovery_verified = False
    result = None
    code = 0
    try:
        if phase not in PHASES:
            raise ValueError("Unknown stage workflow phase: " + str(phase))
        transport = install_transport(config, output)
        store = CampaignStore(config, output)
        if transport is not None:
            transport.bind_store(store)
        from v5_resume_guard import verified_resume_inventory
        inventory = verified_resume_inventory(config, output, store)
        finish_verified_resume(store, inventory)
        recovery_verified = True
        persist_current_execution(config, output, store, sources)
        from v5_selective_access import prepare_phase
        print("[resume] " + phase + ": recovering and verifying required saved files; "
              "the judge and learner have not been loaded in this worker yet.", flush=True)
        prepare_phase(store, phase)
        print("[resume] Required saved files verified; entering " + phase + ".", flush=True)
        if phase in GRADIENT_PHASES:
            from v5_gradient_study import run_phase
            result = run_phase(config, output, store, phase)
        elif phase == "benchmark_generate":
            from v5_stage_benchmark import run_generation
            from v5_stage_training import register_existing_checkpoints
            register_existing_checkpoints(config, output, store)
            result = run_generation(config, output, store)
        elif phase == "benchmark_judge":
            from v5_stage_benchmark import run_evaluation
            from v5_resume_cache import install_curate_cache
            with install_curate_cache(config, output, store, phase=phase):
                result = run_evaluation(config, output, store)
        elif phase == "train_stage":
            from v5_stage_training import run_training_until_boundary
            from v5_durable_training import install
            with install():
                result = run_training_until_boundary(config, output, store)
        else:
            if phase in {"publish_dataset", "publish_dataset_final"}:
                mirror_stage_evidence(output, store)
                mirror_resume_evidence(output, store)
                mirror_reference_batch_evidence(output, store)
            if phase in {"curate", "evaluate"}:
                from v5_resume_cache import install_curate_cache
                from v5_judge import ExternalVisualJudge
                original_score = ExternalVisualJudge.score
                with install_curate_cache(config, output, store, phase=phase) as cache:
                    if phase == "curate":
                        from v5_reference_pipeline import install_reference_batches
                        with install_reference_batches(config, output, store, cache=cache,
                                                       original_score=original_score):
                            result = campaign.curate(config, output, store)
                    else:
                        result = campaign.evaluate(config, output, store)
            elif phase in {"export", "verify_export"}:
                from v5_resume_export import install_export_cache
                with install_export_cache(config, output, store):
                    result = getattr(campaign, phase)(config, output, store)
            else:
                result = getattr(campaign, phase)(config, output, store)
        if phase in {"benchmark_generate", "benchmark_judge"}:
            mirror_stage_evidence(output, store)
    except HubTransportPause as exc:
        result = {"status": "paused_hub_transport", "hub_transport_pause": _transport_pause(exc),
                  "pending_phase": phase, "new_work_stopped": True,
                  "phase_report_uploaded": False}
        print("[Hub] Paused " + phase + "; no blocked request will be replayed by this worker. "
              "Previously verified progress remains recoverable.", flush=True)
    except RecoveryBudgetExceeded as exc:
        result = {"status": "partial_time_budget", "recovery_pause": {
            "reason": getattr(exc, "reason", "recovery time budget"),
            "message": safe_error(exc),
            "pending_phase": phase,
            "verified_local_members_reused_on_resume": True,
        }}
        print("[resume] " + safe_error(exc), flush=True)
    except Exception as exc:
        result = {"status": "failed_with_diagnostics", "error": {
            "type": type(exc).__name__, "message": safe_error(exc),
            "traceback": safe_error(traceback.format_exc()),
        }}
        code = 2
    finally:
        result = {**(result or {"status": "failed_with_diagnostics", "error": {"message": "No phase result"}}),
                  "phase": phase, "session_id": config["session_id"], "workflow_schema": SCHEMA,
                  "workflow_call_id": config.get("workflow_call_id")}
        path = output / "phase_results" / (phase + ".json")
        atomic_json(path, result)
        if store is not None and recovery_verified and result["status"] != "paused_hub_transport":
            try:
                receipt = store.save([path], {"last_phase_result": {"phase": phase, "status": result["status"]}},
                                     phase + " phase report")
                if not isinstance(receipt, dict) or receipt.get("verified") is not True:
                    raise RuntimeError("Phase result did not receive a verified publication receipt.")
            except HubTransportPause as exc:
                result["completed_phase_status_before_report_pause"] = result["status"]
                result["status"] = "paused_hub_transport"
                result["hub_transport_pause"] = _transport_pause(exc)
                result["phase_report_uploaded"] = False
                atomic_json(path, result)
            except Exception as exc:
                result["required_persistence_error"] = safe_error(exc)
                result["status"] = "failed_with_diagnostics"
                atomic_json(path, result)
                code = 2
        print("[phase result] " + phase + ": " + str(result["status"]), flush=True)
    return result, code


def run_phases(config, output, source_dir):
    """Run all, or resume pending measurements before any further SFT updates."""
    output = Path(output).resolve()
    source_dir = Path(source_dir).resolve()
    current_sources = snapshot_sources(config, source_dir)
    # A fresh session path cannot be replaced by a prior session's state archive.
    execution_dir = output / "session_sources" / config["session_id"]
    execution_dir.mkdir(parents=True, exist_ok=True)
    for name, data in current_sources.items():
        (execution_dir / name).write_bytes(data)
    logs = output / "session_logs" / config["session_id"]
    logs.mkdir(parents=True, exist_ok=True)
    session = {"session_id": config["session_id"], "started_at_unix": time.time(),
               "phases": [], "errors": [], "status": "running", "workflow_schema": SCHEMA}

    def execute(phase):
        remaining = float(config["session_deadline_unix"]) - time.time()
        if remaining < float(config.get("checkpoint_reserve_seconds", 600)) + 60:
            session["status"] = "partial_time_budget"
            return None
        descriptions = {
            "benchmark_generate": "Fixed development panel: pinned base and pending saved SFT checkpoints; equal complete generation allowances.",
            "benchmark_judge": "27B visual scoring of actual rendered development scenes, then base/previous-stage comparisons.",
            "train_stage": "9B SFT until the next completed epoch, original early stop, or a verified session pause.",
            "gradient_prepare": "Register the post-SFT study, exact candidates, independent held-out panels and regular-SFT comparator.",
            "gradient_rubrics": "Freeze task-only itemized rubrics before any new policy output is generated.",
            "gradient_probes": "Actual reversible optimizer updates, fixed held-out loss and verified restoration of weights, optimizer and RNG.",
            "gradient_search": "Bounded beam search with recomputed updates at each current parent and saved branches.",
            "gradient_arms": "Three-seed comparisons from identical per-seed base initialization, with recorded matched presentation/update budgets.",
            "gradient_audit_generate": "Fresh rendered-output candidates for sampled temporary updates; generation-only worker.",
            "gradient_audit_judge": "Frozen 27B visual audit with itemized rubrics and counterbalanced blinded comparisons.",
            "gradient_confirmation_generate": "All completed methods and both baselines on the same untouched confirmation tasks.",
            "gradient_confirmation_judge": "Paired visual comparisons, execution outcomes and uncertainty; no test-driven model selection.",
            "gradient_publish": "Publish exact study evidence and comparisons to the filtered dataset; retain the regular standalone model.",
        }
        print("[phase] " + phase + ": " + descriptions.get(phase, "Verified original campaign phase."), flush=True)
        try:
            call_dir = logs / (str(len(session["phases"]) + 1).zfill(3) + "_" + phase)
            call_id = config["session_id"] + ":" + str(len(session["phases"]) + 1) + ":" + phase
            call_config = {**config, "workflow_call_id": call_id}
            config_path = call_dir / "active_config.json"
            support.write_json(config_path, call_config)
            process = support.logged_command(
                [sys.executable, "-u", str(execution_dir / "v5_stage_workflow.py"),
                 "--config", str(config_path), "--phase", phase],
                call_dir, MONITOR_LABELS.get(phase, phase), timeout_seconds=max(600, remaining + 600))
            result = support.read_json(output / "phase_results" / (phase + ".json"), {})
            if result.get("session_id") != config["session_id"]:
                raise RuntimeError("Worker result is absent or belongs to another session: " + phase)
            if result.get("workflow_call_id") != call_id:
                raise RuntimeError("Worker result is stale or belongs to another invocation: " + phase)
            session["phases"].append({"phase": phase, "process": process, "status": result.get("status")})
            if phase == "prepare" and result.get("status") == "completed":
                try:
                    support.retain_previous_failure(config, output)
                except Exception as exc:
                    print("[diagnostics] Prior-error display unavailable: " + support.safe_text(exc), flush=True)
            status = result.get("status")
            if status in {"partial_time_budget", "paused_hub_transport"}:
                session["status"] = status
                if status == "paused_hub_transport":
                    session["hub_transport_pause"] = result["hub_transport_pause"]
                return None
            if status != "completed" and not (phase == "train_stage" and status == "paused_for_stage_benchmark"):
                raise RuntimeError(phase + " did not complete its required gates: " + str(status))
            support.write_json(output / "session_status.json", session)
            return result
        except Exception as exc:
            detail = support.read_json(output / "phase_results" / (phase + ".json"), {}).get("error")
            error = {"phase": phase, "type": type(exc).__name__, "message": support.safe_text(exc),
                     "traceback": support.safe_text(traceback.format_exc())}
            if detail:
                error["underlying_error"] = detail
                print("[diagnostics] " + support.safe_text(detail)[-18000:], flush=True)
            session["errors"].append(error)
            session["status"] = "failed_with_diagnostics"
            return None

    try:
        ready = all(execute(phase) is not None for phase in PREPARATION_PHASES)
        if ready:
            # At most one pause per remaining epoch. The guard catches a broken
            # observer instead of starting an unbounded training/evaluation loop.
            for _ in range(int(config["sft_epochs"]) + 2):
                if execute("benchmark_generate") is None or execute("benchmark_judge") is None:
                    break
                training = execute("train_stage")
                if training is None:
                    break
                if training["status"] == "paused_for_stage_benchmark":
                    continue
                if execute("benchmark_generate") is None or execute("benchmark_judge") is None:
                    break
                if all(execute(phase) is not None for phase in FINAL_PHASES):
                    session["regular_baseline_completed"] = True
                    if not config.get("gradient_study", {}).get("enabled") or all(execute(phase) is not None for phase in GRADIENT_PHASES):
                        session["status"] = "completed"
                break
            else:
                raise RuntimeError("Epoch scheduler exceeded its fixed boundary count; no extra training was started.")
    except Exception as exc:
        session["status"] = "failed_with_diagnostics"
        session["errors"].append({"phase": "stage_controller", "type": type(exc).__name__,
                                  "message": support.safe_text(exc), "traceback": support.safe_text(traceback.format_exc())})
    finally:
        session["finished_at_unix"] = time.time()
        support.write_json(output / "session_status.json", session)
    return session


def publish_final(config, output, session):
    """Use reserved time for verified reports, including nested report stores."""
    from v5_selective_restore import finalization_scope
    with finalization_scope():
        return _publish_final(config, output, session)


def _publish_final(config, output, session):
    """Include verified progress summaries in the existing required Hub upload."""
    install_selective_restore(config)
    transport = install_transport(config, output)
    from v5_campaign import VerifiedArtifacts
    from v5_storage import CampaignStore
    output = Path(output)
    if config.get("durable_resume") and (output / "hub_binding.json").is_file() and not (output / "campaign_state.json").is_file():
        raise RuntimeError("Known recovery state was not verified; finalization will not create or overwrite campaign progress.")
    if (output / "campaign_state.json").is_file() and (output / "hub_binding.json").is_file():
        store = CampaignStore(config, output, restore=False)
        if transport is not None:
            transport.bind_store(store)
        # Final reporting may use the reserved time; it still obeys the
        # absolute session deadline and bounded range/batch transfer limits.
        store._selective_finalizing = True
        state = support.read_json(output / "campaign_state.json", {})
        store._validate_state(state)
        store.state = state
        from v5_selective_access import prepare_reports
        prepare_reports(store)
        if config.get("durable_resume"):
            from v5_resume_guard import verified_resume_inventory
            inventory = verified_resume_inventory(config, output, store)
            finish_verified_resume(store, inventory)
            mirror_resume_evidence(output, store)
        if config.get("gradient_study", {}).get("enabled"):
            from v5_gradient_study import mirror_evidence, publish_evidence
            publish_evidence(config, output, store)
            mirror_evidence(output, store)
        reader = VerifiedArtifacts(store, output)
        summaries = []
        for name in sorted(state.get("files", {})):
            if name.startswith("stage_benchmarks/") and name.endswith("/learning_curve.json"):
                value = reader.json(name)
                summaries.append({"source_path": name, "source_sha256": state["files"][name]["sha256"],
                                  "report": value})
        from v5_gradient_study import summary as gradient_summary
        gradient = gradient_summary(output) if config.get("gradient_study", {}).get("enabled") else None
        if summaries or gradient:
            path = output / "generation_summary.json"
            support.write_json(path, {"schema": SCHEMA, "stage_development_benchmarks": summaries,
                "test_results_are_separate": True, "visual_scores_select_checkpoints": False,
                "post_sft_gradient_study": gradient,
                "evidence_manifest": "evaluation/stage_progress/evidence_manifest.json"})
            receipt = store.save([path], {"stage_benchmark_report_path": "generation_summary.json"},
                                 "verified stage benchmark summaries for required report upload")
            if not isinstance(receipt, dict) or receipt.get("verified") is not True:
                raise RuntimeError("Stage benchmark summary did not receive a verified save.")
    from v5_gradient_study import install_reporting
    with install_reporting():
        return support.publish_final(config, output, session)


def finalize_session(config, output, session, previous=None):
    """Publish before Run returns; reuse only this unchanged session's result."""
    from v5_campaign import build_report
    output = Path(output)
    def file_digest(name):
        path = output / name
        return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    identity = {"session_id": config.get("session_id"), "execution_hash": config.get("execution_hash"),
                "campaign_hash": config.get("campaign_hash"), "session_digest": _hash(session),
                "report_digest": file_digest("RUN_REPORT.json"), "state_digest": file_digest("campaign_state.json")}
    if isinstance(previous, dict) and previous.get("identity") == identity and isinstance(previous.get("publication"), dict) and previous["publication"].get("verified") is True:
        print("[reports] Reusing this session's verified final report publication.", flush=True)
        return previous
    publication = None
    try:
        if session.get("status") == "paused_hub_transport":
            raise HubTransportPause(session["hub_transport_pause"])
        report, publication = publish_final(config, output, session)
    except HubTransportPause as exc:
        session["status"] = "paused_hub_transport"
        session["hub_transport_pause"] = _transport_pause(exc)
        support.write_json(output / "session_status.json", session)
        from v5_gradient_study import install_reporting
        import v5_campaign as campaign
        with install_reporting():
            report = campaign.build_report(config, output, session)
        report["status"] = "paused_hub_transport"
        report["hub_transport_pause"] = _transport_pause(exc)
        support.write_json(output / "RUN_REPORT.json", report)
        text_path = output / "RUN_REPORT.txt"
        if text_path.is_file():
            text = re.sub(r"(?m)^Status: .*", "Status: paused_hub_transport", text_path.read_text(encoding="utf-8"), count=1)
            text += "\n\nHUB TRANSPORT PAUSE\n" + json.dumps(_transport_pause(exc), indent=2, ensure_ascii=False)
            text_path.write_text(text, encoding="utf-8")
        print("[Hub] Reports are saved locally. Remote report publication was deferred while Hub access is paused; "
              "no new upload verification is claimed.", flush=True)
    except Exception as exc:
        session.setdefault("errors", []).append({"phase": "final_report", "type": type(exc).__name__,
            "message": support.safe_text(exc), "traceback": support.safe_text(traceback.format_exc())})
        session["status"] = "failed_with_diagnostics"
        support.write_json(output / "session_status.json", session)
        from v5_gradient_study import install_reporting
        import v5_campaign as campaign
        with install_reporting():
            report = campaign.build_report(config, output, session)
        print("Required report upload was not verified: " + support.safe_text(exc), flush=True)
    receipt = support.read_json(output / "hub/campaign_receipt.json", {})
    progress_verified = (receipt.get("verified") is True and receipt.get("repo_id") == config.get("hf_cache_repo_id") and
                        re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", str(receipt.get("commit_sha", ""))) is not None)
    reports_verified = isinstance(publication, dict) and publication.get("verified") is True
    safe = progress_verified and reports_verified and report.get("status") in {"completed", "partial_time_budget"}
    identity.update(session_digest=_hash(session), report_digest=file_digest("RUN_REPORT.json"), state_digest=file_digest("campaign_state.json"))
    result = {"schema": DURABLE_SCHEMA, "identity": identity, "report": report, "publication": publication,
              "verified_campaign_receipt": receipt if progress_verified else None, "safe_to_disconnect": safe}
    print("FINAL NOTEBOOK STATUS: " + str(report.get("status")), flush=True)
    print("Required reports upload verified: " + str(reports_verified), flush=True)
    if safe:
        print("SAFE TO DISCONNECT: this session's completed progress and final reports are verified on Hugging Face.", flush=True)
        if report.get("status") == "partial_time_budget":
            print("RESUME: keep this runtime when available and Run all again. "
                  "Do not reset it: verified local downloads will be reused.", flush=True)
    elif progress_verified:
        print("[resume] Previously verified progress remains recoverable. Full session finalization is not verified.", flush=True)
    else:
        print("[resume] No new verified safe-stop receipt was established by this session.", flush=True)
    return result


def show_benchmark_report(config, output):
    """Display only verified progress reports, including explicit not-started state."""
    from IPython.display import Markdown, display
    from v5_campaign import VerifiedArtifacts
    from v5_storage import CampaignStore
    output = Path(output)
    display(Markdown("## Performance after each training stage"))
    if not (output / "campaign_state.json").is_file():
        display(Markdown("No verified stage-benchmark evidence is available yet."))
        return {"status": "not_started"}
    # Read the already verified local index, without a restore over unsaved diagnostics.
    store = CampaignStore(config, output, restore=False)
    state = support.read_json(output / "campaign_state.json", {})
    store._validate_state(state)
    store.state = state
    reader = VerifiedArtifacts(store, output)
    reports = []
    for name in sorted(state.get("files", {})):
        if name.startswith("stage_benchmarks/") and name.endswith("/learning_curve.md"):
            path = reader.file(name)
            display(Markdown(path.read_text(encoding="utf-8")))
            reports.append(name)
    if not reports:
        display(Markdown("The development baseline and SFT milestones have not produced a verified learning-curve report yet. "
                         "A curation-only session has no trained-model improvement measurement."))
    display(Markdown("Progress checks use the fixed **development** panel. The existing final **test** comparison remains separate. "
                     "Quality is conditional on valid rendered pairs; execution failures and missing judgments are shown separately. "
                     "Visual scores do not select or alter the training checkpoint."))
    return {"status": "available" if reports else "not_started", "reports": reports}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--phase", required=True, choices=PHASES)
    args = parser.parse_args()
    config = support.read_json(args.config)
    _, code = run_worker(config, config["output_dir"], Path(__file__).resolve().parent, args.phase)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
