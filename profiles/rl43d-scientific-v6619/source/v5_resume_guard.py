"""Fail-closed, read-only continuation guard for the known V5.1.1 campaign.

The immutable anchor is a lower bound, never a restore target.  This module
reads the latest authenticated state and a historical authenticated anchor,
checks that the completed evidence is retained, and returns an inventory.  It
does not upload, call ``store.save``, load a model, or replace current files.
The campaign's existing per-artifact checks still run before evidence is used.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
import tempfile

import v5_hub as hub
import v5_storage as storage
from v5_campaign import VerifiedArtifacts


SCHEMA = "rl43d-v5.1.1-anchored-resume-inventory.v1"
CAMPAIGN_HASH = "940d7e73054926d2a7fe653e8920084897ea81d3da96c07cbe18e6ce1460c1d6"
CACHE_REPO = "TimeLordRaps/rl43d-v5-cache-940d7e73054926d2"
ANCHOR_COMMIT = "8018f68989e72027f396b8e2f16b96436ab1c598"
OBSERVED_PHASE_REPORT_COMMIT = "db120866177067f9e1e4d2883d8a6452610a0689"
KNOWN_MINIMUM = {
    "preview_attempts": 4146,
    "reference_decisions": 620,
    "accepted_examples": 551,
    "repair_attempts_consumed": 16,
}
INDEX_FILES = (
    "curation/preview_index.json",
    "curation/reference_index.json",
    "curation/accepted_train.json",
    "curation/candidates.json",
    "curation/curation_report.json",
)
IMMUTABLE_FILES = frozenset({
    "curation/preview_index.json", "curation/candidates.json",
})
IMMUTABLE_PREFIXES = (
    "data/", "assets/", "curation/previews/", "curation/references/", "curation/renders/",
)
MUTABLE_DIAGNOSTICS = frozenset({"curation/renders/renderer_preflight.json"})
# The complete accepted corpus contains the original HTML for each admitted
# example. Its logical JSON can exceed the former 512 MiB cap before the fixed
# 2,048-example target is reached. This is an explicit read bound, not permission
# to truncate, skip checksum verification, or accept larger arbitrary indices.
MAX_INDEX_BYTES = 2 * 1024**3


class ResumeGuardError(RuntimeError):
    """Existing verified work could not be proved retained; do not recompute it."""


def _integer(value, label, *, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ResumeGuardError("Invalid resume counter: " + label)
    return value


def _object(value, label):
    if not isinstance(value, dict):
        raise ResumeGuardError("Invalid resume object: " + label)
    return value


def _commit(value, label):
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", value) is None:
        raise ResumeGuardError("Missing immutable " + label + " commit.")
    return value


def _read_state(store, info, *, expected_commit=None):
    revision = _commit(hub._field(info, "sha"), "campaign state")
    if expected_commit is not None and revision != expected_commit:
        raise ResumeGuardError("The Hub returned a different immutable anchor revision.")
    remote_id = hub._field(info, "id")
    if remote_id is not None and remote_id != CACHE_REPO:
        raise ResumeGuardError("The Hub returned metadata for a different recovery repository.")
    files = {hub._field(item, "rfilename"): item for item in (hub._field(info, "siblings") or [])}
    if storage.STATE_REMOTE not in files:
        raise ResumeGuardError(
            "The known recovery repository has no campaign/state.json. "
            "Starting an empty campaign would repeat verified work; recovery is blocked."
        )
    state, evidence = hub._read_remote_json(
        store.publisher.download, CACHE_REPO, storage.STATE_REMOTE, revision,
        files[storage.STATE_REMOTE], limit=storage.MAX_STATE_BYTES,
    )
    store._validate_state(state)
    return state, evidence, files


def _load_json(path, label):
    path = Path(path)
    if path.stat().st_size > MAX_INDEX_BYTES:
        raise ResumeGuardError("Recovery index exceeds its explicit read bound: " + label)
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=hub._unique_json_pairs)
    except (ValueError, UnicodeError) as exc:
        raise ResumeGuardError("Invalid recovery index JSON: " + label) from exc


def _anchor_indices(store, state, remote_files):
    """Extract only the historical indices into temporary storage, not the run."""
    groups = {}
    for name in INDEX_FILES:
        item = state["files"].get(name)
        if item is None:
            raise ResumeGuardError("The verified anchor lacks required recovery evidence: " + name)
        if item["size"] > MAX_INDEX_BYTES:
            raise ResumeGuardError("Historical recovery index exceeds its read bound: " + name)
        groups.setdefault(item["chunk"], {})[name] = item
    result = {}
    with tempfile.TemporaryDirectory(prefix="resume_anchor_", dir=Path(store.output) / "hub") as temporary:
        destination = Path(temporary)
        for chunk_id, members in groups.items():
            descriptor = state["chunks"][chunk_id]
            name = descriptor["path"]
            item = remote_files.get(name)
            size = hub._field(item, "size") if item is not None else None
            if isinstance(size, bool) or not isinstance(size, int) or size != descriptor["size"]:
                raise ResumeGuardError("Historical recovery archive metadata is missing or changed: " + name)
            local = Path(hub._retry(lambda: store.publisher.download(
                repo_id=CACHE_REPO, repo_type="model", filename=name, revision=ANCHOR_COMMIT,
            )))
            if not local.is_file() or local.stat().st_size != descriptor["size"] or storage.sha256(local) != descriptor["sha256"]:
                raise ResumeGuardError("Historical recovery archive failed byte verification: " + name)
            storage.checked_extract(local, destination, members)
        for name in INDEX_FILES:
            result[name] = _load_json(destination / name, name)
    return result


def _indices_inventory(state, documents, *, label):
    previews = _object(documents[INDEX_FILES[0]], label + " preview index")
    references = _object(documents[INDEX_FILES[1]], label + " reference index")
    accepted = documents[INDEX_FILES[2]]
    if not isinstance(accepted, list):
        raise ResumeGuardError("Invalid " + label + " accepted corpus.")
    candidates = _object(documents[INDEX_FILES[3]], label + " candidate order")
    candidate_ids = candidates.get("ids")
    if not isinstance(candidate_ids, list) or any(not isinstance(item, str) or not item for item in candidate_ids):
        raise ResumeGuardError("Invalid " + label + " candidate identities.")
    if len(set(candidate_ids)) != len(candidate_ids) or set(references) - set(candidate_ids):
        raise ResumeGuardError("The " + label + " reference decisions disagree with the fixed candidate order.")
    if any(not isinstance(key, str) or not key or not isinstance(value, dict) for key, value in previews.items()):
        raise ResumeGuardError("Invalid " + label + " preview identities.")
    accepted_by_original = {}
    accepted_ids = set()
    for task in accepted:
        task = _object(task, label + " accepted task")
        task_id = task.get("task_id")
        lineage = task.get("repair_lineage") or {}
        if not isinstance(lineage, dict):
            raise ResumeGuardError("Invalid " + label + " accepted repair lineage.")
        original = lineage.get("original_task_id", task_id)
        if not isinstance(task_id, str) or not task_id or task_id in accepted_ids or not isinstance(original, str) or not original or original in accepted_by_original:
            raise ResumeGuardError("Duplicate or invalid " + label + " accepted identity.")
        admission = task.get("quality_admission") or {}
        if not isinstance(admission, dict) or admission.get("original_id") != original:
            raise ResumeGuardError("Accepted task lacks its " + label + " original admission identity.")
        accepted_ids.add(task_id)
        accepted_by_original[original] = task_id
    admitted = {}
    for original, entry in references.items():
        entry = _object(entry, label + " reference decision")
        decision = _object(entry.get("decision"), label + " admission decision")
        if not isinstance(entry.get("record_path"), str) or not storage.safe_member(entry["record_path"]):
            raise ResumeGuardError("Invalid " + label + " reference record path.")
        target_id = entry.get("accepted_target_id")
        if decision.get("accepted") is True:
            if not isinstance(target_id, str) or not target_id:
                raise ResumeGuardError("An accepted " + label + " decision lacks its target identity.")
            admitted[original] = target_id
        elif target_id is not None:
            raise ResumeGuardError("A rejected " + label + " decision unexpectedly names an accepted target.")
    if admitted != accepted_by_original:
        raise ResumeGuardError("The " + label + " accepted corpus and reference decisions disagree.")
    curation = _object(state.get("curation"), label + " curation state")
    preview_summary = _object(curation.get("preview"), label + " preview summary")
    reference_summary = _object(curation.get("reference"), label + " reference summary")
    report = _object(documents[INDEX_FILES[4]], label + " curation report")
    repairs = _integer(curation.get("repair_attempts"), label + " repair attempts")
    counts = {
        "preview_attempts": len(previews), "reference_decisions": len(references),
        "accepted_examples": len(accepted), "repair_attempts_consumed": repairs,
    }
    if _integer(preview_summary.get("processed"), label + " processed previews") != len(previews):
        raise ResumeGuardError("The " + label + " preview summary disagrees with the verified index.")
    if _integer(preview_summary.get("total"), label + " source total") != KNOWN_MINIMUM["preview_attempts"]:
        raise ResumeGuardError("The " + label + " source coverage differs from the known pinned dataset.")
    for summary in (reference_summary, report):
        for key, expected in (("references_attempted", len(references)), ("accepted", len(accepted)),
                              ("repair_attempts", repairs), ("candidate_count", len(candidate_ids))):
            if _integer(summary.get(key), label + " " + key) != expected:
                raise ResumeGuardError("The " + label + " curation summary disagrees with verified records: " + key)
    return counts, candidate_ids


def _retained_anchor_files(anchor, current):
    retained = 0
    for name, expected in anchor["files"].items():
        if name in MUTABLE_DIAGNOSTICS:
            continue
        if name not in IMMUTABLE_FILES and not name.startswith(IMMUTABLE_PREFIXES):
            continue
        actual = current["files"].get(name)
        if actual is None or actual.get("sha256") != expected["sha256"] or actual.get("size") != expected["size"]:
            raise ResumeGuardError("Previously completed evidence was removed or replaced: " + name)
        retained += 1
    return retained


def verified_resume_inventory(config, output, store):
    """Prove this known campaign retains prior work; never reset or roll it back.

    Call immediately after ``CampaignStore(..., restore=True)`` and before any
    provenance save or GPU work.  A missing/changed/newer remote state requires
    an explicit fresh restore; an unrelated campaign is never silently allowed.
    The returned ``verified`` describes retained committed work, not a model
    quality claim or authorization to reuse unverified in-progress files.
    """
    if config.get("campaign_hash") != CAMPAIGN_HASH or config.get("hf_cache_repo_id") != CACHE_REPO:
        raise ResumeGuardError("This notebook must resume its known campaign and recovery repository; an empty replacement campaign is not authorized.")
    if getattr(store, "semantic_hash", None) != CAMPAIGN_HASH or store.publisher.repo_id != CACHE_REPO:
        raise ResumeGuardError("The recovery store is bound to a different campaign or repository.")
    if Path(output).resolve() != Path(store.output).resolve():
        raise ResumeGuardError("The recovery inventory output directory differs from its store.")
    store._validate_state(store.state)
    current_info = store.publisher._latest()
    latest, latest_evidence, _ = _read_state(store, current_info)
    if latest != store.state:
        raise ResumeGuardError("The restored campaign differs from the latest verified remote state. Restore the current state again before continuing; no rollback or overwrite was attempted.")
    anchor_info = hub._retry(lambda: store.publisher.api.repo_info(
        repo_id=CACHE_REPO, repo_type="model", revision=ANCHOR_COMMIT, files_metadata=True,
    ))
    anchor, anchor_evidence, anchor_files = _read_state(store, anchor_info, expected_commit=ANCHOR_COMMIT)
    if latest["sequence"] < anchor["sequence"]:
        raise ResumeGuardError("The latest recovery state is older than the known verified anchor. Recomputing the lost work is blocked.")
    for phase, status in anchor["phase_statuses"].items():
        if status == "completed" and latest["phase_statuses"].get(phase) != "completed":
            raise ResumeGuardError("A completed anchored phase regressed: " + phase)
    anchor_documents = _anchor_indices(store, anchor, anchor_files)
    reader = VerifiedArtifacts(store, output)
    current_documents = {name: _load_json(reader.file(name), name) for name in INDEX_FILES}
    anchor_counts, anchor_candidates = _indices_inventory(anchor, anchor_documents, label="anchor")
    counts, candidates = _indices_inventory(latest, current_documents, label="restored")
    for key, minimum in KNOWN_MINIMUM.items():
        if anchor_counts[key] < minimum:
            raise ResumeGuardError("The immutable anchor does not contain its known completed work: " + key)
        if counts[key] < anchor_counts[key]:
            raise ResumeGuardError("Recovered progress regressed below the verified anchor: " + key)
    if counts["preview_attempts"] != KNOWN_MINIMUM["preview_attempts"]:
        raise ResumeGuardError("The restored preview index no longer describes exactly the pinned source rows.")
    budget = _integer(config.get("teacher_repair_budget"), "configured repair budget")
    if counts["repair_attempts_consumed"] > budget:
        raise ResumeGuardError("Consumed repair attempts exceed the unchanged experiment budget.")
    if candidates != anchor_candidates:
        raise ResumeGuardError("The pinned reference candidate order changed after the anchor.")
    for ident, entry in anchor_documents[INDEX_FILES[1]].items():
        if current_documents[INDEX_FILES[1]].get(ident) != entry:
            raise ResumeGuardError("A completed anchored reference decision changed or disappeared: " + ident)
    anchor_accepted = anchor_documents[INDEX_FILES[2]]
    if current_documents[INDEX_FILES[2]][:len(anchor_accepted)] != anchor_accepted:
        raise ResumeGuardError("The anchored accepted examples were changed, reordered, or removed.")
    retained = _retained_anchor_files(anchor, latest)
    target = _integer(config.get("train_target"), "training target", minimum=1)
    training = latest.get("training") or {}
    _object(training, "training state")
    steps = _integer(training.get("global_step", 0), "optimizer updates")
    return {
        "schema": SCHEMA, "status": "verified_existing_campaign", "verified": True,
        "campaign_hash": CAMPAIGN_HASH, "repo_id": CACHE_REPO,
        "known_minimum": copy.deepcopy(KNOWN_MINIMUM), "counts": counts,
        "candidate_count": len(candidates),
        "logical_index_read_bound_bytes": MAX_INDEX_BYTES,
        "remaining_candidate_decisions": len(candidates) - counts["reference_decisions"],
        "accepted_target": target, "accepted_needed_to_target": max(0, target - counts["accepted_examples"]),
        "optimizer_updates": steps,
        "anchor": {"commit_sha": ANCHOR_COMMIT, "state_sequence": anchor["sequence"],
                   "state_sha256": anchor_evidence["content_sha256"], "counts": anchor_counts,
                   "observed_later_phase_report_commit": OBSERVED_PHASE_REPORT_COMMIT,
                   "later_report_commit_verified_by_this_guard": False},
        "restored_state": {"commit_sha": latest_evidence["revision"], "state_sequence": latest["sequence"],
                           "state_sha256": latest_evidence["content_sha256"],
                           "tracked_files": len(latest["files"])},
        "retained_anchored_evidence_files": retained,
        "phase_statuses": copy.deepcopy(latest["phase_statuses"]),
        "checks": {"latest_remote_state_matches_restored_state": True,
                   "immutable_anchor_metadata_and_archives_verified": True,
                   "anchored_reference_decisions_unchanged": True,
                   "anchored_accepted_examples_preserved_in_order": True,
                   "anchored_source_preview_reference_and_render_descriptors_retained": True,
                    "logical_index_read_bound_enforced": True,
                   "no_remote_writes": True, "no_rollback_performed": True,
                   "per_artifact_checks_still_required_before_reuse": True},
        "interpretation": "Verified completed work is retained for reuse. In-flight work without a verified save may still require repetition; this guard never turns missing evidence into permission to recompute the completed campaign.",
    }
