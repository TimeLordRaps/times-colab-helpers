"""Narrow physical retirement of superseded V6 native checkpoint payloads.

Only manifest-bound ordinary model shards and optimizer segments in this exact
private child repository are candidates. An immutable source commit, durable
intent and preserved non-payload checkpoint metadata precede pointer removal.
Every current file, staged object and branch/tag/PR/conversion head is protected.
The Hub's repository-scoped exact-object API is used with rewrite_history=False;
Git commit identities and scientific metadata survive. A retired checkpoint's
binary payload is deliberately unavailable and its ledger says so explicitly.

Object absence is not a measurement of account billing/quota reclamation.
Account-wide statistics are optional: a denied statistics endpoint does not
revoke independently established repository authorization. Unknown usage stays
unknown, while object identity and retirement guards remain mandatory. Capacity
planning never assumes Xet dedup. No network client is created at import time.
"""
from __future__ import annotations

import copy
import hashlib
import re
from pathlib import Path

import v5_hub as hub
import v6_durable_store as ds

SCHEMA = "rl43d-v6-native-checkpoint-retention.v1"
PREFIX = "storage/native_checkpoint_retention"
ROOT_RE = re.compile(r"v6_training/checkpoints/slot_[abc]\Z")
PAYLOAD_RE = re.compile(r"(?:model/(?:[^/]+/)*[^/]+\.safetensors|optimizer_rng/part_[0-9]{5}\.bin)\Z")
MAX_OBJECTS = 200000
MAX_REFS = 1024
MAX_PLANS = 8192


class NativeRetentionError(ds.StoreIntegrityError):
    """Retention lacks an exact dependency, authorization, or identity proof."""


class StorageCapacityError(NativeRetentionError):
    """The declared private-storage budget cannot fit the required peak."""


def policy(store, *, required=False):
    value = store.config.get("native_checkpoint_retention")
    if value is not None and not isinstance(value, dict):
        raise NativeRetentionError("Native checkpoint retention policy must be a mapping.")
    if not value or value.get("enabled") is not True:
        if required:
            raise NativeRetentionError("V6 native retention is not configured.")
        return None
    if (not isinstance(value, dict) or value.get("schema") != SCHEMA
            or value.get("authorized") is not True or value.get("exclusive_writer_confirmed") is not True):
        raise NativeRetentionError("Native retirement needs its separate V6 policy, existing cleanup authorization and exclusive writer.")
    if store.repo_id in {store.config.get("hf_repo_id"), store.config.get("hf_dataset_repo_id"),
                        "TimeLordRaps/rl43d-v5-cache-940d7e73054926d2"}:
        raise NativeRetentionError("Retirement is restricted to the independent V6 private checkpoint cache.")
    for key in ("noncampaign_private_reserve_bytes", "minimum_free_margin_bytes"):
        if type(value.get(key, 0)) is not int or value.get(key, 0) < 0:
            raise NativeRetentionError("Invalid declared private-storage budget: " + key)
    cap = value.get("account_private_capacity_bytes")
    if cap is not None and (type(cap) is not int or cap <= 0):
        raise NativeRetentionError("A configured capacity planning bound must be a positive byte count.")
    limit = value.get("maximum_objects_per_pass", 100)
    if type(limit) is not int or not 1 <= limit <= 100:
        raise NativeRetentionError("Native retirement must use bounded batches of at most 100 exact objects.")
    return value


def _seal(value):
    return {**value, "record_sha256": ds._json_hash(value)}


def _check(value):
    if (not isinstance(value, dict) or value.get("schema") != SCHEMA
            or value.get("record_sha256") != ds._json_hash({k: v for k, v in value.items() if k != "record_sha256"})):
        raise NativeRetentionError("Native retirement evidence has a changed identity.")
    return value


def _lfs(store):
    method = getattr(store.publisher.api, "list_lfs_files", None)
    if not callable(method) or not callable(getattr(store.publisher.api, "permanently_delete_lfs_files", None)):
        raise NativeRetentionError("This Hub SDK cannot inventory and retire exact repository-scoped large-file objects.")
    def read():
        result = {}
        for item in method(repo_id=store.repo_id, repo_type="model"):
            oid, size = hub._field(item, "file_oid"), hub._field(item, "size")
            if not ds._SHA256.fullmatch(str(oid)) or type(size) is not int or size < 0:
                raise NativeRetentionError("Large-file inventory lacks an exact SHA-256 and size.")
            if oid in result and hub._field(result[oid], "size") != size:
                raise NativeRetentionError("Large-file inventory contains conflicting object sizes.")
            result[oid] = item
            if len(result) > MAX_OBJECTS:
                raise NativeRetentionError("Large-file inventory exceeds its explicit bound.")
        return result
    return store._read_retry(read, "inventory native checkpoint large-file objects")


def _refs(store):
    method = getattr(store.publisher.api, "list_repo_refs", None)
    if not callable(method):
        raise NativeRetentionError("Cannot protect branches, tags, conversion and pull-request refs.")
    raw = store._read_retry(lambda: method(repo_id=store.repo_id, repo_type="model", include_pull_requests=True),
                            "inventory native checkpoint repository refs")
    result = {}
    for category in ("branches", "tags", "converts", "pull_requests"):
        entries = hub._field(raw, category)
        if entries is None:
            if category in {"branches", "tags", "pull_requests"}:
                raise NativeRetentionError("Incomplete repository reference inventory: " + category)
            entries = []
        for item in entries:
            name = hub._field(item, "ref")
            if not isinstance(name, str) or not name.startswith("refs/") or name in result:
                raise NativeRetentionError("Invalid or duplicate repository reference.")
            result[name] = ds._commit_id(hub._field(item, "target_commit"))
            if len(result) > MAX_REFS:
                raise NativeRetentionError("Repository reference inventory exceeds its bound.")
    if result.get("refs/heads/main") != store.head:
        raise ds.StoreConflictError("The private cache main ref changed during retention inventory.")
    return result


def _tree(info):
    result = {}
    for name, item in ds._files(info).items():
        ds._name(name)
        lfs = hub._field(item, "lfs")
        size = hub._field(item, "size")
        if type(size) is not int or size < 0:
            raise NativeRetentionError("Retention requires complete immutable file metadata.")
        oid = hub._field(lfs, "sha256") if lfs else None
        if lfs and (not ds._SHA256.fullmatch(str(oid)) or hub._field(lfs, "size") != size):
            raise NativeRetentionError("Retention cannot identify a large-file object's exact content.")
        result[name] = {"size": size, "sha256": oid, "git_blob_sha1": hub._field(item, "blob_id")}
    return result


def inventory(store):
    """Read-only exact current closure; pending payloads are protected by HEAD."""
    store.assert_current_remote_state()
    store._checkpoint_inventory(store.state)
    refs = _refs(store)
    trees = {store.head: _tree(store._info)}
    for revision in sorted(set(refs.values()) - {store.head}):
        trees[revision] = _tree(store._repo_info(revision))
    protected = {item["sha256"] for tree in trees.values() for item in tree.values() if item["sha256"]}
    large = _lfs(store)
    if not protected <= set(large):
        raise NativeRetentionError("A required or staged object is absent from the exact large-file inventory; backend coverage is insufficient.")
    return {"head": store.head, "state_sha256": store.state_sha256, "refs": refs,
            "trees": trees, "protected_oids": sorted(protected), "large": large}


def _assert_fresh(store, snapshot):
    store.assert_current_remote_state()
    if (store.head != snapshot["head"] or store.state_sha256 != snapshot["state_sha256"]
            or _refs(store) != snapshot["refs"] or _tree(store._info) != snapshot["trees"][store.head]):
        raise ds.StoreConflictError("Repository state or refs changed during native checkpoint retirement.")


def _manifest(store, root):
    name = root + "/checkpoint_manifest.json"
    descriptor = store.state["files"].get(name)
    if descriptor is None:
        # An interrupted, never-completed upload has no admitted checkpoint to
        # retire. Keep it; the capacity guard must not invent deletion authority.
        return None
    value = store.reader.json(name)
    identity = ds._json_hash({k: v for k, v in value.items() if k != "checkpoint_sha256"})
    step = value.get("cursor", {}).get("global_step")
    if (value.get("checkpoint_sha256") != identity or value.get("method") != "full_parameter"
            or value.get("adapter_training") is not False or type(step) is not int or step <= 0
            or not isinstance(value.get("files"), dict) or not value["files"]):
        raise NativeRetentionError("Only exact positive-step ordinary full-parameter checkpoint manifests authorize retirement.")
    return value


def prepare_removal(store, removed):
    """Caller holds the store writer lock; persist intent before main removal."""
    if policy(store) is None:
        return None
    protected = store._checkpoint_inventory(store.state)
    if set(removed) & protected:
        raise NativeRetentionError("An authoritative checkpoint cannot be enrolled for retirement.")
    roots = sorted({"/".join(name.split("/")[:3]) for name in removed
                    if name.startswith("v6_training/checkpoints/")})
    source_commit, source_hash = store.head, store.state_sha256
    source_tree = _tree(store._info)
    objects, preserved, manifests = {}, {}, {}
    for root in roots:
        if not ROOT_RE.fullmatch(root):
            raise NativeRetentionError("Retirement only supports the declared native checkpoint slots.")
        manifest = _manifest(store, root)
        if manifest is None:
            continue
        checkpoint = manifest["checkpoint_sha256"]
        manifests[checkpoint] = copy.deepcopy(manifest)
        for relative, expected in manifest["files"].items():
            ds._name(relative)
            logical = root + "/" + relative
            entry = store.state["files"].get(logical)
            if entry is None or any(entry.get(k) != expected.get(k) for k in ("sha256", "size")):
                raise NativeRetentionError("Historical native manifest no longer matches its full inventory.")
            if PAYLOAD_RE.fullmatch(relative) and logical in removed:
                remote = source_tree.get(entry["remote_path"])
                if not remote or any(remote.get(k) != entry.get(k) for k in ("sha256", "size")):
                    raise NativeRetentionError("Native retirement requires the original exact LFS/Xet-compatible pointer.")
                oid = entry["sha256"]
                item = objects.setdefault(oid, {"sha256": oid, "size": entry["size"], "sources": []})
                if item["size"] != entry["size"]:
                    raise NativeRetentionError("Conflicting native payload alias sizes.")
                item["sources"].append({"logical_path": logical, "remote_path": entry["remote_path"],
                    "checkpoint_sha256": checkpoint, "manifest_relative_path": relative,
                    "source_commit": source_commit, "descriptor": copy.deepcopy(entry)})
            elif not PAYLOAD_RE.fullmatch(relative):
                preserved[checkpoint + "/" + relative] = store.reader.file(logical)
        preserved[checkpoint + "/checkpoint_manifest.json"] = store.reader.file(root + "/checkpoint_manifest.json")
    if not objects:
        return None
    plan = _seal({"schema": SCHEMA, "kind": "native_payload_retirement_intent", "repo_id": store.repo_id,
        "campaign_hash": store.semantic_hash, "source_commit": source_commit, "source_state_sha256": source_hash,
        "objects": sorted(objects.values(), key=lambda item: item["sha256"]), "manifests": manifests,
        "retired_payloads_remain_downloadable": False, "history_rewritten": False,
        "scope": "superseded ordinary native checkpoint model shards and optimizer segments only"})
    identity = plan["record_sha256"]
    paths = []
    for relative, source in preserved.items():
        target = ds._owned(store.output, PREFIX + "/evidence/" + relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Small provenance stays a first-class current artifact, not only an old
        # Git pointer, so future payload retirement cannot remove its evidence.
        if Path(source).stat().st_size > ds.MAX_STATE_BYTES:
            raise NativeRetentionError("Checkpoint scientific metadata exceeds the explicit preservation bound.")
        data = Path(source).read_bytes()
        target.write_bytes(data)
        paths.append(target)
    path = ds._write_json(store.output / PREFIX / "plans" / (identity + ".json"), plan)
    paths.append(path)
    store._save_locked(paths, {"native_checkpoint_retention": {"schema": SCHEMA, "plans": {
        identity: {"path": path.relative_to(store.output).as_posix(), "sha256": hub._sha256(path), "status": "prepared"}}}},
        "Preserve native checkpoint metadata and exact physical-retirement intent")
    return identity


def _plans(store):
    value = store.state.get("native_checkpoint_retention", {})
    if not value:
        return {}
    if value.get("schema") != SCHEMA or not isinstance(value.get("plans"), dict) or len(value["plans"]) > MAX_PLANS:
        raise NativeRetentionError("Invalid durable native retirement ledger.")
    return value["plans"]


def _read_plan(store, identity, entry):
    if not ds._SHA256.fullmatch(identity):
        raise NativeRetentionError("Invalid retirement identity.")
    value = _check(store.reader.json(entry["path"], expected_sha256=entry["sha256"]))
    if (value["record_sha256"] != identity or value.get("repo_id") != store.repo_id
            or value.get("campaign_hash") != store.semantic_hash):
        raise NativeRetentionError("Retirement intent belongs to another checkpoint repository.")
    return value


def _verify_sources(store, plan):
    info = store._repo_info(ds._commit_id(plan["source_commit"]))
    original_state, original_hash = store._read_state(info)
    if original_hash != plan["source_state_sha256"]:
        raise NativeRetentionError("Retirement source state changed at its immutable commit.")
    tree = _tree(info)
    seen = set()
    checked_manifests = {}
    for item in plan["objects"]:
        oid = item.get("sha256")
        if not ds._SHA256.fullmatch(str(oid)) or oid in seen or not item.get("sources"):
            raise NativeRetentionError("Invalid duplicate or unbound retirement object.")
        seen.add(oid)
        for source in item["sources"]:
            logical, relative = source["logical_path"], source["manifest_relative_path"]
            root = logical[:-(len(relative) + 1)]
            manifest = plan["manifests"].get(source["checkpoint_sha256"], {})
            if root not in checked_manifests:
                manifest_entry = original_state["files"].get(root + "/checkpoint_manifest.json")
                if manifest_entry is None:
                    raise NativeRetentionError("Retirement source lacks its original checkpoint manifest.")
                original_manifest, evidence = store._remote_json(info, manifest_entry["remote_path"])
                if evidence["content_sha256"] != manifest_entry["sha256"] or original_manifest != manifest:
                    raise NativeRetentionError("Retirement manifest is not the exact original immutable source artifact.")
                checked_manifests[root] = original_manifest
            if (not ROOT_RE.fullmatch(root) or not PAYLOAD_RE.fullmatch(relative)
                    or source["source_commit"] != plan["source_commit"]
                    or source["descriptor"] != original_state["files"].get(logical)
                    or source["remote_path"] != source["descriptor"]["remote_path"]
                    or manifest.get("checkpoint_sha256") != source["checkpoint_sha256"]
                    or ds._json_hash({k: v for k, v in manifest.items() if k != "checkpoint_sha256"}) != source["checkpoint_sha256"]
                    or any(manifest.get("files", {}).get(relative, {}).get(k) != item.get(k) for k in ("sha256", "size"))
                    or any(tree.get(source["remote_path"], {}).get(k) != item.get(k) for k in ("sha256", "size"))):
                raise NativeRetentionError("Native payload identity is not bound to its immutable manifest and original pointer.")


def finish_pending(store):
    """Reconcile before every irreversible call; caller owns the writer lock."""
    settings = policy(store)
    if settings is None:
        return []
    receipts = []
    for identity, entry in list(_plans(store).items()):
        if entry.get("status") == "retired_verified":
            continue
        if entry.get("status") != "prepared":
            raise NativeRetentionError("Unknown native checkpoint retirement state.")
        plan = _read_plan(store, identity, entry)
        _verify_sources(store, plan)
        snapshot = inventory(store)
        targets = {item["sha256"]: item for item in plan["objects"]}
        # An intent precedes its logical removals. If that boundary was
        # interrupted, leave its payload untouched until remove() resumes.
        if any(store.state["files"].get(source["logical_path"]) == source["descriptor"]
               for item in targets.values() for source in item["sources"]):
            continue
        # Identical bytes can still serve current checkpoints or branch/tag
        # roots. Keep those exact objects, and retire only disjoint identities.
        retained = set(targets) & set(snapshot["protected_oids"])
        eligible = set(targets) - retained
        present = snapshot["large"]
        outstanding = [oid for oid in sorted(eligible) if oid in present]
        for offset in range(0, len(outstanding), settings.get("maximum_objects_per_pass", 100)):
            group = outstanding[offset:offset + settings.get("maximum_objects_per_pass", 100)]
            actual = []
            for oid in group:
                if hub._field(present[oid], "size") != targets[oid]["size"]:
                    raise NativeRetentionError("Listed retirement object size differs from its exact source.")
                actual.append(present[oid])
            _assert_fresh(store, snapshot)
            error = None
            try:
                store.publisher.api.permanently_delete_lfs_files(repo_id=store.repo_id, repo_type="model",
                    lfs_files=actual, rewrite_history=False)
            except Exception as exc:
                error = exc
            # Never replay an uncertain POST. Read the authoritative inventory
            # even when its successful response was lost; next attempt starts
            # from this durable intent and selects only still-present objects.
            try:
                present = _lfs(store)
            except Exception as read_error:
                if not hub._is_transient_transport_error(read_error):
                    raise
                exc = ds.StoreTransportError("Physical checkpoint retirement response is unverified; reconcile the durable exact-object intent before continuing.")
                exc.record = {"reason": "http_transport_failure", "request_method": "POST",
                    "mutation_outcome_unknown": True, "repo_id": store.repo_id,
                    "retirement_identity": identity, "message": str(exc)}
                raise exc from read_error
            _assert_fresh(store, snapshot)
            if not set(snapshot["protected_oids"]) <= set(present):
                raise NativeRetentionError("A protected object disappeared during retirement.") from error
            remaining = [oid for oid in group if oid in present]
            if remaining:
                if error is not None and not hub._is_transient_transport_error(error):
                    raise NativeRetentionError("The exact-object retirement API rejected the request; intent retained.") from error
                exc = ds.StoreTransportError("Native payload retirement remains incomplete; its durable intent will be reconciled before resuming.")
                exc.record = {"reason": "http_transport_failure", "request_method": "POST",
                    "mutation_outcome_unknown": True, "repo_id": store.repo_id,
                    "retirement_identity": identity, "message": str(exc)}
                raise exc from error
        receipt = _seal({"schema": SCHEMA, "kind": "native_payload_retirement_receipt", "verified": True,
            "repo_id": store.repo_id, "campaign_hash": store.semantic_hash, "plan_sha256": identity,
            "source_commit": plan["source_commit"], "observed_commit": snapshot["head"],
            "retired_objects": sorted(eligible), "retained_shared_or_ref_protected_objects": sorted(retained),
            "retired_object_bytes": sum(targets[oid]["size"] for oid in eligible),
            "protected_objects_present": len(snapshot["protected_oids"]), "refs": snapshot["refs"],
            "checkpoint_payload_availability": "retired_unavailable" if eligible else "retained_by_other_references",
            "scientific_metadata_preserved": True,
            "git_commit_identities_preserved": True, "history_rewritten": False, "quota_change_measured": False})
        path = ds._write_json(store.output / PREFIX / "receipts" / (identity + ".json"), receipt)
        store._save_locked([path], {"native_checkpoint_retention": {"plans": {identity: {
            "status": "retired_verified", "receipt_path": path.relative_to(store.output).as_posix(),
            "receipt_sha256": hub._sha256(path)}}}}, "Verify exact superseded native checkpoint payload retirement")
        receipts.append(receipt)
        store._emit("[V6 retention] exact superseded payload objects absent; scientific metadata and Git identities retained", flush=True)
    return receipts


def reconciliation(store):
    """Read-only recovery evidence, including lost irreversible-call responses."""
    pending = [(identity, entry) for identity, entry in _plans(store).items() if entry.get("status") != "retired_verified"]
    if not pending:
        return None
    snapshot = inventory(store)
    present = set(snapshot["large"])
    records = []
    for identity, entry in pending:
        plan = _read_plan(store, identity, entry)
        _verify_sources(store, plan)
        targets = {item["sha256"] for item in plan["objects"]}
        records.append({"plan_sha256": identity, "already_absent": sorted(targets - present),
                        "remaining": sorted(targets & present)})
    return {"mutation_resolution": "resume_from_authoritative_state", "replay_original_request": False,
            "retirements": records}


def capacity_preflight(store, required_additional_bytes=0, *, phase="native checkpoint upload", enforce=True):
    """Plan capacity without requiring account-wide or LFS-admin endpoints.

    Normal V6 execution only needs the authorized current repository tree. Exact
    LFS/Xet object enumeration is reserved for a real physical-retirement
    operation, where that stronger authority is actually necessary.
    """
    settings = policy(store, required=True)
    if type(required_additional_bytes) is not int or required_additional_bytes < 0:
        raise ValueError("Additional storage must be a nonnegative byte count.")

    observation = None
    reused_denial = False
    observe_account = settings.get("observe_account_storage", False) is True
    if observe_account:
        previous_denial = getattr(store, "_account_storage_permission_denied", None)
        if previous_denial is not None:
            observation, reused_denial = copy.deepcopy(previous_denial), True
        else:
            from v6_storage_account import observe_account_storage
            observation = store._read_retry(lambda: observe_account_storage(store),
                                             "observe optional account storage statistics")

    account_observed = bool(observation and observation.get("available") is True
        and observation.get("account_usage_observed") is True and observation.get("verified") is True)
    permission_denied = bool(observation and observation.get("status") == "unavailable"
        and observation.get("available") is False and observation.get("account_usage_observed") is False
        and observation.get("verified") is False and observation.get("authenticated_owner_verified") is True
        and observation.get("http_status") == 403
        and observation.get("unavailable_reason") == "account_storage_listing_permission_denied")
    if observation is not None and not account_observed and not permission_denied:
        raise NativeRetentionError("Optional account observation returned an unrecognized or unverified result.")
    if permission_denied and not reused_denial:
        store._account_storage_permission_denied = copy.deepcopy(observation)
        store._emit("[V6 storage] Optional account statistics are unavailable (403); continuing with authorized repository-local evidence.", flush=True)

    # Repository-local observation: no settings endpoint, list_lfs_files, ref
    # enumeration, or deletion authority is required for ordinary preflight.
    store.assert_current_remote_state()
    store._checkpoint_inventory(store.state)
    tree = _tree(store._info)
    large_by_oid = {}
    current_git = 0
    for item in tree.values():
        oid, size = item.get("sha256"), item.get("size")
        if oid:
            previous = large_by_oid.get(oid)
            if previous is not None and previous != size:
                raise NativeRetentionError("Current repository tree contains conflicting large-object sizes.")
            large_by_oid[oid] = size
        else:
            current_git += size
    listed = sum(large_by_oid.values())

    reserve = settings.get("noncampaign_private_reserve_bytes", 0)
    margin = settings.get("minimum_free_margin_bytes", 0)
    outside_observed = observation["other_private_bytes"] if account_observed else None
    cache_observed = observation["current_cache_private_bytes"] if account_observed else None
    if account_observed and any(type(value) is not int or value < 0 for value in (outside_observed, cache_observed)):
        raise NativeRetentionError("Observed account storage has invalid byte counts.")
    repo_reported = hub._field(store._info, "used_storage", hub._field(store._info, "usedStorage"))
    if repo_reported is not None and (type(repo_reported) is not int or repo_reported < 0):
        raise NativeRetentionError("Authorized repository storage metadata has an invalid byte count.")
    existing_cache = max(listed + current_git, repo_reported if repo_reported is not None else 0,
                         cache_observed if cache_observed is not None else 0)
    configured_capacity = settings.get("account_private_capacity_bytes")
    capacity = configured_capacity if configured_capacity is not None else (
        observation.get("capacity_planning_bound_bytes") if observation else None)
    if capacity is not None and (type(capacity) is not int or capacity <= 0):
        raise NativeRetentionError("Capacity planning bound must be a positive byte count when known.")

    known_requirement = existing_cache + reserve + required_additional_bytes + margin
    outside = max(reserve, outside_observed) if account_observed else None
    required = existing_cache + outside + required_additional_bytes + margin if account_observed else None
    sufficient = required <= capacity if required is not None and capacity is not None else None
    can_enforce = capacity is not None and (account_observed or configured_capacity is not None)
    effective_enforcement = bool(enforce and can_enforce)
    checked_requirement = required if required is not None else known_requirement
    exceeds = can_enforce and checked_requirement > capacity
    if account_observed:
        basis = "live_usage_plus_authorized_repository_tree"
    elif permission_denied:
        basis = "authorized_repository_tree_with_account_statistics_unavailable"
    elif observe_account:
        basis = "authorized_repository_tree_with_optional_account_observation"
    else:
        basis = "authorized_repository_tree_only_account_statistics_disabled"

    report = {"schema": SCHEMA, "status": "completed", "verified": True,
        "verification_scope": "current authorized repository tree and configured planning values; account capacity adequacy is not established",
        "basis": basis, "repo_id": store.repo_id, "phase": str(phase),
        "account_storage_observation": observation, "account_usage_observed": account_observed,
        "account_statistics_permission_denied": permission_denied,
        "account_storage_observation_requested": observe_account,
        "lfs_admin_inventory_used": False, "repository_refs_inventory_used": False,
        "capacity_adequacy_verified": False, "source_commit": store.head,
        "listed_unique_current_tree_large_file_bytes": listed,
        "current_git_metadata_bytes": current_git, "accounted_current_cache_bytes": existing_cache,
        "repository_reported_storage_bytes": repo_reported,
        "observed_other_private_bytes": outside_observed, "noncampaign_private_reserve_bytes": outside,
        "configured_noncampaign_private_reserve_bytes": reserve,
        "known_repository_and_configured_reserve_requirement_bytes": known_requirement,
        "required_additional_bytes": required_additional_bytes, "minimum_free_margin_bytes": margin,
        "declared_capacity_bytes": capacity, "conservative_required_bytes": required,
        "explicit_capacity_budget_configured": configured_capacity is not None,
        "xet_dedup_savings_assumed": False, "quota_change_measured": False,
        "live_account_quota_verified": False, "enforcement_requested": bool(enforce),
        "enforced": effective_enforcement, "sufficient_declared_budget": sufficient,
        "known_requirement_exceeds_configured_budget": bool(configured_capacity is not None and known_requirement > configured_capacity),
        "account_usage_unavailability_blocks_repository_writes": False}
    ds._write_json(store.internal / "storage_capacity_preflight.json", report)
    if effective_enforcement and exceeds:
        scope = "observed usage plus configured reserve and margin" if account_observed else "known repository demand plus configured reserve and margin; other private usage remains unknown"
        exc = StorageCapacityError("The configured private-storage planning check cannot fit " + str(phase) + ": requires "
            + str(checked_requirement) + " bytes (" + scope + "); planning capacity "
            + str(capacity) + " bytes. This is not an observed account-specific quota.")
        exc.evidence = report
        raise exc
    return report


def guard_upload(store, selected):
    """Conservatively plan each proposed checkpoint upload.

    When account-wide observation is disabled (the default), do not call the
    Hub LFS administration inventory merely to discover deduplication. Counting
    every proposed payload byte as new is conservative and keeps normal training
    on repository-scoped read/write APIs. Exact object inventory is reserved for
    a later explicit physical-retirement operation.
    """
    settings = policy(store)
    if settings is None:
        return None
    objects = {}
    for name, item in selected.items():
        if not name.startswith("v6_training/checkpoints/"):
            continue
        relative = "/".join(name.split("/")[3:])
        if PAYLOAD_RE.fullmatch(relative):
            entry = item["descriptor"]
            objects[entry["sha256"]] = entry["size"]
    if not objects:
        return None
    if settings.get("observe_account_storage", False) is not True:
        return capacity_preflight(store, sum(objects.values()), phase="next exact native payload upload")
    # Account observation is read-only; it must not implicitly require or use
    # large-object administration. The complete checkpoint is guarded before
    # its first chunk by v6_storage_guard; this is an additional chunk check.
    return capacity_preflight(store, sum(objects.values()), phase="next exact native payload upload")
