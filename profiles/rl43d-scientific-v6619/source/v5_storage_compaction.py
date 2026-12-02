"""Lossless relocation and explicitly authorized cleanup of campaign archives.

Compaction preserves every logical file size/SHA and every scientific state
field.  It packs only current legacy members; old cumulative members are not
copied.  Upload, pointer removal, and permanent object deletion are separate
operations.  Nothing in this module runs on import.

Hugging Face's permanent LFS deletion acts on object IDs across history.
Filename hints from list_lfs_files are never deletion authority.  We retain
the current state, the known campaign anchor, all checkpoint receipt roots,
all non-main refs, and all non-archive objects at main.  History is NOT
rewritten: discarded partial archives can no longer be read from old commits,
but retained anchor/checkpoint commits keep their identities and required data.

Permanent deletion requires an exclusive writer.  The Hub deletion API has
no parent-commit parameter; pre/post checks detect a race but cannot prevent
another process from writing during that API call.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re
import stat
import tempfile
import threading
import time
import uuid
import zipfile

import v5_hub as hub
import v5_storage as storage

SCHEMA = "rl43d-v5.1.1-storage-compaction.v1"
KNOWN_ANCHORS = {
    "TimeLordRaps/rl43d-v5-cache-940d7e73054926d2":
        ("8018f68989e72027f396b8e2f16b96436ab1c598",),
}
ARCHIVE_RE = re.compile(r"campaign/chunks/[A-Za-z0-9][A-Za-z0-9_-]{0,127}\.zip")
SHA_RE = re.compile(r"[0-9a-f]{64}")
COMMIT_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
MAX_ROOTS = 1024
MAX_CHECKPOINT_RECEIPTS = 16384
MAX_CLEANUP_INTENTS = 8192
MAX_LFS_OBJECTS = 200000
MAX_OPERATIONS = 100
MAX_REMOVAL_PATHS = MAX_OPERATIONS - 1
MAX_INTENT_BYTES = 2 * 1024**2
DEFAULT_COMPACTION_BYTES = 16 * 1024**2
DEFAULT_COMPACTION_ARCHIVES = 64
AVAILABILITY_LEDGER = "storage/checkpoint_retention/availability.json"
_INSTALL_LOCK = threading.RLock()
_ORIGINALS = {}
_INSTALLED = False


class StorageCompactionError(RuntimeError):
    pass


class StorageMaintenanceError(StorageCompactionError):
    """Maintenance stopped execution with the verified campaign state retained."""


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")).encode("utf-8")


def _signature(value):
    return hashlib.sha256(_canonical(value)).hexdigest()


def _seal(value):
    value = copy.deepcopy(value)
    value["plan_sha256"] = _signature(value)
    return value


def _check_seal(value):
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise StorageCompactionError("Invalid storage maintenance record.")
    data = {key: item for key, item in value.items() if key != "plan_sha256"}
    if value.get("plan_sha256") != _signature(data):
        raise StorageCompactionError("Storage maintenance record was changed.")
    return value


def _commit(value):
    if not isinstance(value, str) or COMMIT_RE.fullmatch(value) is None:
        raise StorageCompactionError("Storage maintenance requires an immutable commit.")
    return value


def _positive_integer(value, label, *, zero=False):
    if type(value) is not int or value < (0 if zero else 1):
        raise StorageCompactionError("Invalid " + label + ".")
    return value


def _repo(store):
    value = store.publisher.repo_id
    if not isinstance(value, str) or value.count("/") != 1:
        raise StorageCompactionError("Invalid maintenance repository binding.")
    expected = store.config.get("hf_cache_repo_id")
    if expected is not None and expected != value:
        raise StorageCompactionError("Maintenance repository differs from the campaign cache.")
    store._validate_state(store.state)
    return value


def _tree(info, repo_id, expected_commit=None):
    revision = _commit(hub._field(info, "sha"))
    if expected_commit is not None and revision != expected_commit:
        raise StorageCompactionError("The Hub returned a different maintenance revision.")
    if hub._field(info, "private") is not True:
        raise StorageCompactionError("Storage maintenance requires the existing private cache.")
    if hub._field(info, "id", repo_id) != repo_id:
        raise StorageCompactionError("The Hub returned a different repository.")
    result = {}
    siblings = hub._field(info, "siblings")
    if not isinstance(siblings, (list, tuple)):
        raise StorageCompactionError("Full repository file metadata is required.")
    for item in siblings:
        name = hub._field(item, "rfilename")
        if not storage.safe_member(name) or name in result:
            raise StorageCompactionError("Invalid or duplicate remote maintenance path.")
        size = _positive_integer(hub._field(item, "size"), "remote file size", zero=True)
        lfs = hub._field(item, "lfs")
        oid = hub._field(lfs, "sha256") if lfs else None
        if lfs and (not isinstance(oid, str) or SHA_RE.fullmatch(oid) is None or
                    hub._field(lfs, "size") != size):
            raise StorageCompactionError("Invalid remote large-file object metadata: " + name)
        result[name] = {"size": size, "file_oid": oid,
                        "blob_id": hub._field(item, "blob_id")}
    return revision, result


def _refs(api, repo_id):
    method = getattr(api, "list_repo_refs", None)
    if not callable(method):
        raise StorageCompactionError("Cannot inventory branches, tags, and pull-request refs.")
    result = method(repo_id=repo_id, repo_type="model", include_pull_requests=True)
    observed = {}
    for category in ("branches", "tags", "converts", "pull_requests"):
        entries = hub._field(result, category)
        if entries is None:
            if category == "pull_requests":
                raise StorageCompactionError("The refs response did not include pull-request refs.")
            entries = []
        for entry in entries:
            name = hub._field(entry, "ref")
            if not isinstance(name, str) or not name.startswith("refs/") or name in observed:
                raise StorageCompactionError("Invalid or duplicate repository ref.")
            observed[name] = _commit(hub._field(entry, "target_commit"))
    if "refs/heads/main" not in observed:
        raise StorageCompactionError("The expected main branch was not observed.")
    if len(observed) > MAX_ROOTS:
        raise StorageCompactionError("Too many repository retention roots.")
    return observed


def required_remote_objects(state):
    """Include every block in a CAS recipe, not only its compatibility chunk."""
    if any("block_recipe" in entry for entry in state["files"].values()):
        try:
            from v5_incremental_storage import required_remote_objects as block_objects
        except ImportError as exc:
            raise StorageCompactionError("Block storage support is required before cleanup.") from exc
        return block_objects(state)
    needed = {record["chunk"] for record in state["files"].values()}
    return {item["path"]: {"size": item["size"], "sha256": item["sha256"]}
            for chunk, item in state["chunks"].items() if chunk in needed}


def _recipe_chunks(state):
    chunks = set()
    for record in state["files"].values():
        if "block_recipe" not in record:
            continue
        recipe = record["block_recipe"]
        if not isinstance(recipe, dict) or not isinstance(recipe.get("blocks"), list):
            raise StorageCompactionError("Invalid block recipe in maintenance state.")
        chunks.update(block["chunk"] for block in recipe["blocks"])
    return chunks


def _state_at(store, info, tree):
    revision = _commit(hub._field(info, "sha"))
    if storage.STATE_REMOTE not in tree:
        raise StorageCompactionError("A retained campaign revision lacks its state index.")
    remote = next(item for item in hub._field(info, "siblings")
                  if hub._field(item, "rfilename") == storage.STATE_REMOTE)
    state, _ = hub._read_remote_json(store.publisher.download, store.publisher.repo_id,
                                    storage.STATE_REMOTE, revision, remote,
                                    limit=storage.MAX_STATE_BYTES)
    store._validate_state(state)
    return state


def _match_required(tree, needed):
    for name, expected in needed.items():
        actual = tree.get(name)
        if actual is None or actual["size"] != expected["size"]:
            raise StorageCompactionError("Retained archive metadata is missing or changed: " + name)
        # Campaign ZIPs are large-file objects.  A missing SHA is not permission
        # to guess which historical object may be removed.
        if actual["file_oid"] != expected["sha256"]:
            raise StorageCompactionError("Retained archive lacks its exact large-file SHA: " + name)


def _checkpoint_receipts(store):
    name = "hub/checkpoint_receipts.json"
    if name not in store.state["files"]:
        if store.state.get("last_verified_checkpoint") or getattr(store.publisher, "receipts", []) or \
                AVAILABILITY_LEDGER in store.state["files"]:
            raise StorageCompactionError("Checkpoint roots lack a verified receipt ledger.")
        return []
    _materialize(store, [name])
    path = storage._owned_path(store.output, name)
    if path.stat().st_size > storage.MAX_STATE_BYTES:
        raise StorageCompactionError("Checkpoint ledger exceeds its read bound.")
    receipts = json.loads(path.read_text("utf-8"), object_pairs_hook=hub._unique_json_pairs)
    if not isinstance(receipts, list) or len(receipts) > MAX_CHECKPOINT_RECEIPTS:
        raise StorageCompactionError("Invalid checkpoint retention ledger.")
    for receipt in receipts:
        if not isinstance(receipt, dict) or receipt.get("verified") is not True or \
                receipt.get("repo_id") != store.publisher.repo_id or not isinstance(receipt.get("files"), dict):
            raise StorageCompactionError("Invalid retained checkpoint receipt.")
        _commit(receipt.get("commit_sha"))
    latest = store.state.get("last_verified_checkpoint")
    if latest is not None and latest not in receipts:
        raise StorageCompactionError("Latest checkpoint is absent from the verified ledger.")
    if AVAILABILITY_LEDGER in store.state["files"]:
        try:
            from v5_checkpoint_retention import retained_checkpoint_receipts
        except ImportError as exc:
            raise StorageCompactionError("Checkpoint availability support is required before cleanup.") from exc
        retained = retained_checkpoint_receipts(store, receipts)
        if not isinstance(retained, list) or any(item not in receipts for item in retained) or \
                (latest is not None and latest not in retained):
            raise StorageCompactionError("Invalid retained checkpoint availability projection.")
        receipts = retained
    return receipts


def inventory_retention_roots(store, *, anchor_commits=()):
    """Read-only, authenticated closure used by every maintenance operation.

    The known historical anchor cannot be removed by passing an empty list.
    Non-main refs retain their complete file trees, not only the campaign
    manifest.  Main retains all non-archive files plus its current logical
    evidence.  Only unreferenced campaign ZIPs can become deletion candidates.
    """
    repo_id = _repo(store)
    info = store.publisher._latest()
    revision, tree = _tree(info, repo_id)
    store.assert_current_remote_state(info)
    refs = _refs(store.publisher.api, repo_id)
    if refs["refs/heads/main"] != revision:
        raise StorageCompactionError("Repository head advanced during retention inventory.")
    anchors = sorted({_commit(x) for x in (*KNOWN_ANCHORS.get(repo_id, ()), *anchor_commits)})
    receipts = _checkpoint_receipts(store)
    fixed_roots = {commit: {"kinds": ["anchor"], "full_tree": False} for commit in anchors}
    for name, commit in refs.items():
        if name == "refs/heads/main":
            continue
        record = fixed_roots.setdefault(commit, {"kinds": [], "full_tree": True})
        record["kinds"].append(name); record["full_tree"] = True
    for receipt in receipts:
        commit = receipt["commit_sha"]
        record = fixed_roots.setdefault(commit, {"kinds": [], "full_tree": False})
        record["kinds"].append("checkpoint")
    if len(fixed_roots) > MAX_ROOTS:
        raise StorageCompactionError("Too many immutable maintenance roots.")
    current = required_remote_objects(store.state)
    _match_required(tree, current)
    protected_oids = {item["file_oid"] for name, item in tree.items()
                      if item["file_oid"] and (ARCHIVE_RE.fullmatch(name) is None or name in current)}
    fixed_paths, roots = set(), []
    for commit, source in sorted(fixed_roots.items()):
        root_info = store.publisher.api.repo_info(repo_id=repo_id, repo_type="model",
                                                 revision=commit, files_metadata=True)
        _, root_tree = _tree(root_info, repo_id, commit)
        if source["full_tree"]:
            selected = dict(root_tree)
            state_hash = None
        elif "anchor" in source["kinds"]:
            state = _state_at(store, root_info, root_tree)
            required = required_remote_objects(state)
            _match_required(root_tree, required)
            selected = {name: item for name, item in root_tree.items()
                        if name in required or ARCHIVE_RE.fullmatch(name) is None}
            state_hash = _signature(state)
        else:
            # A checkpoint receipt proves its exact listed model artifacts.
            # Only explicit recovery anchors retain whole campaign snapshots;
            # otherwise old optimizer archives would remain pinned forever.
            selected, state_hash = {}, None
        for receipt in receipts:
            if receipt["commit_sha"] != commit:
                continue
            for name, expected in receipt["files"].items():
                actual = root_tree.get(name)
                if actual is None or actual["size"] != expected.get("size"):
                    raise StorageCompactionError("Retained checkpoint artifact is missing: " + name)
                if actual["file_oid"] and actual["file_oid"] != expected.get("sha256"):
                    raise StorageCompactionError("Retained checkpoint artifact checksum changed: " + name)
                selected[name] = actual
        fixed_paths.update(selected)
        protected_oids.update(item["file_oid"] for item in selected.values() if item["file_oid"])
        roots.append({"commit_sha": commit, "kinds": sorted(set(source["kinds"])),
                      "full_tree": source["full_tree"], "state_sha256": state_hash,
                      "objects": selected})
    # Protect OID aliases even if the eligible-looking filename differs.
    obsolete = {}
    for name, item in tree.items():
        if ARCHIVE_RE.fullmatch(name) is not None and name not in current and name not in fixed_paths \
                and item["file_oid"] and item["file_oid"] not in protected_oids:
            obsolete[name] = item
    return _seal({
        "schema": SCHEMA, "kind": "retention_inventory", "repo_id": repo_id,
        "campaign_hash": store.semantic_hash, "base_commit": revision,
        "state_sha256": _signature(store.state), "refs": refs,
        "anchor_commits": anchors, "roots": roots, "current_objects": current,
        "head_tree": tree, "fixed_paths": sorted(fixed_paths),
        "protected_oids": sorted(protected_oids), "obsolete_archives": obsolete,
        "checkpoint_receipt_count": len(receipts),
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })


def _fresh_inventory(store, inventory):
    _check_seal(inventory)
    if inventory.get("kind") != "retention_inventory" or inventory.get("repo_id") != _repo(store) \
            or inventory.get("campaign_hash") != store.semantic_hash:
        raise StorageCompactionError("Maintenance inventory is bound to another campaign.")
    if inventory["state_sha256"] != _signature(store.state):
        raise StorageCompactionError("Campaign state changed after maintenance planning.")
    info = store.publisher._latest()
    revision, tree = _tree(info, store.publisher.repo_id, inventory["base_commit"])
    store.assert_current_remote_state(info)
    if tree != inventory["head_tree"] or _refs(store.publisher.api, store.publisher.repo_id) != inventory["refs"]:
        raise StorageCompactionError("Repository files or refs changed after maintenance planning.")
    return info


def _fixed_oids(inventory):
    result = {item["file_oid"] for root in inventory["roots"]
              for item in root["objects"].values() if item["file_oid"]}
    result.update(item["file_oid"] for name, item in inventory["head_tree"].items()
                  if item["file_oid"] and ARCHIVE_RE.fullmatch(name) is None)
    return result


def plan_compaction(store, inventory, *, max_live_bytes=DEFAULT_COMPACTION_BYTES,
                    max_archives=DEFAULT_COMPACTION_ARCHIVES, minimum_saved_bytes=1024**2):
    """Dry-run selection, using conservative uncompressed live-byte costs."""
    _check_seal(inventory)
    if inventory.get("state_sha256") != _signature(store.state):
        raise StorageCompactionError("Compaction plan would use stale campaign state.")
    _positive_integer(max_live_bytes, "compaction byte limit")
    _positive_integer(max_archives, "compaction archive limit")
    _positive_integer(minimum_saved_bytes, "minimum savings", zero=True)
    protected = set(inventory["fixed_paths"])
    fixed_oids = _fixed_oids(inventory)
    recipes = _recipe_chunks(store.state)
    members = {}
    for name, item in store.state["files"].items():
        if "block_recipe" not in item:
            members.setdefault(item["chunk"], []).append(name)
    candidates = []
    for chunk_id, names in members.items():
        archive = store.state["chunks"][chunk_id]
        if chunk_id in recipes or archive["path"] in protected or archive["sha256"] in fixed_oids:
            continue
        live = sum(store.state["files"][name]["size"] for name in names)
        saved = archive["size"] - live
        if saved < minimum_saved_bytes or live > max_live_bytes:
            continue
        candidates.append({"chunk": chunk_id, "path": archive["path"], "size": archive["size"],
                           "sha256": archive["sha256"], "live_bytes": live,
                           "conservative_saved_bytes": saved, "members": sorted(names)})
    candidates.sort(key=lambda item: (-item["conservative_saved_bytes"], item["path"]))
    selected, total = [], 0
    for item in candidates:
        if len(selected) >= max_archives:
            break
        if total + item["live_bytes"] <= max_live_bytes:
            selected.append(item); total += item["live_bytes"]
    return _seal({"schema": SCHEMA, "kind": "compaction_plan",
                  "inventory_sha256": inventory["plan_sha256"],
                  "repo_id": inventory["repo_id"], "base_commit": inventory["base_commit"],
                  "state_sha256": inventory["state_sha256"], "selected": selected,
                  "selected_live_bytes": total,
                  "old_archive_bytes": sum(item["size"] for item in selected),
                  "maximum_live_bytes": max_live_bytes,
                  "conservative_saved_bytes": sum(item["conservative_saved_bytes"] for item in selected)})


def _materialize(store, names):
    ensure = getattr(store, "ensure_files", None)
    if callable(ensure):
        ensure(names)
    for name in names:
        expected = store.state["files"][name]
        path = storage._owned_path(store.output, name)
        if not path.is_file() or path.stat().st_size != expected["size"] or \
                storage.sha256(path) != expected["sha256"]:
            raise StorageCompactionError("Live compaction member is not verified: " + name)


def _pack(store, archive, names):
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "w", allowZip64=True) as target:
        for name in sorted(names):
            expected = store.state["files"][name]
            path = storage._owned_path(store.output, name)
            info = zipfile.ZipInfo(name); info.create_system = 3
            info.external_attr = (stat.S_IFREG | 0o600) << 16
            info.compress_type = zipfile.ZIP_STORED if path.suffix in (
                ".pt", ".safetensors", ".bin", ".png", ".jpg") else zipfile.ZIP_DEFLATED
            digest, size = hashlib.sha256(), 0
            with path.open("rb") as source, target.open(info, "w", force_zip64=True) as output:
                for block in iter(lambda: source.read(1024**2), b""):
                    size += len(block); digest.update(block); output.write(block)
            if size != expected["size"] or digest.hexdigest() != expected["sha256"]:
                raise StorageCompactionError("Live member changed while compacting: " + name)
    # Exercise the ordinary reader before publishing a replacement.
    with tempfile.TemporaryDirectory(prefix="verify_", dir=archive.parent) as directory:
        storage.checked_extract(archive, directory,
                                {name: store.state["files"][name] for name in names})


def compact_selected_chunks(store, inventory, plan, *, maximum_upload_bytes=32*1024**2):
    """Publish one verified relocation; no pointers or LFS objects are deleted."""
    _check_seal(plan)
    if plan.get("kind") != "compaction_plan" or plan.get("inventory_sha256") != inventory.get("plan_sha256"):
        raise StorageCompactionError("Compaction plan does not match its retention inventory.")
    _positive_integer(maximum_upload_bytes, "compaction upload bound")
    prior = _fresh_inventory(store, inventory)
    selected = plan.get("selected")
    if not isinstance(selected, list) or not selected:
        raise StorageCompactionError("Compaction plan has no selected archives.")
    fixed = set(inventory["fixed_paths"]); fixed_oids = _fixed_oids(inventory)
    recipes = _recipe_chunks(store.state)
    ids, names = set(), set()
    for selected_item in selected:
        chunk = selected_item["chunk"]
        descriptor = store.state["chunks"].get(chunk)
        if chunk in ids or descriptor is None or chunk in recipes or descriptor["path"] in fixed \
                or descriptor["sha256"] in fixed_oids:
            raise StorageCompactionError("Selected compaction archive is duplicated or retained.")
        actual = sorted(name for name, item in store.state["files"].items()
                        if item.get("chunk") == chunk and "block_recipe" not in item)
        if actual != selected_item["members"] or descriptor["path"] != selected_item["path"] or \
                descriptor["sha256"] != selected_item["sha256"] or descriptor["size"] != selected_item["size"]:
            raise StorageCompactionError("Selected compaction members differ from current state.")
        ids.add(chunk); names.update(actual)
    if len(names) > storage.MAX_ARCHIVE_MEMBERS or \
            sum(store.state["files"][name]["size"] for name in names) > plan["maximum_live_bytes"]:
        raise StorageCompactionError("Compaction exceeds its explicit member/byte bound.")
    _materialize(store, sorted(names))
    before = copy.deepcopy(store.state)
    operation = "compact_" + uuid.uuid4().hex
    next_state = copy.deepcopy(before)
    next_state["sequence"] += 1
    next_state["updated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    next_state["last_save_label"] = "verified storage compaction"
    chunk_id = f"{next_state['sequence']:07d}_" + operation
    archive_name = "campaign/chunks/" + chunk_id + ".zip"
    audit_name = "campaign/maintenance/" + operation + ".json"
    with tempfile.TemporaryDirectory(prefix="storage_compact_", dir=store.output/"hub") as temporary:
        staging = Path(temporary); archive = staging/archive_name
        _pack(store, archive, names)
        descriptor = {"path": archive_name, "size": archive.stat().st_size,
                      "sha256": storage.sha256(archive)}
        if descriptor["size"] >= plan["old_archive_bytes"]:
            raise StorageCompactionError("Compaction does not reduce archive storage.")
        next_state["chunks"][chunk_id] = descriptor
        for name in names:
            next_state["files"][name]["chunk"] = chunk_id
        needed = set(required_remote_objects(next_state))
        next_state["chunks"] = {key: value for key, value in next_state["chunks"].items()
                                if value["path"] in needed}
        next_state["last_storage_compaction"] = {
            "schema": SCHEMA, "operation_id": operation, "audit_path": audit_name,
            "previous_commit": inventory["base_commit"], "previous_state_sha256": inventory["state_sha256"],
            "relocated_files": len(names), "replaced_archives": len(ids),
            "logical_file_bytes_unchanged": True}
        store._validate_state(next_state)
        if {name: (item["size"], item["sha256"]) for name, item in next_state["files"].items()} != \
                {name: (item["size"], item["sha256"]) for name, item in before["files"].items()}:
            raise StorageCompactionError("Compaction changed logical file checksums.")
        audit = {"schema": SCHEMA, "kind": "verified_logical_relocation",
                 "operation_id": operation, "repo_id": inventory["repo_id"],
                 "base_commit": inventory["base_commit"], "before_state_sha256": inventory["state_sha256"],
                 "after_state_sha256": _signature(next_state),
                 "old_archives": {item["path"]: {"size": item["size"], "sha256": item["sha256"]}
                                  for item in selected},
                 "new_archive": descriptor, "logical_files": {
                     name: {"size": before["files"][name]["size"], "sha256": before["files"][name]["sha256"]}
                     for name in sorted(names)},
                 "protected_root_commits": [item["commit_sha"] for item in inventory["roots"]],
                 "permanent_deletion_performed": False}
        storage.atomic_json(staging/audit_name, audit)
        storage.atomic_json(staging/storage.STATE_REMOTE, next_state)
        expected = hub._inventory(staging)
        if sum(item["size"] for item in expected.values()) > maximum_upload_bytes:
            raise StorageCompactionError("Compaction upload exceeds its explicit temporary headroom bound.")
        if expected[storage.STATE_REMOTE]["size"] > storage.MAX_STATE_BYTES:
            raise StorageCompactionError("Compacted state exceeds its supported read bound.")
        # Recheck immediately before the parent-gated publication.
        prior = _fresh_inventory(store, inventory)
        revision = hub._upload_verified(store.publisher.api, store.publisher.download,
                    store.publisher.repo_id, staging, expected,
                    message="RL43D V5 compact current evidence without recomputation",
                    previous_info=prior)
    revision = _commit(revision)
    storage.atomic_json(store.local_state, next_state); store.state = next_state
    receipt = {"schema": SCHEMA, "kind": "compaction_receipt", "verified": True,
               "repo_id": inventory["repo_id"], "commit_sha": revision,
               "before_commit": inventory["base_commit"], "operation_id": operation,
               "audit_path": audit_name, "relocated_files": len(names),
               "old_archive_bytes": plan["old_archive_bytes"],
               "new_archive_bytes": descriptor["size"],
               "candidate_reclaim_bytes": plan["old_archive_bytes"] - descriptor["size"],
               "permanent_deletion_performed": False}
    storage.atomic_json(store.output/"hub"/"storage_compaction_receipt.json", receipt)
    print("[storage] COMPACTION_VERIFIED " + str(len(names)) + " files @ " + revision, flush=True)
    return receipt


def plan_cleanup(inventory, *, maximum_objects=100):
    """Select exact, observed, obsolete archive OIDs; never use LFS name hints."""
    _check_seal(inventory)
    _positive_integer(maximum_objects, "cleanup object limit")
    if maximum_objects > MAX_OPERATIONS:
        raise StorageCompactionError("One cleanup plan may contain at most 100 objects.")
    grouped = {}
    for name, item in inventory["obsolete_archives"].items():
        value = grouped.setdefault(item["file_oid"], {"file_oid": item["file_oid"],
                                  "size": item["size"], "paths": []})
        if value["size"] != item["size"]:
            raise StorageCompactionError("One large-file OID has contradictory sizes.")
        value["paths"].append(name)
    selected, selected_paths = [], 0
    for item in sorted(grouped.values(), key=lambda item: (-item["size"], item["file_oid"])):
        if len(selected) >= maximum_objects:
            break
        # One atomic pointer commit includes the durable intent; never leave a
        # partially deleted multi-commit plan after a runtime reset.
        if selected_paths + len(item["paths"]) > MAX_REMOVAL_PATHS:
            continue
        item["paths"].sort(); selected.append(item); selected_paths += len(item["paths"])
    return _seal({"schema": SCHEMA, "kind": "cleanup_plan",
                  "repo_id": inventory["repo_id"], "campaign_hash": inventory["campaign_hash"],
                  "base_commit": inventory["base_commit"], "state_sha256": inventory["state_sha256"],
                  "inventory_sha256": inventory["plan_sha256"],
                  "anchor_commits": inventory["anchor_commits"],
                  "objects": selected, "object_bytes": sum(item["size"] for item in selected),
                  "permanent_deletion_performed": False,
                  "historical_scope": "Only redundant campaign ZIP objects. Old partial snapshots referencing them become unavailable."})


def remove_obsolete_pointers(store, inventory, plan, *, authorized=False,
                             operation_factory=None, addition_factory=None):
    """Delete only approved obsolete HEAD paths, retaining their old LFS bytes."""
    if authorized is not True:
        raise StorageCompactionError("Explicit authorization is required for storage cleanup.")
    _check_seal(plan)
    if plan.get("kind") != "cleanup_plan" or plan.get("inventory_sha256") != inventory.get("plan_sha256"):
        raise StorageCompactionError("Cleanup plan does not match its retained roots.")
    prior = _fresh_inventory(store, inventory)
    paths = {name for item in plan["objects"] for name in item["paths"]}
    if not paths:
        raise StorageCompactionError("There are no verified obsolete paths to remove.")
    if len(paths) > MAX_REMOVAL_PATHS or len(plan["objects"]) > MAX_OPERATIONS:
        raise StorageCompactionError("Pointer removal exceeds its explicit plan bound.")
    if paths.intersection(required_remote_objects(store.state)):
        raise StorageCompactionError("Cleanup paths include current logical evidence.")
    for item in plan["objects"]:
        if item["file_oid"] in inventory["protected_oids"]:
            raise StorageCompactionError("Cleanup selects a retained object.")
        for name in item["paths"]:
            actual = inventory["obsolete_archives"].get(name)
            if actual is None or actual["file_oid"] != item["file_oid"] or actual["size"] != item["size"]:
                raise StorageCompactionError("Cleanup path/OID binding changed.")
    if operation_factory is None:
        from huggingface_hub import CommitOperationDelete
        operation_factory = CommitOperationDelete
    if addition_factory is None:
        from huggingface_hub import CommitOperationAdd
        addition_factory = CommitOperationAdd
    remaining = dict(inventory["head_tree"]); current_commit = inventory["base_commit"]
    removed, commits = [], []
    journal_path = store.output/"hub"/"storage_pointer_removal_receipt.json"
    audit_name = "campaign/maintenance/cleanup_" + plan["plan_sha256"] + ".json"
    batch_size = MAX_OPERATIONS - 1  # One operation records the durable intent.
    for start in range(0, len(paths), batch_size):
        batch = sorted(paths)[start:start+batch_size]
        latest = store.publisher._latest()
        revision, actual = _tree(latest, store.publisher.repo_id, current_commit)
        store.assert_current_remote_state(latest)
        expected_refs = dict(inventory["refs"]); expected_refs["refs/heads/main"] = current_commit
        if actual != remaining or _refs(store.publisher.api, store.publisher.repo_id) != expected_refs:
            raise StorageCompactionError("Repository changed during pointer removal.")
        expected = {name: item for name, item in remaining.items()
                    if name not in batch and name != audit_name}
        intent = _seal({"schema": SCHEMA, "kind": "pointer_removal_intent",
                        "repo_id": inventory["repo_id"], "campaign_hash": inventory["campaign_hash"],
                        "before_commit": inventory["base_commit"], "parent_commit": current_commit,
                        "state_sha256": inventory["state_sha256"], "refs": expected_refs,
                        "anchor_commits": inventory["anchor_commits"], "objects": plan["objects"],
                        "removed_paths": sorted(removed + batch),
                        "all_planned_paths_removed": len(removed + batch) == len(paths),
                        "completed_deletion_commits": list(commits),
                        "permanent_deletion_performed": False})
        payload = _canonical(intent)
        if len(payload) > MAX_INTENT_BYTES:
            raise StorageCompactionError("Deletion intent exceeds its bounded metadata size.")
        error = None
        try:
            store.publisher.api.create_commit(repo_id=store.publisher.repo_id, repo_type="model",
                operations=[operation_factory(path_in_repo=name) for name in batch] +
                    [addition_factory(path_in_repo=audit_name, path_or_fileobj=payload)],
                commit_message="Remove verified redundant RL43D partial archive pointers",
                parent_commit=current_commit)
        except Exception as exc:
            error = exc
        latest = store.publisher._latest(); revision, actual = _tree(latest, store.publisher.repo_id)
        if {name: item for name, item in actual.items() if name != audit_name} != expected:
            raise StorageCompactionError("Pointer removal was not verified; no LFS purge is allowed.") from error
        observed_intent = _read_intent(store, latest, audit_name)
        if observed_intent != intent:
            raise StorageCompactionError("Pointer removal lacks its exact durable intent.") from error
        store.assert_current_remote_state(latest)
        current_commit = revision; remaining = actual; removed.extend(batch); commits.append(revision)
        receipt = _seal({"schema": SCHEMA, "kind": "pointer_removal_receipt", "verified": True,
                        "repo_id": inventory["repo_id"], "campaign_hash": inventory["campaign_hash"],
                        "before_commit": inventory["base_commit"], "commit_sha": current_commit,
                        "state_sha256": inventory["state_sha256"], "refs": {
                            **inventory["refs"], "refs/heads/main": current_commit},
                        "anchor_commits": inventory["anchor_commits"], "objects": plan["objects"],
                        "removed_paths": sorted(removed), "deletion_commits": list(commits),
                        "remote_intent_path": audit_name,
                        "remote_intent_sha256": hashlib.sha256(payload).hexdigest(),
                        "all_planned_paths_removed": len(removed) == len(paths),
                        "permanent_deletion_performed": False})
        storage.atomic_json(journal_path, receipt)
    return receipt


def _read_intent(store, info, name):
    if not isinstance(name, str) or re.fullmatch(r"campaign/maintenance/cleanup_[0-9a-f]{64}\.json", name) is None:
        raise StorageCompactionError("Invalid durable deletion intent path.")
    revision, tree = _tree(info, store.publisher.repo_id)
    if name not in tree or tree[name]["size"] > MAX_INTENT_BYTES:
        raise StorageCompactionError("Durable deletion intent is missing or oversized.")
    remote = next(item for item in hub._field(info, "siblings") if hub._field(item, "rfilename") == name)
    intent, _ = hub._read_remote_json(store.publisher.download, store.publisher.repo_id,
                    name, revision, remote, limit=MAX_INTENT_BYTES)
    _check_seal(intent)
    if intent.get("kind") != "pointer_removal_intent":
        raise StorageCompactionError("Invalid durable deletion intent kind.")
    return intent


def recover_pointer_removal_receipt(store, intent_path):
    """Read a committed deletion intent after a runtime reset; no remote writes.

    Partial pointer batches cannot authorize a purge. A complete intent can be
    rebound to an unchanged campaign HEAD only after its current retention
    closure and original immutable path/OID source are rechecked by the purge.
    """
    info = store.publisher._latest()
    intent = _read_intent(store, info, intent_path)
    if intent.get("repo_id") != _repo(store) or intent.get("campaign_hash") != store.semantic_hash:
        raise StorageCompactionError("Durable deletion intent belongs to another campaign.")
    if intent.get("all_planned_paths_removed") is not True:
        raise StorageCompactionError("Durable deletion intent describes an incomplete pointer batch.")
    current = inventory_retention_roots(store, anchor_commits=intent["anchor_commits"])
    expected_refs = {**intent["refs"], "refs/heads/main": current["base_commit"]}
    if intent["state_sha256"] != current["state_sha256"] or expected_refs != current["refs"]:
        raise StorageCompactionError("Campaign or retained refs changed since the deletion intent.")
    paths = {name for item in intent["objects"] for name in item["paths"]}
    if paths != set(intent["removed_paths"]) or paths.intersection(current["head_tree"]):
        raise StorageCompactionError("Durable intent does not match the observed removed paths.")
    receipt = _seal({"schema": SCHEMA, "kind": "pointer_removal_receipt", "verified": True,
                    "repo_id": current["repo_id"], "campaign_hash": current["campaign_hash"],
                    "before_commit": _commit(intent["before_commit"]), "commit_sha": current["base_commit"],
                    "state_sha256": current["state_sha256"], "refs": current["refs"],
                    "anchor_commits": current["anchor_commits"], "objects": intent["objects"],
                    "removed_paths": sorted(paths), "all_planned_paths_removed": True,
                    "remote_intent_path": intent_path, "recovered_from_remote_intent": True,
                    "permanent_deletion_performed": False})
    storage.atomic_json(store.output/"hub"/"storage_pointer_removal_receipt.json", receipt)
    return receipt


def pending_cleanup_intents(store):
    """List durable cleanup intents with objects still present; read-only.

    Finished intents stay as provenance, but never trigger another deletion.
    A pending intent whose campaign has advanced is reported for review rather
    than silently rebased by this routine.
    """
    repo_id = _repo(store); info = store.publisher._latest()
    revision, tree = _tree(info, repo_id)
    store.assert_current_remote_state(info)
    names = sorted(name for name in tree if re.fullmatch(
        r"campaign/maintenance/cleanup_[0-9a-f]{64}\.json", name))
    if len(names) > MAX_CLEANUP_INTENTS:
        raise StorageCompactionError("Durable cleanup intent inventory exceeds its read bound.")
    present = _lfs_inventory(store.publisher.api, repo_id)
    pending = []
    completed = getattr(store, "_storage_completed_cleanup_intents", {})
    if not isinstance(completed, dict): completed = {}
    for name in names:
        identity = (tree[name]["blob_id"], tree[name]["file_oid"], tree[name]["size"])
        if completed.get(name) == identity:
            continue
        intent = _read_intent(store, info, name)
        if intent.get("repo_id") != repo_id or intent.get("campaign_hash") != store.semantic_hash:
            raise StorageCompactionError("A durable cleanup intent has a different campaign binding.")
        objects = intent.get("objects")
        if not isinstance(objects, list) or len(objects) > MAX_OPERATIONS:
            raise StorageCompactionError("A durable cleanup intent has an invalid object bound.")
        outstanding = [item for item in objects if item["file_oid"] in present]
        if outstanding:
            pending.append({"intent_path": name, "observed_commit": revision,
                            "remaining_objects": len(outstanding),
                            "remaining_bytes": sum(item["size"] for item in outstanding),
                            "campaign_state_unchanged": intent["state_sha256"] == _signature(store.state),
                            "all_planned_paths_removed": intent.get("all_planned_paths_removed") is True})
        else:
            completed[name] = identity
    store._storage_completed_cleanup_intents = completed
    return pending


def _lfs_inventory(api, repo_id):
    result = {}
    for item in api.list_lfs_files(repo_id=repo_id, repo_type="model"):
        oid, size = hub._field(item, "file_oid"), hub._field(item, "size")
        if not isinstance(oid, str) or SHA_RE.fullmatch(oid) is None:
            raise StorageCompactionError("LFS listing lacks an exact SHA-256 object ID.")
        _positive_integer(size, "LFS object size", zero=True)
        if oid in result and hub._field(result[oid], "size") != size:
            raise StorageCompactionError("Conflicting LFS object sizes.")
        result[oid] = item
        if len(result) > MAX_LFS_OBJECTS:
            raise StorageCompactionError("LFS inventory exceeds its explicit bound.")
    return result


def purge_obsolete_lfs(store, removal_receipt, *, authorized=False, exclusive_writer_confirmed=False):
    """Permanently remove ONLY the exact obsolete OIDs after all safety checks.

    This never rewrites history or deletes repositories/weights. The public
    large-file API applies to objects, including Xet-backed large files exposed
    through that API; if an object is not explicitly listed it is not guessed.
    """
    if authorized is not True or exclusive_writer_confirmed is not True:
        raise StorageCompactionError("Authorized cleanup and an exclusive writer are required.")
    _check_seal(removal_receipt)
    if removal_receipt.get("kind") != "pointer_removal_receipt" or \
            removal_receipt.get("verified") is not True or removal_receipt.get("all_planned_paths_removed") is not True:
        raise StorageCompactionError("A fully verified pointer-removal receipt is required.")
    if removal_receipt.get("repo_id") != _repo(store) or \
            removal_receipt.get("campaign_hash") != store.semantic_hash:
        raise StorageCompactionError("Purge receipt is bound to a different campaign.")
    current = inventory_retention_roots(store, anchor_commits=removal_receipt["anchor_commits"])
    if current["base_commit"] != removal_receipt["commit_sha"] or \
            current["state_sha256"] != removal_receipt["state_sha256"] or current["refs"] != removal_receipt["refs"]:
        raise StorageCompactionError("Repository changed after pointer removal; plan cleanup again.")
    remaining = _lfs_inventory(store.publisher.api, store.publisher.repo_id)
    retained_oids = set(current["protected_oids"])
    retained_oids.update(item["file_oid"] for item in current["head_tree"].values() if item["file_oid"])
    if not retained_oids.issubset(remaining):
        raise StorageCompactionError("A retained large-file object is absent before cleanup.")
    objects = removal_receipt["objects"]
    if not isinstance(objects, list) or not objects or len(objects) > MAX_OPERATIONS:
        raise StorageCompactionError("Purge exceeds its explicit batch bound.")
    # A local journal is not an authority to invent historical path/OID pairs.
    # Observe each original pointer again at its immutable, authenticated source.
    original_info = store.publisher.api.repo_info(
        repo_id=store.publisher.repo_id, repo_type="model",
        revision=_commit(removal_receipt["before_commit"]), files_metadata=True)
    _, original_tree = _tree(original_info, store.publisher.repo_id,
                             removal_receipt["before_commit"])
    planned, already_absent, seen_oids = [], [], set()
    for item in objects:
        oid = item["file_oid"]
        if not isinstance(oid, str) or SHA_RE.fullmatch(oid) is None or oid in seen_oids:
            raise StorageCompactionError("Purge contains invalid or duplicate object IDs.")
        seen_oids.add(oid)
        _positive_integer(item["size"], "purge object size", zero=True)
        if not isinstance(item.get("paths"), list) or not item["paths"]:
            raise StorageCompactionError("Purge requires exact observed archive paths.")
        if oid in retained_oids or any(path in current["head_tree"] for path in item["paths"]):
            raise StorageCompactionError("Purge object remains reachable from retained evidence.")
        if any(ARCHIVE_RE.fullmatch(path) is None or path not in removal_receipt["removed_paths"]
               for path in item["paths"]):
            raise StorageCompactionError("Purge path is not an observed removed campaign archive.")
        if any(path not in original_tree or original_tree[path]["file_oid"] != oid or
               original_tree[path]["size"] != item["size"] for path in item["paths"]):
            raise StorageCompactionError("Purge path/OID binding differs from the immutable source.")
        actual = remaining.get(oid)
        if actual is None:
            already_absent.append(item); continue
        if hub._field(actual, "size") != item["size"]:
            raise StorageCompactionError("Purge OID size differs from the approved object.")
        planned.append(actual)
    # Recheck immediately before the only irreversible API call.
    _fresh_inventory(store, current)
    error = None
    if planned:
        try:
            store.publisher.api.permanently_delete_lfs_files(
                repo_id=store.publisher.repo_id, lfs_files=planned,
                rewrite_history=False, repo_type="model")
        except Exception as exc:
            error = exc
    after = _lfs_inventory(store.publisher.api, store.publisher.repo_id)
    latest = store.publisher._latest()
    _, tree = _tree(latest, store.publisher.repo_id, current["base_commit"])
    store.assert_current_remote_state(latest)
    if tree != current["head_tree"] or _refs(store.publisher.api, store.publisher.repo_id) != current["refs"]:
        raise StorageCompactionError("Repository history or refs changed during object deletion.") from error
    if not retained_oids.issubset(after):
        raise StorageCompactionError("A retained object disappeared during cleanup.") from error
    removed = [item for item in objects if item["file_oid"] not in after]
    outstanding = [item for item in objects if item["file_oid"] in after]
    receipt = {"schema": SCHEMA, "kind": "lfs_cleanup_receipt", "verified": not outstanding,
               "repo_id": current["repo_id"], "commit_sha": current["base_commit"],
               "state_sha256": current["state_sha256"], "history_rewritten": False,
               "removed_objects": removed, "remaining_objects": outstanding,
               "removed_object_bytes": sum(item["size"] for item in removed),
               "already_absent_objects": len(already_absent),
               "protected_objects_present": len(retained_oids),
               "quota_change_measured": False,
               "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    storage.atomic_json(store.output/"hub"/"storage_lfs_cleanup_receipt.json", receipt)
    if outstanding:
        raise StorageCompactionError("LFS cleanup is incomplete; verified partial receipt was saved.") from error
    print("[storage] LFS_CLEANUP_VERIFIED " + str(len(removed)) + " redundant objects; " +
          str(receipt["removed_object_bytes"]) + " logical bytes", flush=True)
    return receipt


def _maintenance_settings(store):
    value = store.config.get("storage_maintenance")
    if value is None:
        return None
    if not isinstance(value, dict):
        raise StorageMaintenanceError("Invalid storage maintenance configuration.")
    if value.get("enabled") is not True:
        return None
    if value.get("schema") != SCHEMA or value.get("authorized") is not True or \
            value.get("exclusive_writer_confirmed") is not True:
        raise StorageMaintenanceError("Enabled storage maintenance requires its schema, authorization, and exclusive writer.")
    result = {}
    for name, default, maximum in (("every_save_sequences", 32, 10000),
                                    ("maximum_objects", 99, MAX_REMOVAL_PATHS),
                                    ("maximum_batches", 4, 16),
                                    ("maximum_unmaintained_archive_bytes", 256*1024**2, 8*1024**3)):
        result[name] = _positive_integer(value.get(name, default), name)
        if result[name] > maximum:
            raise StorageMaintenanceError("Storage maintenance setting exceeds its supported bound: " + name)
    return result


def resume_guard_pending(store):
    """Known-campaign continuity must be admitted before automatic mutation."""
    config = getattr(store, "config", {})
    settings = config.get("storage_maintenance") or {}
    repo_id = getattr(getattr(store, "publisher", None), "repo_id", config.get("hf_cache_repo_id"))
    required = repo_id in KNOWN_ANCHORS or (isinstance(settings, dict) and
                                           settings.get("defer_until_resume_guard") is True)
    return required and getattr(store, "_storage_resume_guard_admitted", False) is not True


def admit_verified_resume(store, inventory):
    """Read-only admission of the guard's exact restored state before cleanup."""
    store._storage_resume_guard_admitted = False
    required_checks = (
        "latest_remote_state_matches_restored_state",
        "anchored_reference_decisions_unchanged", "anchored_accepted_examples_preserved_in_order",
        "anchored_source_preview_reference_and_render_descriptors_retained", "logical_index_read_bound_enforced",
        "no_remote_writes", "no_rollback_performed", "per_artifact_checks_still_required_before_reuse")
    if not isinstance(inventory, dict) or inventory.get("schema") != "rl43d-v5.1.1-anchored-resume-inventory.v1" or \
            inventory.get("verified") is not True or inventory.get("status") != "verified_existing_campaign" or \
            inventory.get("repo_id") != _repo(store) or inventory.get("campaign_hash") != store.semantic_hash:
        raise StorageMaintenanceError("A verified continuity inventory for this campaign is required before maintenance.")
    checks, restored = inventory.get("checks"), inventory.get("restored_state")
    if not isinstance(checks, dict) or any(checks.get(name) is not True for name in required_checks) or \
            not isinstance(restored, dict) or restored.get("state_sequence") != store.state["sequence"] or \
            restored.get("tracked_files") != len(store.state["files"]):
        raise StorageMaintenanceError("The continuity inventory is incomplete or bound to another state.")
    transport = inventory.get("artifact_transport")
    full_archive_proof = checks.get("immutable_anchor_metadata_and_archives_verified") is True and transport is None
    from v5_selective_access import SCHEMA as selective_access_schema
    selected_member_proof = (
        checks.get("immutable_anchor_metadata_and_archives_verified") is False and
        checks.get("immutable_anchor_metadata_and_selected_members_verified") is True and
        isinstance(transport, dict) and transport.get("schema") == selective_access_schema and
        transport.get("verification_scope") == "immutable_state_and_selected_member_size_sha256" and
        transport.get("whole_archive_payload_sha256_claimed") is False and
        transport.get("historical_checkpoint_weights_eagerly_downloaded") is False)
    if not full_archive_proof and not selected_member_proof:
        raise StorageMaintenanceError("The continuity inventory lacks a recognized full-archive or selected-member proof.")
    anchors = KNOWN_ANCHORS.get(store.publisher.repo_id, ())
    if anchors and inventory.get("anchor", {}).get("commit_sha") not in anchors:
        raise StorageMaintenanceError("The continuity inventory does not prove the mandatory recovery anchor.")
    info = store.publisher._latest()
    revision, tree = _tree(info, store.publisher.repo_id, _commit(restored.get("commit_sha")))
    if storage.STATE_REMOTE not in tree:
        raise StorageMaintenanceError("The verified continuity state is missing remotely.")
    remote = next(item for item in hub._field(info, "siblings")
                  if hub._field(item, "rfilename") == storage.STATE_REMOTE)
    state, evidence = hub._read_remote_json(store.publisher.download, store.publisher.repo_id,
                    storage.STATE_REMOTE, revision, remote, limit=storage.MAX_STATE_BYTES)
    store._validate_state(state)
    if state != store.state or restored.get("state_sha256") != evidence.get("content_sha256"):
        raise StorageMaintenanceError("The remote continuity state changed before maintenance admission.")
    store._storage_resume_guard_admitted = True
    store._storage_resume_guard_commit = revision
    store._storage_resume_guard_state_sha256 = _signature(state)
    store._storage_maintenance_ready = False
    return {"verified": True, "commit_sha": revision, "state_sequence": state["sequence"],
            "remote_mutation": False}


def _admit_before_save(store):
    # Unchanged final-report helpers construct nested stores without using the
    # outer workflow admission. Re-run the same read-only proof before allowing
    # their first save; a rejected proof has made no remote maintenance writes.
    from v5_resume_guard import verified_resume_inventory
    inventory = verified_resume_inventory(store.config, store.output, store)
    admit_verified_resume(store, inventory)
    from v5_checkpoint_retention import finish_resume_maintenance
    finish_resume_maintenance(store)


def run_obsolete_archive_maintenance(store):
    """Recover pending intents, then remove bounded obsolete archive objects.

    This never compacts live archives. Configuration must explicitly authorize
    cleanup and confirm one writer. Scientific state/file identities stay fixed.
    """
    settings = _maintenance_settings(store)
    if settings is None:
        return {"enabled": False, "verified": True, "remote_mutation": False}
    if resume_guard_pending(store):
        raise StorageMaintenanceError("Known-campaign continuity must be verified before storage maintenance.")
    if store.state["sequence"] == 0 and not store.state["files"] and not store.state["chunks"]:
        return {"enabled": True, "verified": True, "empty_campaign": True, "remote_mutation": False}
    starting_state = _signature(store.state)
    receipts, remaining_budget = [], settings["maximum_batches"]
    pending = pending_cleanup_intents(store)
    if len(pending) > remaining_budget:
        raise StorageMaintenanceError("Pending storage cleanup exceeds this bounded maintenance session.")
    for item in pending:
        receipt = recover_pointer_removal_receipt(store, item["intent_path"])
        receipts.append(purge_obsolete_lfs(store, receipt, authorized=True, exclusive_writer_confirmed=True))
        remaining_budget -= 1
    while True:
        inventory = inventory_retention_roots(store)
        plan = plan_cleanup(inventory, maximum_objects=settings["maximum_objects"])
        if not plan["objects"]:
            if inventory["obsolete_archives"]:
                raise StorageMaintenanceError("An obsolete object's aliases exceed the atomic cleanup bound.")
            break
        if remaining_budget <= 0:
            raise StorageMaintenanceError("Obsolete archives remain after the bounded maintenance budget; verified work is retained.")
        receipt = remove_obsolete_pointers(store, inventory, plan, authorized=True)
        receipts.append(purge_obsolete_lfs(store, receipt, authorized=True, exclusive_writer_confirmed=True))
        remaining_budget -= 1
    if _signature(store.state) != starting_state:
        raise StorageMaintenanceError("Maintenance unexpectedly changed the scientific campaign state.")
    result = {"schema": SCHEMA, "kind": "automatic_archive_maintenance", "verified": True,
              "repo_id": store.publisher.repo_id, "campaign_hash": store.semantic_hash,
              "state_sequence": store.state["sequence"], "state_sha256": starting_state,
              "commit_sha": inventory["base_commit"], "batches": len(receipts),
              "removed_objects": sum(len(item["removed_objects"]) for item in receipts),
              "removed_object_bytes": sum(item["removed_object_bytes"] for item in receipts),
              "remaining_obsolete_paths": len(inventory["obsolete_archives"]),
              "quota_change_measured": False,
              "verified_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    storage.atomic_json(store.output/"hub"/"storage_maintenance_receipt.json", result)
    return result


def _run_required_maintenance(store):
    if resume_guard_pending(store):
        raise StorageMaintenanceError("Known-campaign continuity must be verified before storage maintenance.")
    if getattr(store, "_storage_maintenance_active", False):
        return
    store._storage_maintenance_active = True
    try:
        receipt = run_obsolete_archive_maintenance(store)
        if not isinstance(receipt, dict) or receipt.get("verified") is not True:
            raise StorageMaintenanceError("Storage maintenance did not return a verified receipt.")
        store._storage_maintenance_ready = True
        store._storage_maintenance_sequence = store.state["sequence"]
        store._storage_unmaintained_archive_bytes = 0
    except Exception as exc:
        store._storage_maintenance_ready = False
        error = StorageMaintenanceError(
            "STORAGE_MAINTENANCE_SAFE_STOP: verified campaign sequence " + str(store.state["sequence"]) +
            " is retained; maintenance must complete before new progress. " + hub.safe_error(exc))
        error.verified_campaign_state_retained = True
        error.state_sequence = store.state["sequence"]
        raise error from None
    finally:
        store._storage_maintenance_active = False


def _maintenance_save(store, *args, **kwargs):
    settings = _maintenance_settings(store)
    if settings is None:
        return _ORIGINALS["save"](store, *args, **kwargs)
    with _INSTALL_LOCK:
        if resume_guard_pending(store):
            if getattr(store, "_storage_maintenance_active", False) or \
                    getattr(store, "_rl43d_checkpoint_retention_active", False):
                raise StorageMaintenanceError("Nested maintenance cannot bypass the continuity guard.")
            _admit_before_save(store)
        if getattr(store, "_storage_maintenance_active", False) or \
                getattr(store, "_rl43d_checkpoint_retention_active", False):
            return _ORIGINALS["save"](store, *args, **kwargs)
        # Repair a reset/interrupted purge before new progress makes its
        # durable intent's scientific-state binding stale.
        if getattr(store, "_storage_maintenance_ready", False) is not True:
            _run_required_maintenance(store)
        previous_chunks = set(store.state["chunks"])
        receipt = _ORIGINALS["save"](store, *args, **kwargs)
        if not isinstance(receipt, dict) or receipt.get("verified") is not True:
            raise StorageMaintenanceError("Campaign save was not verified; maintenance cannot run.")
        novel_bytes = sum(item["size"] for key, item in store.state["chunks"].items()
                          if key not in previous_chunks)
        store._storage_unmaintained_archive_bytes = getattr(store, "_storage_unmaintained_archive_bytes", 0) + novel_bytes
        if store.state["sequence"] - store._storage_maintenance_sequence >= settings["every_save_sequences"] or \
                store._storage_unmaintained_archive_bytes >= settings["maximum_unmaintained_archive_bytes"]:
            _run_required_maintenance(store)
        return receipt


def _maintenance_restore(store, *args, **kwargs):
    store._storage_resume_guard_admitted = False
    settings = _maintenance_settings(store)
    if settings is None or getattr(store, "_storage_maintenance_active", False) or \
            getattr(store, "_rl43d_checkpoint_retention_active", False):
        return _ORIGINALS["restore"](store, *args, **kwargs)
    with _INSTALL_LOCK:
        store._storage_maintenance_ready = False
        result = _ORIGINALS["restore"](store, *args, **kwargs)
        if not resume_guard_pending(store):
            _run_required_maintenance(store)
        return result


class _Installation:
    def __init__(self, owns):
        self.owns, self.closed = owns, False

    def close(self):
        global _INSTALLED
        with _INSTALL_LOCK:
            if not self.owns or self.closed:
                return
            if not _INSTALLED:
                self.closed = True
                return
            if storage.CampaignStore.save is not _maintenance_save or \
                    storage.CampaignStore.restore is not _maintenance_restore:
                raise StorageMaintenanceError("Close later storage wrappers before archive maintenance.")
            storage.CampaignStore.save = _ORIGINALS["save"]
            storage.CampaignStore.restore = _ORIGINALS["restore"]
            _ORIGINALS.clear(); _INSTALLED = False
            self.closed = True


def install():
    """Install after selective/CAS readers, before checkpoint-retention hooks."""
    global _INSTALLED
    with _INSTALL_LOCK:
        if _INSTALLED:
            return _Installation(False)
        _ORIGINALS.update(save=storage.CampaignStore.save, restore=storage.CampaignStore.restore)
        storage.CampaignStore.save = _maintenance_save
        storage.CampaignStore.restore = _maintenance_restore
        _INSTALLED = True
    return _Installation(True)
