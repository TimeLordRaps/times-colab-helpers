"""Exact-byte incremental persistence for the V5 campaign artifact store.

Large logical files use content-addressed blocks. Each committed file retains
its original size and SHA-256; only novel blocks are uploaded on later saves.
Legacy ZIP members remain readable. No remote deletion is performed here.
Install after v5_selective_restore.install(), before constructing a store.
"""
from __future__ import annotations
import copy
import hashlib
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
import v5_selective_restore as selective

SCHEMA = "rl43d-v5.1.1-incremental-storage.v1"
RECIPE_SCHEMA = "rl43d-v5.1.1-block-recipe.v1"
STATE_SCHEMA = "rl43d-campaign-state-v5.1-blocks"
BLOCK_PREFIX = "__storage_blocks__/"
BLOCK_CACHE = "hub/incremental_block_cache"
DEFAULT_BLOCK_BYTES = 1024 ** 2
DEFAULT_THRESHOLD_BYTES = 1024 ** 2
MIN_BLOCK_BYTES = 64 * 1024
MAX_BLOCK_BYTES = 4 * 1024 ** 2
MAX_BLOCK_ARCHIVE_BYTES = 16 * 1024 ** 2
_LOCK = threading.RLock()
_INSTALLED = False
_ORIGINALS = {}
_TEXT_SUFFIXES = frozenset({".json", ".jsonl", ".txt", ".html", ".csv", ".log", ".js", ".py", ".md", ".yaml", ".yml"})

class IncrementalStorageError(RuntimeError):
    """Incremental evidence cannot be represented or verified safely."""

def entry_is_recipe(entry):
    return isinstance(entry, dict) and "block_recipe" in entry

def _configuration(store):
    config = store.config.get("incremental_storage")
    if config is None: return None
    if not isinstance(config, dict) or config.get("schema") != SCHEMA:
        raise IncrementalStorageError("Unknown incremental storage configuration.")
    block = config.get("block_bytes", DEFAULT_BLOCK_BYTES)
    threshold = config.get("threshold_bytes", DEFAULT_THRESHOLD_BYTES)
    if type(block) is not int or not MIN_BLOCK_BYTES <= block <= MAX_BLOCK_BYTES or block & (block - 1):
        raise IncrementalStorageError("Incremental block size must be a power of two between 64 KiB and 4 MiB.")
    if type(threshold) is not int or not block <= threshold <= storage.MAX_UNCOMPRESSED_BYTES:
        raise IncrementalStorageError("Incremental threshold must be at least one block and within the artifact size bound.")
    if not selective.enabled(store):
        raise IncrementalStorageError("Incremental storage requires the verified selective recovery protocol.")
    return {"schema": SCHEMA, "block_bytes": block, "threshold_bytes": threshold}

def _chunk_descriptor(chunks, chunk):
    if not isinstance(chunk, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", chunk) is None or chunk not in chunks:
        raise IncrementalStorageError("Incremental artifact references an invalid archive.")
    descriptor = chunks[chunk]
    storage._size_digest(descriptor, allow_empty=False, maximum=storage.MAX_ARCHIVE_BYTES)
    if descriptor.get("path") != "campaign/chunks/" + chunk + ".zip":
        raise IncrementalStorageError("Incremental artifact archive has an invalid path.")
    return descriptor

def _recipe_parts(entry, chunks):
    recipe = entry.get("block_recipe")
    if not isinstance(recipe, dict) or set(recipe) != {"schema", "block_bytes", "blocks"} or recipe.get("schema") != RECIPE_SCHEMA:
        raise IncrementalStorageError("Unknown or malformed block recipe.")
    width = recipe.get("block_bytes")
    if type(width) is not int or not MIN_BLOCK_BYTES <= width <= MAX_BLOCK_BYTES or width & (width - 1):
        raise IncrementalStorageError("Invalid block width in persisted recipe.")
    parts = recipe.get("blocks")
    maximum = (storage.MAX_UNCOMPRESSED_BYTES + width - 1) // width
    if not isinstance(parts, list) or not parts or len(parts) > maximum:
        raise IncrementalStorageError("Invalid or unbounded block recipe.")
    total = 0
    for number, part in enumerate(parts):
        if not isinstance(part, dict) or set(part) != {"chunk", "member", "size", "sha256"}:
            raise IncrementalStorageError("Malformed block recipe member.")
        storage._size_digest(part, allow_empty=False, maximum=width)
        if number < len(parts) - 1 and part["size"] != width:
            raise IncrementalStorageError("Only the final recipe block may be partial.")
        if part.get("member") != BLOCK_PREFIX + part["sha256"] + ".bin":
            raise IncrementalStorageError("Block member name is not its exact content address.")
        _chunk_descriptor(chunks, part.get("chunk")); total += part["size"]
    if total != entry.get("size") or entry.get("chunk") != parts[0]["chunk"]:
        raise IncrementalStorageError("Block recipe does not bind the logical file size and first archive.")
    return parts

def referenced_chunks(state):
    """Return every current archive dependency, including all recipe blocks."""
    if not isinstance(state, dict) or not isinstance(state.get("files"), dict) or not isinstance(state.get("chunks"), dict):
        raise IncrementalStorageError("Invalid campaign artifact inventory.")
    if state.get("schema") not in (storage.SCHEMA, STATE_SCHEMA):
        raise IncrementalStorageError("Unknown campaign storage-state format.")
    required, seen_sizes = set(), {}
    for name, entry in state["files"].items():
        if not storage.safe_member(name) or not isinstance(entry, dict):
            raise IncrementalStorageError("Invalid logical artifact path or descriptor.")
        storage._size_digest(entry); _chunk_descriptor(state["chunks"], entry.get("chunk"))
        required.add(entry["chunk"])
        if entry_is_recipe(entry):
            if state.get("schema") != STATE_SCHEMA:
                raise IncrementalStorageError("Block recipes require the explicit incremental state format.")
            for part in _recipe_parts(entry, state["chunks"]):
                previous = seen_sizes.setdefault(part["sha256"], part["size"])
                if previous != part["size"]:
                    raise IncrementalStorageError("A block content address has inconsistent lengths.")
                required.add(part["chunk"])
    return required

def required_remote_objects(state):
    """Inventory retained ZIP objects for a separate, verified cleanup plan."""
    return {state["chunks"][chunk]["path"]: {
        "size": state["chunks"][chunk]["size"], "sha256": state["chunks"][chunk]["sha256"]}
        for chunk in sorted(referenced_chunks(state))}

def _validate_state(store, state):
    if not isinstance(state, dict): return _ORIGINALS["_validate_state"](store, state)
    schema = state.get("schema")
    if schema not in (storage.SCHEMA, STATE_SCHEMA):
        raise IncrementalStorageError("Unknown campaign storage-state format.")
    shadow = {**state, "schema": storage.SCHEMA} if schema == STATE_SCHEMA else state
    _ORIGINALS["_validate_state"](store, shadow)
    if any(entry_is_recipe(entry) for entry in state["files"].values()) and schema != STATE_SCHEMA:
        raise IncrementalStorageError("Block recipes require the explicit incremental state format.")
    referenced_chunks(state)
    return state

def _validate_state_once(store, state):
    # Accept both versions without rescanning a verified immutable inventory.
    if (not isinstance(state, dict) or state.get("schema") not in (storage.SCHEMA, STATE_SCHEMA)
            or state.get("campaign_hash") != store.semantic_hash):
        store._validate_state(state)
    signature = (state.get("sequence"), id(state.get("files")), id(state.get("chunks")),
                 len(state.get("files", {})), len(state.get("chunks", {}))) if isinstance(state, dict) else None
    if (getattr(store, "_selective_validated_state", None) is not state
            or getattr(store, "_selective_validated_signature", None) != signature):
        store._validate_state(state)
        store._selective_validated_state = state; store._selective_validated_signature = signature

def _known_blocks(state):
    known = {}
    for entry in state["files"].values():
        if entry_is_recipe(entry):
            for part in _recipe_parts(entry, state["chunks"]):
                known.setdefault((part["sha256"], part["size"]), part)
    return known

def _store_lock(store):
    with _LOCK:
        if not hasattr(store, "_incremental_write_lock"): store._incremental_write_lock = threading.RLock()
        return store._incremental_write_lock

def _selected_files(store, paths, force, config):
    selected = {}
    if isinstance(paths, (str, Path)): paths = (paths,)
    for supplied in paths:
        candidate = Path(supplied)
        if not candidate.is_absolute(): candidate = store.output / candidate
        try: relative_candidate = candidate.relative_to(store.output).as_posix()
        except ValueError as exc:
            raise IncrementalStorageError("Persisted artifacts must remain inside the campaign directory.") from exc
        if candidate != store.output: storage._owned_path(store.output, relative_candidate, allow_directory=True)
        candidates = candidate.rglob("*") if candidate.is_dir() else [candidate]
        for file in candidates:
            if file.is_symlink(): raise IncrementalStorageError("Refusing a symlink in persisted artifacts.")
            if not file.is_file(): continue
            name = file.relative_to(store.output).as_posix(); storage._owned_path(store.output, name)
            if name.startswith(BLOCK_PREFIX):
                raise IncrementalStorageError("A logical artifact uses the reserved block namespace.")
            if name == BLOCK_CACHE or name.startswith(BLOCK_CACHE + "/"): continue
            digest, size = storage.sha256(file), file.stat().st_size
            old = store.state["files"].get(name, {})
            same = old.get("sha256") == digest and old.get("size") == size
            convert = name in force and not entry_is_recipe(old) and size >= config["threshold_bytes"]
            if same and not convert: continue
            if name in force and not same:
                raise IncrementalStorageError("Repacking cannot change the bytes of a verified logical artifact.")
            selected[name] = {"path": file, "size": size, "sha256": digest,
                              "chunked": size > 0 and (size >= config["threshold_bytes"] or entry_is_recipe(old))}
    if len(selected) > storage.MAX_ARCHIVE_MEMBERS or sum(item["size"] for item in selected.values()) > storage.MAX_UNCOMPRESSED_BYTES:
        raise IncrementalStorageError("Changed logical artifacts exceed the supported publication bounds.")
    return selected

def _build_parts(item, block_bytes, known, novel, block_dir, chunk_id, metrics):
    parts, digest, count = [], hashlib.sha256(), 0
    with item["path"].open("rb") as source:
        while True:
            data = source.read(block_bytes)
            if not data: break
            count += len(data)
            if count > item["size"]: raise IncrementalStorageError("A logical artifact grew during persistence.")
            digest.update(data); block_hash = hashlib.sha256(data).hexdigest(); key = (block_hash, len(data))
            if key in known:
                part = copy.deepcopy(known[key]); metrics["reused_committed_block_bytes"] += len(data)
                metrics["reused_committed_blocks"] += 1
            elif key in novel:
                part = copy.deepcopy(novel[key]["part"]); metrics["deduplicated_new_block_bytes"] += len(data)
            else:
                target = block_dir / (block_hash + ".bin"); target.write_bytes(data)
                part = {"chunk": chunk_id, "member": BLOCK_PREFIX + block_hash + ".bin", "size": len(data), "sha256": block_hash}
                novel[key] = {"part": part, "path": target,
                    "compression": zipfile.ZIP_DEFLATED if item["path"].suffix.lower() in _TEXT_SUFFIXES else zipfile.ZIP_STORED}
                metrics["novel_block_bytes"] += len(data)
            parts.append(part)
    if count != item["size"] or digest.hexdigest() != item["sha256"]:
        raise IncrementalStorageError("A logical artifact changed during incremental persistence.")
    return parts

def _zip_member(archive, name, source_path, expected, compression):
    info = zipfile.ZipInfo(name); info.compress_type, info.create_system = compression, 3
    info.external_attr = (stat.S_IFREG | 0o600) << 16; digest, count = hashlib.sha256(), 0
    with source_path.open("rb") as source, archive.open(info, "w", force_zip64=True) as target:
        for block in iter(lambda: source.read(1024 ** 2), b""):
            count += len(block)
            if count > expected["size"]: raise IncrementalStorageError("An archive member grew during persistence.")
            digest.update(block); target.write(block)
    if count != expected["size"] or digest.hexdigest() != expected["sha256"]:
        raise IncrementalStorageError("An artifact changed while its verified archive was being written.")

def _save_locked(store, paths, state_updates, label, config, force=frozenset()):
    store._validate_state(store.state)
    if state_updates is not None and not isinstance(state_updates, dict):
        raise IncrementalStorageError("Campaign state updates must be an object.")
    if (storage.RESERVED_STATE_FIELDS | {"artifact_storage"}).intersection(state_updates or {}):
        raise IncrementalStorageError("State updates cannot replace owned persistence metadata.")
    base_state = store.state; selected = _selected_files(store, paths, force, config)
    next_state = storage.merge_dict(base_state, state_updates)
    next_state["sequence"] = base_state["sequence"] + 1
    next_state["updated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    next_state["last_save_label"] = str(label)
    next_state["artifact_storage"] = {**config, "block_archive_bytes": MAX_BLOCK_ARCHIVE_BYTES,
                                      "logical_file_bytes_preserved": True, "automatic_remote_deletion": False}
    metrics = {"schema": SCHEMA, "logical_changed_bytes": sum(item["size"] for item in selected.values()),
               "recipe_files_written": 0, "novel_blocks": 0, "novel_block_bytes": 0,
               "reused_committed_blocks": 0, "reused_committed_block_bytes": 0,
               "deduplicated_new_block_bytes": 0, "archive_uncompressed_bytes": 0, "archive_bytes": 0,
               "archives_written": 0}
    known = _known_blocks(base_state)
    with tempfile.TemporaryDirectory(prefix="incremental_publish_", dir=store.output / "hub") as temporary:
        work = Path(temporary); publish, block_dir = work / "publish", work / "blocks"
        publish.mkdir(); block_dir.mkdir()
        chunk_id = f"{next_state['sequence']:07d}_" + uuid.uuid4().hex[:12]
        novel, ordinary = {}, {}
        for name, item in sorted(selected.items()):
            storage._owned_path(store.output, name)
            if item["chunked"]:
                parts = _build_parts(item, config["block_bytes"], known, novel, block_dir, chunk_id, metrics)
                next_state["files"][name] = {"chunk": parts[0]["chunk"], "size": item["size"], "sha256": item["sha256"],
                    "block_recipe": {"schema": RECIPE_SCHEMA, "block_bytes": config["block_bytes"], "blocks": parts}}
                next_state["schema"] = STATE_SCHEMA; metrics["recipe_files_written"] += 1
            else:
                ordinary[name] = item
                next_state["files"][name] = {"chunk": chunk_id, "size": item["size"], "sha256": item["sha256"]}
        metrics["novel_blocks"] = len(novel)
        ordinary_members = [(name, item["path"], item,
                    zipfile.ZIP_STORED if item["path"].suffix.lower() in {".pt", ".safetensors", ".bin", ".png", ".jpg"}
                    else zipfile.ZIP_DEFLATED) for name, item in ordinary.items()]
        # Small unique evidence must not keep an obsolete large block archive
        # live. Block-only archives are also bounded so one surviving block
        # cannot retain an arbitrarily large superseded snapshot.
        groups = [(chunk_id, ordinary_members)] if ordinary_members else []
        block_groups, group, group_bytes = [], [], 0
        for key, item in sorted(novel.items()):
            if group and group_bytes + item["part"]["size"] > MAX_BLOCK_ARCHIVE_BYTES:
                block_groups.append(group); group, group_bytes = [], 0
            group.append((key, item)); group_bytes += item["part"]["size"]
        if group: block_groups.append(group)
        for number, group in enumerate(block_groups):
            block_chunk = chunk_id + "_b" + str(number)
            block_members = []
            for _, item in group:
                item["part"]["chunk"] = block_chunk
                block_members.append((item["part"]["member"], item["path"], item["part"], item["compression"]))
            groups.append((block_chunk, block_members))
        for name, item in selected.items():
            if not item["chunked"]: continue
            entry = next_state["files"][name]
            for part in entry["block_recipe"]["blocks"]:
                key = (part["sha256"], part["size"])
                if key in novel: part["chunk"] = novel[key]["part"]["chunk"]
            entry["chunk"] = entry["block_recipe"]["blocks"][0]["chunk"]
        members = [member for _, group in groups for member in group]
        metrics["archive_uncompressed_bytes"] = sum(expected["size"] for _, _, expected, _ in members)
        if len(members) > storage.MAX_ARCHIVE_MEMBERS or metrics["archive_uncompressed_bytes"] > storage.MAX_UNCOMPRESSED_BYTES:
            raise IncrementalStorageError("Incremental archive exceeds its bounded member or byte limit.")
        created_chunks = set()
        for archive_id, group in groups:
            remote_name = "campaign/chunks/" + archive_id + ".zip"
            archive_path = publish / remote_name; archive_path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive_path, "w", allowZip64=True) as archive:
                for name, path, expected, compression in sorted(group, key=lambda item: item[0]):
                    if name in ordinary: storage._owned_path(store.output, name)
                    _zip_member(archive, name, path, expected, compression)
            metrics["archive_bytes"] += archive_path.stat().st_size; metrics["archives_written"] += 1
            next_state["chunks"][archive_id] = {"path": remote_name, "size": archive_path.stat().st_size,
                                                "sha256": storage.sha256(archive_path)}
            created_chunks.add(archive_id)
        required = referenced_chunks(next_state)
        next_state["chunks"] = {key: value for key, value in next_state["chunks"].items() if key in required}
        store._validate_state(next_state); storage.atomic_json(publish / storage.STATE_REMOTE, next_state)
        if (publish / storage.STATE_REMOTE).stat().st_size > storage.MAX_STATE_BYTES:
            raise IncrementalStorageError("Incremental state exceeds its verified readback bound.")
        prior = store.publisher._latest()
        if store.state is not base_state:
            raise IncrementalStorageError("The local campaign state changed while preparing an incremental save.")
        store.assert_current_remote_state(prior)
        remote_files = {hub._field(item, "rfilename"): item for item in (hub._field(prior, "siblings") or [])}
        for key, descriptor in next_state["chunks"].items():
            if key in created_chunks: continue
            remote_item = remote_files.get(descriptor["path"])
            size = hub._field(remote_item, "size")
            if type(size) is not int or size != descriptor["size"]:
                raise IncrementalStorageError("A retained archive is missing or changed at the publication base.")
            lfs = hub._field(remote_item, "lfs")
            if lfs and (hub._field(lfs, "sha256") != descriptor["sha256"] or hub._field(lfs, "size") != size):
                raise IncrementalStorageError("A retained archive has changed LFS content at the publication base.")
        revision = hub._upload_verified(store.publisher.api, store.publisher.download, store.publisher.repo_id,
            publish, hub._inventory(publish), message="RL43D V5 " + str(label)[:80], previous_info=prior)
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", revision) is None:
        raise IncrementalStorageError("Incremental publication did not return a verified immutable commit.")
    storage.atomic_json(store.local_state, next_state); store.state = next_state; selective._bind(store, revision)
    receipt = {"status": "CAMPAIGN_STATE_VERIFIED", "verified": True, "repo_id": store.publisher.repo_id,
               "commit_sha": revision, "sequence": next_state["sequence"], "changed_files": len(selected),
               "label": str(label), "incremental_storage": metrics}
    storage.atomic_json(store.output / "hub/campaign_receipt.json", receipt)
    print("[Hub] CAMPAIGN_STATE_VERIFIED " + str(label) + " @ " + revision, flush=True)
    if metrics["recipe_files_written"]:
        print("[storage] exact logical bytes=" + str(metrics["logical_changed_bytes"]) +
              "; new block bytes=" + str(metrics["novel_block_bytes"]) +
              "; reused committed block bytes=" + str(metrics["reused_committed_block_bytes"]), flush=True)
    return receipt

def _save(store, paths=(), state_updates=None, label="campaign progress"):
    config = _configuration(store)
    if config is None:
        if store.state.get("schema") == STATE_SCHEMA or any(entry_is_recipe(entry) for entry in store.state.get("files", {}).values()):
            raise IncrementalStorageError("This campaign requires its recorded incremental storage configuration before saving.")
        return _ORIGINALS["save"](store, paths, state_updates, label)
    with _store_lock(store): return _save_locked(store, paths, state_updates, label, config)

def repack_verified_files(store, names, *, label="incremental representation of verified files"):
    """Convert named current legacy files without changing their logical bytes.

    Baseline blocks are uploaded once, so this needs remote headroom. It does
    not enumerate historical weights or remove old objects.
    """
    config = _configuration(store)
    if config is None: raise IncrementalStorageError("Incremental storage must be configured before repacking.")
    names = selective._names(names)
    with _store_lock(store):
        for name in names:
            if name not in store.state.get("files", {}):
                raise IncrementalStorageError("Repacking requires an existing verified logical file.")
        selective.ensure_files(store, names)
        return _save_locked(store, names, {}, label, config, force=frozenset(names))

def _merge_transfer_stats(total, part):
    for key in ("archives_opened", "archives_completed", "range_requests", "archive_transfer_bytes",
                "cached_archive_read_bytes", "whole_archive_downloads", "http_redirects",
                "reader_groups_total", "reader_groups_started", "reader_groups_completed", "member_span_prefetch_ranges"):
        total[key] = total.get(key, 0) + part.get(key, 0)
    total["readers_peak"] = max(total.get("readers_peak", 0), part.get("readers_peak", 0))
    total["range_cache_bytes"] = max(total.get("range_cache_bytes", 0), part.get("range_cache_bytes", 0))

def _block_cache(store):
    target = storage._owned_path(store.output, BLOCK_CACHE, create_parents=True, allow_directory=True)
    return storage._owned_root(target)

def _bounded_extract(store, state, remote_files, revision, names, destination, budget):
    """Share the outer batch deadline across legacy and block transfers."""
    budget.check()
    remaining = budget.deadline - time.monotonic()
    if remaining < 1:
        error = selective.RecoveryBudgetExceeded("Recovery paused at its " + budget.reason + "; verified files were retained for resume.")
        error.reason = budget.reason
        raise error
    proxy = copy.copy(store)
    proxy.config = {**store.config, "selective_restore": {
        **store.config.get("selective_restore", {}), "batch_seconds": min(remaining, 4 * 3600)}}
    return _ORIGINALS["extract"](proxy, state, remote_files, revision, names, destination, incremental=True)

def _restore_recipe(store, entry, cache, target, budget):
    digest, total = hashlib.sha256(), 0
    with target.open("wb") as output:
        for part in entry["block_recipe"]["blocks"]:
            budget.check(); path = storage._owned_path(cache, part["member"]); block_hash, count = hashlib.sha256(), 0
            with path.open("rb") as source:
                for data in iter(lambda: source.read(1024 ** 2), b""):
                    budget.check(); count += len(data); total += len(data)
                    if count > part["size"] or total > entry["size"]:
                        raise IncrementalStorageError("A reconstructed artifact exceeded its committed size.")
                    block_hash.update(data); digest.update(data); output.write(data)
            if count != part["size"] or block_hash.hexdigest() != part["sha256"]:
                raise IncrementalStorageError("A content-addressed block changed during reconstruction.")
    if total != entry["size"] or digest.hexdigest() != entry["sha256"]:
        raise IncrementalStorageError("Reconstructed logical artifact failed its exact size/SHA-256 check.")

def _extract(store, state, remote_files, revision, names, destination, validate=None, incremental=False):
    names = selective._names(names); _validate_state_once(store, state)
    for name in names: selective._required_item(state, name)
    if not any(entry_is_recipe(state["files"][name]) for name in names):
        return _ORIGINALS["extract"](store, state, remote_files, revision, names, destination, validate, incremental)
    if incremental and validate is not None:
        raise IncrementalStorageError("A transactional validator cannot use incremental promotion.")
    revision = selective._commit(revision); root = storage._owned_root(destination)
    finalizing = getattr(store, "_selective_finalizing", False) is True or getattr(selective._FINALIZATION, "active", False)
    budget, started = selective._Budget(store.config, finalizing=finalizing), time.monotonic()
    statistics = selective._stats()
    statistics.update(storage_schema=SCHEMA, recipe_files=0, recipe_block_files=0,
                      recipe_block_bytes=0, recipe_blocks_materialized=0, recipe_blocks_reused=0)
    store._selective_last_materialization = statistics; budget.check()
    if incremental: selective._adopt_staged(store, state, names, root, statistics, budget)
    missing = []
    for name in names:
        entry = state["files"][name]; statistics["requested_files"] += 1; statistics["requested_bytes"] += entry["size"]
        if selective._local_matches(store, root, name, entry):
            statistics["reused_local_files"] += 1; statistics["reused_local_bytes"] += entry["size"]
        else: missing.append(name)
    legacy = [name for name in missing if not entry_is_recipe(state["files"][name])]
    recipes = [name for name in missing if entry_is_recipe(state["files"][name])]
    with tempfile.TemporaryDirectory(prefix="selective_restore_", dir=root) as temporary:
        staging = Path(temporary)
        try:
            if legacy:
                target_root = root if incremental else staging
                part_stats = _bounded_extract(store, state, remote_files, revision, legacy, target_root, budget)
                _merge_transfer_stats(statistics, part_stats)
                statistics["materialized_files"] += len(legacy)
                statistics["materialized_bytes"] += sum(state["files"][name]["size"] for name in legacy)
            if recipes:
                parts = {}
                for name in recipes:
                    for part in state["files"][name]["block_recipe"]["blocks"]:
                        parts.setdefault(part["member"], {key: part[key] for key in ("chunk", "size", "sha256")})
                block_state = {"schema": storage.SCHEMA, "campaign_hash": state["campaign_hash"],
                               "sequence": state["sequence"], "phase_statuses": {}, "files": parts,
                               "chunks": state["chunks"]}
                cache = _block_cache(store)
                part_stats = _bounded_extract(store, block_state, remote_files, revision, list(parts), cache, budget)
                _merge_transfer_stats(statistics, part_stats)
                statistics["recipe_block_files"] = len(parts)
                statistics["recipe_block_bytes"] = sum(item["size"] for item in parts.values())
                statistics["recipe_blocks_materialized"] = part_stats["materialized_files"]
                statistics["recipe_blocks_reused"] = part_stats["reused_local_files"]
                for name in recipes:
                    budget.check(); target = storage._owned_path(staging, name, create_parents=True)
                    _restore_recipe(store, state["files"][name], cache, target, budget)
                    if incremental: target.replace(storage._owned_path(root, name, create_parents=True))
                    statistics["recipe_files"] += 1; statistics["materialized_files"] += 1
                    statistics["materialized_bytes"] += state["files"][name]["size"]
            if validate is not None:
                validate(lambda name: staging / name if (staging / name).is_file() else root / name)
            if not incremental:
                for name in missing: storage._owned_path(root, name)
                for name in missing: (staging / name).replace(storage._owned_path(root, name, create_parents=True))
        finally:
            statistics["elapsed_seconds"] = round(time.monotonic() - started, 3)
            statistics["readers_active"] = 0; store._selective_last_materialization = statistics
    return statistics

class _Installation:
    def __init__(self, owns): self.owns = owns
    def __enter__(self): return self
    def __exit__(self, *_): self.close()
    def close(self):
        global _INSTALLED
        if not self.owns: return
        with _LOCK:
            storage.CampaignStore.save = _ORIGINALS["save"]
            storage.CampaignStore._validate_state = _ORIGINALS["_validate_state"]
            selective._extract = _ORIGINALS["extract"]
            selective._validate_state_once = _ORIGINALS["validate_state_once"]
            _ORIGINALS.clear(); _INSTALLED = False; self.owns = False

def install():
    """Install immediately and idempotently after selective recovery."""
    global _INSTALLED
    with _LOCK:
        if _INSTALLED: return _Installation(False)
        if not getattr(selective, "_INSTALLED", False):
            raise IncrementalStorageError("Install selective recovery before incremental persistence.")
        _ORIGINALS.update(save=storage.CampaignStore.save, _validate_state=storage.CampaignStore._validate_state,
                          extract=selective._extract, validate_state_once=selective._validate_state_once)
        storage.CampaignStore.save = _save; storage.CampaignStore._validate_state = _validate_state
        selective._extract = _extract; selective._validate_state_once = _validate_state_once
        _INSTALLED = True
        return _Installation(True)
