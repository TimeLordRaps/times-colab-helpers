"""Verified on-demand reads for the unchanged V5.1.1 scientific workflow.

Committed inventories select needed artifacts; actual model/data consumers keep
their original checks. No universal digest hook touches freshly written weights.
"""
from __future__ import annotations

from functools import wraps
from contextvars import ContextVar
import hashlib
import importlib
import json
from pathlib import Path, PurePosixPath
import re
import stat
import tempfile
import zipfile

SCHEMA = "rl43d-v5.1.1-selective-artifact-access.v1"
TRANSPORT_SCHEMA = "rl43d-v5.1.1-selective-restore.v1"
TERMINAL_TRAINING = frozenset({"completed", "completed_with_quarantines", "early_stopped"})
REPORT_METADATA = (
    "training_resume/training_report.json", "training_resume/metadata.json",
    "curation/curation_report.json", "data/prepare_report.json", "data/source_manifest.json",
    "evaluation/evaluation_report.json", "hub/checkpoint_receipts.json",
    "hub/latest_checkpoint_receipt.json", "hub/full_model_receipt.json",
    "export/full_model_manifest.json", "export/full_model_export.json", "full_model_export.json",
    "export/reload_verification.json", "dataset_publication.json",
    "dataset_release/dataset_receipt.json", "dataset_release/export_manifest.json",
    "generation_summary.json",
)
_ACTIVE_STORE = None
_INSTALLED = None
_PREVIEW_METADATA = ContextVar("rl43d_committed_preview_metadata", default=None)
EVIDENCE_METADATA_SCHEMA = "rl43d-v5.1.1-admission-metadata-replay.v1"
CAPSULE_SCHEMA = "rl43d-v5.1.1-curation-metadata-capsule.v1"
CAPSULE_PATH = "hub/curation_metadata_capsule.zip"
CAPSULE_MANIFEST = "__rl43d_capsule_manifest__.json"
CAPSULE_MAX_FILES = 20000
CAPSULE_MAX_MEMBER_BYTES = 32 * 1024**2
CAPSULE_MAX_TOTAL_BYTES = 512 * 1024**2
CAPSULE_MAX_ARCHIVE_BYTES = 256 * 1024**2


def _core():
    return importlib.import_module("v5_selective_restore")


def _can_restore(store):
    # Curation's SimpleNamespace validation overlay intentionally has no config
    # or publisher; new uncommitted bytes in that overlay must stay local.
    cfg = getattr(store, "config", {})
    return (isinstance(cfg, dict) and isinstance(cfg.get("selective_restore"), dict)
            and cfg["selective_restore"].get("schema") == TRANSPORT_SCHEMA
            and hasattr(store, "output") and hasattr(store, "publisher")
            and isinstance(getattr(store, "state", None), dict))


def _activate(store):
    global _ACTIVE_STORE
    if _can_restore(store):
        _ACTIVE_STORE = store


def _relative(store, value):
    from v5_storage import _owned_path
    root = Path(store.output).resolve()
    path = Path(value)
    if path.is_absolute():
        try:
            name = path.relative_to(root).as_posix()
        except ValueError as exc:
            raise RuntimeError("Selective artifact access leaves the campaign output.") from exc
    else:
        name = path.as_posix()
    _owned_path(root, name, allow_directory=True)
    return name


def _ensure(store, names, *, missing_only=False):
    if not _can_restore(store):
        return
    requested = []
    for value in names:
        if value is None:
            continue
        name = _relative(store, value)
        entry = store.state.get("files", {}).get(name)
        if (isinstance(entry, dict) and isinstance(entry.get("chunk"), str)
                and (not missing_only or not (Path(store.output) / name).is_file())):
            requested.append(name)
    if requested:
        _core().ensure_files(store, sorted(set(requested)))


def _prefix(store, value):
    if _can_restore(store) and value:
        _core().ensure_prefix(store, _relative(store, value).rstrip("/") + "/")


def _missing_metadata(store, names):
    # Preflight bindings may have just been rewritten legitimately this session.
    if _can_restore(store):
        _ensure(store, [name for name in names if not (Path(store.output) / name).is_file()])


def _matching_store(output):
    current = _ACTIVE_STORE
    if _can_restore(current) and output and Path(output).resolve() == Path(current.output).resolve():
        return current
    return None


def _prepare_training(store):
    if not _can_restore(store):
        return
    _activate(store)
    if store.state.get("phase_statuses", {}).get("train") == "completed":
        return
    state = store.state.get("training", {})
    if not state:
        return
    _ensure(store, [state.get("report_path")])
    if state.get("status") in TERMINAL_TRAINING:
        if state.get("global_step", 0) > 0 and state.get("best_step", 0) > 0:
            _prefix(store, state.get("best_adapter_path"))
        return
    _prefix(store, state.get("latest_adapter_path"))
    _prefix(store, state.get("best_adapter_path"))
    _ensure(store, [state.get("resume_state_path"), "training_resume/steps.jsonl",
                    "training_resume/metadata.json", "training_resume/data_admission.json"])


def _prepare_export(store, phase):
    if not _can_restore(store):
        return
    state = store.state.get("full_model_export", {})
    if state.get("status") == "published":
        _ensure(store, [state.get("receipt_path", "hub/full_model_receipt.json")])
        return
    _prefix(store, store.state.get("training", {}).get("selected_adapter_path"))
    _ensure(store, [state.get("manifest_path"), "export/full_model_manifest.json",
                    "export/merge_probe.json", "export/reload_verification.json",
                    "export/durable_export_staging.json"])
    manifest_name = state.get("manifest_path")
    if manifest_name and manifest_name in store.state.get("files", {}):
        from v5_campaign import VerifiedArtifacts
        manifest = VerifiedArtifacts(store, store.output).json(manifest_name)
        model_path = manifest.get("model_path", "merged_model")
        if not isinstance(manifest.get("files"), dict):
            raise RuntimeError("Staged native export has no manifest file inventory.")
        _ensure(store, [str(PurePosixPath(model_path) / name) for name in manifest["files"]])


def prepare_phase(store, phase):
    """Hydrate direct filesystem reads at a worker boundary, never all history."""
    if not _can_restore(store):
        return {"schema": SCHEMA, "status": "not_enabled"}
    _activate(store)
    if phase == "curate":
        # Recompute the original decisions from SHA-verified JSON. Historical
        # captures, source HTML and raw responses remain bound to their exact
        # committed descriptors until an actual byte consumer needs them.
        roots = ["curation/reference_index.json"]
        if store.state.get("phase_statuses", {}).get("curate") != "completed":
            roots.insert(0, "curation/preview_index.json")
        capsule = _restore_metadata_capsule(store) if _capsule_enabled(store) else None
        metadata_names = _batch_evidence(store, roots, metadata_only=True)
        if _capsule_enabled(store):
            _publish_metadata_capsule(store, metadata_names, capsule)
    if phase in {"train", "train_stage"}:
        _prepare_training(store)
        if store.state.get("phase_statuses", {}).get("train") != "completed":
            _batch_evidence(store, ["curation/reference_index.json"])
    elif phase in {"export", "verify_export"}:
        _prepare_export(store, phase)
    if (phase in {"curate", "evaluate", "benchmark_judge", "gradient_rubrics",
                  "gradient_audit_judge", "gradient_confirmation_judge"}
            and store.state.get("phase_statuses", {}).get(phase) != "completed"):
        _ensure(store, ["assets/three_0.160.0.module.js", "assets/three_manifest.json"])
    if phase in {"publish_dataset", "publish_dataset_final", "gradient_publish"}:
        _missing_metadata(store, ["dataset_hub_binding.json"])
    return {"schema": SCHEMA, "phase": phase, "historical_weights_eagerly_restored": False}


def _batch_evidence(store, roots, *, metadata_only=False):
    """Follow current evidence references in chunk-grouped batches.

    Metadata replay reads the exact historical JSON records without eagerly
    restoring their image/raw/HTML payloads. Full consumers retain the complete
    closure. No member absent from the current file index is eligible.
    """
    if not _can_restore(store):
        return
    index = store.state.get("files", {})
    output_prefix = str(Path(store.output).resolve()) + "/"
    allowed = {".json"} if metadata_only else {
        ".json", ".jsonl", ".txt", ".html", ".png", ".jpg", ".jpeg", ".webp", ".log", ".csv"}
    seen = set()
    pending = {name for name in roots if name in index}
    while pending:
        requested = sorted(pending - seen)
        if not requested:
            break
        _ensure(store, requested)
        seen.update(requested)
        pending = set()
        def visit(value):
            if isinstance(value, dict):
                for item in value.values():
                    visit(item)
            elif isinstance(value, list):
                for item in value:
                    visit(item)
            elif isinstance(value, str):
                name = value[len(output_prefix):] if value.startswith(output_prefix) else value
                if name in index and Path(name).suffix.lower() in allowed and name not in seen:
                    pending.add(name)
        for name in requested:
            if name.endswith(".json"):
                try:
                    value = json.loads((Path(store.output) / name).read_text(encoding="utf-8"))
                except (ValueError, UnicodeError):
                    # The original typed consumer retains responsibility for
                    # rejecting invalid evidence. Do not invent references.
                    if metadata_only:
                        raise RuntimeError("Committed admission metadata is not valid UTF-8 JSON: " + name)
                    continue
                visit(value)
    return sorted(seen)


def _capsule_enabled(store):
    value = store.config.get("selective_restore", {}).get("curation_metadata_capsule")
    if value is None:
        return False
    if value != CAPSULE_SCHEMA:
        raise RuntimeError("Unknown curation metadata capsule protocol.")
    return True


def _capsule_producer(store):
    return {"access_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "execution_hash": store.config.get("execution_hash"),
            "source_hashes": store.config.get("source_hashes", {})}


def _capsule_name(name):
    from v5_storage import safe_member
    return (isinstance(name, str) and safe_member(name) and name != CAPSULE_MANIFEST
            and name.endswith(".json") and not name.startswith("hub/"))


def _capsule_members(archive):
    infos = archive.infolist()
    if not 1 <= len(infos) <= CAPSULE_MAX_FILES + 1:
        raise RuntimeError("Metadata capsule exceeds its bounded member count.")
    members, total = {}, 0
    for info in infos:
        mode = info.external_attr >> 16
        if (info.filename in members or info.is_dir() or info.flag_bits & 1
                or (stat.S_IFMT(mode) not in {0, stat.S_IFREG})
                or (info.filename != CAPSULE_MANIFEST and not _capsule_name(info.filename))
                or info.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
                or not 0 < info.file_size <= CAPSULE_MAX_MEMBER_BYTES):
            raise RuntimeError("Metadata capsule contains an unsafe or unbounded member.")
        total += info.file_size
        if total > CAPSULE_MAX_TOTAL_BYTES:
            raise RuntimeError("Metadata capsule exceeds its decompressed-byte bound.")
        members[info.filename] = info
    if CAPSULE_MANIFEST not in members:
        raise RuntimeError("Metadata capsule is missing its exact manifest.")
    return members


def _restore_metadata_capsule(store):
    """Materialize only exact current metadata from one verified packed file."""
    from v5_campaign import VerifiedArtifacts
    from v5_hub import _unique_json_pairs
    from v5_storage import _owned_path, _size_digest
    if CAPSULE_PATH not in store.state.get("files", {}):
        return None
    reader = VerifiedArtifacts(store, store.output)
    path = reader.file(CAPSULE_PATH)
    if path.stat().st_size > CAPSULE_MAX_ARCHIVE_BYTES:
        raise RuntimeError("Committed metadata capsule exceeds its archive-byte bound.")
    admitted, reused, stale, promoted = [], [], [], []
    try:
        with zipfile.ZipFile(path) as archive, tempfile.TemporaryDirectory(
                prefix="metadata_capsule_", dir=Path(store.output) / "hub") as temporary:
            members = _capsule_members(archive)
            with archive.open(members[CAPSULE_MANIFEST]) as stream:
                manifest = json.loads(stream.read(CAPSULE_MAX_MEMBER_BYTES + 1).decode("utf-8"),
                                      object_pairs_hook=_unique_json_pairs)
            if not isinstance(manifest, dict):
                raise RuntimeError("Metadata capsule manifest must be an object.")
            inventory = manifest.get("files")
            campaign_hash = store.state.get("campaign_hash", store.config.get("campaign_hash"))
            if (manifest.get("schema") != CAPSULE_SCHEMA or manifest.get("campaign_hash") != campaign_hash
                    or not isinstance(inventory, dict) or len(inventory) > CAPSULE_MAX_FILES
                    or set(members) != set(inventory) | {CAPSULE_MANIFEST}
                    or manifest.get("canonical_files_remain_authoritative") is not True):
                raise RuntimeError("Metadata capsule has a foreign or inconsistent inventory.")
            staging = Path(temporary)
            for name, expected in sorted(inventory.items()):
                if not _capsule_name(name) or not isinstance(expected, dict) or set(expected) != {"size", "sha256"}:
                    raise RuntimeError("Metadata capsule has an invalid canonical member descriptor.")
                _size_digest(expected, allow_empty=False, maximum=CAPSULE_MAX_MEMBER_BYTES)
                if members[name].file_size != expected["size"]:
                    raise RuntimeError("Metadata capsule member size differs from its manifest.")
                current = store.state.get("files", {}).get(name)
                matches = isinstance(current, dict) and all(current.get(key) == expected[key] for key in expected)
                target = _owned_path(store.output, name)
                present = matches and (target.exists() or target.is_symlink())
                if present:
                    reader.file(name)
                    reused.append(name)
                elif matches:
                    admitted.append(name)
                else:
                    stale.append(name)
                staged = _owned_path(staging, name, create_parents=True) if matches and not present else None
                digest, count = hashlib.sha256(), 0
                output = staged.open("wb") if staged is not None else None
                try:
                    with archive.open(members[name]) as stream:
                        while True:
                            block = stream.read(min(1024**2, expected["size"] - count + 1))
                            if not block:
                                break
                            count += len(block)
                            if count > expected["size"]:
                                raise RuntimeError("Metadata capsule expanded beyond its declared member size.")
                            digest.update(block)
                            if output is not None:
                                output.write(block)
                finally:
                    if output is not None:
                        output.close()
                if count != expected["size"] or digest.hexdigest() != expected["sha256"]:
                    raise RuntimeError("Metadata capsule member checksum failed.")
            # Nothing is promoted until the entire capsule has passed all size,
            # path, CRC and SHA checks. Stale snapshots never replace new bytes.
            for name in admitted:
                target = _owned_path(store.output, name, create_parents=True)
                if target.exists() or target.is_symlink():
                    reader.file(name)
                else:
                    _owned_path(staging, name).replace(target)
                    reader.file(name)
                    promoted.append(name)
    except (OSError, ValueError, UnicodeError, zipfile.BadZipFile) as exc:
        raise RuntimeError("Committed metadata capsule failed verification: " + type(exc).__name__) from exc
    store._selective_metadata_capsule_report = {
        "schema": CAPSULE_SCHEMA, "capsule_path": CAPSULE_PATH,
        "capsule_sha256": store.state["files"][CAPSULE_PATH]["sha256"],
        "materialized_canonical_files": len(promoted), "matching_local_files_reused": len(reused),
        "stale_members_skipped": len(stale), "canonical_member_hashes_verified": True,
        "historical_payloads_included": False}
    print("[resume] metadata capsule verified: " + str(len(promoted)) + " canonical JSON files restored, " +
          str(len(reused)) + " local files reused, " + str(len(stale)) + " stale members left for normal recovery", flush=True)
    return manifest


def _publish_metadata_capsule(store, names, previous):
    """One bounded checkpoint per resume; no per-row metadata snapshots."""
    from v5_campaign import VerifiedArtifacts
    from v5_storage import _owned_path, _size_digest, sha256
    names = sorted(set(names or []))
    if not names:
        return None
    if len(names) > CAPSULE_MAX_FILES or any(not _capsule_name(name) for name in names):
        raise RuntimeError("Curation metadata closure exceeds the capsule member contract.")
    reader = VerifiedArtifacts(store, store.output)
    inventory, paths, total = {}, {}, 0
    for name in names:
        entry = store.state["files"][name]
        _size_digest(entry, allow_empty=False, maximum=CAPSULE_MAX_MEMBER_BYTES)
        total += entry["size"]
        if total > CAPSULE_MAX_TOTAL_BYTES - CAPSULE_MAX_MEMBER_BYTES:
            raise RuntimeError("Curation metadata closure exceeds the bounded capsule size.")
        inventory[name] = {key: entry[key] for key in ("size", "sha256")}
        paths[name] = reader.file(name)
    producer = _capsule_producer(store)
    campaign_hash = store.state.get("campaign_hash", store.config.get("campaign_hash"))
    if (isinstance(previous, dict) and previous.get("files") == inventory
            and previous.get("campaign_hash") == campaign_hash and previous.get("producer") == producer):
        print("[resume] verified metadata capsule already covers this exact metadata closure; no new capsule commit", flush=True)
        return {"status": "reused", "files": len(names)}
    manifest = {"schema": CAPSULE_SCHEMA, "campaign_hash": campaign_hash,
        "producer": producer, "input_state_sequence": store.state.get("sequence"),
        "files": inventory, "canonical_files_remain_authoritative": True,
        "canonical_logical_paths_and_bytes_unchanged": True,
        "actual_payload_consumers_still_require_materialization_and_sha256": True,
        "historical_payloads_included": False}
    manifest_bytes = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()
    if len(manifest_bytes) > CAPSULE_MAX_MEMBER_BYTES:
        raise RuntimeError("Metadata capsule manifest exceeds its bounded size.")
    target = _owned_path(store.output, CAPSULE_PATH, create_parents=True)
    with tempfile.NamedTemporaryFile(prefix="metadata_capsule_build_", suffix=".zip", dir=target.parent, delete=False) as handle:
        temporary = Path(handle.name)
    backup, state_before, installed = None, store.state, False
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6, allowZip64=False) as archive:
            for name in [CAPSULE_MANIFEST, *names]:
                info = zipfile.ZipInfo(name)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o600) << 16
                if name == CAPSULE_MANIFEST:
                    archive.writestr(info, manifest_bytes)
                    continue
                digest, count = hashlib.sha256(), 0
                with paths[name].open("rb") as incoming, archive.open(info, "w") as outgoing:
                    while True:
                        block = incoming.read(1024**2)
                        if not block:
                            break
                        count += len(block)
                        if count > inventory[name]["size"]:
                            raise RuntimeError("Canonical metadata grew while building its capsule.")
                        digest.update(block)
                        outgoing.write(block)
                if count != inventory[name]["size"] or digest.hexdigest() != inventory[name]["sha256"]:
                    raise RuntimeError("Canonical metadata changed while building its capsule.")
        if temporary.stat().st_size > CAPSULE_MAX_ARCHIVE_BYTES:
            raise RuntimeError("Metadata capsule exceeds its compressed-byte bound.")
        if target.exists():
            with tempfile.NamedTemporaryFile(prefix="metadata_capsule_previous_", suffix=".zip", dir=target.parent, delete=False) as handle:
                backup = Path(handle.name)
            target.replace(backup)
        temporary.replace(target)
        installed = True
        receipt = store.save([target], {}, "verified curation metadata capsule")
        if not isinstance(receipt, dict) or receipt.get("verified") is not True:
            raise RuntimeError("Curation metadata capsule publication was not verified.")
        saved = store.state.get("files", {}).get(CAPSULE_PATH, {})
        if saved.get("size") != target.stat().st_size or saved.get("sha256") != sha256(target):
            raise RuntimeError("Published metadata capsule differs from its verified state descriptor.")
        reader.file(CAPSULE_PATH)
        print("[resume] metadata capsule saved and verified: " + str(len(names)) + " canonical JSON records; " +
              str(target.stat().st_size) + " compressed bytes for later resumes", flush=True)
        return receipt
    except BaseException:
        # A deadline/rate-limit pause is deliberately a BaseException. Keep the
        # last locally verified capsule if publication did not advance state;
        # a post-commit maintenance pause must retain the newly committed file.
        if store.state is state_before:
            if backup is not None and backup.exists():
                backup.replace(target)
            elif installed:
                target.unlink(missing_ok=True)
        raise
    finally:
        temporary.unlink(missing_ok=True)
        if backup is not None:
            backup.unlink(missing_ok=True)


class _CommittedEvidenceMetadata:
    """Reader for admission replay, never for loading or publishing payloads.

    The unchanged scientific verifier parses real, hash-verified JSON and
    recomputes its original gates. Its ``file`` calls only assert evidence
    bindings; they never open payload bytes. Missing historical payloads can
    therefore be checked against the authenticated immutable manifest. Present
    local bytes still undergo the original byte checks. All actual byte
    consumers keep the ordinary VerifiedArtifacts reader and hydrate on demand.
    """
    def __init__(self, reader):
        import v5_hub as hub
        self.reader, self.store, self.output = reader, reader.store, reader.output
        self.state = self.store.state
        core = _core()
        core._validate_state_once(self.store, self.state)
        self.revision, self.remote_files = core._binding(self.store)
        if not isinstance(self.revision, str) or re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", self.revision) is None:
            raise RuntimeError("Admission metadata requires a verified immutable state commit.")
        self._field = hub._field
        self._chunks_checked = set()
        self.deferred, self.local, self.metadata = {}, set(), set()

    def relative(self, value):
        return self.reader.relative(value)

    def _descriptor(self, name, *, required=True, expected_sha256=None):
        from v5_storage import _owned_path, _size_digest, MAX_ARCHIVE_BYTES
        if self.store.state is not self.state:
            raise RuntimeError("Campaign state changed during admission metadata verification.")
        entry = self.state.get("files", {}).get(name)
        if entry is None:
            if required:
                raise RuntimeError("Required artifact is absent from verified campaign state: " + name)
            return None, None
        if not isinstance(entry, dict):
            raise RuntimeError("Invalid committed evidence descriptor: " + name)
        _size_digest(entry)
        target = _owned_path(self.output, name)
        if expected_sha256 is not None and expected_sha256 != entry["sha256"]:
            raise RuntimeError("Artifact reference digest differs from verified state: " + name)
        chunks = {entry.get("chunk")}
        if "block_recipe" in entry:
            from v5_incremental_storage import _recipe_parts
            chunks.update(part["chunk"] for part in _recipe_parts(entry, self.state.get("chunks", {})))
        for chunk in chunks:
            if not isinstance(chunk, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", chunk) is None:
                raise RuntimeError("Committed evidence has an invalid archive identity: " + name)
            descriptor = self.state.get("chunks", {}).get(chunk)
            if not isinstance(descriptor, dict):
                raise RuntimeError("Committed evidence refers to a missing archive: " + name)
            _size_digest(descriptor, allow_empty=False, maximum=MAX_ARCHIVE_BYTES)
            if descriptor.get("path") != "campaign/chunks/" + chunk + ".zip":
                raise RuntimeError("Committed evidence refers to an invalid archive path: " + name)
            identity = (chunk, descriptor["path"], descriptor["size"], descriptor["sha256"])
            if identity not in self._chunks_checked:
                remote = self.remote_files.get(descriptor["path"])
                if self._field(remote, "rfilename") != descriptor["path"] or self._field(remote, "size") != descriptor["size"]:
                    raise RuntimeError("Committed evidence archive is absent or changed at its immutable revision: " + name)
                lfs = self._field(remote, "lfs")
                if lfs and (self._field(lfs, "size") != descriptor["size"] or self._field(lfs, "sha256") != descriptor["sha256"]):
                    raise RuntimeError("Committed evidence archive has a different remote content hash: " + name)
                self._chunks_checked.add(identity)
        return target, entry

    def file(self, path, *, required=True, expected_sha256=None):
        name = self.relative(path)
        target, entry = self._descriptor(name, required=required, expected_sha256=expected_sha256)
        if target is None:
            return None
        if target.exists() or target.is_symlink():
            checked = self.reader.file(path, required=required, expected_sha256=expected_sha256)
            self.local.add(name)
            return checked
        self.deferred[name] = {"size": entry["size"], "sha256": entry["sha256"]}
        return target

    def json(self, path, default=None, *, required=True, expected_sha256=None):
        # Deliberately delegate to the REAL reader; a JSON path must never be a
        # descriptor-only stand-in for a parsed score, decision or proposal.
        self._descriptor(self.relative(path), required=required, expected_sha256=expected_sha256)
        value = self.reader.json(path, default, required=required, expected_sha256=expected_sha256)
        if self.relative(path) in self.state.get("files", {}):
            self.metadata.add(self.relative(path))
        return value

    def report(self, scope):
        result = {"schema": EVIDENCE_METADATA_SCHEMA, "scope": scope,
            "immutable_state_commit": self.revision, "state_sequence": self.state.get("sequence"),
            "json_records_read_and_byte_verified": len(self.metadata),
            "historical_payload_files_deferred": len(self.deferred),
            "historical_payload_logical_bytes_deferred": sum(item["size"] for item in self.deferred.values()),
            "existing_local_payload_files_byte_verified": len(self.local),
            "referenced_archive_descriptors_verified": len(self._chunks_checked),
            "original_admission_gates_recomputed": True,
            "missing_evidence_reclassified_as_cache_miss": False,
            "deferred_payload_bytes_downloaded_or_rehashed_claimed": False,
            "actual_payload_consumers_still_require_materialization_and_sha256": True}
        records = getattr(self.store, "_selective_evidence_metadata_reports", {})
        records[scope] = result
        self.store._selective_evidence_metadata_reports = records
        print("[resume] " + scope + ": " + str(len(self.metadata)) + " JSON records byte-verified; " +
              str(len(self.deferred)) + " historical payload files remain bound to the verified manifest; " +
              "payloads materialize and hash-check when consumed", flush=True)
        return result


def prepare_reports(store):
    """Restore committed report inputs, preserving this session's new reports."""
    if not _can_restore(store):
        return {"schema": SCHEMA, "status": "not_enabled"}
    _activate(store)
    names = list(REPORT_METADATA)
    # Current local campaign_state/campaign_receipt are maintained by the store.
    # RUN_REPORT/session files belong to this session and may be uncommitted.
    active = store.state.get("active_gradient_study")
    if active:
        prefix = "gradient_studies/" + str(active) + "/"
        names.extend(name for name in store.state.get("files", {})
                     if name.startswith(prefix) and name.endswith(("/comparison_report.json", "/comparison_report.md", "/comparison_report.csv")))
    _ensure(store, names)
    _missing_metadata(store, ["dataset_hub_binding.json"])
    return {"schema": SCHEMA, "verification_scope": "committed_report_metadata",
            "model_weights_requested": False, "optimizer_tensors_requested": False}


def _manifest_adapter_metadata(original, output, store, relative, digest, step):
    """Register identity from committed inventory; defer tensor I/O to load."""
    if not _can_restore(store):
        return original(output, store, relative, digest, step)
    import v5_campaign as campaign
    import v5_student as student
    if not isinstance(relative, str) or not relative:
        raise RuntimeError("Stage checkpoint is missing its verified adapter path.")
    name = _relative(store, relative).rstrip("/")
    reader = campaign.VerifiedArtifacts(store, output)
    metadata = reader.json(name + "/training_metadata.json")
    if not isinstance(metadata, dict) or metadata.get("global_step") != step:
        raise RuntimeError("Stage checkpoint metadata does not describe the selected step.")
    reader.file(name + "/adapter_config.json")
    weights = {}
    for path, item in store.state.get("files", {}).items():
        member = PurePosixPath(path)
        if member.parent.as_posix() != name or not member.name.startswith("adapter") or not member.name.endswith(".safetensors"):
            continue
        if (not isinstance(item, dict) or type(item.get("size")) is not int or item["size"] <= 0
                or not re.fullmatch(r"[0-9a-f]{64}", str(item.get("sha256", "")))):
            raise RuntimeError("Invalid committed adapter tensor descriptor.")
        weights[member.name] = item["sha256"]
    if not weights or student.json_sha256(weights) != digest:
        raise RuntimeError("Stage checkpoint committed tensor inventory differs from its verified training digest.")
    print("[resume access] stage " + str(step) + " identity verified from committed tensor manifest; byte verification occurs when loaded", flush=True)
    return metadata


def _gradient_descriptor(study, descriptor):
    import v5_gradient_student as learner
    import v5_student as student
    if descriptor.get("protocol_hash") != study.key or descriptor.get("schema") != learner.CHECKPOINT_SCHEMA:
        raise RuntimeError("Foreign gradient-study checkpoint cannot be restored.")
    if descriptor.get("base_revision") != student.BASE_REVISION:
        raise RuntimeError("Different checkpoint base revision.")
    record = study.reader.json(descriptor["descriptor_path"], expected_sha256=descriptor["descriptor_sha256"])
    ignored = {"descriptor_path", "descriptor_sha256", "verified_commit"}
    if any(record.get(key) != value for key, value in descriptor.items() if key not in ignored):
        raise RuntimeError("Checkpoint descriptor changed after verified commit.")
    _prefix(study.store, descriptor["adapter_path"])


def _install_readers(change):
    import v5_campaign as campaign
    import v5_dataset_release as dataset
    import v5_export as export
    import v5_release_generation as release

    original = campaign.VerifiedArtifacts.file
    @wraps(original)
    def file(reader, path, **kwargs):
        _ensure(reader.store, [reader.relative(path)], missing_only=True)
        return original(reader, path, **kwargs)
    change(campaign.VerifiedArtifacts, "file", file)

    old_init, old_path = dataset._Reader.__init__, dataset._Reader.path
    @wraps(old_init)
    def init(reader, out, store):
        old_init(reader, out, store)
        reader._selective_store = store
    @wraps(old_path)
    def path(reader, value, required=True):
        # Finalization intentionally publishes the recoverable checkpoint's
        # exposure, including after a crash left an uncommitted local step log.
        # Restore indexed bytes even when an existing local file is dirty.
        _ensure(getattr(reader, "_selective_store", None), [value])
        return old_path(reader, value, required)
    change(dataset._Reader, "__init__", init)
    change(dataset._Reader, "path", path)

    tracked = export.tracked_file
    @wraps(tracked)
    def tracked_file(store, output, relative, **kwargs):
        _ensure(store, [relative], missing_only=True)
        return tracked(store, output, relative, **kwargs)
    change(export, "tracked_file", tracked_file)
    if release.tracked_file is tracked:
        change(release, "tracked_file", tracked_file)

    references = campaign.verify_reference_cache
    @wraps(references)
    def verify_reference_cache(reader, manifest, accepted, task_map, cfg, fingerprint=None):
        if not _can_restore(reader.store):
            return references(reader, manifest, accepted, task_map, cfg, fingerprint)
        evidence = _CommittedEvidenceMetadata(reader)
        result = references(evidence, manifest, accepted, task_map, cfg, fingerprint)
        evidence.report("reference_admission_replay")
        return result
    change(campaign, "verify_reference_cache", verify_reference_cache)

    judgments = campaign.verify_judge_evidence
    @wraps(judgments)
    def verify_judge_evidence(reader, path, fingerprint=None):
        context = _PREVIEW_METADATA.get()
        if (context is not None and reader.store is context["store"]
                and reader.relative(path) in context["prior_judge_paths"]):
            if context["reader"] is None:
                context["reader"] = _CommittedEvidenceMetadata(reader)
            return judgments(context["reader"], path, fingerprint)
        return judgments(reader, path, fingerprint)
    change(campaign, "verify_judge_evidence", verify_judge_evidence)


def _install_training(change):
    import v5_student as student
    import v5_durable_training as durable
    import v5_stage_training as stages
    import v5_gradient_student as gradient
    import v5_gradient_evaluation as evaluation

    def training_wrapper(original):
        @wraps(original)
        def run(cfg, output, train_rows, dev_rows, store):
            _prepare_training(store)
            return original(cfg, output, train_rows, dev_rows, store)
        return run
    change(student, "run_training", training_wrapper(student.run_training))
    change(durable, "run_training", training_wrapper(durable.run_training))

    metadata = stages._metadata
    @wraps(metadata)
    def stage_metadata(output, store, relative, digest, step):
        return _manifest_adapter_metadata(metadata, output, store, relative, digest, step)
    change(stages, "_metadata", stage_metadata)

    restore = gradient._restore_checkpoint
    @wraps(restore)
    def restore_checkpoint(study, runner, descriptor):
        if _can_restore(study.store):
            _gradient_descriptor(study, descriptor)
        return restore(study, runner, descriptor)
    change(gradient, "_restore_checkpoint", restore_checkpoint)

    initialize = gradient._Runner.__init__
    @wraps(initialize)
    def runner_init(runner, study, seed, task_ids):
        if _can_restore(study.store):
            _activate(study.store)
            descriptor = study.state.get("initializations", {}).get(str(seed))
            if descriptor is None:
                descriptor = gradient._checkpoint_from_file(study, study.directory / "initializations" / str(seed) / "checkpoint.json")
            if descriptor is not None:
                _gradient_descriptor(study, descriptor)
        return initialize(runner, study, seed, task_ids)
    change(gradient._Runner, "__init__", runner_init)

    load = evaluation._load_policy
    @wraps(load)
    def load_policy(cfg, output, store, descriptor, directory):
        if descriptor.get("receipt") is None and descriptor.get("policy_id") != "base":
            _prefix(store, descriptor.get("adapter_path"))
        return load(cfg, output, store, descriptor, directory)
    change(evaluation, "_load_policy", load_policy)

    # The active notebook uses standalone release generation; preserve the old
    # adapter collector too without changing its descriptor/request algorithm.
    collect = student.collect_generations
    @wraps(collect)
    def collect_generations(cfg, output, tasks, store, checkpoints=None):
        if _can_restore(store):
            training = store.state.get("training", {})
            paths = checkpoints if checkpoints is not None else {"trained": training.get("selected_adapter_path", training.get("best_adapter_path"))}
            if isinstance(paths, dict):
                for value in paths.values():
                    if value is not None:
                        _prefix(store, value)
            _ensure(store, [item.get("path") for item in store.state.get("generation", {}).get("jobs", {}).values() if isinstance(item, dict)])
        return collect(cfg, output, tasks, store, checkpoints)
    change(student, "collect_generations", collect_generations)


def _install_runtime_and_publication(change):
    import v5_campaign as campaign
    import v5_stage_benchmark as benchmark
    import v5_gradient_evaluation as evaluation
    import v5_dataset_release as dataset
    import v5_gradient_study as study
    import v5_export as export

    render = campaign.renderer
    @wraps(render)
    def renderer(cfg, output):
        enabled = isinstance(cfg.get("selective_restore"), dict) and cfg["selective_restore"].get("schema") == TRANSPORT_SCHEMA
        store = _matching_store(cfg.get("output_dir")) if enabled else None
        if store is not None:
            _ensure(store, ["assets/three_0.160.0.module.js"])
        return render(cfg, output)
    change(campaign, "renderer", renderer)
    for module in (benchmark, evaluation):
        if getattr(module, "renderer", None) is render:
            change(module, "renderer", renderer)

    previews = campaign.preview_screen
    @wraps(previews)
    def preview_screen(cfg, output, store, judge, tasks):
        if not _can_restore(store):
            return previews(cfg, output, store, judge, tasks)
        tasks = list(tasks)
        reader = campaign.VerifiedArtifacts(store, output)
        prior = reader.json("curation/preview_index.json", {}, required=False)
        if isinstance(prior, dict):
            _ensure(store, [task.get("preview_path") for task in tasks if campaign.source_key(task) not in prior])
        # Only paths already named by the committed preview index receive
        # metadata replay. New scores and pending-operation cache checks keep
        # the ordinary payload reader even while this context is active.
        paths = {reader.relative(item["judge_path"]) for item in prior.values()
                 if isinstance(item, dict) and isinstance(item.get("judge_path"), str)} if isinstance(prior, dict) else set()
        context = {"store": store, "prior_judge_paths": paths, "reader": None}
        token = _PREVIEW_METADATA.set(context)
        try:
            result = previews(cfg, output, store, judge, tasks)
            if context["reader"] is not None:
                context["reader"].report("preview_decision_replay")
            return result
        finally:
            _PREVIEW_METADATA.reset(token)
    change(campaign, "preview_screen", preview_screen)

    publish = dataset.publish_dataset
    @wraps(publish)
    def publish_dataset(cfg, out, store, final=False):
        _activate(store)
        _missing_metadata(store, [dataset.BINDING_NAME])
        return publish(cfg, out, store, final)
    change(dataset, "publish_dataset", publish_dataset)

    publish_study = study.publish_evidence
    @wraps(publish_study)
    def publish_evidence(cfg, output, store, protocol_hash=None):
        _activate(store)
        _missing_metadata(store, [dataset.BINDING_NAME])
        return publish_study(cfg, output, store, protocol_hash)
    change(study, "publish_evidence", publish_evidence)

    def exporter_wrapper(original, phase):
        @wraps(original)
        def run(cfg, output, store):
            _activate(store)
            _prepare_export(store, phase)
            return original(cfg, output, store)
        return run
    change(export, "export_model", exporter_wrapper(export.export_model, "export"))
    change(export, "verify_export_and_publish", exporter_wrapper(export.verify_export_and_publish, "verify_export"))


def _install_anchor(change):
    import v5_resume_guard as guard

    anchor = guard._anchor_indices
    @wraps(anchor)
    def anchor_indices(store, state, remote_files):
        if not _can_restore(store):
            return anchor(store, state, remote_files)
        for name in guard.INDEX_FILES:
            item = state.get("files", {}).get(name)
            if item is None:
                raise guard.ResumeGuardError("The verified anchor lacks required recovery evidence: " + name)
            if item["size"] > guard.MAX_INDEX_BYTES:
                raise guard.ResumeGuardError("Historical recovery index exceeds its read bound: " + name)
        from v5_storage import _owned_path
        destination = _owned_path(Path(store.output).resolve(), "hub/selective_anchor/" + guard.ANCHOR_COMMIT, allow_directory=True)
        destination.mkdir(parents=True, exist_ok=True)
        _core().extract_at_state(store, state, remote_files, guard.ANCHOR_COMMIT,
                                 list(guard.INDEX_FILES), destination)
        return {name: guard._load_json(destination / name, name) for name in guard.INDEX_FILES}
    change(guard, "_anchor_indices", anchor_indices)

    verify = guard.verified_resume_inventory
    @wraps(verify)
    def verified_resume_inventory(config, output, store):
        _activate(store)
        if _can_restore(store):
            _ensure(store, guard.INDEX_FILES)
        result = verify(config, output, store)
        if _can_restore(store) and result.get("status") == "verified_existing_campaign":
            checks = result.setdefault("checks", {})
            checks["immutable_anchor_metadata_and_archives_verified"] = False
            checks["immutable_anchor_metadata_and_selected_members_verified"] = True
            result["artifact_transport"] = {"schema": SCHEMA,
                "verification_scope": "immutable_state_and_selected_member_size_sha256",
                "whole_archive_payload_sha256_claimed": False,
                "historical_checkpoint_weights_eagerly_downloaded": False}
        return result
    change(guard, "verified_resume_inventory", verified_resume_inventory)


class _Installation:
    def __init__(self, core_installation):
        self.changes = []
        self.core_installation = core_installation
        self.closed = False

    def change(self, owner, name, replacement):
        original = getattr(owner, name)
        self.changes.append((owner, name, original, replacement))
        setattr(owner, name, replacement)

    def __enter__(self):
        return self

    def close(self):
        global _INSTALLED, _ACTIVE_STORE
        if self.closed:
            return
        for owner, name, original, replacement in reversed(self.changes):
            if getattr(owner, name) is replacement:
                setattr(owner, name, original)
        self.closed = True
        if _INSTALLED is self:
            _INSTALLED = None
        _ACTIVE_STORE = None
        if hasattr(self.core_installation, "__exit__"):
            self.core_installation.__exit__(None, None, None)

    def __exit__(self, exc_type, exc, traceback):
        self.close()


def install():
    """Install process-wide hooks once; optional context use restores them."""
    global _INSTALLED
    if _INSTALLED is not None and not _INSTALLED.closed:
        return _INSTALLED
    installation = _Installation(_core().install())
    try:
        _install_readers(installation.change)
        _install_training(installation.change)
        _install_runtime_and_publication(installation.change)
        _install_anchor(installation.change)
    except BaseException:
        installation.close()
        raise
    _INSTALLED = installation
    return installation
