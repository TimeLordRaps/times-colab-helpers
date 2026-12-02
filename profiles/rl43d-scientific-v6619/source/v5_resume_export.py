"""Persist complete native exports before their phase can finish.

The original merge and fresh-reload implementations remain unchanged. Their
metadata saves are extended with private, bounded file staging. Completed
reload evidence may authorize publication of the exact same verified bytes;
it never claims a new runtime probe or bypasses the original Hub publisher.
"""
from __future__ import annotations

from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import re

import v5_export as export
import v5_student as student
from v5_storage import atomic_json, _owned_path, MAX_UNCOMPRESSED_BYTES


SCHEMA = "rl43d-v5.1.1-durable-native-export.v1"
STAGING_RECORD = "export/durable_export_staging.json"
MAX_FILE_BYTES = MAX_UNCOMPRESSED_BYTES - 2 * 1024**2


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False).encode()).hexdigest()


class _ExportCache:
    def __init__(self, cfg, output, store, save):
        self.cfg, self.output, self.store, self.save = cfg, Path(output).resolve(), store, save
        if Path(store.output).resolve() != self.output:
            raise RuntimeError("Export staging store belongs to a different campaign directory.")
        cache = cfg.get("hf_cache_repo_id")
        if not cache or cache == cfg.get("hf_repo_id") or getattr(getattr(store, "publisher", None), "repo_id", None) != cache:
            raise RuntimeError("Durable native exports require the configured separate private campaign cache.")
        if not isinstance(cfg.get("campaign_hash"), str) or not cfg["campaign_hash"]:
            raise RuntimeError("Durable native export requires the existing campaign identity.")

    def _contract(self, manifest):
        source = self.cfg.get("source_hashes", {}).get("v5_export.py")
        actual = student.file_sha256(Path(export.__file__))
        if source != actual:
            raise RuntimeError("Native export recovery requires the exact registered export implementation.")
        _, selection = export._selected_adapter(self.cfg, self.output, self.store)
        if any(manifest.get(key) != value for key, value in selection.items()):
            raise RuntimeError("Native export staging belongs to a different selected checkpoint.")
        if manifest.get("schema") != export.SCHEMA or manifest.get("model_path") != export.MODEL_DIR:
            raise RuntimeError("Native export staging has an unsupported manifest.")
        if manifest.get("merge_verification", {}).get("verified") is not True:
            raise RuntimeError("Native export staging requires completed merge verification.")
        if not isinstance(manifest.get("files"), dict) or not manifest["files"]:
            raise RuntimeError("Native export staging has no file inventory.")
        for name, item in manifest["files"].items():
            _owned_path(self.output / export.MODEL_DIR, name)
            if type(item.get("size")) is not int or not 0 < item["size"] <= MAX_FILE_BYTES:
                raise RuntimeError("A native export file exceeds the bounded per-file archive limit.")
            if not re.fullmatch(r"[0-9a-f]{64}", str(item.get("sha256", ""))):
                raise RuntimeError("Native export staging has an invalid file checksum.")
        return {"schema": SCHEMA, "campaign_hash": self.cfg["campaign_hash"],
            "export_source_sha256": source, "selection": selection,
            "manifest_sha256": student.file_sha256(self.output / export.MANIFEST),
            "files": copy.deepcopy(manifest["files"])}

    def _staged(self, name, descriptor):
        relative = export.MODEL_DIR + "/" + name
        current = self.store.state.get("files", {}).get(relative)
        if current is None:
            return False
        if any(current.get(key) != descriptor[key] for key in ("size", "sha256")):
            return False
        export.tracked_file(self.store, self.output, relative, expected_sha256=descriptor["sha256"])
        return True

    def _record(self, contract, names):
        return {"schema": SCHEMA, "contract": contract, "contract_hash": _hash(contract),
            "status": "complete" if set(names) == set(contract["files"]) else "staging",
            "staged_files": sorted(names), "full_model_publication_verified": False,
            "purpose": "Private recoverable export bytes; final model publication requires its own verified receipt."}

    def _valid_completed_record(self, contract):
        record = export._tracked_json(self.store, self.output, STAGING_RECORD, required=False)
        if record is None:
            return False
        if record.get("schema") != SCHEMA:
            raise RuntimeError("Durable native export record has an unsupported schema.")
        if record.get("contract") != contract:
            return False
        if record.get("contract_hash") != _hash(contract):
            raise RuntimeError("Durable native export record has a different contract checksum.")
        return record.get("status") == "complete" and set(record.get("staged_files", [])) == set(contract["files"]) \
            and all(self._staged(name, item) for name, item in contract["files"].items())

    def stage(self, paths=(), state_updates=None, label="durable native export"):
        manifest_path = self.output / export.MANIFEST
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        contract = self._contract(manifest)
        export._check_files(self.output / export.MODEL_DIR, contract["files"])
        if not state_updates and self._valid_completed_record(contract):
            print("[resume export] all complete native files already verified in the private cache", flush=True)
            return {"verified": True, "already_staged": True, "not_a_model_publication_receipt": True}
        staged = {name for name, item in contract["files"].items() if self._staged(name, item)}
        missing = [name for name in sorted(contract["files"], key=lambda name: (name.endswith(".safetensors"), name)) if name not in staged]
        # The evidence JSON changes when fresh reload succeeds. It is deliberately
        # staged as new metadata; unchanged tensor shards are not republished.
        for name in missing:
            if name.endswith(".safetensors"):
                previous = self.store.state.get("files", {}).get(export.MODEL_DIR + "/" + name)
                if previous is not None:
                    raise RuntimeError("A regenerated native shard differs from already verified bytes; refusing to overwrite it.")
        record_path = self.output / STAGING_RECORD
        # Reload changes this small file. Save it atomically with the updated
        # manifest/proof so a crash cannot leave a new manifest bound to the
        # previous evidence JSON while all of its tensor shards are intact.
        if export.EVIDENCE not in contract["files"]:
            raise RuntimeError("Native export manifest lacks its verification evidence file.")
        staged.add(export.EVIDENCE)
        missing = [name for name in missing if name != export.EVIDENCE]
        record = self._record(contract, staged)
        atomic_json(record_path, record)
        metadata_paths = list(paths) + [manifest_path, self.output / "export/merge_probe.json", record_path,
                                      self.output / export.MODEL_DIR / export.EVIDENCE]
        if (self.output / "export/reload_verification.json").is_file():
            metadata_paths.append(self.output / "export/reload_verification.json")
        metadata_paths = list(dict.fromkeys(Path(path) for path in metadata_paths))
        if any(not path.is_file() for path in metadata_paths):
            raise RuntimeError("Required native export evidence is missing before durable staging.")
        # Small files also use one-file commits below, avoiding an accidental
        # unbounded metadata bundle when tokenizer assets grow.
        if sum(path.stat().st_size for path in metadata_paths) >= 2 * 1024**2:
            raise RuntimeError("Native export staging metadata exceeds its reserved archive bound.")
        updates = copy.deepcopy(state_updates or {})
        updates["native_export_staging"] = {"schema": SCHEMA, "record_path": STAGING_RECORD,
            "contract_hash": _hash(contract), "status": record["status"], "file_count": len(contract["files"]),
            "staged_file_count": len(staged), "not_a_model_publication_receipt": True}
        receipt = self.save(metadata_paths, updates, label)
        student.verified_receipt(receipt)
        for name in missing:
            target = self.output / export.MODEL_DIR / name
            staged.add(name)
            record = self._record(contract, staged)
            atomic_json(record_path, record)
            receipt = self.save([target, record_path], {"native_export_staging": {
                "status": record["status"], "staged_file_count": len(staged)}},
                "stage native export file " + name)
            student.verified_receipt(receipt)
            if not self._staged(name, contract["files"][name]):
                raise RuntimeError("Native export file was not indexed by its verified cache save.")
        if not self._valid_completed_record(contract):
            raise RuntimeError("Native export staging did not finish with a verified complete inventory.")
        return receipt

    def intercepted_save(self, paths=(), state_updates=None, label="campaign progress"):
        native = (state_updates or {}).get("full_model_export", {})
        if native.get("status") in {"local_export_ready", "reload_verified_local"}:
            return self.stage(paths, state_updates, label)
        return self.save(paths, state_updates, label)

    def run_export(self, original, cfg, output, store):
        result = original(cfg, output, store)
        if result.get("status") == "completed" and not result.get("already_published"):
            self.stage()
        return result

    def _reusable_reload(self):
        state = self.store.state.get("full_model_export", {})
        if state.get("status") != "reload_verified_local" or state.get("fresh_reload_verified") is not True:
            return None
        manifest = export._read_manifest(self.output, self.store)
        if manifest is None:
            return None
        contract = self._contract(manifest)
        if not self._valid_completed_record(contract):
            return None
        verification = manifest.get("reload_verification", {})
        recorded = export._tracked_json(self.store, self.output, "export/reload_verification.json")
        if recorded.get("verification") != verification or state.get("reload_verification") != verification:
            raise RuntimeError("Cached native reload evidence disagrees with its verified manifest.")
        required = ("verified", "fresh_process", "native_config_preserved", "chat_template_preserved")
        if any(verification.get(key) is not True for key in required) or verification.get("requires_peft_to_load") is not False:
            raise RuntimeError("Cached native reload did not satisfy the original verification contract.")
        if verification.get("text_forward", {}).get("verified") is not True or verification.get("image_forward", {}).get("verified") is not True:
            raise RuntimeError("Cached native reload lacks verified text and image forwards.")
        merged = manifest.get("export_process", {})
        if (merged.get("session_id"), merged.get("pid")) == (verification.get("session_id"), verification.get("pid")):
            raise RuntimeError("Cached native reload was not independent of the merge process.")
        evidence = export._tracked_json(self.store, self.output, export.MODEL_DIR + "/" + export.EVIDENCE)
        if evidence.get("reload_verification") != verification:
            raise RuntimeError("Staged model evidence differs from its independent reload proof.")
        export.tracked_file(self.store, self.output, "export/merge_probe.json")
        export._check_files(self.output / export.MODEL_DIR, manifest["files"])
        return manifest

    def _publish_reloaded(self, manifest):
        """Use the same publisher, immutable receipt checks, and cache receipt."""
        verification = manifest["reload_verification"]
        metadata = {**{key: manifest[key] for key in ("selected_adapter_sha256", "selected_step", "base_model", "base_revision")},
            "artifact_kind": "complete_merged_model", "requires_peft_to_load": False,
            "merge_verification": manifest["merge_verification"], "reload_verification": verification,
            "template_sha256": manifest["template_sha256"],
            "export_manifest_sha256": student.file_sha256(self.output / export.MANIFEST)}
        receipt = self.store.model_publisher.publish_full_model(self.output / export.MODEL_DIR, metadata=metadata)
        student.verified_receipt(receipt)
        if not re.fullmatch(r"[0-9a-f]{40}|[0-9a-f]{64}", str(receipt.get("commit_sha", ""))):
            raise RuntimeError("Full-model publisher did not return an immutable commit.")
        if receipt.get("artifact_kind") != "complete_merged_model" or receipt.get("requires_peft_to_load") is not False:
            raise RuntimeError("Publisher did not verify a standalone complete model.")
        if receipt.get("repo_id") != self.cfg.get("hf_repo_id"):
            raise RuntimeError("Full model was published to an unexpected repository.")
        for name, item in manifest["files"].items():
            remote = receipt.get("files", {}).get(name, {})
            if any(remote.get(key) != item[key] for key in ("sha256", "size")):
                raise RuntimeError("Publication receipt does not cover the exact verified full-model bytes: " + name)
        atomic_json(self.output / export.RECEIPT, receipt)
        updates = {**self.store.state["full_model_export"], "status": "published", "receipt": receipt,
            "receipt_path": export.RECEIPT, "receipt_sha256": student.file_sha256(self.output / export.RECEIPT)}
        student.verified_receipt(self.save([self.output / export.RECEIPT], {"full_model_export": updates},
                                         "verified complete model publication receipt"))
        export.verified_full_receipt(self.cfg, self.output, self.store)
        return {"status": "completed", "receipt": receipt, "merge_verification": manifest["merge_verification"],
                "reload_verification": verification, "reused_verified_reload_evidence": True}

    def run_verify(self, original, cfg, output, store):
        if store.state.get("full_model_export", {}).get("status") == "published":
            return original(cfg, output, store)
        manifest = self._reusable_reload()
        if manifest is not None:
            print("[resume export] reusing verified independent reload evidence for identical native bytes", flush=True)
            return self._publish_reloaded(manifest)
        return original(cfg, output, store)


@contextmanager
def install_export_cache(cfg, output, store):
    """Wrap the original export/verify phase before it marks completion."""
    if getattr(store, "_durable_native_export_active", False):
        raise RuntimeError("A durable native-export context is already active.")
    original_save = store.save
    original_export, original_verify = export.export_model, export.verify_export_and_publish
    cache = _ExportCache(cfg, output, store, original_save)
    store._durable_native_export_active = True
    store.save = cache.intercepted_save
    export.export_model = lambda config, directory, current: cache.run_export(original_export, config, directory, current)
    export.verify_export_and_publish = lambda config, directory, current: cache.run_verify(original_verify, config, directory, current)
    try:
        yield cache
    finally:
        store.save = original_save
        export.export_model, export.verify_export_and_publish = original_export, original_verify
        store._durable_native_export_active = False
