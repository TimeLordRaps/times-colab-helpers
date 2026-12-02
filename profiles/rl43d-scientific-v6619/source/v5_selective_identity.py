"""Preserve a study registered by an explicitly audited execution.

The immutable definition retains registration-time source provenance. Actual
execution provenance remains separate. Scientific source changes and any
storage/transport, fresh-reference batching or autotuning revision not explicitly pinned
below still fail the guard. Batching applies only to unfinished reference
curation, not to the already registered study or its frozen evaluation paths.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import re

SCHEMA = "rl43d-v5.1.1-audited-execution-study-compatibility.v5"
TRANSPORT_SCHEMA = "rl43d-v5.1.1-selective-restore.v1"
STORAGE_SCHEMA = "rl43d-v5.1.1-incremental-storage.v1"
RETENTION_SCHEMA = "rl43d-v5.1.1-checkpoint-retention.v1"
BATCH_SCHEMA = "rl43d-v5.1.1-reference-batch.v1"
AUTOTUNE_SCHEMA = "rl43d-v5.1.1-reference-autotune.v1"
HUB_TRANSPORT_SCHEMA = "rl43d-v5.1.1-hub-transport.v1"
LEGACY_SOURCES = {'v41_auth.py': '09886f810dcb21b87acffa3de6b3fafc0343b75714a38f1f0509d79bd2541342',
 'v4_generation.py': '192c89f1412a1bae7380fc23a97d6edf1bad72cc77363e6234e92ca1261d7e0a',
 'v4_render_judge.py': 'c0604a65062e1386f9d1bf05de1eed6f307710fcf9f778b9fa40a96ed8c1ee06',
 'v4_training.py': 'b5baff4296521e5307b509fc5ffa820313c0fb89f30f49b2d40b72c27f9ef0d8',
 'v5_campaign.py': '0daebc8e6362a5eeb03fb385edf89bbca51ee41965364b00a1a72a4332046993',
 'v5_config.py': '8debc90b28cfa17e744dac470b5e1af2c27a785f49b2d0a0e23e551a9b7d6f38',
 'v5_data.py': '42314d18bcf990713027dbc8cb23fd2cfbdcfa9959d000ede0b13e2ac881844a',
 'v5_dataset_release.py': '1abdc9235d763f7d18c6a87a7d774fc028468a5b0ff8736fd0a97434384ca2c1',
 'v5_durable_training.py': '280c5d546719375981da6442493c248a9d68583fa4da17ac698c2ae600b87f77',
 'v5_export.py': '1d02a2a542faa612eeab3bcc74b3611cc038e0478b1e3cb15e96c27e390cb959',
 'v5_generation.py': '2068abae1658f509814aeee7afccaeab47d62c6b75fbf17e0056aaf8255e6b53',
 'v5_gradient_evaluation.py': 'f9694b75b16e00ec42964692ae3a8f194d1788c2950f2a56b91735ab20751926',
 'v5_gradient_protocol.py': '6da041606bfb59402227f7fae6851f451d6286b4dc45aafd3a1bcd1a6937b308',
 'v5_gradient_student.py': 'dfbddf9037df52c58fb6a84e791f7985cb0992c3d0e362ce8263e3e77ff1613a',
 'v5_gradient_study.py': '75252429b52f348f1de327bbc8793e521215a7c6e84010d7fc608f428c38440c',
 'v5_hub.py': 'dee0e4ff659dae3edc50c8d09e6a241e07fe475e8c065b3d0b3d61231f3cd722',
 'v5_judge.py': '92ec988086cfea116ba93e52a5b06d4020020607caae2744f39d47bad3d93171',
 'v5_model_card.py': 'e82e66b973a0a793357e155446ecf8cf87c0c02cdf2cabf71c9260b83a8a88a4',
 'v5_native_kernels.py': '11b9c8c25c8dc532aec88a4a2fbf34d3bf4f83bd3dd9d40f090f4f783c5bd50e',
 'v5_notebook_support.py': '091a0b81c3f55d72388ab8d33314f0d837e4b9e8ac9b4e96ed5d5eba59649692',
 'v5_recovery.py': 'c9176955aae69056f53aab9301bd5e7e36c37e832ac851b0434e826fe7cc2436',
 'v5_release_generation.py': '542f98b2052c214ef6e050c095f4ed1d47b2709542c34db2fd0b55ffebc9f010',
 'v5_renderer.py': 'afebd56620aa004ddb76112c153816708dc86e62a7ee8811500e2e880c7fb0d3',
 'v5_resume_cache.py': '31f3064ad57bed44c47d8d576f6d3c893be8cade9e49c5c30fb5541301562afe',
 'v5_resume_export.py': '5550c114d7a69b89ee7ed6af7a35f34d3ec1be6655ddaea964f98c3bc8041b23',
 'v5_resume_guard.py': 'd370f858aced79f08f5d8fa4a73fec0a4212e1ddf0b9ec7255e108245a89fe61',
 'v5_runtime_assets.py': '50337082af78d346aa6cb020a5f3e0feec9d066ab96a072440a92dd4ac174ee3',
 'v5_stage_benchmark.py': 'db5730bdb2995cf89a76c956c2389ab15c31a20bef61e597386b95fc771a68bb',
 'v5_stage_training.py': 'b6594528c3cf0a920951c20543ff8c1f0aa23d728b4fa1ddcb5f6f81d51305bd',
 'v5_stage_workflow.py': 'ff89e84b28763953aca9af574faa40b6e46155e5b0f742cfa858e9034133e926',
 'v5_storage.py': '4dc6643247deca8aeac33a60e1ff84b1a3a16829feae26b3c4973200db234bb6',
 'v5_student.py': '59de4bea99650c664abf99ff69a3585162ee6182c76a9060f5792c95b83dc446',
 'v5_telemetry.py': 'fe9cf98e3f387a82c50b9bddd9804dbef269147439791c3147aa1f71367f3ebb'}
SELECTIVE_MODULES = frozenset({"v5_selective_restore.py", "v5_selective_access.py", "v5_selective_identity.py"})
STORAGE_MODULES = frozenset({"v5_incremental_storage.py", "v5_storage_compaction.py", "v5_checkpoint_retention.py"})
BATCH_MODULES = frozenset({"v5_reference_batch.py", "v5_reference_pipeline.py"})
AUTOTUNE_MODULES = frozenset({"v5_reference_autotune.py"})
HUB_TRANSPORT_MODULES = frozenset({"v5_hub_transport.py"})
TRANSPORT_MODULES = SELECTIVE_MODULES | STORAGE_MODULES | HUB_TRANSPORT_MODULES
NEW_MODULES = TRANSPORT_MODULES | BATCH_MODULES | AUTOTUNE_MODULES
EXECUTION_ONLY_MODULES = frozenset({"v5_stage_workflow.py", "v5_resume_guard.py"})
INDEX_READ_POLICY = {
    "module": "v5_resume_guard.py",
    "previous_maximum_logical_bytes": 512 * 1024**2,
    "maximum_logical_bytes": 2 * 1024**3,
    "size_checksum_json_and_continuity_checks_retained": True,
    "logical_content_truncated": False,
}
# Exact source map embedded in the first selective-restore notebook. Original
# scientific module bytes remain those of LEGACY_SOURCES; only these four transport
# modules differ. This is a release allowlist, not permission to migrate an
# arbitrary source map with similar filenames or unchanged settings.
PRIOR_SELECTIVE_SOURCES = {
    **LEGACY_SOURCES,
    "v5_stage_workflow.py": "d9c6cd7ad015de80a11b320bf3343c6267bd89cfd665c9ca06582c6bb143846b",
    "v5_selective_restore.py": "cee22bb3573068f0e260e8db7d6dd2cc67fe16c74ab9539cf99745024dd84b3e",
    "v5_selective_access.py": "537610011a563006aa28d564f70551a1f56203d760c3f7ebb9b4d59f499c2cee",
    "v5_selective_identity.py": "480aacf8b7c3ab563453d4aa12d0f202d9a9495bf17f14b846985406c6df3092",
}
# Exact source map of the delivered v2 notebook (notebook SHA-256
# 2bcda13db52e6d3af9e1df4631c8fe71058ff4198369a774d3f2d481ae43a490).
# Its SOURCE_HASHES and embedded source bytes agree; all original scientific modules
# are byte-identical to LEGACY_SOURCES. Only this complete release is allowed.
PRIOR_SELECTIVE_V2_SOURCES = {
    **LEGACY_SOURCES,
    "v5_stage_workflow.py": "2ea5972cafdba46e0a2921d487c314437d33ef29fea10bacc945821a59647f1d",
    "v5_selective_restore.py": "c642aafbd469dcd51d1269d2245edccdc98d1228f1ca3b42e9c14cc66a5be440",
    "v5_selective_access.py": "59069fbb04f01257c36c043e7260d75b2467e0b1fc5fa58e9839052210b92524",
    "v5_selective_identity.py": "3fe7bd02b893002a0e6b6d877d5e36123753f48b279ce4e42c9a56df284a8799",
}
# Exact source map of the delivered v3 notebook (notebook SHA-256
# 8c8a105a309ccf71078c94ac76b451a746afe623118d2276d5535361c44ca583).
# This map records the old guard with its 512 MiB index bound. The new bounded
# read allowance is an explicitly pinned execution change, never a rewrite of
# this registration-time definition or the outcomes produced under it.
PRIOR_SELECTIVE_V3_SOURCES = {
    **LEGACY_SOURCES,
    "v5_stage_workflow.py": "8550afc0e792869e8a7a76981d7921c713d5aba72d73ff123cb71124b339c5d9",
    "v5_selective_restore.py": "0432fbd441f2ad8a5c970128aef478acf3fb29c47a9280062ece6c14c46c8dd1",
    "v5_selective_access.py": "59069fbb04f01257c36c043e7260d75b2467e0b1fc5fa58e9839052210b92524",
    "v5_selective_identity.py": "0412f4ef1fa714958d5eb2ff110174c6759f06ce17537b5493fd0bc784aa7e1c",
}
# Exact 39-module source map verified from the delivered storage/frontend
# notebook (SHA-256 e06ab14cf5a134e1cf87d0ad6fc0389d970cd80e90a1b9bf367126ef0ed8ae87).
# The embedded source bytes and both source manifests matched before this
# release was edited. This named historical map never adopts current pins.
PRIOR_STORAGE_V4_SOURCES = {
    **LEGACY_SOURCES,
    "v5_stage_workflow.py": "ca1a59a3e1b43d46f0d57102334822a4aa27f0d109f84c01925cc706dc4805be",
    "v5_resume_guard.py": "fa4f25aa5751b78bdf52d4dd4f8e1de839b57a6611ec8764f8593df166e7a549",
    "v5_selective_restore.py": "0432fbd441f2ad8a5c970128aef478acf3fb29c47a9280062ece6c14c46c8dd1",
    "v5_selective_access.py": "59069fbb04f01257c36c043e7260d75b2467e0b1fc5fa58e9839052210b92524",
    "v5_selective_identity.py": "7733dfb262015b3ebca085b8519e00ac44fb1c92c5a9b59c829ff16764c60ffe",
    "v5_incremental_storage.py": "aa38b9c4c54ff82744af6918438d96af2070af24d4b8423af60022b832bbe50a",
    "v5_storage_compaction.py": "4084b034ffb9bfce55862da89a5be4c0e458d50a26b79b52e5274213e5303557",
    "v5_checkpoint_retention.py": "5486296ff20e42d2e4b7befdf5a74e0e270f07608ae76aaa8db65b7d16020fe3",
}
# Exact 41-module map from the first delivered fresh-reference batch notebook
# (SHA-256 bbaf56f3a24ecb74b1f9fe91ced5a569d0236265ac61480574e3bd275a723410).
# Both manifests and every embedded source byte were independently verified and
# snapshotted before the autotune revision. Prior 1/4/8-row execution evidence
# retains this original provenance; it is not relabeled as autotuned evidence.
PRIOR_REFERENCE_BATCH_V1_SOURCES = {
    **PRIOR_STORAGE_V4_SOURCES,
    "v5_stage_workflow.py": "16c7c06462f830ec9ac6be615b28c9917d53ae8ba4e3a728f94b42edd98d73b9",
    "v5_selective_identity.py": "37ba9cf0812392fe722d379bc9a92e388c09c49ce8202c416e0d0adcd42268f8",
    "v5_reference_batch.py": "0e739cf2e85945496c5640e286db43ac1b9e863ecdfce8824b02b7702f4d88e6",
    "v5_reference_pipeline.py": "904a79b53f7552b7bdd4186809594db50a8817ca732dde752a43bfea6a25149f",
}
# Exact 42-module source map of the delivered autotune notebook (SHA-256
# 776582aba272f5389d7fdf3541586a9b9dbc08930d4d1ffacf1ba0c3b42d7ff6).
# Its complete embedded sources and both manifests were verified and saved
# before the lazy historical-payload/Hub-transport revision. This prior map
# remains immutable even when current transport pins are refreshed.
PRIOR_REFERENCE_AUTOTUNE_V1_SOURCES = {
    **PRIOR_REFERENCE_BATCH_V1_SOURCES,
    "v5_stage_workflow.py": "bc6f270c8e223fa25a0c684ecb8ad2113bd702b143ba0eaafea7f0a5b9dcd55d",
    "v5_selective_identity.py": "81ed679460308205bfe9ddf83bd0fa7280e5a2107a006d8bfeeba7333bb92a48",
    "v5_reference_batch.py": "7149b01e434ffdb1b2f578c44d0593464e9bdf816b98cce82033fca0373c6457",
    "v5_reference_pipeline.py": "8420c628acd489e98be42edb5818a7bb2602103a480579f9eee129ea1595a3ce",
    "v5_reference_autotune.py": "a1a6ad2cfaabfcc25aca04017e1bbcf3d2038a8a4d181b0bf1ef69b8124563f6",
}
# Release pins, not user-configurable permissions. The builder verifies these.
CURRENT_TRANSPORT_HASHES = {'v5_stage_workflow.py': 'ac266d88a47f20a898ad5f1b7217d8dcd5f7cd3d4b89eec77a9806ea29447415',
 'v5_selective_restore.py': 'ea27f90eccc0447212ca8aa07c8ddd4a70b3c0bafa24b53c5c4636730ade3abb',
 'v5_selective_access.py': '85d67cb63064e0c22084c71f5021c563b6fc723e271488c64e1817adcd1a2997',
 'v5_resume_guard.py': 'fa4f25aa5751b78bdf52d4dd4f8e1de839b57a6611ec8764f8593df166e7a549',
 'v5_incremental_storage.py': 'aa38b9c4c54ff82744af6918438d96af2070af24d4b8423af60022b832bbe50a',
 'v5_storage_compaction.py': '4084b034ffb9bfce55862da89a5be4c0e458d50a26b79b52e5274213e5303557',
 'v5_checkpoint_retention.py': '5486296ff20e42d2e4b7befdf5a74e0e270f07608ae76aaa8db65b7d16020fe3',
 'v5_hub_transport.py': '0ccaf0916e8b83871341f64c1e3e4204f2b690b7b9f1f71f7d740d47997aeed2'}
# Kept separate because fresh-reference inference batching is not transport.
CURRENT_BATCH_HASHES = {
    "v5_reference_batch.py": "7149b01e434ffdb1b2f578c44d0593464e9bdf816b98cce82033fca0373c6457",
    "v5_reference_pipeline.py": "8420c628acd489e98be42edb5818a7bb2602103a480579f9eee129ea1595a3ce",
}
# Autotuning changes fresh inference execution and has its own audited pins.
CURRENT_AUTOTUNE_HASHES = {
    "v5_reference_autotune.py": "a1a6ad2cfaabfcc25aca04017e1bbcf3d2038a8a4d181b0bf1ef69b8124563f6",
}


def verify_release_pins(source_root=None):
    """Authoring/runtime gate: unreviewed execution bytes are incompatible."""
    root = Path(source_root or Path(__file__).parent).resolve()
    required = (EXECUTION_ONLY_MODULES | TRANSPORT_MODULES) - {"v5_selective_identity.py"}
    if set(CURRENT_TRANSPORT_HASHES) != required:
        raise RuntimeError("Storage execution compatibility has an incomplete source-pin set.")
    if set(CURRENT_BATCH_HASHES) != BATCH_MODULES:
        raise RuntimeError("Reference batch execution compatibility has an incomplete source-pin set.")
    if set(CURRENT_AUTOTUNE_HASHES) != AUTOTUNE_MODULES:
        raise RuntimeError("Reference autotune execution compatibility has an incomplete source-pin set.")
    for scope, pins in (("transport", CURRENT_TRANSPORT_HASHES), ("reference batch", CURRENT_BATCH_HASHES),
                        ("reference autotune", CURRENT_AUTOTUNE_HASHES)):
        for name, expected in pins.items():
            if not isinstance(expected, str) or re.fullmatch(r"[0-9a-f]{64}", expected) is None:
                raise RuntimeError("Audited execution compatibility has an unpinned " + scope + " source: " + name)
            path = root / name
            if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise RuntimeError("Audited execution compatibility does not cover these " + scope + " bytes: " + name)
    return True


def compatible_configuration(cfg, registered_sources, *, source_root=None):
    """Copy config only for the unchanged study-registration guard.

    Actual learner, evaluator and report workers retain the original config.
    """
    actual = cfg.get("source_hashes")
    if not isinstance(actual, dict) or not isinstance(registered_sources, dict):
        raise RuntimeError("Selective restore compatibility requires explicit source maps.")
    identical = registered_sources == actual
    if identical:
        registered_revision = "current-audited-execution"
    elif registered_sources == LEGACY_SOURCES:
        registered_revision = "pre-selective-restore"
    elif registered_sources == PRIOR_SELECTIVE_SOURCES:
        registered_revision = "selective-restore.v1"
    elif registered_sources == PRIOR_SELECTIVE_V2_SOURCES:
        registered_revision = "selective-restore.v2"
    elif registered_sources == PRIOR_SELECTIVE_V3_SOURCES:
        registered_revision = "selective-restore.v3"
    elif registered_sources == PRIOR_STORAGE_V4_SOURCES:
        registered_revision = "incremental-storage.v4"
    elif registered_sources == PRIOR_REFERENCE_BATCH_V1_SOURCES:
        registered_revision = "reference-batch.v1"
    elif registered_sources == PRIOR_REFERENCE_AUTOTUNE_V1_SOURCES:
        registered_revision = "reference-autotune.v1"
    else:
        raise RuntimeError("The registered study differs from the explicitly supported source definitions.")
    if set(actual) != set(LEGACY_SOURCES) | NEW_MODULES:
        raise RuntimeError("Selective restore compatibility cannot add, omit or rename other source modules.")
    for name, digest in LEGACY_SOURCES.items():
        if name not in EXECUTION_ONLY_MODULES and actual.get(name) != digest:
            raise RuntimeError("Scientific or training source changed; the saved study cannot be reused: " + name)
    verify_release_pins(source_root)
    for name, digest in {**CURRENT_TRANSPORT_HASHES, **CURRENT_BATCH_HASHES, **CURRENT_AUTOTUNE_HASHES}.items():
        if actual.get(name) != digest:
            raise RuntimeError("Current execution differs from the audited execution revision: " + name)
    root = Path(source_root or Path(__file__).parent).resolve()
    for name, digest in actual.items():
        if not isinstance(digest, str) or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
            raise RuntimeError("Invalid actual source digest: " + name)
        path = root / name
        if path.is_symlink() or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError("Actual execution source bytes disagree with their registered digest: " + name)
    execution_hash = cfg.get("execution_hash")
    if not isinstance(execution_hash, str) or re.fullmatch(r"[0-9a-f]{64}", execution_hash) is None:
        raise RuntimeError("Transport compatibility requires the actual immutable execution hash.")
    selective_protocol = cfg.get("selective_restore")
    if not isinstance(selective_protocol, dict) or selective_protocol.get("schema") != TRANSPORT_SCHEMA:
        raise RuntimeError("Selective restore requires its explicit versioned execution protocol.")
    hub_transport_protocol = cfg.get("hub_transport")
    if not isinstance(hub_transport_protocol, dict) or hub_transport_protocol.get("schema") != HUB_TRANSPORT_SCHEMA:
        raise RuntimeError("Hub transport requires its explicit versioned execution protocol.")
    storage_protocol = cfg.get("incremental_storage")
    if not isinstance(storage_protocol, dict) or storage_protocol.get("schema") != STORAGE_SCHEMA:
        raise RuntimeError("Storage compatibility requires its explicit versioned execution protocol.")
    retention_protocol = cfg.get("checkpoint_retention")
    if not isinstance(retention_protocol, dict) or retention_protocol.get("schema") != RETENTION_SCHEMA:
        raise RuntimeError("Checkpoint retention requires its explicit versioned execution protocol.")
    batch_protocol = cfg.get("reference_batch")
    if not isinstance(batch_protocol, dict) or batch_protocol.get("schema") != BATCH_SCHEMA:
        raise RuntimeError("Reference batching requires its explicit versioned execution protocol.")
    autotune_protocol = cfg.get("reference_autotune")
    if not isinstance(autotune_protocol, dict) or autotune_protocol.get("schema") != AUTOTUNE_SCHEMA:
        raise RuntimeError("Reference autotuning requires its explicit versioned execution protocol.")
    if identical:
        return cfg, None
    result = dict(cfg)
    result["source_hashes"] = copy.deepcopy(registered_sources)
    receipt = {
        "schema": SCHEMA, "execution_hash": execution_hash,
        "registered_source_revision": registered_revision,
        "registered_source_hashes": copy.deepcopy(registered_sources),
        "actual_execution_source_hashes": copy.deepcopy(actual),
        "changed_existing_modules": sorted(name for name, digest in registered_sources.items()
                                           if actual[name] != digest),
        "added_transport_modules": sorted(TRANSPORT_MODULES - set(registered_sources)),
        "added_hub_transport_modules": sorted(HUB_TRANSPORT_MODULES - set(registered_sources)),
        "added_reference_batch_modules": sorted(BATCH_MODULES - set(registered_sources)),
        "added_reference_autotune_modules": sorted(AUTOTUNE_MODULES - set(registered_sources)),
        "audited_transport_hashes": copy.deepcopy(CURRENT_TRANSPORT_HASHES),
        "audited_hub_transport_hashes": {name: CURRENT_TRANSPORT_HASHES[name] for name in sorted(HUB_TRANSPORT_MODULES)},
        "audited_reference_batch_hashes": copy.deepcopy(CURRENT_BATCH_HASHES),
        "audited_reference_autotune_hashes": copy.deepcopy(CURRENT_AUTOTUNE_HASHES),
        "storage_execution_protocol": copy.deepcopy(storage_protocol),
        "selective_restore_execution_protocol": copy.deepcopy(selective_protocol),
        "hub_transport_execution_protocol": copy.deepcopy(hub_transport_protocol),
        "checkpoint_retention_protocol": copy.deepcopy(retention_protocol),
        "reference_batch_execution_protocol": copy.deepcopy(batch_protocol),
        "reference_autotune_execution_protocol": copy.deepcopy(autotune_protocol),
        "reference_batch_scope": "Unfinished fresh-reference curation only; registered study generation and evaluation paths are unchanged.",
        "reference_batch_bitwise_equivalence_claimed": False,
        "reference_autotune_bitwise_equivalence_claimed": False,
        "cached_reference_judgment_provenance_rewritten": False,
        "historical_curation_verification": {
            "record_type": "Declared verification policy; observed replay counts belong to the per-session access report.",
            "decision_json_materialized_and_sha256_verified": True,
            "original_decision_and_repair_gates_replayed": True,
            "absent_historical_payload_scope": "Validated immutable-state descriptors and referenced hashes; payload bytes deferred until needed.",
            "all_historical_payloads_rehashed_during_resume": False,
            "present_historical_payloads_still_hashed": True,
            "pending_operation_and_publication_payload_checks_retained": True,
            "verified_cache_entries_reclassified_as_misses": False,
            "metadata_capsule_requested_schema": selective_protocol.get("curation_metadata_capsule"),
            "metadata_capsule_is_an_optional_exact_byte_transport_cache": True,
            "metadata_capsule_members_require_current_canonical_size_and_sha256_match": True,
            "metadata_capsule_replaces_canonical_evidence_authority": False,
        },
        "transport_only_change_claimed": False,
        "logical_index_read_policy": copy.deepcopy(INDEX_READ_POLICY),
        "declared_existing_execution_modules": sorted((EXECUTION_ONLY_MODULES | NEW_MODULES) & set(registered_sources)),
        "all_other_registered_modules_byte_identical": all(actual[name] == digest for name, digest in registered_sources.items()
                                                            if name not in EXECUTION_ONLY_MODULES | NEW_MODULES),
        "original_scientific_modules_byte_identical": True,
        "saved_protocol_and_outcomes_rewritten": False,
        "scope": "Versioned incremental persistence, compaction, ordinary-SFT checkpoint retirement, selective retrieval, logical-index bounds, metadata replay with deferred historical payload reads and an optional exact-byte metadata capsule, bounded Hub transport and separately identified fresh-reference inference batching with current-runtime capacity/throughput autotuning. Completed curation records retain original execution provenance and the registered gradient-study definition remains unchanged; training mathematics, search, rendering, evaluation paths and publication destinations remain fixed. Deferred historical payload descriptors are not described as fresh payload-byte verification. New autotuned curation outcomes are not claimed bitwise equivalent to previous serial or batched inference.",
        "provenance_interpretation": "The saved definition describes registration-time sources. Actual continuation sources are recorded here and in the campaign execution record.",
    }
    return result, receipt


def _record_compatibility(output, store, protocol_hash, record):
    from v5_campaign import VerifiedArtifacts
    from v5_storage import atomic_json, sha256, _owned_path
    if re.fullmatch(r"[0-9a-f]{64}", str(protocol_hash)) is None:
        raise RuntimeError("Invalid gradient study identity for transport compatibility.")
    name = "gradient_studies/" + protocol_hash + "/execution_compatibility/" + record["execution_hash"] + ".json"
    path = _owned_path(Path(output).resolve(), name, create_parents=True)
    prior = store.state.get("gradient_studies", {}).get(protocol_hash, {}).get("execution_compatibility", {}).get(record["execution_hash"])
    if prior is not None:
        if not isinstance(prior, dict) or prior.get("path") != name or re.fullmatch(r"[0-9a-f]{64}", str(prior.get("sha256"))) is None:
            raise RuntimeError("Transport compatibility receipt points to a different record.")
        existing = VerifiedArtifacts(store, output).json(name, expected_sha256=prior.get("sha256"))
        if existing != record:
            raise RuntimeError("Transport compatibility changed within one immutable execution.")
        return prior
    atomic_json(path, record)
    descriptor = {"path": name, "sha256": sha256(path)}
    receipt = store.save([path], {"gradient_studies": {protocol_hash: {
        "execution_compatibility": {record["execution_hash"]: descriptor}}}},
        "record audited execution continuation of immutable gradient study")
    if not isinstance(receipt, dict) or receipt.get("verified") is not True:
        raise RuntimeError("Transport compatibility provenance did not receive verified persistence.")
    return descriptor


def _wrapper(original_prepare):
    def prepare(cfg, output, store):
        transport = cfg.get("selective_restore")
        if not isinstance(transport, dict) or transport.get("schema") != TRANSPORT_SCHEMA:
            return original_prepare(cfg, output, store)
        prior_id = store.state.get("active_gradient_study")
        if not prior_id:
            return original_prepare(cfg, output, store)
        from v5_campaign import VerifiedArtifacts
        from v5_gradient_protocol import validate_manifest
        if re.fullmatch(r"[0-9a-f]{64}", str(prior_id)) is None:
            raise RuntimeError("Invalid registered gradient-study identity.")
        prior = store.state.get("gradient_studies", {}).get(prior_id, {})
        reader = VerifiedArtifacts(store, output)
        manifest = reader.json(prior["manifest_path"], expected_sha256=prior["manifest_sha256"])
        validate_manifest(manifest)
        if manifest.get("protocol_hash") != prior_id:
            raise RuntimeError("Registered study and immutable manifest identities disagree.")
        registration_cfg, record = compatible_configuration(cfg, manifest["definition"]["source_hashes"])
        result = original_prepare(registration_cfg, output, store)
        if record is not None:
            _record_compatibility(output, store, prior_id, {**record, "protocol_hash": prior_id,
                "manifest_path": prior["manifest_path"], "manifest_sha256": prior["manifest_sha256"]})
        return result
    prepare._selective_identity_wrapper = True
    prepare.__wrapped__ = original_prepare
    return prepare


def install():
    """Install once per process before entering any gradient study phase."""
    import v5_gradient_study as study
    if not getattr(study.prepare, "_selective_identity_wrapper", False):
        study.prepare = _wrapper(study.prepare)
    return True
