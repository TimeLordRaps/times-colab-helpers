"""Read-only full-checkpoint budget gate; unknown capacity is not success.

No deletion, history rewrite, visibility change, plan upgrade or purchased
storage. A measured planning bound is not an atomic server-side reservation.
"""
from __future__ import annotations
import json
from pathlib import Path
import time

REVISION = 'rl43d-complete-checkpoint-budget.v1'

class CheckpointStorageBlocked(RuntimeError):
    pass


def require_capacity(store, required_bytes, *, phase):
    if type(required_bytes) is not int or required_bytes < 0:
        raise ValueError('Whole-checkpoint requirement must be nonnegative bytes.')
    check = getattr(store, 'storage_preflight', None)
    if not callable(check):
        raise CheckpointStorageBlocked('A complete checkpoint cannot be uploaded without a storage budget check.')
    report = check(required_additional_bytes=required_bytes, phase=phase, enforce=True)
    # A repository-local or permission-denied calculation cannot establish
    # account-wide headroom, even when its own arithmetic is valid.
    ok = (isinstance(report, dict) and report.get('verified') is True
          and report.get('account_usage_observed') is True
          and report.get('enforced') is True
          and report.get('sufficient_declared_budget') is True)
    if not ok:
        raise CheckpointStorageBlocked(
            'CHECKPOINT STORAGE BLOCKED before new training or checkpoint-payload upload: '
            'account-wide usage and sufficient complete-checkpoint planning headroom were not established. '
            'No storage was deleted or purchased. Inspect storage_capacity_preflight.json. '
            f'required_additional_bytes={required_bytes}; phase={phase}; '
            f'account_usage_observed={report.get("account_usage_observed") if isinstance(report,dict) else None}; '
            f'sufficient_declared_budget={report.get("sufficient_declared_budget") if isinstance(report,dict) else None}.')
    print('[checkpoint storage] complete-checkpoint planning gate passed; '
          f'additional={required_bytes} bytes; this is not a live quota reservation.', flush=True)
    return report


def before_training(store):
    from v6_workflow import BASE_ID, BASE_REVISION
    from v5_hub import _field
    info = store.publisher.api.model_info(BASE_ID, revision=BASE_REVISION, files_metadata=True)
    parameters = _field(_field(info, 'safetensors', {}), 'total')
    weights = sum(int(_field(item,'size',0) or 0) for item in (_field(info,'siblings',[]) or [])
                  if str(_field(item,'rfilename','')).endswith('.safetensors'))
    if _field(info, 'sha') != BASE_REVISION or type(parameters) is not int or parameters <= 0 or weights <= 0:
        raise CheckpointStorageBlocked('Pinned model inventory cannot size the next full checkpoint.')
    estimate = weights+3*parameters+8*1024**3
    return require_capacity(store, estimate, phase='next_complete_native_checkpoint_before_model_load')


def before_checkpoint_upload(store, folder, manifest):
    # Includes ALL model shards, optimizer segments, RNG/buffer state and
    # metadata, not just the first transport chunk. Duplicate object savings
    # are deliberately not assumed. The local complete snapshot is preserved
    # when this gate refuses the upload.
    total = sum(item['size'] for item in manifest['files'].values())
    total += (Path(folder)/'checkpoint_manifest.json').stat().st_size
    return require_capacity(store, total, phase='entire_completed_native_checkpoint_before_first_payload')
