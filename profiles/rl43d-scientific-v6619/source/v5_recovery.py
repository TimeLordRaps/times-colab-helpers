"""Explicit transport-only compatibility with the completed V5.1 preview work.

The notebook verifies its actual embedded bytes before calling this module.
This wrapper keeps the original experiment identity only when every scientific
module matches the audited V5.1 source. Actual patched bytes have a separate
execution identity and remain the source hashes published for reproduction.
It neither downloads state nor authorizes unverified local/remote artifacts.
"""
from __future__ import annotations

from collections.abc import Mapping
import copy
import hashlib
import json
import re
from types import MappingProxyType

import v5_config


SCHEMA = 'rl43d-v5.1.1-persistence-recovery.v1'
PATCH_VERSION = 'v5.1.1'
RECOVERY_MODULE = 'v5_recovery.py'
OBSERVED_FAILED_CAMPAIGN_HASH = '940d7e73054926d2a7fe653e8920084897ea81d3da96c07cbe18e6ce1460c1d6'
ALLOWED_PATCH_MODULES = frozenset({'v5_hub.py', 'v5_storage.py', 'v5_notebook_support.py'})

# Extracted from the executed V5.1 notebook saved in Drive. These identify the
# experiment whose 4,146 preview assessments have a verified publication receipt.
BASELINE_SOURCE_HASHES = MappingProxyType({
    'v41_auth.py': '09886f810dcb21b87acffa3de6b3fafc0343b75714a38f1f0509d79bd2541342',
    'v4_generation.py': '192c89f1412a1bae7380fc23a97d6edf1bad72cc77363e6234e92ca1261d7e0a',
    'v4_render_judge.py': 'c0604a65062e1386f9d1bf05de1eed6f307710fcf9f778b9fa40a96ed8c1ee06',
    'v4_training.py': 'b5baff4296521e5307b509fc5ffa820313c0fb89f30f49b2d40b72c27f9ef0d8',
    'v5_campaign.py': '0daebc8e6362a5eeb03fb385edf89bbca51ee41965364b00a1a72a4332046993',
    'v5_config.py': '8debc90b28cfa17e744dac470b5e1af2c27a785f49b2d0a0e23e551a9b7d6f38',
    'v5_data.py': '42314d18bcf990713027dbc8cb23fd2cfbdcfa9959d000ede0b13e2ac881844a',
    'v5_dataset_release.py': '1abdc9235d763f7d18c6a87a7d774fc028468a5b0ff8736fd0a97434384ca2c1',
    'v5_export.py': '1d02a2a542faa612eeab3bcc74b3611cc038e0478b1e3cb15e96c27e390cb959',
    'v5_generation.py': '2068abae1658f509814aeee7afccaeab47d62c6b75fbf17e0056aaf8255e6b53',
    'v5_hub.py': 'b4e757da214e3962a8a3097aa921fb7087892d0fd6273c950a2308705394ecbe',
    'v5_judge.py': '92ec988086cfea116ba93e52a5b06d4020020607caae2744f39d47bad3d93171',
    'v5_model_card.py': 'e82e66b973a0a793357e155446ecf8cf87c0c02cdf2cabf71c9260b83a8a88a4',
    'v5_native_kernels.py': '11b9c8c25c8dc532aec88a4a2fbf34d3bf4f83bd3dd9d40f090f4f783c5bd50e',
    'v5_notebook_support.py': '5b26142db536dbd6b5ae264581a4c26d4bba257ecd28fd012b4f49be95043e55',
    'v5_release_generation.py': '542f98b2052c214ef6e050c095f4ed1d47b2709542c34db2fd0b55ffebc9f010',
    'v5_renderer.py': 'afebd56620aa004ddb76112c153816708dc86e62a7ee8811500e2e880c7fb0d3',
    'v5_runtime_assets.py': '50337082af78d346aa6cb020a5f3e0feec9d066ab96a072440a92dd4ac174ee3',
    'v5_storage.py': 'bc262bc29634d9798326467ecd424b2c6afd46ea81d82d001d62685e5284bb89',
    'v5_student.py': '59de4bea99650c664abf99ff69a3585162ee6182c76a9060f5792c95b83dc446',
    'v5_telemetry.py': 'fe9cf98e3f387a82c50b9bddd9804dbef269147439791c3147aa1f71367f3ebb',
})


class RecoveryCompatibilityError(ValueError):
    """The supplied code/configuration cannot reuse this compatibility policy."""


def _actual_sources(source_hashes):
    if not isinstance(source_hashes, Mapping) or any(not isinstance(name, str) for name in source_hashes):
        raise RecoveryCompatibilityError('Recovery requires the complete actual source-hash mapping.')
    actual = dict(source_hashes)
    expected = set(BASELINE_SOURCE_HASHES) | {RECOVERY_MODULE}
    missing, unexpected = expected - set(actual), set(actual) - expected
    if missing or unexpected:
        raise RecoveryCompatibilityError('Recovery source module set differs: missing=' +
            repr(sorted(missing)) + '; unexpected=' + repr(sorted(unexpected)))
    if any(not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None
           for digest in actual.values()):
        raise RecoveryCompatibilityError('Every actual source requires a lowercase SHA-256 digest.')
    changed = {name for name, digest in BASELINE_SOURCE_HASHES.items() if actual[name] != digest}
    forbidden = changed - ALLOWED_PATCH_MODULES
    if forbidden:
        raise RecoveryCompatibilityError('Scientific or configuration source changed; transport-only recovery refused: ' +
                                         ', '.join(sorted(forbidden)))
    return dict(sorted(actual.items())), sorted(changed)


def resolve_campaign(defaults, source_hashes, hardware, root, session_id, started_at_unix):
    """Resolve the experiment, then separately record its operational patch.

    Caller defaults are passed unchanged to the original identity function.
    A changed scientific default or precision therefore selects a different
    campaign; it cannot inherit the failed run's scores under its old identity.
    Only the persistence interval is overridden after identity calculation.
    """
    actual, changed = _actual_sources(source_hashes)
    if not isinstance(defaults, Mapping):
        raise RecoveryCompatibilityError('Recovery requires an experiment-defaults mapping.')
    reserved = {'source_hashes', 'experiment_source_hashes', 'execution_hash', 'recovery_patch', 'campaign_hash'}
    if reserved.intersection(defaults):
        raise RecoveryCompatibilityError('Experiment defaults cannot supply derived recovery identities or provenance.')
    original_sources = dict(BASELINE_SOURCE_HASHES)
    cfg = v5_config.resolve_campaign(copy.deepcopy(dict(defaults)), copy.deepcopy(original_sources),
        copy.deepcopy(hardware), root, session_id, started_at_unix)
    original_interval = cfg.get('reference_commit_every')
    if isinstance(original_interval, bool) or not isinstance(original_interval, int) or original_interval < 1:
        raise RecoveryCompatibilityError('The original reference persistence interval must be a positive integer.')
    overrides = {'reference_commit_every': {'experiment_value': original_interval, 'execution_value': 1,
        'reason': 'Persist each completed expensive reference decision before starting another.'}}
    execution_identity = {'schema': SCHEMA, 'patch_version': PATCH_VERSION,
        'campaign_hash': cfg['campaign_hash'], 'experiment_source_hashes': original_sources,
        'actual_source_hashes': actual, 'packages': copy.deepcopy(v5_config.PACKAGES),
        'operational_overrides': overrides}
    execution_hash = hashlib.sha256(json.dumps(execution_identity, sort_keys=True,
        separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()
    provenance = {**execution_identity, 'execution_hash': execution_hash,
        'scope': 'Explicit transport and persistence compatibility with the pinned V5.1 experiment sources.',
        'allowed_modified_modules': sorted(ALLOWED_PATCH_MODULES), 'changed_modules': changed,
        'added_modules': [RECOVERY_MODULE],
        'scientific_source_modules_unchanged': True, 'scientific_config_changed_by_recovery': False,
        'quality_sampling_and_teacher_budgets_changed_by_recovery': False,
        'session_work_may_differ_due_to_persistence_overhead': True,
        'experiment_identity_calculated_before_operational_overrides': True,
        'matched_failed_campaign_identity': cfg['campaign_hash'] == OBSERVED_FAILED_CAMPAIGN_HASH,
        'remote_state_verification_performed_by_this_module': False,
        'resume_requires_verified_campaign_state': True,
        'ownership_and_content_hash_checks_remain_required': True,
        'uncommitted_reference_decisions_may_repeat': True}
    cfg['reference_commit_every'] = 1
    cfg['source_hashes'] = copy.deepcopy(actual)
    cfg['experiment_source_hashes'] = copy.deepcopy(original_sources)
    cfg['execution_hash'] = execution_hash
    cfg['recovery_patch'] = copy.deepcopy(provenance)
    return cfg
