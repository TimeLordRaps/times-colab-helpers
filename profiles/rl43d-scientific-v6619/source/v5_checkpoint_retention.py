"""Verified rolling retention of ordinary SFT checkpoints in this campaign.

Original receipts remain immutable. A separate availability ledger records
retired weights. Latest/best/selected weights, every benchmark milestone,
unknown consumers, anchors, and non-SFT checkpoints remain protected. The hook
runs only after the original coherent checkpoint is durably verified.

Deletion requires an explicitly authorized exclusive writer. The Hub object
endpoint has no parent-CAS argument: pre/post checks detect races and the
exclusive-writer requirement prevents concurrent publication. Nothing runs
on import. The planner performs no network operations.
"""
from __future__ import annotations
import copy
from functools import wraps
import hashlib
import json
from pathlib import Path
import re
import threading
import time
import v5_hub as hub
import v5_storage as storage

SCHEMA = "rl43d-v5.1.1-checkpoint-retention.v1"
AVAILABILITY_SCHEMA = "rl43d-v5.1.1-checkpoint-availability.v1"
AVAILABILITY_PATH = "storage/checkpoint_retention/availability.json"
SUPPORTED_REPO = "TimeLordRaps/rl43d-v5-cache-940d7e73054926d2"
SUPPORTED_CAMPAIGN = "940d7e73054926d2a7fe653e8920084897ea81d3da96c07cbe18e6ce1460c1d6"
ANCHOR = "8018f68989e72027f396b8e2f16b96436ab1c598"
WEIGHT_RE = re.compile(r"adapter_model(?:-\d{5}-of-\d{5})?\.safetensors")
ARCHIVE_RE = re.compile(r"campaign/chunks/[A-Za-z0-9][A-Za-z0-9_-]{0,127}\.zip")
SHA_RE = re.compile(r"[0-9a-f]{64}")
COMMIT_RE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}")
MAX_RECEIPTS = 16384
MAX_OBJECTS = 4096
_LOCK = threading.RLock()
_ORIGINALS = {}


def _serialized(call):
    @wraps(call)
    def invoke(*args, **kwargs):
        from v5_storage_compaction import _INSTALL_LOCK
        with _INSTALL_LOCK:
            return call(*args, **kwargs)
    return invoke


class CheckpointRetentionError(RuntimeError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def signature(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def _seal(value):
    result = copy.deepcopy(value)
    result["record_sha256"] = signature(result)
    return result


def _check_seal(value, kind):
    if (not isinstance(value, dict) or value.get("schema") != SCHEMA or value.get("kind") != kind or
            value.get("record_sha256") != signature({k: v for k, v in value.items() if k != "record_sha256"})):
        raise CheckpointRetentionError("Changed or unsupported checkpoint retention record: " + kind)
    return value


def _digest(value, label="checksum"):
    if not isinstance(value, str) or SHA_RE.fullmatch(value) is None:
        raise CheckpointRetentionError("Invalid retention " + label + ".")
    return value


def _commit(value):
    if not isinstance(value, str) or COMMIT_RE.fullmatch(value) is None:
        raise CheckpointRetentionError("An immutable retention commit is required.")
    return value


def _integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise CheckpointRetentionError("Invalid retention " + label + ".")
    return value


def _binding(cfg, state):
    if cfg.get("hf_cache_repo_id") != SUPPORTED_REPO or cfg.get("campaign_hash") != SUPPORTED_CAMPAIGN:
        raise CheckpointRetentionError("Checkpoint retirement is restricted to the explicitly authorized cache campaign.")
    if state.get("campaign_hash") != SUPPORTED_CAMPAIGN:
        raise CheckpointRetentionError("Checkpoint retirement state belongs to another campaign.")
    return SUPPORTED_REPO


def _require_resume_admitted(store):
    from v5_storage_compaction import resume_guard_pending
    if resume_guard_pending(store):
        raise CheckpointRetentionError('Verified campaign continuity must pass before checkpoint retention or publication can mutate the Hub.')


def _policy(cfg, *, execution=False):
    value = cfg.get("checkpoint_retention")
    if value is None: return None
    if not isinstance(value, dict) or value.get("schema") != SCHEMA or type(value.get("enabled")) is not bool:
        raise CheckpointRetentionError("Checkpoint retirement needs its explicit versioned execution policy.")
    maximum = value.get("maximum_objects_per_pass", 512)
    if type(maximum) is not int or not 1 <= maximum <= MAX_OBJECTS:
        raise CheckpointRetentionError("Checkpoint retirement object bound is invalid.")
    if execution and value["enabled"] and (value.get("authorized") is not True or value.get("exclusive_writer_confirmed") is not True):
        raise CheckpointRetentionError("Checkpoint retirement requires authorized cleanup and one confirmed exclusive writer.")
    return value


def receipt_id(receipt):
    return signature(receipt)


def adapter_digest(receipt):
    return signature({name: item["sha256"] for name, item in sorted(receipt["files"].items()) if WEIGHT_RE.fullmatch(name)})


def _ordinary_step(receipt):
    tag = receipt.get("tag")
    if receipt.get("stage") != "sft" or not isinstance(tag, str) or re.fullmatch(r"step_[0-9]{6,}", tag) is None: return None
    step = int(tag[5:])
    return step if step > 0 and tag == "step_" + f"{step:06d}" else None


def _receipt_map(cfg, receipts):
    if not isinstance(receipts, list) or len(receipts) > MAX_RECEIPTS:
        raise CheckpointRetentionError("Invalid or oversized checkpoint receipt ledger.")
    result = {}
    for receipt in receipts:
        if (not isinstance(receipt, dict) or receipt.get("verified") is not True or
                receipt.get("repo_id") != SUPPORTED_REPO or receipt.get("run_id") != cfg.get("run_id")):
            raise CheckpointRetentionError("Checkpoint ledger contains an unverified or foreign receipt.")
        _commit(receipt.get("commit_sha"))
        files = receipt.get("files")
        if not isinstance(files, dict) or not {"adapter_config.json", "adapter_model.safetensors"} <= set(files):
            raise CheckpointRetentionError("Checkpoint receipt lacks its exact adapter artifacts.")
        for name, item in files.items():
            if not storage.safe_member(name) or not isinstance(item, dict): raise CheckpointRetentionError("Invalid checkpoint receipt file.")
            _integer(item.get("size"), "receipt file size")
            _digest(item.get("sha256"))
        ident = receipt_id(receipt)
        if ident in result: raise CheckpointRetentionError("Duplicate immutable checkpoint receipt.")
        result[ident] = receipt
    return result


def empty_availability():
    return {"schema": AVAILABILITY_SCHEMA, "repo_id": SUPPORTED_REPO, "campaign_hash": SUPPORTED_CAMPAIGN, "receipts": {}}


def _availability(value, receipts):
    value = empty_availability() if value is None else value
    if (not isinstance(value, dict) or value.get("schema") != AVAILABILITY_SCHEMA or value.get("repo_id") != SUPPORTED_REPO or
            value.get("campaign_hash") != SUPPORTED_CAMPAIGN or not isinstance(value.get("receipts"), dict) or set(value["receipts"]) - set(receipts)):
        raise CheckpointRetentionError("Unknown checkpoint availability ledger or receipt dependency.")
    for ident, record in value["receipts"].items():
        receipt = receipts[ident]
        if (not isinstance(record, dict) or record.get("receipt_sha256") != ident or record.get("commit_sha") != receipt["commit_sha"] or
                record.get("adapter_sha256") != adapter_digest(receipt) or record.get("status") not in {"retirement_planned", "retired_verified"}):
            raise CheckpointRetentionError("Availability record changed its immutable checkpoint identity.")
        if _ordinary_step(receipt) is None: raise CheckpointRetentionError("Only ordinary SFT checkpoints can have retirement records.")
        _digest(record.get("plan_sha256"), "retirement plan")
        expected = sorted({v["sha256"] for k, v in receipt["files"].items() if WEIGHT_RE.fullmatch(k)})
        if record.get("weight_oids") != expected: raise CheckpointRetentionError("Availability record does not cover the exact checkpoint weights.")
        if record["status"] == "retired_verified": _digest(record.get("completion_sha256"), "retirement completion")
    return value


def retention_roots(cfg, state, receipts, availability=None):
    """Pure dependency closure; ambiguous checkpoint references stop retirement."""
    _binding(cfg, state)
    records = _receipt_map(cfg, receipts)
    ledger = _availability(availability, records)
    training = state.get("training", {})
    if not isinstance(training, dict): raise CheckpointRetentionError("Training state is invalid.")
    step = _integer(training.get("global_step", 0), "training step")
    reasons = {ident: set() for ident in records}
    by_value = {}
    for ident, receipt in records.items():
        for value in (ident, receipt["commit_sha"], adapter_digest(receipt),
                      *[v["sha256"] for k, v in receipt["files"].items() if WEIGHT_RE.fullmatch(k)]):
            by_value.setdefault(value, set()).add(ident)
        ordinary = _ordinary_step(receipt)
        if ordinary is None: reasons[ident].add("nonordinary_or_non_sft_checkpoint")
        elif ordinary >= step: reasons[ident].add("latest_or_future_step")
        for key in ("best_step", "selected_step"):
            selected = training.get(key, 0)
            _integer(selected, key)
            if selected > 0 and ordinary == selected: reasons[ident].add(key)
    nodes = [0]
    def visit(value, path=(), depth=0):
        nodes[0] += 1
        if depth > 80 or nodes[0] > 1000000: raise CheckpointRetentionError("Checkpoint dependencies exceed the audited traversal bound.")
        if isinstance(value, dict):
            if "files" in value and ("stage" in value or "verified" in value) and "commit_sha" in value:
                if value.get("repo_id") == SUPPORTED_REPO and receipt_id(value) not in records:
                    raise CheckpointRetentionError("An unknown checkpoint receipt dependency prevents retirement.")
            for key, item in value.items():
                if not path and key in {"files", "chunks", "checkpoint_retention"}: continue
                if key == "receipt" and item is not None and not isinstance(item, dict):
                    raise CheckpointRetentionError("An uninterpretable checkpoint receipt prevents retirement.")
                visit(item, path + (str(key),), depth + 1)
        elif isinstance(value, list):
            for i, item in enumerate(value): visit(item, path + (str(i),), depth + 1)
        elif isinstance(value, str):
            for ident in by_value.get(value, ()): reasons[ident].add("state_dependency:" + "/".join(path))
        elif value is not None and type(value) not in (int, float, bool):
            raise CheckpointRetentionError("Non-JSON checkpoint dependency prevents retirement.")
    visit(state)
    retired = {ident for ident, value in ledger["receipts"].items() if value["status"] == "retired_verified"}
    if any(reasons[ident] for ident in retired): raise CheckpointRetentionError("A required checkpoint was previously retired; no substitute weights will be used.")
    protected = {ident: sorted(values) for ident, values in reasons.items() if values}
    return {"protected_receipts": protected, "eligible_receipts": sorted(set(records) - set(protected) - retired),
            "retired_receipts": sorted(retired), "receipt_ledger_sha256": signature(receipts)}


def _read_tracked_json(store, name, *, required=True):
    entry = store.state.get("files", {}).get(name)
    if entry is None:
        if required: raise CheckpointRetentionError("Missing verified retention evidence: " + name)
        return None
    from v5_storage_compaction import _materialize
    _materialize(store, [name])
    path = storage._owned_path(store.output, name)
    if (not path.is_file() or path.is_symlink() or path.stat().st_size != entry["size"] or
            path.stat().st_size > storage.MAX_STATE_BYTES or storage.sha256(path) != entry["sha256"]):
        raise CheckpointRetentionError("Tracked retention evidence changed: " + name)
    return json.loads(path.read_text("utf-8"), object_pairs_hook=hub._unique_json_pairs)


def load_availability(store):
    value = _read_tracked_json(store, AVAILABILITY_PATH, required=False)
    declared = store.state.get("checkpoint_retention", {}).get("availability")
    if value is None:
        if declared is not None: raise CheckpointRetentionError("The availability ledger disappeared.")
        return empty_availability()
    if declared != {"path": AVAILABILITY_PATH, "sha256": store.state["files"][AVAILABILITY_PATH]["sha256"]}:
        raise CheckpointRetentionError("Availability ledger is not bound to the verified campaign state.")
    return value


def retained_checkpoint_receipts(store, receipts):
    """Archive-maintenance adapter: omit only verified, completed retirements."""
    ledger = load_availability(store)
    roots = retention_roots(store.config, store.state, receipts, ledger)
    if any(record['status'] == 'retirement_planned' for record in ledger['receipts'].values()):
        raise CheckpointRetentionError('Finish pending checkpoint retirement before archive maintenance.')
    # Completion metadata must itself be a retained, verified artifact.
    for key in roots['retired_receipts']:
        item = ledger['receipts'][key]
        registered = store.state.get('checkpoint_retention', {}).get('plans', {}).get(item['plan_sha256'])
        if not isinstance(registered, dict) or registered.get('status') != 'completed':
            raise CheckpointRetentionError('Retired weights lack a completed durable deletion plan.')
        completion = _read_tracked_json(store, registered['completion_path'])
        plan = _read_tracked_json(store, registered['path'])
        _check_seal(plan, 'checkpoint_retention_plan')
        _check_seal(completion, 'checkpoint_retention_completion')
        if (completion.get('verified') is not True or completion['record_sha256'] != item['completion_sha256'] or
                completion.get('plan_sha256') != item['plan_sha256'] or
                plan['record_sha256'] != item['plan_sha256'] or key not in plan.get('retiring_receipts', []) or
                completion.get('removed_objects') != plan.get('objects') or
                not set(item['weight_oids']) <= {obj['file_oid'] for obj in completion['removed_objects']
                    if obj.get('kind') == 'sft_weight' and any(s.get('receipt_sha256') == key for s in obj.get('sources', []))} or
                store.state['files'][registered['path']]['sha256'] != registered['sha256'] or
                store.state['files'][registered['completion_path']]['sha256'] != registered['completion_sha256']):
            raise CheckpointRetentionError('Checkpoint retirement completion evidence changed.')
    retired = set(roots['retired_receipts'])
    return [receipt for receipt in receipts if receipt_id(receipt) not in retired]


def verified_checkpoint_barrier(store, checkpoint_receipt, state_updates):
    """Verify the original writer's exact atomically committed resume payload.

    The pinned writer serializes optimizer/RNG plus full metadata into state.pt.
    The payload and companions are hash checked without loading a second full
    optimizer into host RAM. Remote verification is provided by the original
    campaign save and rechecked against the current HEAD before maintenance.
    """
    _binding(store.config, store.state)
    state = store.state
    training = state.get('training')
    proposed = (state_updates or {}).get('training')
    if (not isinstance(training, dict) or not isinstance(proposed, dict) or
            any(training.get(k) != v for k, v in proposed.items()) or training.get('global_step', 0) <= 0 or
            state.get('last_verified_checkpoint') != checkpoint_receipt):
        raise CheckpointRetentionError('No coherent newly verified training checkpoint was established.')
    if _read_tracked_json(store, 'training_resume/metadata.json') != training:
        raise CheckpointRetentionError('Optimizer/cursor metadata differs from the verified training state.')
    if (training.get('resume_state_path') != 'training_resume/state.pt' or
            training.get('latest_adapter_path') != 'training_resume/latest_adapter' or
            training.get('best_adapter_path') != 'training_resume/best_adapter'):
        raise CheckpointRetentionError('Unknown training resume paths prevent checkpoint retirement.')
    required = {'training_resume/state.pt', 'training_resume/metadata.json', 'training_resume/data_admission.json',
                'training_resume/steps.jsonl', training.get('report_path'),
                'hub/checkpoint_receipts.json', 'hub/latest_checkpoint_receipt.json'}
    for name in required:
        if not isinstance(name, str) or name not in state['files']:
            raise CheckpointRetentionError('The coherent resume set is incomplete.')
        item = state['files'][name]
        path = storage._owned_path(store.output, name)
        if (not path.is_file() or path.is_symlink() or path.stat().st_size != item['size'] or storage.sha256(path) != item['sha256']):
            raise CheckpointRetentionError('The just-published resume file changed: ' + name)
    if state['files']['training_resume/state.pt']['size'] <= 0:
        raise CheckpointRetentionError('Optimizer/RNG resume payload is empty.')
    for role in ('latest', 'best'):
        prefix = training[role + '_adapter_path'] + '/'
        names = {name for name in state['files'] if name.startswith(prefix)}
        weights = {}
        if prefix + 'adapter_config.json' not in names:
            raise CheckpointRetentionError('The coherent resume adapter lacks configuration.')
        for name in sorted(names):
            path = storage._owned_path(store.output, name)
            item = state['files'][name]
            if (not path.is_file() or path.is_symlink() or path.stat().st_size != item['size'] or storage.sha256(path) != item['sha256']):
                raise CheckpointRetentionError('The coherent resume adapter changed: ' + name)
            if WEIGHT_RE.fullmatch(name[len(prefix):]): weights[name[len(prefix):]] = item['sha256']
        if not weights or signature(weights) != training.get(role + '_adapter_sha256'):
            raise CheckpointRetentionError('The coherent resume adapter digest does not match training state.')
    receipts = _read_tracked_json(store, 'hub/checkpoint_receipts.json')
    records = _receipt_map(store.config, receipts)
    ident = receipt_id(checkpoint_receipt)
    if (ident not in records or _ordinary_step(checkpoint_receipt) != training['global_step'] or
            adapter_digest(checkpoint_receipt) != training['latest_adapter_sha256'] or
            _read_tracked_json(store, 'hub/latest_checkpoint_receipt.json') != checkpoint_receipt):
        raise CheckpointRetentionError('The published root adapter differs from the coherent resume checkpoint.')
    path = storage._owned_path(store.output, 'hub/campaign_receipt.json')
    if not path.is_file() or path.is_symlink() or path.stat().st_size > storage.MAX_STATE_BYTES:
        raise CheckpointRetentionError('A verified campaign-state publication receipt is required.')
    publication = json.loads(path.read_text('utf-8'), object_pairs_hook=hub._unique_json_pairs)
    if (publication.get('verified') is not True or publication.get('status') != 'CAMPAIGN_STATE_VERIFIED' or
            publication.get('repo_id') != SUPPORTED_REPO or publication.get('sequence') != state.get('sequence')):
        raise CheckpointRetentionError('Root weights alone do not establish a safely resumable checkpoint.')
    _commit(publication.get('commit_sha'))
    return {'schema': SCHEMA, 'checkpoint_receipt_sha256': ident,
            'checkpoint_commit_sha': checkpoint_receipt['commit_sha'], 'campaign_receipt': publication,
            'training_sha256': signature(training), 'state_sha256': signature(state),
            'receipt_ledger_sha256': signature(receipts), 'global_step': training['global_step'],
            'resume_payload_sha256': state['files']['training_resume/state.pt']['sha256']}


def inventory_retention(store, receipts, availability):
    """Authenticated closure; checkpoint roots include receipt files only."""
    import v5_storage_compaction as maintenance
    _binding(store.config, store.state)
    store._validate_state(store.state)
    roots = retention_roots(store.config, store.state, receipts, availability)
    info = store.publisher._latest()
    revision, tree = maintenance._tree(info, SUPPORTED_REPO)
    store.assert_current_remote_state(info)
    refs = maintenance._refs(store.publisher.api, SUPPORTED_REPO)
    if refs.get('refs/heads/main') != revision:
        raise CheckpointRetentionError('Main changed during checkpoint retention inventory.')
    current = maintenance.required_remote_objects(store.state)
    maintenance._match_required(tree, current)
    protected = {item['file_oid'] for name, item in tree.items() if item['file_oid'] and
                 (ARCHIVE_RE.fullmatch(name) is None or name in current)}
    fixed = {}
    wanted = {ANCHOR: {'anchor'}}
    for name, commit in refs.items():
        if name != 'refs/heads/main': wanted.setdefault(commit, set()).add(name)
    for commit, kinds in sorted(wanted.items()):
        root_info = store.publisher.api.repo_info(repo_id=SUPPORTED_REPO, repo_type='model', revision=commit, files_metadata=True)
        _, root_tree = maintenance._tree(root_info, SUPPORTED_REPO, commit)
        if any(kind != 'anchor' for kind in kinds):
            selected = root_tree
        else:
            historical = maintenance._state_at(store, root_info, root_tree)
            required = maintenance.required_remote_objects(historical)
            maintenance._match_required(root_tree, required)
            selected = {name: item for name, item in root_tree.items() if name in required or ARCHIVE_RE.fullmatch(name) is None}
        fixed[commit] = {'kinds': sorted(kinds), 'objects': selected}
        protected.update(item['file_oid'] for item in selected.values() if item['file_oid'])
    records = _receipt_map(store.config, receipts)
    checkpoint_objects, trees = {}, {}
    for ident, receipt in records.items():
        if ident in roots['retired_receipts']: continue
        commit = receipt['commit_sha']
        if commit not in trees:
            checkpoint_info = store.publisher.api.repo_info(repo_id=SUPPORTED_REPO, repo_type='model', revision=commit, files_metadata=True)
            _, trees[commit] = maintenance._tree(checkpoint_info, SUPPORTED_REPO, commit)
        observed = {}
        for name, expected in receipt['files'].items():
            actual = trees[commit].get(name)
            if actual is None or actual['size'] != expected['size'] or (actual['file_oid'] is not None and actual['file_oid'] != expected['sha256']):
                raise CheckpointRetentionError('Historical checkpoint file changed: ' + name)
            if WEIGHT_RE.fullmatch(name) and actual['file_oid'] != expected['sha256']:
                raise CheckpointRetentionError('Checkpoint weights need exact authenticated LFS identities.')
            observed[name] = actual
            if actual['file_oid'] and (ident in roots['protected_receipts'] or not WEIGHT_RE.fullmatch(name)):
                protected.add(actual['file_oid'])
        checkpoint_objects[ident] = observed
    obsolete = {name: item for name, item in tree.items() if ARCHIVE_RE.fullmatch(name) and
                name not in current and item['file_oid'] and item['file_oid'] not in protected}
    return _seal({'schema': SCHEMA, 'kind': 'checkpoint_retention_inventory', 'repo_id': SUPPORTED_REPO,
        'campaign_hash': SUPPORTED_CAMPAIGN, 'base_commit': revision, 'refs': refs,
        'state_sha256': signature(store.state), 'receipt_ledger_sha256': signature(receipts),
        'retention_roots': roots, 'anchor_commits': [ANCHOR], 'fixed_roots': fixed,
        'head_tree': tree, 'current_objects': current, 'protected_oids': sorted(protected),
        'checkpoint_objects': checkpoint_objects, 'obsolete_archives': obsolete})


def plan_retention(cfg, state, receipts, inventory, availability=None, *, maximum_objects=None):
    """Pure bounded plan from authenticated metadata; does not delete anything."""
    _binding(cfg, state)
    _check_seal(inventory, 'checkpoint_retention_inventory')
    roots = retention_roots(cfg, state, receipts, availability)
    if (inventory.get('repo_id') != SUPPORTED_REPO or inventory.get('campaign_hash') != SUPPORTED_CAMPAIGN or
            inventory.get('state_sha256') != signature(state) or inventory.get('receipt_ledger_sha256') != signature(receipts) or
            inventory.get('retention_roots') != roots or inventory.get('anchor_commits') != [ANCHOR] or
            ANCHOR not in inventory.get('fixed_roots', {}) or inventory.get('refs', {}).get('refs/heads/main') != inventory.get('base_commit')):
        raise CheckpointRetentionError('Checkpoint retention inventory has stale or incomplete dependencies.')
    _commit(inventory['base_commit'])
    maximum = maximum_objects if maximum_objects is not None else (_policy(cfg) or {}).get('maximum_objects_per_pass', 512)
    if type(maximum) is not int or not 1 <= maximum <= MAX_OBJECTS:
        raise CheckpointRetentionError('Invalid checkpoint retention plan bound.')
    protected = {_digest(oid) for oid in inventory['protected_oids']}
    records = _receipt_map(cfg, receipts)
    objects = {}
    for ident in roots['eligible_receipts']:
        receipt = records[ident]
        if _ordinary_step(receipt) is None: raise CheckpointRetentionError('Only exact ordinary SFT checkpoint tags authorize weight retirement.')
        observed = inventory['checkpoint_objects'].get(ident)
        if not isinstance(observed, dict): raise CheckpointRetentionError('Missing immutable checkpoint object evidence.')
        for name, expected in receipt['files'].items():
            if not WEIGHT_RE.fullmatch(name): continue
            actual = observed.get(name)
            if not isinstance(actual, dict) or actual.get('file_oid') != expected['sha256'] or actual.get('size') != expected['size']:
                raise CheckpointRetentionError('Weight retirement must use exact receipt-bound LFS hashes and sizes.')
            oid = expected['sha256']
            if oid in protected: continue
            record = objects.setdefault(oid, {'kind': 'sft_weight', 'file_oid': oid, 'size': expected['size'], 'sources': []})
            if record['kind'] != 'sft_weight' or record['size'] != expected['size']:
                raise CheckpointRetentionError('Conflicting object identities prevent checkpoint retirement.')
            record['sources'].append({'receipt_sha256': ident, 'commit_sha': receipt['commit_sha'], 'path': name})
    for name, item in inventory['obsolete_archives'].items():
        if (ARCHIVE_RE.fullmatch(name) is None or item != inventory['head_tree'].get(name) or
                name in inventory['current_objects'] or item['file_oid'] in protected):
            raise CheckpointRetentionError('Archive retirement is not unreferenced current metadata.')
        oid = _digest(item['file_oid'])
        record = objects.setdefault(oid, {'kind': 'campaign_archive', 'file_oid': oid, 'size': item['size'], 'sources': []})
        if record['kind'] != 'campaign_archive' or record['size'] != item['size']:
            raise CheckpointRetentionError('Ambiguous archive object aliases prevent retirement.')
        record['sources'].append({'commit_sha': inventory['base_commit'], 'path': name})
    ordered = sorted(objects.values(), key=lambda item: (item['kind'] != 'sft_weight', -item['size'], item['file_oid']))
    selected = ordered[:maximum]
    selected_oids = {item['file_oid'] for item in selected}
    retiring = []
    for ident in roots['eligible_receipts']:
        weight_oids = {v['sha256'] for k, v in records[ident]['files'].items() if WEIGHT_RE.fullmatch(k)}
        if weight_oids <= selected_oids: retiring.append(ident)
    permitted = {v['sha256'] for ident in retiring for k, v in records[ident]['files'].items() if WEIGHT_RE.fullmatch(k)}
    selected = [item for item in selected if item['kind'] == 'campaign_archive' or item['file_oid'] in permitted]
    return _seal({'schema': SCHEMA, 'kind': 'checkpoint_retention_plan', 'repo_id': SUPPORTED_REPO,
        'campaign_hash': SUPPORTED_CAMPAIGN, 'base_commit': inventory['base_commit'],
        'state_sha256': inventory['state_sha256'], 'training_sha256': signature(state.get('training', {})),
        'receipt_ledger_sha256': signature(receipts), 'anchor_commits': [ANCHOR], 'refs': inventory['refs'],
        'protected_receipts': roots['protected_receipts'], 'retiring_receipts': sorted(retiring),
        'objects': selected, 'planned_bytes': sum(item['size'] for item in selected),
        'omitted_object_count': len(ordered) - len(selected), 'history_rewritten': False, 'original_receipts_modified': False})


def _fresh(store, inventory):
    import v5_storage_compaction as maintenance
    _check_seal(inventory, 'checkpoint_retention_inventory')
    if signature(store.state) != inventory['state_sha256']:
        raise CheckpointRetentionError('Campaign changed during checkpoint retirement.')
    info = store.publisher._latest()
    _, tree = maintenance._tree(info, SUPPORTED_REPO, inventory['base_commit'])
    store.assert_current_remote_state(info)
    if tree != inventory['head_tree'] or maintenance._refs(store.publisher.api, SUPPORTED_REPO) != inventory['refs']:
        raise CheckpointRetentionError('Repository files or refs changed during checkpoint retirement.')
    return info


def _save_ledger(store, ledger, paths, updates, label):
    _require_resume_admitted(store)
    storage.atomic_json(store.output / AVAILABILITY_PATH, ledger)
    descriptor = {'path': AVAILABILITY_PATH, 'sha256': storage.sha256(store.output / AVAILABILITY_PATH)}
    receipt = store.save([*paths, store.output / AVAILABILITY_PATH],
                         {'checkpoint_retention': {'schema': SCHEMA, 'availability': descriptor, **updates}}, label)
    if not isinstance(receipt, dict) or receipt.get('verified') is not True or receipt.get('repo_id') != SUPPORTED_REPO:
        raise CheckpointRetentionError('Retention evidence did not receive verified durable persistence.')
    return receipt


def _prepare_plan(store, plan, receipts, ledger):
    _require_resume_admitted(store)
    _check_seal(plan, 'checkpoint_retention_plan')
    ident = plan['record_sha256']
    relative = 'storage/checkpoint_retention/plans/' + ident + '.json'
    path = store.output / relative
    storage.atomic_json(path, plan)
    next_ledger = copy.deepcopy(ledger)
    records = _receipt_map(store.config, receipts)
    for key in plan['retiring_receipts']:
        receipt = records[key]
        next_ledger['receipts'][key] = {'receipt_sha256': key, 'commit_sha': receipt['commit_sha'],
            'adapter_sha256': adapter_digest(receipt), 'status': 'retirement_planned', 'plan_sha256': ident,
            'weight_oids': sorted({v['sha256'] for k, v in receipt['files'].items() if WEIGHT_RE.fullmatch(k)})}
    _save_ledger(store, next_ledger, [path], {'plans': {ident: {'path': relative,
        'sha256': storage.sha256(path), 'status': 'planned'}}}, 'verified checkpoint retirement intent')
    return next_ledger


def _execute_plan(store, plan, receipts, ledger, *, operation_factory=None):
    """Recheck exact OIDs and current dependencies, then perform bounded cleanup."""
    import v5_storage_compaction as maintenance
    _require_resume_admitted(store)
    policy = _policy(store.config, execution=True)
    if not policy or not policy['enabled']:
        raise CheckpointRetentionError('Checkpoint retirement execution is disabled.')
    _check_seal(plan, 'checkpoint_retention_plan')
    if plan.get('repo_id') != SUPPORTED_REPO or plan.get('campaign_hash') != SUPPORTED_CAMPAIGN:
        raise CheckpointRetentionError('Checkpoint retirement plan has a foreign binding.')
    ident = plan['record_sha256']
    registered = store.state.get('checkpoint_retention', {}).get('plans', {}).get(ident)
    if not isinstance(registered, dict) or registered.get('status') != 'planned':
        raise CheckpointRetentionError('No verified durable deletion intent exists for this plan.')
    if _read_tracked_json(store, registered['path']) != plan or store.state['files'][registered['path']]['sha256'] != registered['sha256']:
        raise CheckpointRetentionError('Durable deletion intent differs from the requested plan.')
    if receipts != _read_tracked_json(store, 'hub/checkpoint_receipts.json') or ledger != load_availability(store):
        raise CheckpointRetentionError('Deletion inputs differ from the verified receipt or availability ledger.')
    current = inventory_retention(store, receipts, ledger)
    if {k: v for k, v in current['refs'].items() if k != 'refs/heads/main'} != {k: v for k, v in plan['refs'].items() if k != 'refs/heads/main'}:
        raise CheckpointRetentionError('Retained refs changed since the checkpoint retirement intent.')
    roots = current['retention_roots']
    if set(plan['retiring_receipts']) - set(roots['eligible_receipts']):
        raise CheckpointRetentionError('A planned checkpoint acquired a required or unknown consumer.')
    records = _receipt_map(store.config, receipts)
    expected_weights = {v['sha256'] for key in plan['retiring_receipts']
                        for name, v in records[key]['files'].items() if WEIGHT_RE.fullmatch(name)}
    if expected_weights != {item.get('file_oid') for item in plan['objects'] if item.get('kind') == 'sft_weight'}:
        raise CheckpointRetentionError('Retirement plan must contain every exact weight object for each retired receipt.')
    for key in plan['retiring_receipts']:
        intent = ledger['receipts'].get(key)
        if not isinstance(intent, dict) or intent.get('status') != 'retirement_planned' or intent.get('plan_sha256') != ident:
            raise CheckpointRetentionError('Each retired checkpoint requires its matching durable availability intent.')
    original_trees = {}
    seen, archive_paths = set(), []
    for item in plan['objects']:
        oid = _digest(item.get('file_oid'))
        _integer(item.get('size'), 'retirement object size', 1)
        if oid in seen or oid in current['protected_oids'] or not isinstance(item.get('sources'), list) or not item['sources']:
            raise CheckpointRetentionError('Retirement object is duplicated, required, or lacks source evidence.')
        seen.add(oid)
        if item.get('kind') not in {'sft_weight', 'campaign_archive'}:
            raise CheckpointRetentionError('Unknown retirement object kind.')
        for source in item['sources']:
            name, commit = source.get('path'), _commit(source.get('commit_sha'))
            if item['kind'] == 'sft_weight':
                key = source.get('receipt_sha256')
                receipt = records.get(key)
                if (key not in plan['retiring_receipts'] or receipt is None or _ordinary_step(receipt) is None or
                        receipt['commit_sha'] != commit or not isinstance(name, str) or WEIGHT_RE.fullmatch(name) is None or
                        receipt['files'].get(name, {}).get('size') != item['size'] or
                        receipt['files'].get(name, {}).get('sha256') != oid):
                    raise CheckpointRetentionError('Weight deletion is not an exact superseded ordinary-SFT receipt object.')
                actual = current['checkpoint_objects'][key].get(name)
            else:
                if not isinstance(name, str) or ARCHIVE_RE.fullmatch(name) is None:
                    raise CheckpointRetentionError('Only unreferenced campaign archive paths may be removed.')
                if commit not in original_trees:
                    info = store.publisher.api.repo_info(repo_id=SUPPORTED_REPO, repo_type='model', revision=commit, files_metadata=True)
                    _, original_trees[commit] = maintenance._tree(info, SUPPORTED_REPO, commit)
                actual = original_trees[commit].get(name)
                if name in current['head_tree']:
                    if current['head_tree'][name] != actual:
                        raise CheckpointRetentionError('An archive pointer changed after the retirement intent.')
                    archive_paths.append(name)
            if not isinstance(actual, dict) or actual.get('file_oid') != oid or actual.get('size') != item['size']:
                raise CheckpointRetentionError('Retirement source does not authenticate the exact object hash and size.')
    if len(seen) > MAX_OBJECTS: raise CheckpointRetentionError('Retirement plan exceeds the bounded deletion size.')
    if operation_factory is None and archive_paths:
        from huggingface_hub import CommitOperationDelete
        operation_factory = CommitOperationDelete
    for offset in range(0, len(set(archive_paths)), 100):
        names = sorted(set(archive_paths))[offset:offset + 100]
        _fresh(store, current)
        expected = {name: item for name, item in current['head_tree'].items() if name not in names}
        error = None
        try:
            store.publisher.api.create_commit(repo_id=SUPPORTED_REPO, repo_type='model',
                operations=[operation_factory(path_in_repo=name) for name in names],
                commit_message='Retire superseded verified SFT archive pointers', parent_commit=current['base_commit'])
        except Exception as exc:
            error = exc
        info = store.publisher._latest()
        revision, observed = maintenance._tree(info, SUPPORTED_REPO)
        store.assert_current_remote_state(info)
        refs = maintenance._refs(store.publisher.api, SUPPORTED_REPO)
        if observed != expected or refs != {**current['refs'], 'refs/heads/main': revision}:
            raise CheckpointRetentionError('Archive pointer removal was not verified; original intent remains resumable.') from error
        current = inventory_retention(store, receipts, ledger)
    retained = set(current['protected_oids']) | {item['file_oid'] for item in current['head_tree'].values() if item['file_oid']}
    if seen & retained: raise CheckpointRetentionError('A retirement object is still reachable from retained evidence.')
    before = maintenance._lfs_inventory(store.publisher.api, SUPPORTED_REPO)
    if not retained <= set(before): raise CheckpointRetentionError('Required objects are already absent; checkpoint retirement stopped.')
    known = {item['file_oid']: item for item in plan['objects']}
    present = []
    for oid in sorted(seen):
        if oid not in before: continue  # replay of a verified durable intent
        if hub._field(before[oid], 'size') != known[oid]['size']:
            raise CheckpointRetentionError('LFS inventory size differs from the authenticated deletion object.')
        present.append(before[oid])
    for offset in range(0, len(present), 100):
        _fresh(store, current)
        error = None
        try:
            store.publisher.api.permanently_delete_lfs_files(repo_id=SUPPORTED_REPO,
                lfs_files=present[offset:offset + 100], rewrite_history=False, repo_type='model')
        except Exception as exc:
            error = exc
        _fresh(store, current)
        observed = maintenance._lfs_inventory(store.publisher.api, SUPPORTED_REPO)
        if not retained <= set(observed):
            raise CheckpointRetentionError('A required object disappeared during retirement.') from error
        if any(hub._field(item, 'file_oid') in observed for item in present[offset:offset + 100]):
            raise CheckpointRetentionError('Retirement did not complete; the checkpoint and durable deletion intent remain resumable.') from error
    after = maintenance._lfs_inventory(store.publisher.api, SUPPORTED_REPO)
    _fresh(store, current)
    if seen & set(after) or not retained <= set(after):
        raise CheckpointRetentionError('Checkpoint retirement completion could not be verified.')
    completion = _seal({'schema': SCHEMA, 'kind': 'checkpoint_retention_completion', 'verified': True,
        'repo_id': SUPPORTED_REPO, 'campaign_hash': SUPPORTED_CAMPAIGN, 'plan_sha256': ident,
        'commit_sha': current['base_commit'], 'removed_objects': plan['objects'],
        'removed_object_bytes': sum(item['size'] for item in plan['objects']), 'already_absent_objects': len(seen - set(before)),
        'protected_objects_present': len(retained), 'original_receipts_modified': False, 'history_rewritten': False,
        'quota_change_measured': False, 'verified_at_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())})
    path = store.output / ('storage/checkpoint_retention/completions/' + ident + '.json')
    storage.atomic_json(path, completion)
    next_ledger = copy.deepcopy(ledger)
    for key in plan['retiring_receipts']:
        prior = next_ledger['receipts'].get(key)
        if not isinstance(prior, dict) or prior.get('plan_sha256') != ident:
            raise CheckpointRetentionError('Retirement availability intent changed before completion.')
        prior.update(status='retired_verified', completion_sha256=completion['record_sha256'])
    _save_ledger(store, next_ledger, [path], {'plans': {ident: {**registered, 'status': 'completed',
        'completion_path': path.relative_to(store.output).as_posix(), 'completion_sha256': storage.sha256(path)}},
        'last_completion': completion}, 'verified superseded SFT checkpoint retirement')
    return completion


def _maintain(store, barrier, *, operation_factory=None):
    policy = _policy(store.config, execution=True)
    if not policy or not policy['enabled']: return {'status': 'disabled', 'cleanup_performed': False}
    _binding(store.config, store.state)
    if (not isinstance(barrier, dict) or barrier.get('schema') != SCHEMA or barrier.get('state_sha256') != signature(store.state) or
            barrier.get('training_sha256') != signature(store.state.get('training', {})) or
            barrier.get('resume_payload_sha256') != store.state['files']['training_resume/state.pt']['sha256']):
        raise CheckpointRetentionError('Checkpoint retirement requires the matching coherent publication barrier.')
    info = store.publisher._latest()
    if hub._field(info, 'sha') != barrier['campaign_receipt']['commit_sha']:
        raise CheckpointRetentionError('Campaign advanced after the checkpoint barrier; retirement must be replanned.')
    store.assert_current_remote_state(info)
    receipts = _read_tracked_json(store, 'hub/checkpoint_receipts.json')
    if signature(receipts) != barrier['receipt_ledger_sha256']:
        raise CheckpointRetentionError('Checkpoint receipt ledger changed after verified publication.')
    ledger = load_availability(store)
    retention_roots(store.config, store.state, receipts, ledger)
    completions = []
    for ident, registered in list(store.state.get('checkpoint_retention', {}).get('plans', {}).items()):
        if registered.get('status') == 'completed': continue
        if registered.get('status') != 'planned': raise CheckpointRetentionError('Unknown checkpoint retirement plan status.')
        plan = _read_tracked_json(store, registered['path'])
        if plan.get('record_sha256') != ident: raise CheckpointRetentionError('Pending retirement plan changed identity.')
        completions.append(_execute_plan(store, plan, receipts, ledger, operation_factory=operation_factory))
        ledger = load_availability(store)
    for _ in range(8):
        inventory = inventory_retention(store, receipts, ledger)
        plan = plan_retention(store.config, store.state, receipts, inventory, ledger)
        if not plan['objects']:
            if plan['omitted_object_count']:
                raise CheckpointRetentionError('Retention bound cannot admit a complete indivisible checkpoint; increase the bounded pass limit before more training.')
            break
        ledger = _prepare_plan(store, plan, receipts, ledger)
        completions.append(_execute_plan(store, plan, receipts, ledger, operation_factory=operation_factory))
        ledger = load_availability(store)
        # Metadata created by cleanup may leave one superseded tiny archive;
        # collecting it waits until the next checkpoint, avoiding self-loops.
        if plan['omitted_object_count'] == 0: break
    else:
        raise CheckpointRetentionError('Retirement backlog exceeds the pass budget; checkpoint is saved, finish maintenance before more training.')
    result = {'schema': SCHEMA, 'status': 'completed', 'verified': True,
        'completed_plans': len(completions), 'retired_object_bytes': sum(c['removed_object_bytes'] for c in completions),
        'checkpoint_receipt_sha256': barrier['checkpoint_receipt_sha256'], 'original_receipts_modified': False, 'history_rewritten': False}
    print('[storage] SFT_RETENTION_VERIFIED ' + str(result['completed_plans']) + ' plan(s); ' + str(result['retired_object_bytes']) + ' obsolete object bytes', flush=True)
    return result


@_serialized
def maintain_checkpoint_retention(store, barrier, *, operation_factory=None):
    """Active executor, admitted only by a just-verified coherent checkpoint."""
    _require_resume_admitted(store)
    if getattr(store, '_rl43d_checkpoint_retention_active', False):
        raise CheckpointRetentionError('Nested checkpoint retirement is not allowed.')
    store._rl43d_checkpoint_retention_active = True
    try: return _maintain(store, barrier, operation_factory=operation_factory)
    finally: store._rl43d_checkpoint_retention_active = False


@_serialized
def _publish_checkpoint(store, path, *, stage, tag, metadata=None, state_paths=(), state_updates=None):
    _require_resume_admitted(store)
    policy = _policy(store.config, execution=True)
    previous = getattr(store, '_rl43d_checkpoint_retention_active', False)
    store._rl43d_checkpoint_retention_active = True
    try:
        receipt = _ORIGINALS['publish_checkpoint'](store, path, stage=stage, tag=tag, metadata=metadata,
            state_paths=state_paths, state_updates=state_updates)
    finally:
        store._rl43d_checkpoint_retention_active = previous
    if not policy or not policy['enabled'] or stage != 'sft':
        _archive_maintenance(store)
        return receipt
    barrier = verified_checkpoint_barrier(store, receipt, state_updates)
    try:
        maintain_checkpoint_retention(store, barrier)
    except Exception as exc:
        raise CheckpointRetentionError('SFT checkpoint was saved and verified; retention stopped safely before another update. ' + hub.safe_error(exc)) from exc
    _archive_maintenance(store)
    return receipt


@_serialized
def resume_pending_retirement(store, *, operation_factory=None):
    """Complete a durable deletion intent before another optimizer update."""
    _require_resume_admitted(store)
    pending = {ident: value for ident, value in store.state.get('checkpoint_retention', {}).get('plans', {}).items()
               if value.get('status') != 'completed'}
    if not pending: return []
    policy = _policy(store.config, execution=True)
    if not policy or not policy['enabled']:
        raise CheckpointRetentionError('Pending verified checkpoint retirement must finish before training resumes.')
    receipts = _read_tracked_json(store, 'hub/checkpoint_receipts.json')
    ledger = load_availability(store)
    completed = []
    for ident, registered in pending.items():
        if registered.get('status') != 'planned': raise CheckpointRetentionError('Unknown pending checkpoint retirement status.')
        plan = _read_tracked_json(store, registered['path'])
        if plan.get('record_sha256') != ident: raise CheckpointRetentionError('Pending checkpoint retirement changed identity.')
        completed.append(_execute_plan(store, plan, receipts, ledger, operation_factory=operation_factory))
        ledger = load_availability(store)
    return completed


@_serialized
def _restore(store, *args, **kwargs):
    if getattr(store, '_rl43d_checkpoint_retention_active', False):
        raise CheckpointRetentionError('Nested restoration during checkpoint retirement is not allowed.')
    store._rl43d_checkpoint_retention_active = True
    try:
        _ORIGINALS['restore'](store, *args, **kwargs)
    finally:
        store._rl43d_checkpoint_retention_active = False
    from v5_storage_compaction import resume_guard_pending
    if not resume_guard_pending(store): finish_resume_maintenance(store)
    return store.state


@_serialized
def finish_resume_maintenance(store, *, operation_factory=None):
    """Workflow calls this after successful continuity verification/admission."""
    _require_resume_admitted(store)
    if getattr(store, '_rl43d_checkpoint_retention_active', False):
        raise CheckpointRetentionError('Nested resume maintenance is not allowed.')
    store._rl43d_checkpoint_retention_active = True
    try:
        completed = resume_pending_retirement(store, operation_factory=operation_factory) if store.config.get('hf_cache_repo_id') == SUPPORTED_REPO else []
    finally:
        store._rl43d_checkpoint_retention_active = False
    _archive_maintenance(store)
    return {'schema': SCHEMA, 'status': 'completed', 'checkpoint_retirements_finished': len(completed)}


@_serialized
def _archive_maintenance(store):
    _require_resume_admitted(store)
    import v5_storage_compaction as maintenance
    settings = maintenance._maintenance_settings(store)
    if settings is not None:
        maintenance._run_required_maintenance(store)


def _download_checkpoint(store, receipt, destination):
    if AVAILABILITY_PATH in store.state.get('files', {}):
        records = _receipt_map(store.config, _read_tracked_json(store, 'hub/checkpoint_receipts.json'))
        ledger = _availability(load_availability(store), records)
        record = ledger['receipts'].get(receipt_id(receipt))
        if record and record['status'] in {'retirement_planned', 'retired_verified'}:
            raise CheckpointRetentionError('This historical checkpoint is retired or pending retirement; no substitute weights will be downloaded.')
    return _ORIGINALS['download_checkpoint'](store, receipt, destination)


class _Installation:
    def __init__(self, owns): self.owns = owns
    def __enter__(self): return self
    def __exit__(self, *_): self.close()
    def close(self):
        if not self.owns: return
        with _LOCK:
            for name, method in _ORIGINALS.items(): setattr(storage.CampaignStore, name, method)
            _ORIGINALS.clear()
            self.owns = False


def install():
    """Install after selective, incremental, and archive storage maintenance."""
    with _LOCK:
        if _ORIGINALS: return _Installation(False)
        for name, method in (('publish_checkpoint', _publish_checkpoint), ('download_checkpoint', _download_checkpoint), ('restore', _restore)):
            _ORIGINALS[name] = getattr(storage.CampaignStore, name)
            setattr(storage.CampaignStore, name, method)
        return _Installation(True)
