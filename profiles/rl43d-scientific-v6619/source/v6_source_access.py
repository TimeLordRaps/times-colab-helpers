"""Read-only access to pinned source material for a Drive-published workflow.

No repository is created, probed by a commit, uploaded, deleted, or made public.
"""
from __future__ import annotations
import json
import os
import re
from pathlib import Path


def preflight_read_access(cfg, output_dir, interactive=False, *, _api=None):
    if cfg.get('release_backend') != 'google_drive' or not cfg.get('drive_storage', {}).get('enabled'):
        raise ValueError('Read-only source access is reserved for the Drive publication route.')
    token = os.environ.get('HF_TOKEN')
    if _api is None:
        if not token:
            raise PermissionError('A Hugging Face read token is needed for the existing private source evidence.')
        from huggingface_hub import HfApi
        _api = HfApi(endpoint='https://huggingface.co', token=token)
    identity = _api.whoami()
    if str(identity.get('name', '')).casefold() != str(cfg['hf_owner']).casefold():
        raise PermissionError('Source access token must belong to the configured account.')
    from v6_workflow import BASE_ID, BASE_REVISION, SOURCE_ID, SOURCE_REVISION, JUDGE_ID, JUDGE_REVISION
    from v6_topk import PARENT
    sources = [('model', BASE_ID, BASE_REVISION), ('model', JUDGE_ID, JUDGE_REVISION),
               ('dataset', SOURCE_ID, SOURCE_REVISION), ('model', PARENT['repo_id'], PARENT['commit_sha'])]
    checked = []
    for kind, repo_id, revision in sources:
        info = _api.repo_info(repo_id=repo_id, repo_type=kind, revision=revision)
        actual = info.get('sha') if isinstance(info, dict) else getattr(info, 'sha', None)
        if actual != revision:
            raise RuntimeError('Pinned source revision could not be verified: ' + repo_id)
        checked.append({'repo_id': repo_id, 'repo_type': kind, 'revision': revision})
    # The migrated Drive catalog still inherits pinned objects from this child
    # cache. Check token access now; prepare_drive independently checks the exact
    # immutable origin commit from the catalog before it restores any objects.
    child_repo = cfg['hf_cache_repo_id']
    child_info = _api.repo_info(repo_id=child_repo, repo_type='model')
    child_sha = child_info.get('sha') if isinstance(child_info, dict) else getattr(child_info, 'sha', None)
    if not isinstance(child_sha, str) or not re.fullmatch(r'[0-9a-f]{40}', child_sha):
        raise RuntimeError('The inherited recovery source is not readable: ' + child_repo)
    checked.append({'repo_id': child_repo, 'repo_type': 'model', 'observed_head': child_sha,
                    'access_check_only': True, 'origin_pin_verified_by': 'prepare_drive'})
    report = {'schema': 'rl43d-drive-read-only-source-access.v1', 'verified': True,
              'owner': cfg['hf_owner'], 'access_mode': 'read', 'sources': checked,
              'hf_writes_performed': False, 'release_backend': 'google_drive'}
    path = Path(output_dir) / 'hf_source_access.json'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return report
