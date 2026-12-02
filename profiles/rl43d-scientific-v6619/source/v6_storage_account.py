"""Read authenticated Hub storage observations without inventing a live quota.

The documented personal-account repository listing reports repository storage,
not a billing entitlement or remaining quota.  The free/PRO plan figures below
are an explicitly inferred planning bound; exceeding that estimate is not proof
that the server will reject an upload.  No setting or remote file is changed.
Account-settings read permission is optional: an HTTP403 on that listing makes
account usage unavailable, without invalidating authorized repository writes.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

SCHEMA = 'rl43d-v6-account-storage-observation.v1'
OWNER = 'TimeLordRaps'
ENDPOINT = 'https://huggingface.co'
STORAGE_PLANS_URL = 'https://huggingface.co/docs/hub/storage-limits'
REPOSITORIES_API_URL = 'https://huggingface.co/docs/huggingface_hub/main/package_reference/hf_api#huggingface_hub.HfApi.list_user_repos'
MAX_REPOSITORIES = 100000


class StorageObservationError(RuntimeError):
    """A complete authenticated storage observation could not be established."""


def _field(value, name, default=None):
    return value.get(name, default) if isinstance(value, dict) else getattr(value, name, default)


def _documented_repository_listing(api):
    """Compatibility with older installed SDKs using the exact documented API.

    Current HfApi.list_user_repos uses this same authenticated paginated endpoint.
    No namespace is supplied: namespace means an organization, not a username.
    """
    try:
        from huggingface_hub.utils import build_hf_headers, paginate
    except (ImportError, AttributeError) as error:
        raise StorageObservationError('The Hub SDK lacks the documented personal-account storage listing and its pagination utilities.') from error
    return paginate(ENDPOINT + '/api/settings/repositories', params={},
                    headers=build_hf_headers(token=getattr(api, 'token', None)))


def _plan_bound(is_pro):
    return (1_000_000_000_000 if is_pro else 100_000_000_000), {
        'kind': 'documented_plan_baseline_inferred_from_live_isPro',
        'plan': 'PRO' if is_pro else 'free_user_baseline', 'observed_is_pro': is_pro,
        'published_included_private_storage': '1TB' if is_pro else '100GB',
        'units': 'decimal_bytes', 'source_url': STORAGE_PLANS_URL,
        'source_checked_utc': '2026-11-15', 'account_specific_entitlement_observed': False,
        'pay_as_you_go_or_paid_change_authorized': False}


def _seal(result):
    result['observation_sha256'] = hashlib.sha256(json.dumps(result, sort_keys=True, ensure_ascii=False,
        separators=(',', ':')).encode()).hexdigest()
    return result


def _listing_unavailable(error, *, started, is_pro, cache_repo, used_method):
    """Only a permission-denied optional listing can become unavailable.

    Called exclusively around listing/iteration, after identity verification.
    This observer never retries against another endpoint or acquires credentials.
    The notebook may explicitly obtain a separately authorized read credential.
    """
    status = getattr(getattr(error, 'response', None), 'status_code', None)
    if status != 403:
        raise error
    bound, basis = _plan_bound(is_pro)
    return _seal({'schema': SCHEMA, 'status': 'unavailable', 'verified': False,
        'available': False, 'account_usage_observed': False, 'authenticated_owner_verified': True,
        'verification_scope': 'authenticated owner and current plan flag only; account repository usage unavailable',
        'owner': OWNER, 'observed_is_pro': is_pro,
        'observation_started_at_unix': started, 'observed_at_unix': time.time(),
        'usage_api': used_method, 'usage_api_documentation': REPOSITORIES_API_URL,
        'unavailable_reason': 'account_storage_listing_permission_denied', 'http_status': 403,
        'error_type': type(error).__module__ + '.' + type(error).__name__,
        'repository_count': None, 'private_repository_count': None, 'repositories': None,
        'complete_repository_listing_consumed': False, 'observation_is_atomic_billing_snapshot': False,
        'usage_semantics': 'unavailable_due_to_account_listing_permission',
        'observed_private_storage_bytes': None, 'current_cache_repo_id': cache_repo,
        'current_cache_private_bytes': None, 'other_private_bytes': None,
        'capacity_planning_bound_bytes': bound, 'capacity_planning_basis': basis,
        'estimated_private_remaining_bytes': None, 'estimated_remaining_is_not_observed_quota': True,
        'live_account_quota_verified': False, 'live_account_quota_bytes': None,
        'live_account_remaining_quota_bytes': None, 'storage_percent_used_for_quota': False,
        'cross_repo_or_chunk_dedup_assumed': False, 'remote_mutations_performed': False,
        'fallback_after_permission_denial_attempted': False,
        'account_listing_permission_required_for_repository_writes': False,
        'limitations': 'The token cannot read optional account-storage settings. Account usage, remaining capacity and quota adequacy are unknown. Repository-local inventories and authorized repository write results remain independent evidence. This observer does not request broader account permission; the notebook offers explicit authorization recovery before GPU setup.'})


def observe_account_storage(store, *, _api=None):
    """Return fresh JSON-safe identity, repository usage and a labeled plan bound.

    Uses the publisher identity or an explicitly supplied storage-read credential.
    The repository-write client is never changed. `verified` covers
    the authenticated identity and complete returned repository enumeration;
    `live_account_quota_verified` is always False.  Negative estimated remaining
    capacity is reported, not raised as an actual storage-quota error.  HTTP403
    from the optional account listing returns explicit unavailable/None fields;
    identity failures, malformed inventories and other HTTP errors still raise.
    """
    started = time.time()
    api = _api if _api is not None else getattr(getattr(store, 'publisher', None), 'api', None)
    # A purpose-named read credential is supplied only by the notebook's explicit
    # authorization step. Never replace the publisher or its write credential.
    read_token = os.environ.get('RL43D_STORAGE_READ_TOKEN') if _api is None else None
    if read_token:
        from huggingface_hub import HfApi
        from v41_auth import normalize_token
        api = HfApi(endpoint=ENDPOINT, token=normalize_token(read_token))
    if api is None or not callable(getattr(api, 'whoami', None)):
        raise StorageObservationError('Authenticated Hub API is required to observe account storage.')
    if str(getattr(api, 'endpoint', ENDPOINT)).rstrip('/') != ENDPOINT:
        raise StorageObservationError('Account storage observation requires the official Hugging Face endpoint.')
    # whoami defaults to a live request; never pass cache=True or retain tokens.
    identity = api.whoami()
    if _field(identity, 'name') != OWNER or _field(identity, 'type', 'user') != 'user':
        raise StorageObservationError('Storage observation requires the authenticated TimeLordRaps personal account.')
    is_pro = _field(identity, 'isPro')
    if type(is_pro) is not bool:
        raise StorageObservationError('Live account identity did not provide a definite isPro plan flag; a plan bound cannot be inferred.')
    cache_repo = getattr(store, 'repo_id', None)
    if not isinstance(cache_repo, str) or not cache_repo.startswith(OWNER + '/'):
        raise StorageObservationError('The current private cache must have an exact account-owned repository ID.')
    method = getattr(api, 'list_user_repos', None)
    used_method = 'HfApi.list_user_repos' if callable(method) else 'documented_paginated_GET_/api/settings/repositories'
    records = []
    seen = set()
    try:
        raw = method() if callable(method) else _documented_repository_listing(api)
        for item in raw:
            repo_id, repo_type = _field(item, 'id'), _field(item, 'type')
            visibility, storage = _field(item, 'visibility'), _field(item, 'storage')
            if not isinstance(repo_id, str) or not repo_id.startswith(OWNER + '/') or repo_id.count('/') != 1:
                raise StorageObservationError('Account repository listing contains an unexpected namespace or repository ID.')
            if repo_type not in {'model', 'dataset', 'space', 'bucket'}:
                raise StorageObservationError('Account repository listing contains an unsupported resource type; usage must not be silently omitted.')
            if visibility not in {'public', 'private'}:
                raise StorageObservationError('Account repository visibility has no established private-storage accounting rule.')
            if type(storage) is not int or storage < 0:
                raise StorageObservationError('Every repository must have a nonnegative integer server-reported storage size.')
            key = (repo_type, repo_id)
            if key in seen:
                raise StorageObservationError('Repository pagination repeated an identity; a complete unambiguous usage observation is required.')
            seen.add(key)
            records.append({'repo_id': repo_id, 'repo_type': repo_type, 'visibility': visibility, 'storage_bytes': storage})
            if len(records) > MAX_REPOSITORIES:
                raise StorageObservationError('Account repository inventory exceeds its explicit observation bound.')
    except StorageObservationError:
        raise
    except Exception as error:
        return _listing_unavailable(error, started=started, is_pro=is_pro,
                                    cache_repo=cache_repo, used_method=used_method)
    records.sort(key=lambda value: (value['repo_type'], value['repo_id']))
    caches = [value for value in records if value['repo_id'] == cache_repo and value['repo_type'] == 'model']
    if len(caches) != 1 or caches[0]['visibility'] != 'private':
        raise StorageObservationError('The current private model-cache repository is absent or not private in the account storage listing.')
    private = [value for value in records if value['visibility'] == 'private']
    private_bytes = sum(value['storage_bytes'] for value in private)
    current_cache = caches[0]['storage_bytes']
    bound, basis = _plan_bound(is_pro)
    completed = time.time()
    result = {'schema': SCHEMA, 'status': 'completed', 'verified': True,
              'available': True, 'account_usage_observed': True, 'authenticated_owner_verified': True,
              'verification_scope': 'authenticated owner, current plan flag and fully consumed repository storage listing only',
              'owner': OWNER, 'observed_is_pro': is_pro,
              'observation_started_at_unix': started, 'observed_at_unix': completed,
              'usage_api': used_method, 'usage_api_documentation': REPOSITORIES_API_URL,
              'repository_count': len(records), 'private_repository_count': len(private),
              'repositories': records, 'complete_repository_listing_consumed': True,
              'observation_is_atomic_billing_snapshot': False,
              'usage_semantics': 'sum_of_server_reported_repository_storage_bytes',
              'observed_private_storage_bytes': private_bytes,
              'current_cache_repo_id': cache_repo, 'current_cache_private_bytes': current_cache,
              'other_private_bytes': private_bytes - current_cache,
              'capacity_planning_bound_bytes': bound, 'capacity_planning_basis': basis,
              'estimated_private_remaining_bytes': bound - private_bytes,
              'estimated_remaining_is_not_observed_quota': True,
              'live_account_quota_verified': False, 'live_account_quota_bytes': None,
              'live_account_remaining_quota_bytes': None,
              'storage_percent_used_for_quota': False,
              'cross_repo_or_chunk_dedup_assumed': False,
              'remote_mutations_performed': False,
              'limitations': 'The API reports repository usage, not a live account quota or reservation. The plan baseline may omit special entitlements, grants or billing changes. A negative estimate is not proof of upload rejection. Pagination can span concurrent changes, and post-deletion accounting may lag.'}
    return _seal(result)
