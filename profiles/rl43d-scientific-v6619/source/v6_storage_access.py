"""Early, read-only storage access recovery in the normal Colab Run-all path.

Repository write permission is not assumed to grant account-settings reads.
Unknown capacity is never treated as empty storage. No storage purchase,
visibility change, deletion, alternate protected endpoint, or upload is used.
A separate read credential is retained only in this runtime's environment;
the existing repository-write credential is not replaced or serialized.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
from types import SimpleNamespace

from v6_storage_account import observe_account_storage, OWNER, ENDPOINT, _field
from v41_auth import normalize_token

REVISION = 'rl43d-storage-access-recovery.v1'
READ_TOKEN_ENV = 'RL43D_STORAGE_READ_TOKEN'
READ_TOKEN_SECRET = 'HF_STORAGE_READ_TOKEN'
FORM_SCHEMA = 'rl43d.storage-access-form.v1'


class StorageAuthorizationRequired(RuntimeError):
    """No successful authorized, complete account inventory was obtained."""


class StorageBudgetInsufficient(RuntimeError):
    """The observed usage and next-checkpoint budget do not fit the planning bound."""


def _write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def _factory(token):
    from huggingface_hub import HfApi
    return HfApi(endpoint=ENDPOINT, token=token)


def _secret():
    try:
        from google.colab import userdata
        return userdata.get(READ_TOKEN_SECRET)
    except Exception:
        # Secrets access is optional; do not print exception text or values.
        return None


def _prompt():
    """Explicit permission/credential choice in the same normal Run cell."""
    try:
        from google.colab import output
    except ImportError:
        import getpass
        import warnings
        print('Storage inventory access was denied. Supply a personal READ token allowed to read '
              'your account repository/storage listing, or leave blank to cancel. '
              'Do not paste it in chat. Existing write credentials remain unchanged.', flush=True)
        with warnings.catch_warnings():
            warnings.simplefilter('error', getpass.GetPassWarning)
            token = getpass.getpass('Storage read token (hidden): ')
        return {'schema': FORM_SCHEMA, 'status': 'submitted', 'value': token} if token else {
            'schema': FORM_SCHEMA, 'status': 'cancelled'}
    script = r'''(async () => {
      return await new Promise(resolve => {
        const schema='rl43d.storage-access-form.v1';
        const form=document.createElement('form');
        form.style.cssText='padding:16px;border:2px solid #6860b0;border-radius:8px;max-width:720px;font-family:Arial';
        const title=document.createElement('h3'); title.textContent='Storage read authorization needed — training has not started';
        const text=document.createElement('p');
        text.textContent='The current credential can write repositories, but the account repository/storage listing was denied (HTTP 401/403). This does not tell us whether storage is full. Update its permissions on Hugging Face, then recheck; or provide a separate personal read token authorized for that listing. No billing, deletion, or visibility changes are requested.';
        const link=document.createElement('a'); link.href='https://huggingface.co/settings/tokens';
        link.target='_blank'; link.rel='noopener noreferrer'; link.textContent='Open Hugging Face token settings';
        const detail=document.createElement('p'); detail.textContent='Optional separate read token: kept only in runtime memory/environment, never in the notebook or reports. The repository-write token will not be replaced. A plain read token may be used; actual endpoint access is verified, not assumed.';
        const input=document.createElement('input'); input.type='password'; input.autocomplete='off';
        input.spellcheck=false; input.placeholder='hf_… (optional separate read token)';
        input.setAttribute('aria-label','Separate storage read token');
        input.style.cssText='display:block;width:95%;padding:10px;margin:12px 0';
        const submit=document.createElement('button'); submit.type='submit'; submit.textContent='Verify separate read token and continue';
        const recheck=document.createElement('button'); recheck.type='button'; recheck.textContent='Recheck existing token';
        const cancel=document.createElement('button'); cancel.type='button'; cancel.textContent='Stop without changes';
        recheck.style.marginLeft=cancel.style.marginLeft='8px';
        form.append(title,text,link,detail,input,submit,recheck,cancel); document.body.appendChild(form);
        let done=false, timer;
        const finish=(status,value)=>{if(done)return;done=true;clearTimeout(timer);input.value='';form.remove();
          resolve(status==='submitted'?{schema,status,value}:{schema,status});};
        form.addEventListener('submit',e=>{e.preventDefault();finish('submitted',input.value);});
        recheck.addEventListener('click',()=>finish('recheck'));
        cancel.addEventListener('click',()=>finish('cancelled'));
        timer=setTimeout(()=>finish('timeout'),600000);
      });
    })()'''
    return output.eval_js(script, timeout_sec=615)


def _checkpoint_plan(api):
    from v6_workflow import BASE_ID, BASE_REVISION
    info = api.model_info(BASE_ID, revision=BASE_REVISION, files_metadata=True)
    parameters = _field(_field(info, 'safetensors', {}), 'total')
    weights = sum(int(_field(item, 'size', 0) or 0) for item in (_field(info, 'siblings', []) or [])
                  if str(_field(item, 'rfilename', '')).endswith('.safetensors'))
    if _field(info, 'sha') != BASE_REVISION or type(parameters) is not int or parameters <= 0 or weights <= 0:
        raise RuntimeError('Exact pinned model metadata is required to size the next complete checkpoint.')
    return {'base_revision': BASE_REVISION, 'parameters': parameters, 'weight_bytes': weights,
            'checkpoint_planning_bytes': weights + 3 * parameters + 8 * 1024**3,
            'sizing_is_exact_serialized_checkpoint': False}


def _budget(observation, plan, config):
    settings = config.get('native_checkpoint_retention', {})
    limit = settings.get('account_private_capacity_bytes')
    if limit is None:
        limit = observation['capacity_planning_bound_bytes']
    margin = settings.get('minimum_free_margin_bytes', 2_000_000_000)
    reserve = settings.get('noncampaign_private_reserve_bytes', 0)
    if type(limit) is not int or limit <= 0 or any(type(x) is not int or x < 0 for x in (margin, reserve)):
        raise ValueError('Storage capacity, reserve and margin must be explicit nonnegative integer byte counts.')
    used = observation['observed_private_storage_bytes']
    required = used + max(0, reserve - observation['other_private_bytes']) + plan['checkpoint_planning_bytes'] + margin
    return {'observed_private_storage_bytes': used, 'planning_capacity_bytes': limit,
            'next_checkpoint_planning_bytes': plan['checkpoint_planning_bytes'],
            'minimum_free_margin_bytes': margin, 'conservative_required_bytes': required,
            'planning_shortfall_bytes': max(0, required - limit),
            'sufficient_next_checkpoint_planning_budget': required <= limit,
            'account_specific_live_quota_verified': False, 'server_reservation_created': False,
            'whole_workflow_fit_verified': False,
            'later_repository_aware_and_exact_checkpoint_checks_required': True}


def ensure_storage_access(config, output_dir, *, _environment=None, _api_factory=None,
                          _prompt_fn=None, _secret_reader=None, max_prompts=2):
    """Read/account-budget gate before native package setup, no remote writes.

    A 403 is resolved only by an explicit recheck or user-provided credential
    on the SAME documented endpoint. It is never retried as a capacity success.
    Authenticated malformed inventories, server failures and other errors are
    not converted to permission requests. All secret handling is runtime-only.
    """
    if type(max_prompts) is not int or not 0 <= max_prompts <= 2:
        raise ValueError('Storage authorization permits at most two prompts per invocation.')
    environment = os.environ if _environment is None else _environment
    factory = _factory if _api_factory is None else _api_factory
    prompt = _prompt if _prompt_fn is None else _prompt_fn
    secret_reader = _secret if _secret_reader is None else _secret_reader
    path = Path(output_dir) / 'storage_access_preflight.json'
    repo_id = config['hf_cache_repo_id']
    report = {'schema': REVISION, 'status': 'checking', 'owner': OWNER, 'repo_id': repo_id,
              'attempts': [], 'credential_values_saved': False, 'repository_write_token_replaced': False,
              'remote_mutations_performed': False, 'training_started': False,
              'native_installation_started_by_this_preflight': False}
    _write(path, report)
    primary = environment.get('HF_TOKEN')
    if not primary:
        raise StorageAuthorizationRequired('Run the existing repository authentication first; no storage credential was found.')

    def attempt(token, source):
        # Do not include token, whole identity response, arbitrary error text,
        # or exception repr in persisted status. Endpoint result is decisive.
        try:
            value = normalize_token(token)
        except ValueError:
            report['attempts'].append({'source': source, 'status': 'invalid_credential_shape'})
            _write(path, report); return None
        api = factory(value)
        store = SimpleNamespace(repo_id=repo_id, publisher=SimpleNamespace(api=api))
        try:
            observation = observe_account_storage(store, _api=api)
        except Exception as exc:
            status = getattr(getattr(exc, 'response', None), 'status_code', None)
            if status in {401, 403}:
                report['attempts'].append({'source': source, 'status': 'permission_denied', 'http_status': status})
                _write(path, report); return None
            report['status'] = 'observation_error'
            report['attempts'].append({'source': source, 'status': 'observation_error',
                                       'error_type': type(exc).__name__})
            _write(path, report)
            raise RuntimeError('Storage observation failed validation or transport; no capacity was assumed. '
                               'Inspect storage_access_preflight.json; error type: ' + type(exc).__name__) from None
        if observation.get('account_usage_observed') is not True or observation.get('available') is not True:
            report['attempts'].append({'source': source, 'status': 'permission_denied',
                                       'http_status': observation.get('http_status')})
            _write(path, report); return None
        report['attempts'].append({'source': source, 'status': 'authorized_inventory_observed'})
        report['account_storage_observation'] = observation
        report['credential_source'] = source
        _write(path, report)
        return observation, value

    observation = None
    selected = None
    # Only explicitly provided purpose-named credentials may supplement the
    # write token. Never scan stored_tokens, unrelated secrets, or browsers.
    candidates = []
    if environment.get(READ_TOKEN_ENV):
        candidates.append((environment[READ_TOKEN_ENV], 'runtime_storage_read_credential'))
    candidates.append((primary, 'existing_repository_credential'))
    for token, source in candidates:
        result = attempt(token, source)
        if result is not None:
            observation, selected = result; break
    if observation is None:
        token = secret_reader()
        if token:
            result = attempt(token, 'explicit_colab_secret:' + READ_TOKEN_SECRET)
            if result is not None:
                observation, selected = result
    if observation is None:
        print('[storage access] HTTP authorization denied for account storage inventory. '
              'Repository writes passed separately. Storage fullness is UNKNOWN. '
              'No kernel compilation, training, deletion, purchase or checkpoint upload will start.', flush=True)
    for _ in range(max_prompts):
        if observation is not None:
            break
        report['status'] = 'awaiting_storage_authorization'; _write(path, report)
        response = prompt()
        if not isinstance(response, dict) or response.get('schema') != FORM_SCHEMA:
            report['status'] = 'invalid_authorization_response'; _write(path, report)
            raise StorageAuthorizationRequired('Invalid storage authorization response. Nothing was changed.')
        status = response.get('status')
        if status in {'cancelled', 'timeout'}:
            report['status'] = 'authorization_' + status; _write(path, report)
            raise StorageAuthorizationRequired('Storage authorization ' + status + '. Training has not started. '
                'Grant access to the account repository/storage listing or supply a separate read credential in Colab, not chat.')
        if status == 'recheck' and set(response) == {'schema','status'}:
            result = attempt(primary, 'explicit_recheck_existing_credential')
        elif status == 'submitted' and set(response) == {'schema','status','value'}:
            result = attempt(response['value'], 'explicit_masked_storage_read_credential')
        else:
            report['status'] = 'invalid_authorization_action'; _write(path, report)
            raise StorageAuthorizationRequired('Unexpected storage authorization action. Nothing was changed.')
        response.clear()
        if result is not None:
            observation, selected = result
        else:
            print('[storage access] Authorization still unavailable. No capacity assumption or upload was made.', flush=True)
    if observation is None:
        report['status'] = 'authorization_required'; _write(path, report)
        raise StorageAuthorizationRequired('Account storage listing remains unauthorized. '
            'This is not an out-of-space measurement. A credential allowed to read the account repository/storage listing is required. '
            'Do not paste any token in chat. Run all will test this before kernel setup on the next attempt.')

    # Fresh workers receive only the explicitly verified read credential.
    # It does not replace HF_TOKEN, and it is never passed in config or argv.
    if selected == primary:
        environment.pop(READ_TOKEN_ENV, None)
    else:
        environment[READ_TOKEN_ENV] = selected
    report['status'] = 'inventory_observed'
    _write(path, report)
    plan = _checkpoint_plan(factory(primary))
    budget = _budget(observation, plan, config)
    report.update(checkpoint_plan=plan, budget=budget)
    print('[storage budget] observed private usage %.2f GB; planning bound %.2f GB; '
          'next complete checkpoint estimate %.2f GB; safety margin %.2f GB.' % (
          budget['observed_private_storage_bytes']/1e9, budget['planning_capacity_bytes']/1e9,
          budget['next_checkpoint_planning_bytes']/1e9, budget['minimum_free_margin_bytes']/1e9), flush=True)
    if not budget['sufficient_next_checkpoint_planning_budget']:
        report['status'] = 'insufficient_planning_headroom'; _write(path, report)
        print('[storage budget] Largest server-reported private repositories (inventory, NOT a deletion list):', flush=True)
        for item in sorted((r for r in observation['repositories'] if r['visibility']=='private'),
                           key=lambda r: (-r['storage_bytes'], r['repo_id']))[:10]:
            print('  %s %s: %.2f GB' % (item['repo_type'], item['repo_id'], item['storage_bytes']/1e9), flush=True)
        raise StorageBudgetInsufficient('Observed usage plus the next checkpoint exceeds the planning bound by %.2f GB. '
            'Training has not started. No data was deleted, made public, or purchased. '
            'Recovery needs authorized reclamation or an explicitly chosen persistent checkpoint destination/capacity change; '
            'rerunning without one will not solve it.' % (budget['planning_shortfall_bytes']/1e9))
    report.update(status='ready', next_checkpoint_planning_fit_verified=True,
                  full_run_completion_verified=False)
    _write(path, report)
    print('[storage access] Complete authorized inventory and next-checkpoint budget passed. '
          'Continuing this Run all; exact later storage checks remain enabled.', flush=True)
    return report
