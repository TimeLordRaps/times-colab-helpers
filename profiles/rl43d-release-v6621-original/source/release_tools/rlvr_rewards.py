"""Registered RLVR scalar reward and whole-sample group masking.

Unknown evidence is absent from *all* reward/advantage calculations. This is an
on-policy pilot, not an assertion that visual judgments are ground truth.
"""
from __future__ import annotations
import math


def score_result(result, config):
    outcome = result.get('outcome')
    if outcome == 'unknown':
        return None
    if outcome == 'rejected':
        return -1.0
    if outcome != 'accepted':
        raise ValueError('Verifier outcome must be accepted, rejected or unknown.')
    t = result.get('thinking_tokens')
    c, j = result.get('C'), result.get('J')
    maximum = config.get('operator_budgets', {}).get('maximum_thinking_tokens', 49152)
    if type(t) is not int or not 0 <= t <= maximum:
        raise ValueError('Accepted evidence has an invalid thinking-token count.')
    if any(type(x) not in (float, int) or not math.isfinite(x) or not 0 <= x <= 1 for x in (c, j)):
        raise ValueError('Accepted evidence requires finite consistency/visual scores in [0,1].')
    ratio = t / 16384.0
    return 2.0 + .05*c + .05*min(ratio, 1.) - .25*max(ratio-1., 0.)**2 + .25*j


def group_advantages(rewards):
    """Return zero for no-update rows, with an explicit authoritative mask.

    The divisor is population standard deviation (no sample-ddof). A zero
    variance group produces no update, including no optimizer weight decay.
    """
    if any(x is not None and (type(x) not in (int, float) or not math.isfinite(x)) for x in rewards):
        raise ValueError('Rewards must be finite or None.')
    indices = [i for i, x in enumerate(rewards) if x is not None]
    result = {'advantages': [0.]*len(rewards), 'mask': [False]*len(rewards),
              'scorable_count': len(indices), 'total_count': len(rewards),
              'useful': False, 'skip_reason': None, 'mean': None, 'std': None}
    if len(indices) < 2:
        result['skip_reason'] = 'fewer_than_two_scorable'
        return result
    values = [float(rewards[i]) for i in indices]
    mean = math.fsum(values)/len(values)
    std = math.sqrt(math.fsum((x-mean)**2 for x in values)/len(values))
    result.update(mean=mean, std=std)
    if std <= 1e-12:
        result['skip_reason'] = 'zero_reward_variance'
        return result
    for i in indices:
        result['advantages'][i] = (float(rewards[i])-mean)/std
        result['mask'][i] = True
    result['useful'] = True
    return result


def summarize_attempts(attempts):
    total = len(attempts)
    outcomes = {key: sum(x['verification']['outcome'] == key for x in attempts)
                for key in ('accepted', 'rejected', 'unknown')}
    tokens = [x['verification'].get('thinking_tokens') for x in attempts]
    tokens = [x for x in tokens if type(x) is int]
    seconds = sum(float(x.get('generation', {}).get('generation_seconds', 0)) for x in attempts)
    accepted_j = [x['verification']['J'] for x in attempts if x['verification']['outcome']=='accepted']
    return {'attempts': total, **outcomes,
            'acceptance_rate_all_attempts': outcomes['accepted']/total if total else None,
            'scorable_rate_all_attempts': (outcomes['accepted']+outcomes['rejected'])/total if total else None,
            'mean_thinking_tokens_recorded': sum(tokens)/len(tokens) if tokens else None,
            'accepted_visual_quality_mean': sum(accepted_j)/len(accepted_j) if accepted_j else None,
            'generation_seconds': seconds,
            'accepted_per_generation_gpu_hour': outcomes['accepted']*3600/seconds if seconds else None,
            'throughput_excludes_judging_training_and_checkpoint_io': True}
