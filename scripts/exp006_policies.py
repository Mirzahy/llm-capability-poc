"""Frozen-score routing rules. Only fit_success_table accepts calibration outcomes."""
from collections import Counter
import hashlib
import numpy as np

SALT='EXP-006-fixed-question-split-v1'
POLICIES=['argmax','margin_005','cost_lambda_0','cost_lambda_1','cost_lambda_5']
LAMBDAS={'cost_lambda_0':0.,'cost_lambda_1':1.,'cost_lambda_5':5.}


def fixed_split(rows):
    if not rows or any(r['partition']!='validation' for r in rows):
        raise ValueError('Only original validation records may be split')
    if len({r['qid'] for r in rows})!=len(rows):
        raise ValueError('Duplicate question IDs')
    result={}
    for label in [-1,0,1,2]:
        selected=sorted([r for r in rows if r['label']==label],key=lambda r:(hashlib.sha256((SALT+'|'+r['qid']).encode()).hexdigest(),r['qid']))
        ncal=len(selected)//2
        for i,r in enumerate(selected):
            result[r['qid']]='calibration' if i<ncal else 'assessment'
    if len(result)!=len(rows):
        raise ValueError('Unexpected label')
    groups={part:{r['group'] for r in rows if result[r['qid']]==part} for part in ['calibration','assessment']}
    if groups['calibration']&groups['assessment']:
        raise ValueError('Calibration/assessment group overlap')
    return result


def validate_probabilities(probabilities):
    p=np.asarray(probabilities,float)
    if p.ndim!=2 or p.shape[1]!=3 or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(axis=1),1.,atol=1e-10):
        raise ValueError('Invalid frozen class probabilities')
    return p


def fit_success_table(rows,probabilities,allowed_calibration_ids):
    """Fixed empirical-Bayes bin calibration; no classifier weights are fitted."""
    p=validate_probabilities(probabilities)
    if len(rows)!=len(p) or not rows or set(r['qid'] for r in rows)!=set(allowed_calibration_ids):
        raise ValueError('Calibration input IDs do not exactly match frozen calibration IDs')
    if any(r.get('analysis_subset')!='calibration' or r['partition']!='validation' for r in rows):
        raise ValueError('Assessment or non-validation outcomes passed to calibration')
    success=np.array([r['scores'] for r in rows],float)
    costs=np.array([r['costs'] for r in rows],float)
    if success.shape!=(len(rows),3) or not np.isin(success,[0,1]).all() or costs.shape!=success.shape or not np.isfinite(costs).all() or (costs<0).any():
        raise ValueError('Invalid calibration responses/costs')
    global_success=(success.sum(axis=0)+1)/(len(rows)+2)
    bins=p.argmax(axis=1);q=[];counts=[];positives=[]
    for i in range(3):
        mask=bins==i;n=int(mask.sum());counts.append(n)
        s=success[mask].sum(axis=0);positives.append(s.astype(int).tolist())
        q.append(((s+10*global_success)/(n+10)).tolist())
    return {'calibration_ids':sorted(allowed_calibration_ids),'calibration_n':len(rows),
            'bin_definition':'original frozen class-probability argmax, 0/1/2',
            'global_laplace_success_probability':global_success.tolist(),
            'bin_counts':counts,'bin_success_counts_by_llm':positives,
            'success_probability_by_bin_and_llm':q,'estimated_cost_usd_by_llm':costs.mean(axis=0).tolist(),
            'shrinkage_strength':10.,'global_beta_prior_alpha':1.,'global_beta_prior_beta':1.,
            'assumption':'Calibration responses are representative Bernoulli LLM successes conditional on predicted-tier bin; pooled mean cost approximates future cost. Neither assumption is guaranteed.'}


def success_estimates(probabilities,params):
    p=validate_probabilities(probabilities)
    return np.asarray(params['success_probability_by_bin_and_llm'],float)[p.argmax(axis=1)]


def decide(probabilities,policy,params=None):
    """Outcome-free decision function: cannot see realized costs, labels or successes."""
    p=validate_probabilities(probabilities)
    if policy=='argmax':
        return p.argmax(axis=1)
    if policy=='margin_005':
        # Choose the lowest fixed tier within 0.05 of the maximum class score.
        return (p>=p.max(axis=1,keepdims=True)-.05).argmax(axis=1)
    if policy not in LAMBDAS or params is None:
        raise ValueError('Unregistered rule or missing calibration parameters')
    q=success_estimates(p,params);cost=np.array(params['estimated_cost_usd_by_llm'],float)
    utility=(q-q[:,[0]])-LAMBDAS[policy]*(cost-cost[0])
    # Ties: lower estimated cost, then lower fixed-tier index.
    return np.array([np.lexsort((np.arange(3),cost,-u))[0] for u in utility],int)


def nondominated(rows,tolerance=1e-12):
    output=[]
    for row in rows:
        dominated=any(other['total_cost_usd']<=row['total_cost_usd']+tolerance and
                      other['correct_n']>=row['correct_n'] and
                      (other['total_cost_usd']<row['total_cost_usd']-tolerance or other['correct_n']>row['correct_n'])
                      for other in rows)
        if not dominated:
            output.append(row['policy'])
    return output
