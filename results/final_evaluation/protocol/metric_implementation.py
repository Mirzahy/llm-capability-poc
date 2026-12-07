"""Frozen metric contract. Pure arrays only; no file/model loading or inference.

STEP 9 validates this module on synthetic fixtures only. Real test evaluation
requires separate authorization. Labels: Easy=0, Medium=1, Hard=2, unresolved=-1.
"""
from __future__ import annotations

import hashlib
import numpy as np

LABELS = (0, 1, 2)


def _integer_vector(values, allowed):
    a = np.asarray(values)
    if a.ndim != 1 or not np.isin(a, allowed).all():
        raise ValueError('Invalid class vector')
    return a.astype(np.int64)


def classification(y, predicted):
    """Explicit fixed-label, zero_division=0 metrics; resolved population only."""
    y = _integer_vector(y, (-1, 0, 1, 2))
    p = _integer_vector(predicted, LABELS)
    if len(y) != len(p):
        raise ValueError('Length mismatch')
    mask = y >= 0
    y, p = y[mask], p[mask]
    if not len(y):
        return None
    cm = np.bincount(3 * y + p, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(float)
    support, predicted_n = cm.sum(1), cm.sum(0)
    precision = np.divide(tp, predicted_n, out=np.zeros(3), where=predicted_n != 0)
    recall = np.divide(tp, support, out=np.zeros(3), where=support != 0)
    denominator = support + predicted_n
    f1 = np.divide(2 * tp, denominator, out=np.zeros(3), where=denominator != 0)
    return {'resolved_n': len(y), 'accuracy': float(tp.sum() / len(y)),
            'macro_precision': float(precision.mean()), 'macro_recall': float(recall.mean()),
            'macro_f1': float(f1.mean()), 'weighted_f1': float(np.dot(f1, support) / len(y)),
            'medium_recall': float(recall[1]), 'hard_recall': float(recall[2]),
            'per_class': [{'label': i, 'support': int(support[i]), 'predicted_n': int(predicted_n[i]),
                           'precision': float(precision[i]), 'recall': float(recall[i]), 'f1': float(f1[i])}
                          for i in LABELS],
            'confusion_matrix_true_rows_predicted_columns': cm.tolist(),
            'predicted_counts_resolved': predicted_n.tolist()}


def routing(y, choices, scores, costs):
    """All complete requests. Ratios are fractions; losses separately use pp."""
    y = _integer_vector(y, (-1, 0, 1, 2))
    c = _integer_vector(choices, LABELS)
    s, bills = np.asarray(scores), np.asarray(costs, dtype=np.float64)
    if len(c) != len(y) or s.shape != (len(y), 3) or bills.shape != s.shape or not len(y):
        raise ValueError('Invalid routing arrays')
    if not np.isin(s, (0, 1)).all() or not np.isfinite(bills).all() or (bills < 0).any():
        raise ValueError('Invalid recorded outcomes/costs')
    if np.any(s[y == -1] != 0):
        raise ValueError('Unresolved outcome contradiction')
    idx = np.arange(len(y))
    correct = int(s[idx, c].sum())
    total, strong_total = float(bills[idx, c].sum()), float(bills[:, 2].sum())
    resolved = y >= 0
    rn = int(resolved.sum())
    under = int(((c < y) & resolved).sum())
    over = int(((c > y) & resolved).sum())
    return {'complete_n': len(y), 'resolved_n': rn, 'unresolved_n': int((~resolved).sum()),
            'correct_n': correct, 'correct_answer_rate': correct / len(y),
            'total_recorded_llm_cost_usd': total, 'average_cost_usd_per_request': total / len(y),
            'cost_per_correct_usd': total / correct if correct else None,
            'savings_vs_always_strong': 1 - total / strong_total if strong_total > 0 else None,
            'correctness_loss_vs_always_strong_pp': 100 * (float(s[:, 2].mean()) - correct / len(y)),
            'under_routing_n': under, 'over_routing_n': over,
            'under_routing_fraction_resolved': under / rn if rn else None,
            'over_routing_fraction_resolved': over / rn if rn else None,
            'hard_to_easy_n': int(((y == 2) & (c == 0)).sum()),
            'medium_to_easy_n': int(((y == 1) & (c == 0)).sum()),
            'unresolved_correct_n': int(s[idx[~resolved], c[~resolved]].sum()),
            'predicted_counts_all_complete': np.bincount(c, minlength=3).tolist()}


def seed_summary(values):
    """Four fixed seeds; arithmetic mean of seed metrics, never an ensemble."""
    if len(values) != 4:
        raise ValueError('All four retained seeds required')
    if any(v is None or not np.isfinite(v) for v in values):
        return {'mean': None, 'sample_sd': None, 'minimum': None, 'maximum': None, 'range': None,
                'undefined_seed_count': sum(v is None or not np.isfinite(v) for v in values)}
    v = np.asarray(values, dtype=np.float64)
    return {'mean': float(v.mean()), 'sample_sd': float(v.std(ddof=1)),
            'minimum': float(v.min()), 'maximum': float(v.max()), 'range': float(v.max() - v.min()),
            'undefined_seed_count': 0}


def paired_cluster_draws(groups, scope, repeats=10000):
    """Reuse each draw across every model, seed, classification and routing.

    Original request groups are resampled with replacement; all questions of a
    sampled group are retained, including repeats. No model/seed resampling.
    Call separately for primary and prespecified sensitivity populations.
    """
    groups = np.asarray(groups, dtype=str)
    unique = sorted(set(groups.tolist()))
    if not unique:
        raise ValueError('Empty resampling population')
    members = [np.flatnonzero(groups == g) for g in unique]
    salt = hashlib.sha256(('FINAL-PROTOCOL-v1|' + scope).encode()).digest()
    seed = int.from_bytes(salt[:8], 'big')
    rng = np.random.Generator(np.random.PCG64(seed))
    for _ in range(repeats):
        selected = rng.integers(0, len(unique), size=len(unique))
        yield np.concatenate([members[i] for i in selected])


def interval(values, expected=10000):
    """95% percentile intervals, linear quantiles; no selective retry/draws."""
    valid = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=np.float64)
    if len(values) != expected:
        raise ValueError('Unexpected replicate count')
    return {'ci_low': float(np.quantile(valid, .025, method='linear')) if len(valid) else None,
            'ci_high': float(np.quantile(valid, .975, method='linear')) if len(valid) else None,
            'valid_replicates': len(valid), 'undefined_replicates': expected - len(valid),
            'sparse_warning': len(valid) < .95 * expected}


def nondominated(costs, correctness):
    """Feasible empirical frontier; equality does not dominate, no budget fitted."""
    return [not any(c2 <= c and q2 >= q and (c2 < c or q2 > q)
                    for c2, q2 in zip(costs, correctness))
            for c, q in zip(costs, correctness)]


def synthetic_checks():
    """Synthetic-only checks, with no dataset, checkpoints or prediction files."""
    import warnings
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score
    cases = [([0, 1, 2, -1], [0, 2, 1, 0]), ([0, 0, 0], [0, 0, 0]),
             ([0, 1, 2, 2], [2, 1, 2, 0]), ([2, 2], [0, 0])]
    for y, p in cases:
        a = classification(y, p)
        mask = np.array(y) >= 0
        yy, pp = np.array(y)[mask], np.array(p)[mask]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            pr, rc, f, _ = precision_recall_fscore_support(yy, pp, labels=list(LABELS), average='macro', zero_division=0)
        assert np.allclose([a['accuracy'], a['macro_precision'], a['macro_recall'], a['macro_f1'], a['weighted_f1']],
                           [accuracy_score(yy, pp), pr, rc, f, f1_score(yy, pp, labels=list(LABELS), average='weighted', zero_division=0)])
    s = [[1, 0, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0]]
    b = [[.1, .2, .3]] * 4
    a = routing([0, 1, 2, -1], [0, 0, 0, 0], s, b)
    assert a['correct_n'] == 1 and a['unresolved_correct_n'] == 0
    assert a['hard_to_easy_n'] == 1 and a['medium_to_easy_n'] == 1
    assert np.isclose(a['total_recorded_llm_cost_usd'], .4) and np.isclose(a['correctness_loss_vs_always_strong_pp'], 50)
    assert routing([-1], [2], [[0, 0, 0]], [[0, 0, 0]])['cost_per_correct_usd'] is None
    assert classification([-1], [0]) is None
    draws = list(paired_cluster_draws(['a', 'a', 'b'], 'SYNTHETIC-ONLY', repeats=20))
    assert all(np.count_nonzero(d == 0) == np.count_nonzero(d == 1) for d in draws)
    assert all(np.array_equal(a, b) for a, b in zip(draws, paired_cluster_draws(['a', 'a', 'b'], 'SYNTHETIC-ONLY', repeats=20)))
    assert seed_summary([1, 2, 3, 4])['mean'] == 2.5
    assert seed_summary([1, None, 3, 4])['mean'] is None
    assert interval([1., None], expected=2)['undefined_replicates'] == 1
    assert nondominated([1, 2, 3], [.2, .4, .3]) == [True, True, False]
    return {'scope': 'SYNTHETIC ARRAYS ONLY; no real requests, trained classifiers or test metrics',
            'classification_sklearn_equivalence_cases': len(cases), 'routing_hand_checks': 'passed',
            'undefined_ratio_handling': 'passed', 'cluster_pairing_and_determinism': 'passed',
            'fixed_four_seed_summary': 'passed', 'frontier_checks': 'passed'}
