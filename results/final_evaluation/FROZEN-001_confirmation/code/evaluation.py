"""Mechanical scoring/resampling under the sealed arithmetic contract."""
import gzip
import hashlib
import json
import numpy as np
from common import OUT, PROTOCOL, js, csv_file, read, destination, metric_module

M = metric_module()
NAMES = ['Easy', 'Medium', 'Hard']
SEED_IDS = [f'livecodebench__fixed_denominator_seed_{s}' for s in [7, 21, 42, 123]]
MEAN_ID = 'livecodebench__fixed_denominator_four_seed_mean'
CI_KEYS = ['accuracy', 'macro_f1', 'easy_recall', 'medium_recall', 'hard_recall',
           'correct_answer_rate', 'average_cost_usd_per_request', 'total_recorded_llm_cost_usd',
           'cost_per_correct_usd', 'savings_vs_always_strong', 'correctness_loss_vs_always_strong_pp',
           'under_routing_fraction_resolved', 'over_routing_fraction_resolved']


def arrays(rows):
    return (np.array([r['label'] for r in rows]), np.array([r['scores'] for r in rows]),
            np.array([r['costs'] for r in rows], dtype=np.float64))


def flat(c, r):
    out = {k: v for k, v in (c or {}).items() if isinstance(v, (int, float)) or v is None}
    out.update(r)
    out = {k: v for k, v in out.items() if isinstance(v, (int, float)) or v is None}
    if c:
        for name, pc in zip(NAMES, c['per_class']):
            for metric in ('precision', 'recall', 'f1'):
                out[f'{name.lower()}_{metric}'] = pc[metric]
            out[f'{name.lower()}_support'] = pc['support']
            out[f'{name.lower()}_predicted_resolved_n'] = pc['predicted_n']
    for i, name in enumerate(NAMES):
        out[f'{name.lower()}_chosen_all_complete_n'] = r['predicted_counts_all_complete'][i]
    return out


def calculate(y, p, s, cost):
    c, r = M.classification(y, p), M.routing(y, p, s, cost)
    f = flat(c, r)
    for key in CI_KEYS:
        f.setdefault(key, None)
    return c, r, f


def average_fixed_seeds(values):
    return {k: M.seed_summary([values[id][k] for id in SEED_IDS])['mean'] for k in CI_KEYS}


def comparisons(ds, ids):
    pairs = set()
    lr, db = f'{ds}__EXP000_logistic', f'{ds}__EXP000_distilbert'
    pairs.update((f'{ds}__EXP000_{method}', lr) for method in ['svm', 'distilbert'])
    if ds == 'livecodebench':
        pairs.update((i, db) for i in SEED_IDS + [MEAN_ID])
    references = [f'{ds}__majority', f'{ds}__always_small', f'{ds}__always_medium', f'{ds}__always_strong']
    for candidate in list(ids) + ([MEAN_ID] if ds == 'livecodebench' else []):
        for ref in references:
            if candidate != ref:
                pairs.add((candidate, ref))
    return sorted(pairs)


def difference(a, b):
    return a - b if a is not None and b is not None and np.isfinite(a) and np.isfinite(b) else None


def score_population(ds, rows, predictions, name):
    y, scores, costs = arrays(rows)
    results, cls, perclass, routes, counts, records, predrecords = {}, [], [], [], [], [], []
    for id, p in predictions.items():
        c, r, f = calculate(y, p, scores, costs)
        assert r['unresolved_correct_n'] == 0
        results[id] = {'classification': c, 'routing': r, 'flat': f}
        cls.append({'id': id, 'dataset': ds, 'analysis': name, **{k: v for k, v in c.items() if not isinstance(v, list)}})
        routes.append({'id': id, 'dataset': ds, 'analysis': name, **{k: v for k, v in r.items() if not isinstance(v, list)},
                       'cost_per_correct_undefined_reason': 'zero correctly answered requests' if r['cost_per_correct_usd'] is None else '',
                       'savings_undefined_reason': 'zero AlwaysStrong recorded cost' if r['savings_vs_always_strong'] is None else ''})
        for pc in c['per_class']:
            perclass.append({'id': id, 'dataset': ds, 'analysis': name, 'class_name': NAMES[pc['label']], **pc})
        for i, label in enumerate(NAMES):
            counts.append({'id': id, 'dataset': ds, 'analysis': name, 'class': label,
                           'predicted_resolved_n': c['predicted_counts_resolved'][i],
                           'predicted_resolved_pct': 100*c['predicted_counts_resolved'][i]/c['resolved_n'],
                           'predicted_all_complete_n': r['predicted_counts_all_complete'][i],
                           'predicted_all_complete_pct': 100*r['predicted_counts_all_complete'][i]/len(rows)})
        cm = c['confusion_matrix_true_rows_predicted_columns']
        csv_file(f'{name}/confusion_{id}.csv', [{'true_class': NAMES[i], **dict(zip(NAMES, cm[i]))} for i in range(3)])
        for i, row in enumerate(rows):
            predrecords.append({'id': id, 'qid': row['qid'], 'group': row['group'], 'reference_label': row['label'], 'prediction': int(p[i])})
            records.append({'id': id, 'qid': row['qid'], 'group': row['group'], 'reference_label': row['label'],
                            'choice': int(p[i]), 'selected_correct': int(scores[i, p[i]]),
                            'selected_recorded_cost_usd': float(costs[i, p[i]])})
    frontier_ids = list(predictions)
    nd = M.nondominated([results[i]['routing']['total_recorded_llm_cost_usd'] for i in frontier_ids],
                        [results[i]['routing']['correct_answer_rate'] for i in frontier_ids])
    dominations = []
    for id, n in zip(frontier_ids, nd):
        a = results[id]['routing']
        a['empirical_nondominated'] = n
        dominators = [j for j in frontier_ids if results[j]['routing']['total_recorded_llm_cost_usd'] <= a['total_recorded_llm_cost_usd']
                      and results[j]['routing']['correct_answer_rate'] >= a['correct_answer_rate']
                      and (results[j]['routing']['total_recorded_llm_cost_usd'] < a['total_recorded_llm_cost_usd']
                           or results[j]['routing']['correct_answer_rate'] > a['correct_answer_rate'])]
        dominations.append({'id': id, 'nondominated': n, 'dominators': ';'.join(dominators),
                            'constant_dominators': ';'.join(j for j in dominators if '__always_' in j)})
    csv_file(f'{name}/classification.csv', cls)
    csv_file(f'{name}/per_class.csv', perclass)
    csv_file(f'{name}/routing.csv', routes)
    csv_file(f'{name}/predicted_counts.csv', counts)
    csv_file(f'{name}/predictions_all_complete.csv', predrecords)
    csv_file(f'{name}/routing_records.csv', records)
    csv_file(f'{name}/empirical_frontier.csv', dominations)
    js(f'{name}/point_results.json', results)
    if ds == 'livecodebench':
        scalar_keys = list(results[SEED_IDS[0]]['flat'])
        summaries = [{'metric': k, **M.seed_summary([results[i]['flat'][k] for i in SEED_IDS])} for k in scalar_keys]
        csv_file('four_seed_summary.csv', summaries)
        csv_file('seed_specific_results.csv', [{'id': id, **results[id]['flat']} for id in SEED_IDS])
        baseline = results['livecodebench__EXP000_distilbert']['flat']
        diffrows = [{'id': id, **{k: difference(results[id]['flat'][k], baseline[k]) for k in scalar_keys}} for id in SEED_IDS]
        csv_file('seed_specific_differences_vs_original.csv', diffrows)
        csv_file('four_seed_difference_summary.csv', [{'metric': k, **M.seed_summary([r[k] for r in diffrows])} for k in scalar_keys])
    return results, dominations


def bootstrap(ds, rows, predictions, results, scope, prefix):
    y, scores, costs = arrays(rows)
    groups = [r['group'] for r in rows]
    ids = list(predictions)
    allids = ids + ([MEAN_ID] if ds == 'livecodebench' else [])
    pairs = comparisons(ds, ids)
    endpoint_values = {(id, k): [] for id in allids for k in CI_KEYS}
    delta_values = {(a, b, k): [] for a, b in pairs for k in CI_KEYS}
    missing = {'no_resolved_replicates': 0, 'missing_medium_replicates': 0, 'missing_hard_replicates': 0}
    slug = scope.replace(':', '_')
    metadata = {'scope': scope, 'repeats': 10000, 'resampling_unit': 'original saved request group; all member questions retained',
                'question_ids_in_index_order': [r['qid'] for r in rows], 'groups_in_question_order': groups,
                'unique_groups': len(set(groups)), 'seed_rule': 'first8 SHA256(FINAL-PROTOCOL-v1|scope), uint64 big-endian PCG64',
                'seed_value': int.from_bytes(hashlib.sha256(('FINAL-PROTOCOL-v1|' + scope).encode()).digest()[:8], 'big'),
                'conditional_on_fixed_seeds': [7, 21, 42, 123] if ds == 'livecodebench' else [], 'seed_resampling': False}
    js(f'uncertainty/bootstrap_metadata_{slug}.json', metadata)
    with gzip.open(destination(f'uncertainty/bootstrap_draws_{slug}.jsonl.gz'), 'xt', encoding='utf-8') as drawfile, \
         gzip.open(destination(f'uncertainty/bootstrap_replicate_metrics_{slug}.jsonl.gz'), 'xt', encoding='utf-8') as metricfile:
        for iteration, ix in enumerate(M.paired_cluster_draws(groups, scope, repeats=10000)):
            yr = y[ix]
            missing['no_resolved_replicates'] += not np.any(yr >= 0)
            missing['missing_medium_replicates'] += not np.any(yr == 1)
            missing['missing_hard_replicates'] += not np.any(yr == 2)
            values = {}
            for id, p in predictions.items():
                _, r, f = calculate(yr, p[ix], scores[ix], costs[ix])
                f['total_recorded_llm_cost_usd'] = len(rows) * r['average_cost_usd_per_request']
                values[id] = {k: f[k] for k in CI_KEYS}
            if ds == 'livecodebench':
                values[MEAN_ID] = average_fixed_seeds(values)
            deltas = []
            for id in allids:
                for k in CI_KEYS:
                    endpoint_values[(id, k)].append(values[id][k])
            for a, b in pairs:
                d = {k: difference(values[a][k], values[b][k]) for k in CI_KEYS}
                deltas.append({'candidate': a, 'reference': b, **d})
                for k in CI_KEYS:
                    delta_values[(a, b, k)].append(d[k])
            drawfile.write(json.dumps({'replicate': iteration, 'question_indices': ix.tolist()}, separators=(',', ':')) + '\n')
            metricfile.write(json.dumps({'replicate': iteration, 'values': values, 'differences': deltas}, separators=(',', ':'), allow_nan=False) + '\n')
            if (iteration+1) % 1000 == 0:
                print(f'Frozen paired bootstrap {scope}: {iteration+1}/10000', flush=True)
    point = {id: r['flat'] for id, r in results.items()}
    if ds == 'livecodebench':
        point[MEAN_ID] = average_fixed_seeds(point)
    intervals = [{'id': id, 'metric': k, 'point': point[id][k], **M.interval(v)} for (id, k), v in endpoint_values.items()]
    differences = [{'candidate': a, 'reference': b, 'metric': k, 'difference': difference(point[a][k], point[b][k]),
                    'comparison_status': 'P1 primary' if (a, b, k) == (MEAN_ID, 'livecodebench__EXP000_distilbert', 'macro_f1') else 'descriptive pointwise',
                    **M.interval(v)} for (a, b, k), v in delta_values.items()]
    csv_file(f'{prefix}/confidence_intervals.csv', intervals)
    csv_file(f'{prefix}/descriptive_comparisons.csv', differences)
    js(f'uncertainty/bootstrap_validity_{slug}.json', missing)
    if ds == 'livecodebench':
        p1 = next(r for r in differences if r['comparison_status'] == 'P1 primary')
        csv_file('primary_P1_difference.csv', [p1])
        js('primary_P1_difference.json', p1)
    return intervals, differences
