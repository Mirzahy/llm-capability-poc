"""Read-only source-label audit. Never imports/runs a classifier or routing simulator.

Test input scope is restricted to construction/provenance and aggregate labels,
success patterns and recorded-cost label definitions. No test examples are saved.
Outputs are exclusive-create; the sole historical mutation is a byte-preserving
append to report_notes.md. Run --verify-only to verify the completed audit.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import subprocess
from datetime import datetime, timezone
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / 'results/experiments'
OUT = EXP / 'label_quality_review_artifacts'
REPORT = EXP / 'label_quality_review.md'
BASE = EXP / 'EXP-000_baseline'
NAMES = {-1: 'Unresolved', 0: 'Easy', 1: 'Medium', 2: 'Hard'}
POOL = ['deepseek-v3.1-terminus', 'deepseek-r1-0528', 'gpt-5']
DATASETS = ('simpleqa', 'livecodebench')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()


def save(path, obj):
    with Path(path).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def csvsave(name, rows):
    with (OUT / name).open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(map(str, headers)) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(str(v).replace('|', '\\|').replace('\n', ' ') for v in r) + ' |' for r in rows])


def pct(n, d):
    return 100 * n / d if d else 0.0


def independent_request(record, ds):
    # Independently specified from the documented construction contract; no
    # application preprocessing or label functions are imported.
    text = record.get('origin_query') or record.get('prompt')
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Missing request text')
    marker = '### Format: You will use the following starter code'
    if ds == 'livecodebench' and marker in record.get('prompt', ''):
        match = re.search(r'```python\n(.*?)```', record['prompt'].split(marker, 1)[1], flags=re.S)
        if not match:
            raise ValueError('Missing starter code')
        text += '\n\nStarter code:\n```python\n' + match[1] + '```'
    return text.strip()


def qhash(text):
    return hashlib.sha256(' '.join(text.split()).encode('utf-8')).hexdigest()


def independent_label(scores):
    if any(s is None for s in scores):
        return None
    if any(not isinstance(s, (int, float)) or s not in (0, 1) for s in scores):
        raise ValueError('Non-binary observed score')
    passed = [i for i, s in enumerate(scores) if s == 1]
    return passed[0] if passed else -1


def good_cost(c):
    return isinstance(c, (int, float)) and math.isfinite(c) and c >= 0


def hash_inventory(paths):
    result = {}
    for i, path in enumerate(sorted(set(paths))):
        result[rel(path)] = sha(path)
        if i and i % 150 == 0:
            print(f'Preservation checksums: {i} files', flush=True)
    return result


def compare_expected(expected, actual):
    bad = [k for k, v in expected.items() if actual.get(k.replace('\\', '/')) != v]
    if bad:
        raise RuntimeError(f'Historical checksum mismatch: {bad[:5]} ({len(bad)} files)')


def verify():
    m = read(OUT / 'manifest.json')
    for group in ('protected_artifacts_sha256', 'artifacts_sha256'):
        for p, expected in m[group].items():
            if sha(ROOT / p) != expected:
                raise RuntimeError(f'Changed artifact: {p}')
    notes = (ROOT / 'results/report_notes.md').read_bytes()
    before = (OUT / 'report_notes_before.md').read_bytes()
    addition = (OUT / 'report_notes_append.md').read_bytes()
    assert notes == before + addition
    assert sha(ROOT / 'results/report_notes.md') == m['notes_after_sha256']
    print('Verified audit outputs, unchanged historical artifacts/registry, and exact append-only notes.', flush=True)


def main():
    if OUT.exists() or REPORT.exists():
        raise FileExistsError('Audit destination already exists; use --verify-only. Nothing overwritten.')
    historic = read(EXP / 'EXP-006_routing_decision_rules/manifest.json')
    paths = [ROOT / p for p in historic['protected_artifacts_sha256']]
    for directory in ('results', 'data/raw', 'data/processed', 'configs', 'scripts', 'src', 'tests'):
        paths += [p for p in (ROOT / directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    paths += [ROOT / 'data/provenance.json', ROOT / 'data/archive_manifest.json', ROOT / 'data/bench-release.tar.gz']
    paths += [p for p in (ROOT / 'data/upstream').rglob('*') if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts]
    before = hash_inventory(paths)
    compare_expected(historic['protected_artifacts_sha256'], before)
    compare_expected({f'results/experiments/EXP-006_routing_decision_rules/{k}': v
                      for k, v in historic['artifacts_sha256'].items()}, before)
    for item in read(BASE / 'manifest.json')['files']:
        assert before[rel(BASE / item['snapshot_path'])] == item['sha256']
    assert sha(ROOT / 'results/experiments/experiment_registry.csv') == historic['registry_after_sha256']
    assert sha(ROOT / 'results/report_notes.md') == historic['notes_after_sha256']
    provenance = read(ROOT / 'data/provenance.json')
    assert sha(ROOT / 'data/bench-release.tar.gz') == provenance['archive_sha256']
    for item in provenance['extracted']:
        p = Path(item['path'])
        assert before[p.as_posix()] == item['sha256']
        assert before[rel(BASE / 'evidence' / p)] == item['sha256']
    commit = subprocess.check_output(['git', '-C', str(ROOT / 'data/upstream'), 'rev-parse', 'HEAD'], text=True).strip()
    assert commit == provenance['repository_commit']
    OUT.mkdir()
    notes_before = (ROOT / 'results/report_notes.md').read_bytes()
    (OUT / 'report_notes_before.md').write_bytes(notes_before)
    selected = read(ROOT / 'data/processed/selected_pool.json')
    assert selected['pool'] == POOL
    config = read(ROOT / 'configs/experiment.json')
    # Metadata scan of original evaluations, never classifier predictions.
    latest = {}
    raw_meta = []
    for p in sorted((BASE / 'evidence/data/raw').rglob('*.json')):
        obj = read(p)
        key = (obj['dataset_name'], obj['split'], obj['model_name'])
        raw_meta.append({'path': rel(p), 'dataset': key[0], 'upstream_split': key[1], 'model': key[2],
                         'demo': bool(obj.get('demo')), 'records': len(obj['records']),
                         'fingerprint': obj.get('data_fingerprint'), 'sha256': before[rel(p)]})
        if not obj.get('demo'):
            latest[key] = p
    checks = {}
    distributions, patterns, cost_summary, directions, token_costs, selection_stats = [], [], [], [], [], []
    examples, source_records, source_anomalies = [], [], []
    all_ids = {}
    for ds in DATASETS:
        print(f'Independent label construction audit: {ds}', flush=True)
        rows = read(BASE / f'evidence/data/processed/{ds}.json')
        splits = read(BASE / f'evidence/data/processed/{ds}_splits.json')
        assert before[f'data/processed/{ds}.json'] == before[rel(BASE / f'evidence/data/processed/{ds}.json')]
        assert before[f'data/processed/{ds}_splits.json'] == before[rel(BASE / f'evidence/data/processed/{ds}_splits.json')]
        saved = {r['qid']: r for r in rows}
        maps, corpus, index_qids = {}, set(), defaultdict(set)
        duplicate_rows = duplicate_indices = contradictory = missing_scores = invalid_costs = zero_costs = 0
        score_grade_disagreements = 0
        raw_duplicate_by_model = {}
        for model in config['performance_cost_pool']:
            p = latest.get((ds, 'test', model))
            if p is None:
                continue
            obj = read(p)
            chosen = model in POOL
            mapping, indices = {}, Counter()
            dup, conflict = 0, 0
            for r in obj['records']:
                text = independent_request(r, ds)
                q = qhash(text)
                corpus.add(q)
                if not chosen:
                    continue
                indices[r['index']] += 1
                index_qids[r['index']].add(q)
                score, cost = r.get('score'), r.get('cost')
                if score is not None and (not isinstance(score, (int, float)) or score not in (0, 1)):
                    raise ValueError('Invalid binary source score')
                missing_scores += score is None
                invalid_costs += not good_cost(cost)
                zero_costs += cost == 0
                if ds == 'simpleqa':
                    score_grade_disagreements += score is not None and score != int(r.get('prediction') == 'A')
                if q in mapping:
                    dup += 1
                    if (mapping[q]['score'], mapping[q]['cost']) != (score, cost):
                        mapping[q]['ambiguous'] = True
                        conflict += 1
                    continue
                mapping[q] = {'score': score, 'cost': cost, 'index': r['index'], 'text': text, 'ambiguous': False,
                              'prompt_tokens': r.get('prompt_tokens'), 'completion_tokens': r.get('completion_tokens'),
                              'empty_output': not (r.get('raw_output') or '').strip(),
                              'failure_marker': (r.get('raw_output') or '').startswith(('Generation failed:', 'Processing failed'))}
            if chosen:
                maps[model] = mapping
                duplicate_rows += dup
                duplicate_indices += sum(v - 1 for v in indices.values())
                contradictory += conflict
                raw_duplicate_by_model[model] = {'duplicate_question_rows': dup, 'contradictory_duplicates': conflict}
                source_records.append({'dataset': ds, 'model': model, 'path': rel(p), 'sha256': before[rel(p)],
                                       'records': len(obj['records']), 'fingerprint': obj.get('data_fingerprint'),
                                       'upstream_split': obj['split'], 'demo': obj.get('demo')})
        common = set.intersection(*(set(maps[m]) for m in POOL))
        complete = {q for q in common if all(maps[m][q]['score'] is not None and good_cost(maps[m][q]['cost'])
                                            and not maps[m][q]['ambiguous'] for m in POOL)}
        c = Counter()
        c['saved_duplicate_qids'] = len(rows) - len(saved)
        c['source_only_complete_qids'] = len(complete - set(saved))
        c['saved_not_complete_qids'] = len(set(saved) - complete)
        c['missing_split_ids'] = len(corpus - set(splits))
        c['extra_split_ids'] = len(set(splits) - corpus)
        c['indices_with_multiple_requests'] = sum(len(v) > 1 for v in index_qids.values())
        audited = []
        group_parts, normalized_parts = defaultdict(set), defaultdict(set)
        for q in sorted(complete):
            rr = [maps[m][q] for m in POOL]
            scores = [r['score'] for r in rr]
            costs = [r['cost'] for r in rr]
            y = independent_label(scores)
            part = splits[q]['partition']
            r = saved.get(q)
            if r is None:
                continue
            c['label_mismatches'] += r['label'] != y
            c['score_vector_mismatches'] += r['scores'] != scores
            c['cost_vector_mismatches'] += r['costs'] != costs
            c['index_vector_mismatches'] += r['original_indices'] != [x['index'] for x in rr]
            c['qid_text_mismatches'] += qhash(r['text']) != q
            c['source_text_mismatches'] += any(' '.join(x['text'].split()) != ' '.join(r['text'].split()) for x in rr)
            c['partition_mismatches'] += r['partition'] != part
            c['group_mismatches'] += r['group'] != splits[q]['group']
            group_parts[r['group']].add(part)
            normalized_parts[' '.join(r['text'].lower().split())].add(part)
            winners = [i for i, s in enumerate(scores) if s == 1]
            # Only successful responses compete; exact recorded float costs,
            # ties break toward the earlier fixed tier (never an arbitrary model).
            cost_y = min(winners, key=lambda i: (costs[i], i)) if winners else -1
            tied = len([i for i in winners if costs[i] == costs[cost_y]]) > 1 if winners else False
            nonmono = any(scores[i] > scores[i + 1] for i in (0, 1))
            row = {'qid': q, 'part': part, 'y': y, 'cost_y': cost_y, 'scores': scores, 'costs': costs,
                   'nonmonotonic': nonmono, 'tied': tied}
            audited.append(row)
            for i, observed in enumerate(rr):
                flags = {'zero_cost': observed['cost'] == 0,
                         'negative_tokens': any(isinstance(observed[k], (int, float)) and observed[k] < 0
                                                for k in ('prompt_tokens', 'completion_tokens')),
                         'empty_output': observed['empty_output'], 'failure_marker': observed['failure_marker']}
                if any(flags.values()):
                    # Aggregate only, including for test records. No QID/text.
                    key = {'dataset': ds, 'model': POOL[i], 'partition': part, 'label': NAMES[y],
                           'observed_score': observed['score'], **flags}
                    previous = next((x for x in source_anomalies if all(x[k] == v for k, v in key.items())), None)
                    if previous is None:
                        source_anomalies.append({**key, 'count': 1})
                    else:
                        previous['count'] += 1
            # Explicit guard: no test per-question output, even mismatches.
            if part in ('train', 'validation'):
                kind = 'cost_disagreement' if y != cost_y else 'nonmonotonic' if nonmono else None
                if kind and sum(x['dataset'] == ds and x['kind'] == kind for x in examples) < 3:
                    examples.append({'dataset': ds, 'partition': part, 'qid': q, 'kind': kind,
                                     'request_excerpt': r['text'][:180].replace('\n', ' '),
                                     'scores': scores, 'costs': costs,
                                     'fixed_tier': NAMES[y], 'cheapest_successful': NAMES[cost_y]})
        c['cross_partition_group_overlap'] = sum(len(v) > 1 for v in group_parts.values())
        c['cross_partition_casefold_text_overlap'] = sum(len(v) > 1 for v in normalized_parts.values())
        near_pairs = read(ROOT / f'results/{ds}_near_duplicates.json')
        c['saved_near_pairs_split_across_partitions'] = sum(splits[a]['partition'] != splits[b]['partition'] for a, b, *_ in near_pairs)
        checks[ds] = {'available_union_questions': len(corpus), 'selected_common_questions': len(common),
                      'complete_questions': len(complete), 'excluded_missing_or_ambiguous': len(corpus - complete),
                      'selected_missing_evaluations': sum(len(corpus - set(maps[m])) for m in POOL),
                      'selected_missing_scores': missing_scores, 'selected_invalid_costs': invalid_costs,
                      'selected_zero_costs': zero_costs, 'selected_duplicate_question_rows': duplicate_rows,
                      'selected_duplicate_indices': duplicate_indices, 'selected_contradictory_duplicates': contradictory,
                      'simpleqa_score_vs_saved_grader_letter_mismatches': score_grade_disagreements,
                      'construction_checks': dict(c), 'saved_near_duplicate_pairs_checked': len(near_pairs),
                      'raw_duplicate_by_model': raw_duplicate_by_model}
        if any(c.values()) or missing_scores or invalid_costs or contradictory or score_grade_disagreements:
            raise RuntimeError(f'Construction defect found; preserve inputs and investigate: {ds}: {dict(c)}')
        all_ids[ds] = set(saved)
        for part in ('all', 'train', 'validation', 'test'):
            subset = [r for r in audited if part == 'all' or r['part'] == part]
            available = len(corpus) if part == 'all' else sum(v['partition'] == part for v in splits.values())
            n, resolved = len(subset), sum(r['y'] >= 0 for r in subset)
            counts = Counter(r['y'] for r in subset)
            row = {'dataset': ds, 'partition': part, 'available': available, 'complete': n,
                   'excluded': available - n, 'resolved': resolved, 'unresolved': counts[-1]}
            for y in (0, 1, 2, -1):
                name = NAMES[y].lower()
                row[name + '_n'] = counts[y]
                row[name + '_pct_all_complete'] = pct(counts[y], n)
                if y >= 0:
                    row[name + '_pct_resolved'] = pct(counts[y], resolved)
            distributions.append(row)
            patterns_count = Counter(''.join(str(int(v)) for v in r['scores']) for r in subset)
            for bits in itertools.product((0, 1), repeat=3):
                pattern = ''.join(map(str, bits))
                patterns.append({'dataset': ds, 'partition': part, 'pattern_small_medium_strong': pattern,
                                 'label': NAMES[independent_label(list(bits))],
                                 'nonmonotonic': any(bits[i] > bits[i + 1] for i in (0, 1)),
                                 'count': patterns_count[pattern], 'pct_complete': pct(patterns_count[pattern], n)})
            different = [r for r in subset if r['y'] != r['cost_y']]
            nm = sum(r['nonmonotonic'] for r in subset)
            cost_summary.append({'dataset': ds, 'partition': part, 'complete_n': n, 'resolved_n': resolved,
                                 'disagreements': len(different), 'pct_resolved': pct(len(different), resolved),
                                 'pct_complete': pct(len(different), n), 'nonmonotonic_n': nm,
                                 'nonmonotonic_pct_complete': pct(nm, n),
                                 'actual_cost_order_violations': sum(not(r['costs'][0] <= r['costs'][1] <= r['costs'][2]) for r in subset),
                                 'minimum_success_cost_ties': sum(r['tied'] for r in subset)})
            for a, b in ((0, 1), (0, 2), (1, 2)):
                count = sum(r['y'] == a and r['cost_y'] == b for r in subset)
                directions.append({'dataset': ds, 'partition': part, 'fixed_tier': NAMES[a],
                                   'cheapest_successful_tier': NAMES[b], 'count': count,
                                   'pct_resolved': pct(count, resolved)})
        train = [r for r in audited if r['part'] == 'train']
        recorded_stats = selected['statistics'][ds]
        assert len(train) == recorded_stats['train_n']
        for i, model in enumerate(POOL):
            acc = statistics.mean(r['scores'][i] for r in train)
            bill = statistics.mean(r['costs'][i] for r in train)
            assert math.isclose(acc, recorded_stats['train_accuracy'][i], abs_tol=1e-12)
            assert math.isclose(bill, recorded_stats['train_mean_cost'][i], abs_tol=1e-12)
            assert sum(r['y'] == i for r in train) == recorded_stats['train_label_counts'][i]
            selection_stats.append({'dataset': ds, 'model': model, 'training_requests': len(train),
                                    'training_success_pct': 100 * acc, 'training_mean_recorded_usd': bill})
            rr = list(maps[model].values())
            cc, pt, ct = [r['cost'] for r in rr], [r['prompt_tokens'] for r in rr], [r['completion_tokens'] for r in rr]
            token_costs.append({'dataset': ds, 'model': model, 'requests': len(rr),
                               'cost_min_usd': min(cc), 'cost_mean_usd': statistics.mean(cc), 'cost_max_usd': max(cc),
                               'prompt_tokens_min': min(pt), 'prompt_tokens_mean': statistics.mean(pt), 'prompt_tokens_max': max(pt),
                               'completion_tokens_min': min(ct), 'completion_tokens_mean': statistics.mean(ct),
                               'completion_tokens_max': max(ct),
                               'medium_config_fallback_formula_matches': sum(math.isclose(r['cost'],
                                   (r['prompt_tokens'] * .50 + r['completion_tokens'] * 2.15) / 1e6,
                                   rel_tol=1e-9, abs_tol=1e-12) for r in rr) if i == 1 else None})
    checks['cross_dataset_exact_request_hash_overlap'] = len(all_ids['simpleqa'] & all_ids['livecodebench'])
    checks['source_archive_sha256'] = provenance['archive_sha256']
    checks['pinned_repository_commit'] = commit
    checks['extracted_raw_files_verified'] = len(provenance['extracted'])
    checks['existing_seed'] = config['seed']
    checks['classifier_inference_runs'] = checks['training_runs'] = checks['test_classifier_evaluations'] = 0
    checks['scope'] = 'Test labels/raw benchmark records only: construction/provenance and aggregate label, pattern and cost-definition audits. No classifier test predictions parsed; no test examples saved.'
    for ds, count in (('simpleqa', 3), ('livecodebench', 51)):
        assert next(r for r in cost_summary if r['dataset'] == ds and r['partition'] == 'all')['disagreements'] == count
    payload = {'checks': checks, 'distributions': distributions, 'patterns': patterns,
               'cost_comparison': cost_summary, 'cost_disagreement_directions': directions,
               'token_cost_metadata': token_costs, 'verified_selected_pool_training_statistics': selection_stats,
               'selected_raw_sources': source_records, 'raw_run_metadata': raw_meta,
               'representative_training_validation_examples': examples,
               'source_metadata_anomalies': source_anomalies}
    save(OUT / 'audit_results.json', payload)
    csvsave('source_metadata_anomalies.csv', source_anomalies)
    for name, rows in [('distributions', distributions), ('success_patterns', patterns),
                       ('cost_comparison', cost_summary), ('cost_disagreement_directions', directions),
                       ('token_cost_metadata', token_costs), ('selection_training_statistics', selection_stats)]:
        csvsave(name + '.csv', rows)
    sources = ['src/capability_poc/data.py', 'src/capability_poc/prepare.py', 'src/capability_poc/experiments.py',
               'configs/experiment.json', 'configs/prices.json', 'results/model_selection.md',
               'results/model_pool_candidates.json', 'data/provenance.json',
               'data/upstream/generators/generator.py', 'data/upstream/evaluation/base_evaluator.py',
               'data/upstream/evaluation/SimpleQA/simpleqa.py', 'data/upstream/evaluation/SimpleQA/prompts.py',
               'data/upstream/evaluation/LiveCodeBench/livecodebench.py', 'data/upstream/data_collector/runner.py',
               'data/upstream/config/data_collector_proprietary_model_config.yaml',
               'data/upstream/data/LiveCodeBench/README.md', 'scripts/audit_label_quality.py']
    for name in sources:
        dest = OUT / 'methodology_sources' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    save(OUT / 'protocol.json', {'audit_kind': 'non-training methodological audit', 'date_utc': datetime.now(timezone.utc).isoformat(),
                               'pool': POOL, 'inputs': source_records, 'protected_scope': 'All historical results, checkpoints from previous manifest, raw evaluations, processed data, local upstream, code and configurations',
                               'allowed_test_scope': checks['scope'], 'cost_label_rule': 'argmin (recorded cost, fixed tier index) among score=1; unresolved stays -1; no repricing',
                               'new_model_selection': False, 'registry_change': False})
    write_report(payload)
    addition = make_notes(payload).encode('utf-8')
    (OUT / 'report_notes_append.md').write_bytes(addition)
    # Verify preservation before making the only authorized historical append.
    after = hash_inventory([ROOT / p for p in before])
    assert before == after
    assert (ROOT / 'results/report_notes.md').read_bytes() == notes_before
    with (ROOT / 'results/report_notes.md').open('ab') as f:
        f.write(addition)
    protected = {k: v for k, v in before.items() if k != 'results/report_notes.md'}
    artifacts = hash_inventory([p for p in OUT.rglob('*') if p.is_file()] + [REPORT])
    save(OUT / 'manifest.json', {'audit_kind': 'non-training methodological audit', 'training_runs': 0,
                               'classifier_inference_runs': 0, 'test_classifier_evaluation': False,
                               'protected_unchanged': True, 'protected_artifacts_sha256': protected,
                               'artifacts_sha256': artifacts, 'notes_before_sha256': hashlib.sha256(notes_before).hexdigest(),
                               'notes_after_sha256': sha(ROOT / 'results/report_notes.md'),
                               'registry_sha256': sha(EXP / 'experiment_registry.csv'),
                               'source_archive_sha256': provenance['archive_sha256']})
    print('Audit and append-only report notes complete. Historical artifacts and registry unchanged.', flush=True)


def write_report(p):
    d, cs = p['distributions'], p['cost_comparison']
    aggregate = [r for r in cs if r['partition'] == 'all']
    distribution_table = table(['Dataset', 'Partition', 'Available / complete', 'Resolved', 'Easy n (%)', 'Medium n (%)', 'Hard n (%)', 'Unresolved n (%)'],
        [[r['dataset'], r['partition'], f"{r['available']} / {r['complete']}", r['resolved']] +
         [f"{r[k + '_n']} ({r[k + '_pct_all_complete']:.2f}%)" for k in ('easy', 'medium', 'hard', 'unresolved')] for r in d])
    resolved_table = table(['Dataset', 'Partition', 'Resolved n', 'Easy %', 'Medium %', 'Hard %'],
        [[r['dataset'], r['partition'], r['resolved']] + [f"{r[k + '_pct_resolved']:.2f}" for k in ('easy', 'medium', 'hard')] for r in d])
    pattern_table = table(['Pattern Small/Medium/Strong (1=Pass)', 'Label', 'Non-monotonic', 'SimpleQA n (%)', 'LiveCodeBench n (%)'],
        [[bits, next(r['label'] for r in p['patterns'] if r['pattern_small_medium_strong'] == bits),
          'Yes' if any(int(bits[i]) > int(bits[i+1]) for i in (0, 1)) else 'No'] +
         [next(f"{r['count']} ({r['pct_complete']:.2f}%)" for r in p['patterns'] if r['dataset'] == ds and r['partition'] == 'all' and r['pattern_small_medium_strong'] == bits) for ds in DATASETS]
         for bits in map(''.join, itertools.product('01', repeat=3))])
    cost_table = table(['Dataset', 'Partition', 'Resolved', 'Different', '% resolved', '% all complete', 'Cost-order violations', 'Minimum-cost ties'],
        [[r['dataset'], r['partition'], r['resolved_n'], r['disagreements'], f"{r['pct_resolved']:.3f}", f"{r['pct_complete']:.3f}",
          r['actual_cost_order_violations'], r['minimum_success_cost_ties']] for r in cs])
    direction_table = table(['Dataset', 'Fixed tier → cheapest successful tier', 'n', '% resolved'],
        [[r['dataset'], f"{r['fixed_tier']} → {r['cheapest_successful_tier']}", r['count'], f"{r['pct_resolved']:.3f}"]
         for r in p['cost_disagreement_directions'] if r['partition'] == 'all'])
    training_table = table(['Dataset', 'Selected LLM', 'Training n', 'Observed training success %', 'Mean recorded cost USD'],
        [[r['dataset'], r['model'], r['training_requests'], f"{r['training_success_pct']:.3f}", f"{r['training_mean_recorded_usd']:.9f}"] for r in p['verified_selected_pool_training_statistics']])
    integrity_table = table(['Dataset', 'Available / complete / excluded', 'Missing evaluations / scores', 'Invalid / zero costs', 'Duplicate / contradictory rows', 'Label mismatches', 'Other construction mismatches'],
        [[ds, f"{p['checks'][ds]['available_union_questions']} / {p['checks'][ds]['complete_questions']} / {p['checks'][ds]['excluded_missing_or_ambiguous']}",
          f"{p['checks'][ds]['selected_missing_evaluations']} / {p['checks'][ds]['selected_missing_scores']}",
          f"{p['checks'][ds]['selected_invalid_costs']} / {p['checks'][ds]['selected_zero_costs']}",
          f"{p['checks'][ds]['selected_duplicate_question_rows']} / {p['checks'][ds]['selected_contradictory_duplicates']}",
          p['checks'][ds]['construction_checks']['label_mismatches'],
          sum(v for k, v in p['checks'][ds]['construction_checks'].items() if k != 'label_mismatches')] for ds in DATASETS])
    examples_table = table(['Dataset', 'Partition', 'Reason', 'QID', 'Scores S/M/H', 'Recorded costs USD S/M/H', 'Fixed → cost label', 'Request excerpt'],
        [[r['dataset'], r['partition'], r['kind'], r['qid'], str(r['scores']), str(r['costs']),
          f"{r['fixed_tier']} → {r['cheapest_successful']}", r['request_excerpt']] for r in p['representative_training_validation_examples']])
    costs_tokens = table(['Dataset', 'Model', 'Cost min / mean / max USD', 'Completion tokens min / mean / max'],
        [[r['dataset'], r['model'], f"{r['cost_min_usd']:.8f} / {r['cost_mean_usd']:.8f} / {r['cost_max_usd']:.8f}",
          f"{r['completion_tokens_min']} / {r['completion_tokens_mean']:.1f} / {r['completion_tokens_max']}"] for r in p['token_cost_metadata']])
    sources_table = table(['Source', 'SHA-256'], [[r['path'], r['sha256']] for r in p['selected_raw_sources']])
    nonmono = '; '.join(f"{r['dataset']}: {r['nonmonotonic_n']}/{r['complete_n']} ({r['nonmonotonic_pct_complete']:.2f}%)" for r in aggregate)
    anomaly_table = table(['Dataset', 'Model', 'Partition', 'Fixed label', 'Score', 'Zero cost', 'Negative tokens', 'Empty output', 'n'],
        [[r['dataset'], r['model'], r['partition'], r['label'], r['observed_score'],
          r['zero_cost'], r['negative_tokens'], r['empty_output'], r['count']] for r in p['source_metadata_anomalies']])
    text = f'''# Label quality and research-target audit

## 1. Executive summary and scope

This non-training methodological audit independently reconstructs labels from the preserved original benchmark observations. No label-construction defects were found: all 5,381 saved labels, selected score/cost/index vectors, request hashes and saved partitions agree with the independent reconstruction. All selected evaluations have complete binary scores and finite nonnegative recorded costs. However, nine SimpleQA GPT-5 records have empty output and zero cost; five also have impossible negative completion-token counts. These are confirmed source metadata anomalies and a capability/cost interpretation concern. No historical artifacts or registry entries were changed. Report notes were appended with the previous bytes retained.

Observed non-monotonic success is {nonmono}. Fixed-tier and cheapest-successful-response labels disagree on 3/2,444 resolved SimpleQA requests (0.123%) and 51/954 LiveCodeBench requests (5.346%). These are different target definitions, rather than evidence of incorrectly implemented labels.

Retain **Target A: minimum observed successful fixed tier** as the primary thesis target. Interpret capability relative to this fixed pool and these recorded evaluations. Keep routing correctness and recorded cost as separate downstream outcomes. Target B is a justified future sensitivity analysis, requiring separate authorization and an explicit evaluation protocol.

Further qualifications matter before final evaluation: pool eligibility used evaluation availability/validity across the full corpus, although ranking used training outcomes; and EXP-000 already reported test results historically. Therefore neither completely training-only pool eligibility nor an entirely never-observed final test set should be claimed. These are methodological limitations, distinct from the source metadata anomalies and from label/split corruption (none observed).

Only source evaluations, label records, metadata and methodology code were parsed. Test-partition reads were restricted to construction/provenance and aggregate label, success-pattern and cost-definition checks. No classifier predictions, classifier test errors or performance files were parsed. No training, inference, classifier scoring, routing simulation, repricing or model selection was performed. Historical classifier artifacts were read only as opaque bytes for checksums.

## 2. Research target definition

The thesis asks whether request text predicts the LLM capability level needed for cost-efficient routing. The operational target is the earliest successful observation in a preselected tier order. It is a pool-relative empirical proxy, conditional on at least one selected model succeeding; it is not a measurement of intrinsic difficulty or a guarantee of future success.

| Dimension | Target A: minimum observed successful fixed tier | Target B: minimum recorded cost among successful responses |
| --- | --- | --- |
| Definition | First success in Small → Medium → Strong | Minimum bill among models with score 1; earlier tier breaks ties |
| Thesis capability objective | Direct operational match, with pool-relative qualification | Predicts the cheapest observed successful model, with weaker capability interpretation |
| Cost-efficient routing | Capability prediction supports a router; efficiency must be measured separately | Direct retrospective per-request bill objective, not an ex ante cost guarantee |
| Non-monotonic success | Keeps first success; later failures remain visible | Compares all successful models; later failure simply disqualifies that response |
| Dependence on pool | Strong; changing pool/order changes labels | Strong; changing pool or available observations changes labels |
| Dependence on token bills | No dependence once order is frozen | Direct dependence on output length, tokenization, provider charges and price regime |
| Reproducibility | Frozen order, observations and hashes reproduce labels | Frozen observations, costs and tie rule reproduce labels |
| Deployment limitation | One observed success is not a calibrated success probability | The realized output bill and success are unknown before generation |

Primary Target A should be described as **minimum observed successful fixed capability tier**. Target B can later test sensitivity to a different objective, while retaining the original labels and reporting the analyses separately. It should not be substituted post hoc because it gives more favorable results. No alternative labels have been written to the processed datasets.

## 3. Exact labeling implementation and independent verification

`src/capability_poc/data.py` accepts correctness only as numeric 0 or 1; `None` remains missing. `label()` returns `None` for any missing selected result, otherwise the first index with score 1, or -1 when all fail. Easy=0, Medium=1, Hard=2, Unresolved=-1. Missing results are not failures. Costs must be finite, numeric and nonnegative; zero is accepted by the original predicate. Nine zero costs are observed in SimpleQA GPT-5 records. Token-count validity and empty-output status are not complete-case criteria in the original implementation; this is an important qualification to “complete.”

`prepare.aligned_records()` joins on SHA-256 of whitespace-normalized request text, rather than relying only on local row indices. For coding requests the starter-code block is recovered from the formatted prompt and appended to the original problem text; generated answers, costs and correctness are not input features. Duplicate question hashes with contradictory score/cost observations are flagged as ambiguous and excluded, not averaged. Complete eligibility requires all three valid evaluations. Non-demo release runs use the lexicographically latest filename per dataset/source-split/model; this is a fixed run-selection policy, not a best-outcome search.

The independent standard-library auditor `scripts/audit_label_quality.py` imports no application label function or classifier. It reconstructs requests, hashes, binary vectors and first-successful labels from the EXP-000 raw snapshot and compares against both the saved snapshot and byte-identical current processed data. It checks all extracted raw-file checksums against provenance and original preservation records, split membership/group IDs, original indices, complete eligibility, and selected-pool training summaries.

{integrity_table}

Every individual construction-check count is saved in `label_quality_review_artifacts/audit_results.json`. Saved group assignments are disjoint across partitions; saved near-duplicate pair endpoints remain in the same partition. Exact request hashes are unique within each dataset, and case-normalized text does not cross partitions. Cross-dataset exact request-hash overlap: {p['checks']['cross_dataset_exact_request_hash_overlap']}. These checks verify the saved construction; they do not prove the absence of all semantic duplicates or benchmark contamination in pretrained LLMs. Near-duplicate detection was not redefined or splits regenerated.

## 4. Selected LLM pool and rationale

The same pool and tier order are used for both datasets and all preserved experiments:

| Role | Exact benchmark identifier | Frozen published input / output USD per million tokens |
| --- | --- | --- |
| Small | deepseek-v3.1-terminus | 0.27 / 1.00 |
| Medium | deepseek-r1-0528 | 0.571 / 2.286 |
| Strong | gpt-5 | 1.25 / 10.00 |

Roles denote relative routing tiers; Small does not assert a small parameter count. Pool selection searched triples in the configured 13-model performance/cost pool. It required strictly increasing published input and output prices, at least 90% common valid coverage on each dataset, at least five training examples in each resolved class, nondecreasing training mean correctness, and increasing training mean recorded cost on both datasets. Eligible pools were ranked by mean Small-to-Strong training correctness gain over the two datasets, then lower summed mean training cost, then lexicographic identifiers. Four candidates were saved; the selected pool's mean gain was 0.2226594301 and summed training mean cost 0.0982052199 USD. This audit verifies the existing selected-pool statistics and saved ordering; it does not conduct another pool search.

{training_table}

**Selection provenance qualification:** group splits were constructed first using request text only. Candidate correctness, costs, minimum class support and ranking use training requests only. However, candidate existence and the >=90% complete-coverage predicate use the full corpus, including held-out evaluation presence, nonmissing-score status, cost validity and ambiguous-duplicate status. This is availability-based conditioning on held-out metadata, not an observed use of held-out correctness values in ranking. Earlier shorthand “training-only selection” should be qualified accordingly; historical documents remain preserved. No pool is changed by this audit. The monotonicity constraints are averages on training observations, not per-request guarantees or an external capability validation.

## 5. Dataset and split distributions

Percentages in the first table use all complete requests in that row. Available equals complete in every split; no selected-pool requests are excluded for missingness or ambiguity. Resolved equals Easy+Medium+Hard. Unresolved requests remain in the dataset but are excluded from three-class classifier fitting and classification metrics.

{distribution_table}

For class-imbalance interpretation, the next table uses **resolved requests only** as denominator.

{resolved_table}

The saved seed-42 split used request-only connected near-duplicate groups, char-5gram hashed cosine >=0.95, and approximately 70/15/15 GroupShuffleSplit partitions. It was not stratified by pool-derived labels. Label-dependent filtering therefore did not drop a resolved tier; it conditioned classification on solvability. All training and evaluation classes have positive support. LiveCodeBench has few Hard requests, especially nine in validation, limiting stable per-class comparisons and any validation subdivision.

LiveCodeBench resolved Easy prevalence is 73.15% in training versus 80.14% in validation and 74.82% in the test construction audit. Validation therefore has a 6.99 percentage-point excess of Easy relative to training. Its Hard fraction is 10.39% in training and 6.38% in validation. SimpleQA resolved proportions are more similar across partitions, though Medium is consistently the smallest resolved class. These are descriptive label differences, not measured classifier effects or statistical significance claims. Test aggregate counts have not been used to change a model or policy.

Imbalance can favor Easy predictions under accuracy-oriented loss/selection, reduce minority-gradient representation and make accuracy misleading for Logistic Regression, SVM and DistilBERT. It does not by itself explain every error or establish why a particular model collapsed. Preserved EXP-001/EXP-003/EXP-004/EXP-005 evidence already shows that changing weighting or loss normalization has model-dependent consequences; this audit adds no classifier performance measurement. Macro F1 and per-class recall remain necessary alongside accuracy, and routing quality/cost must be evaluated separately.

## 6. All eight observed success patterns

Pattern bits are Small, Medium, Strong. Non-monotonic means an earlier tier succeeds while a later tier fails, equivalent to an adjacent 1→0 transition. Percentages use all complete requests. Split-specific versions are in `success_patterns.csv`.

{pattern_table}

Non-monotonic totals: {nonmono}. Patterns 100, 101 and 110 remain Easy; 010 remains Medium. In 001 the label is Hard, and 000 is Unresolved. A Hard label means only Strong succeeded in this observation; an Easy label never guarantees Medium or Strong will also succeed. These are confirmed observations rather than internally contradictory labels.

Interpreting the labels as intrinsic difficulty would additionally require a validated capability hierarchy across task families, reliable/repeated success estimates, dependable scoring, stable generation settings and a justification that request-text features generalize beyond this pool. Those assumptions have not been established. A softmax class probability estimates a class-label distribution under the learned task; it does not directly estimate each LLM's success probability, especially with non-monotonic patterns and unresolved requests.

Representative examples below are restricted to training and validation. They illustrate definition differences without exposing final-test questions or classifier errors.

{examples_table}

## 7. Fixed-tier versus cheapest realized successful response

The independent comparison considers only models with stored score=1, then minimizes `(recorded_cost, fixed_tier_index)` using original finite floating-point values, without rounding before comparison. Unresolved requests have no successful-cost target and are retained as Unresolved. Equal minimum bills prefer the earliest successful tier. Missing evaluations/invalid costs would be excluded and reported rather than treated as cheap successful responses. The nine observed zero bills are flagged and retained under the existing validity rule. All nine belong to unsuccessful GPT-5 responses, so none enters the successful-cost competition or explains the 3/51 disagreements. Missing/invalid selected-cost counts are zero; zero cost does not establish genuinely free inference.

{cost_table}

{direction_table}

Disagreements can only move from Easy to Medium/Hard or Medium to Hard, since a lower successful tier would already have been chosen by Target A. They occur when a later successful model produces a lower actual bill than the first successful tier. Per-request cost-order violations are more frequent than target disagreements because a cheaper model may fail or the first successful model may still be the cheapest successful option. A realized-cost disagreement is an objective mismatch, not a label-construction error or a measured correctness-scoring error.

Recorded costs and response lengths vary substantially:

{costs_tokens}

The frozen selection catalog is dated 2026-11-23; evaluation filenames indicate 2025 collection. The catalog is a selection snapshot, not proof of historical tariffs. The pinned upstream generator first uses `usage.cost` when present, otherwise a configured prompt/completion-token formula, otherwise zero (including calculation errors). The selected Medium backend configuration supplies 0.50/2.15 USD per million input/output tokens, different from the later published catalog; the Small and Strong configurations request provider usage costs. The supporting metadata table records how many Medium bills match that fallback formula. Per-record metadata do not identify whether each bill came from API usage or fallback, so provider invoices and the exact accounting provenance cannot be independently verified.

Bills share the benchmark's USD convention and can support its recorded-cost simulation, with this comparability limitation: provider contracts, tokenizers, generation/reasoning lengths, caching and historical prices are not standardized by a single later catalog. Output length is one documented mechanism for realized ordering reversals, not a measured causal attribution for every disagreement. All 4,326 SimpleQA and 1,055 LiveCodeBench Medium bills match the pinned fallback token-price formula within 1e-9 relative / 1e-12 absolute tolerance, although equality alone does not prove which generator branch executed. Prices alone cannot replace observed bills. Judge/evaluation and classifier overhead are not automatically included in the recorded generator bill; these are recorded LLM response costs, not measured full deployment expenditure. No costs were recomputed or repriced for this audit.

### Confirmed source metadata anomalies

{anomaly_table}

Nine SimpleQA GPT-5 observations contain empty output, stored judge category C, score 0 and cost 0 (five training, one validation, three test). Five have negative completion-token counts: -36, -21 and -2 in training; two test records have negative counts, reported here only as an aggregate count. All other selected observations have nonnegative token counts, nonempty output and no stored generation/processing-failure marker. Seven of the nine questions are Unresolved and two are Easy; no Medium/Hard label is among these nine. The stored scores thus reproduce the current labels exactly, but an empty response cannot establish the model's underlying inability to solve the request. The release does not establish whether these are failed generation, provider-accounting or other collector problems. The pinned generator rejects None content but does not reject an empty string, and it copies usage token counts without nonnegativity checks; this is a plausible admission path, not proof of the exact runtime cause.

Negative token counts are a confirmed metadata defect. Zero bills with empty outputs are confirmed accounting/response anomalies whose true bill and cause are unknown. Retain these records unchanged and explicitly identify the primary analysis as an as-recorded benchmark analysis. A final protocol must declare their treatment and cost-accounting limits before evaluation; do not silently treat zero as verified free service, impute a price, relabel, remove records or infer a scoring error rate. No alternate classifier scoring or routing was conducted on these cases.

## 8. Label uncertainty and benchmark limitations

| Evidence status | Finding | Consequence |
| --- | --- | --- |
| Verified source behavior | SimpleQA is LLM-as-judge against a gold answer; only grade A is correct, B/C are failures. The grader prompt maps A/B/C to correct/incorrect/not attempted. Selected stored score/letter comparisons agree. | Factual grading differs from executable programming tests; refusal and wrong answer both become Fail. This does not independently validate judge decisions. |
| Verified source behavior, runtime identity unverified | BaseEvaluator defaults to Qwen2.5-72B-Instruct at temperature 0.2 and permits environment overrides; exact collection-time grader environment is not recorded per observation. The parser takes the first capital A/B/C match and defaults to C if absent. | Judge variation/parser sensitivity are plausible uncertainty sources; their activation and error rates are unknown. No regrading was performed. |
| Verified source behavior | LiveCodeBench extracts fenced Python, checks public/private tests with a six-second timeout, and requires every reported test result to be exactly True. Private-test decoding failure falls back to an empty private-test list; an empty total result list can satisfy the all-tests criterion. | Format, timeout and harness behavior can affect success. Stored aggregate scores lack enough test-level detail to measure how often fallback/empty tests occurred; these code paths are risks, not proven bad labels. No generated code or pickle payload was executed. |
| Verified observations | One retained evaluation per selected model/question; duplicate/contradictory retained rows: zero. Generator configurations use temperature 0.2. | A binary recorded outcome is not a repeated-trial probability. Stochasticity is plausible; neither variance nor actual label error rates are measured. |
| Confirmed source defect / anomaly | Five negative completion-token counts; nine zero-cost, empty-output SimpleQA GPT-5 failures, including seven all-fail questions. | Metadata are not universally reliable; recorded failure can include an operational/empty-response event. Underlying cause, counterfactual success and true bills are unknown. No repair or relabeling was performed. |
| Verified observations | Non-monotonic success and all-fail outcomes occur in both datasets. | Tier order is empirical/average, and unresolved requests are outside the supervised label support. Neither observation is automatically noise. |
| Verified selected-pool completeness | No missing/invalid selected evaluations or class-specific complete-case exclusions. | Missingness does not explain the observed selected-pool class imbalance. This does not establish completeness for every other release model. |
| Verified local provenance limitation | Pinned archive and code reproduce the local observations; the coding README names an upstream lite dataset without an immutable dataset revision and original contest metadata are not retained in processed requests. | Do not infer exact original benchmark revision, contamination freedom or deployment generalization from counts alone. |

The audit measures construction consistency and empirical target properties, **not true label error rates**. Without independent adjudication or repeated generation, no percentage can be interpreted as the fraction of semantically wrong labels. Successful completion of this audit does not validate the upstream judges or the capability hierarchy.

## 9. Unresolved questions and conditioning

The first distribution table reports unresolved proportions for every split. Overall, SimpleQA has 1,882/4,326 unresolved requests (43.50%); LiveCodeBench has 101/1,055 (9.57%). Training excludes 1,315/3,025 and 63/737 respectively. Classifier fitting/three-class validation are conditional on at least one selected model's recorded success. There is no supervised fourth-class or abstention target.

Existing routing code uses all complete requests, including unresolved. The chosen LLM's recorded cost is charged, and every selected model has zero correctness on an unresolved request. The privileged retrospective oracle chooses the least recorded bill for unresolved questions while still recording failure; it cannot solve them. This is verified from source code only, without running a routing simulation or reading classifier test choices. A three-class classifier must emit a tier for such inputs and cannot claim to detect unsolvable requests. Deployment will also contain out-of-pool and unsolvable requests; its distribution need not match either benchmark.

The thesis should state separately: (i) capability classification is conditional on observed solvability, and (ii) routing evaluation includes all complete requests and therefore pays for failures on unresolved cases. Do not interpret three-class accuracy/F1 as full-population solvability detection or as the achieved success rate. No fourth class has been introduced.

## 10. Implications for classifier training and routing

The supervised label conveys the earliest successful tier, but selecting a later tier does not necessarily preserve correctness because success is non-monotonic. Classification errors and routing errors are therefore related but not interchangeable. Routing correctness needs the selected LLM's observed outcome; quality, total recorded cost, cost per correct answer, overhead and savings versus a declared reference must be reported separately. Increasing minority recall or Macro F1 is not sufficient evidence of a better quality–cost trade-off. No router or seed is selected on the basis of this audit.

Existing feature generation uses request text rather than model-generated answers or evaluation costs. Saved group and index checks show no observed construction leakage. They cannot rule out pretrained-model benchmark exposure, semantic overlap below the grouping threshold, or adaptive reuse of validation evidence. EXP-006 explicitly remains exploratory because validation supported earlier fitting/checkpoint choices; its assessment subset does not undo that history.

## 11. Methodological recommendations

Retain the existing pool, labels and partitions. Define the primary endpoint as fixed-tier capability prediction on resolved requests and report all-complete routing as a distinct downstream task. Preserve negative results and every retained seed. A future Target B sensitivity analysis should use a separate immutable label artifact and an authorized protocol; this audit does not execute it. Additional independent judging, repeated generation, alternative pools or new datasets would address different uncertainties and require separately authorized work.

The **single recommended next step** is to prepare and seal a final evaluation protocol before any further performance evaluation: name the exact frozen checkpoints/seeds and routing policies, declared primary comparisons, population/denominators, unresolved treatment, as-recorded handling/disclosure of the empty-output and zero-cost anomalies, recorded-cost/overhead definitions, uncertainty reporting and no-adaptation rule, with hashes. State that historical EXP-000 test metrics already exist and that subsequent improvements were validation-driven. Any later test evaluation must be a disclosed frozen confirmation rather than an entirely untouched holdout claim. Do not use this audit's test label/cost aggregates to pick a model, loss, seed, threshold or acceptable quality-loss budget. Final evaluation requires separate authorization.

## 12. Remaining risks, provenance and reproducibility

**Observed defects:** five negative completion-token counts in original SimpleQA GPT-5 metadata. **Observed source anomalies:** nine zero-cost empty responses, all failures; their actual costs and runtime causes cannot be recovered. **No observed construction defects:** selected-pool labels, score/cost/index alignment, hashes, complete-case membership, groups and partitions agree with the defined rules. **Methodological limitations:** held-out availability entered pool eligibility; historical baseline test exposure; single stochastic outcomes; scoring/harness uncertainty; non-monotonic tier successes; conditional classification excluding unresolved; very small minority validation support; adaptive validation reuse; historical/provider cost comparability; uncertain immutable revision of the original coding source. These findings require explicit protocol/thesis disclosure and appropriately bounded claims, not silent relabeling or post hoc pool replacement.

Pinned LLMRouterBench repository: `{p['checks']['pinned_repository_commit']}`. Hugging Face release revision: `b95870f9e60c589e82f7972c91ffa8de9ca89f85`. Archive SHA-256: `{p['checks']['source_archive_sha256']}`. All {p['checks']['extracted_raw_files_verified']} extracted raw-file checksums match preserved provenance and the EXP-000 copies. Original upstream directory `split=test` names the released evaluation corpus; it is not the later PoC test partition. The PoC train/validation/test identifiers are separately frozen in `data/processed/*_splits.json`.

Selected raw evaluation evidence:

{sources_table}

Supporting directory: `label_quality_review_artifacts/`. It contains aggregate CSV tables, JSON checks, selected source paths/checksums, metadata-only release-run inventory, training/validation-only examples, copied methodology sources/configurations, scope protocol, exact before/append report-note bytes and the SHA-256 preservation manifest. `manifest.json` protects EXP-000 through EXP-006, diagnosis reports, registry, original data, models and configurations; it records the sole append-only notes change separately. Historical artifacts are hashed without loading classifier predictions. Run `.venv/Scripts/python.exe scripts/audit_label_quality.py --verify-only` to verify preservation and audit outputs. Re-running the writing mode refuses existing destinations.

Audit stopped. No optimization, sensitivity experiment or final classifier/routing test evaluation was conducted.
'''
    with REPORT.open('x', encoding='utf-8', newline='\n') as f:
        f.write(text)


def make_notes(p):
    return '''

## STEP 8 — Read-only label quality and target-definition audit

An independent raw-evaluation reconstruction verified all 5,381 saved labels and selected score/cost/index vectors, request hashes, split/group membership and current-versus-EXP-000 dataset bytes. Selected evaluations had no missing scores, invalid costs, duplicated or contradictory question evaluations, or label mismatches. However, nine original SimpleQA GPT-5 records contain zero cost and empty output (five train, one validation, three test), all scored 0/category C; five have negative completion-token counts, a confirmed metadata defect. Seven affected questions are Unresolved and two Easy. These failures do not enter the cheapest-successful comparison; their true bill/cause and counterfactual capability are unknown. Retain them unchanged and disclose as-recorded analysis and cost uncertainty. The same fixed Small/Medium/Strong pool remains deepseek-v3.1-terminus / deepseek-r1-0528 / gpt-5 for both datasets. All prior experiments, registry entries, models and labels were preserved; this paragraph is an append-only methodological record, not a new training experiment.

Overall SimpleQA labels are Easy 1,058; Medium 461; Hard 925; Unresolved 1,882 (4,326 total; 2,444 resolved). LiveCodeBench labels are Easy 710; Medium 154; Hard 90; Unresolved 101 (1,055 total; 954 resolved). Non-monotonic success occurs on 605/4,326 SimpleQA and 59/1,055 LiveCodeBench questions. First-successful-tier labels differ from minimum recorded cost among successful models on 3/2,444 (0.123%) and 51/954 (5.346%) resolved questions respectively. These differences concern target definitions rather than implementation defects. Split-specific counts/percentages, all eight patterns, disagreement directions and source checksums are preserved in the audit artifacts.

Retain minimum observed successful fixed tier as the primary pool-relative capability target. A realized-cost target is appropriate only as a separately authorized future sensitivity analysis. One recorded stochastic answer, scoring/harness limitations and non-monotonic success prevent interpreting labels as intrinsic difficulty or guaranteed success probabilities. Classification is conditional on observed solvability; routing includes unresolved requests, charges the selected bill and records failure. Actual upstream scoring error rates were not measured.

Selection provenance requires qualification: training correctness and costs drove pool ranking, but full-corpus evaluation availability/validity drove coverage eligibility; it was not exclusively training-only in every respect. The published selection-price snapshot postdates the benchmark runs and differs from provider/fallback accounting. Historical EXP-000 already exposed test performance, while later comparisons were validation-driven; future final evaluation must disclose that history. These are methodological limitations, distinct from the observed source metadata defect/anomalies and with no observed label-construction defect. This audit used test records solely for construction/provenance and aggregate label/pattern/cost-definition checks, with no classifier test predictions parsed, no per-question test examples, no model selection, inference, training or routing simulation.

Recommended next step: prepare and seal one preregistered final evaluation protocol specifying frozen models/seeds/policies, primary endpoints, populations, unresolved and cost treatment, uncertainty reporting, preservation hashes and a strict no-adaptation rule, while disclosing held-out-availability conditioning and historical test exposure. No final performance evaluation was conducted or authorized by this audit. Full evidence: results/experiments/label_quality_review.md and label_quality_review_artifacts/.
'''


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--verify-only', action='store_true')
    args = ap.parse_args()
    verify() if args.verify_only else main()
