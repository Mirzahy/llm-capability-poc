"""Prepare/verify STEP 9 only. Contains no classifier inference execution mode.

Reads training metadata, saved split IDs, prior aggregate audit evidence and raw
SimpleQA anomaly metadata. Historical test predictions/results are hashed only.
All output files use exclusive creation. Existing protocol means stop/verify.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'results/final_evaluation'
P = DEST / 'protocol'
E = ROOT / 'results/experiments'
BASE = E / 'EXP-000_baseline'
AUDIT = E / 'label_quality_review_artifacts'
NOTES = ROOT / 'results/report_notes.md'
SEEDS = [7, 21, 42, 123]
POOL = ['deepseek-v3.1-terminus', 'deepseek-r1-0528', 'gpt-5']


def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def relative(p):
    return Path(p).relative_to(ROOT).as_posix()


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def js(p, obj):
    with Path(p).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def txt(p, s):
    with Path(p).open('x', encoding='utf-8', newline='\n') as f:
        f.write(s)


def verify_hashes(mapping, label):
    for i, (name, h) in enumerate(sorted(mapping.items())):
        if sha(ROOT / name) != h:
            raise RuntimeError(f'{label}: checksum mismatch: {name}')
        if i and i % 500 == 0:
            print(f'{label}: verified {i} files', flush=True)


def validate_prior():
    audit = read(AUDIT / 'manifest.json')
    expected = {**audit['protected_artifacts_sha256'], **audit['artifacts_sha256'],
                relative(AUDIT / 'manifest.json'): sha(AUDIT / 'manifest.json')}
    verify_hashes(expected, 'Historical audit chain')
    assert sha(NOTES) == audit['notes_after_sha256']
    assert sha(E / 'experiment_registry.csv') == audit['registry_sha256']
    # Independently compare experiment-specific hashes as well as the audit chain.
    count = 0
    for folder in sorted(E.glob('EXP-00*')):
        manifest = read(folder / 'manifest.json')
        if folder == BASE:
            pairs = [(folder / x['snapshot_path'], x['sha256']) for x in manifest['files']]
        else:
            mapping = manifest.get('artifacts_sha256', manifest.get('experiment_artifacts_sha256'))
            pairs = [(folder / name, h) for name, h in mapping.items()]
        for path, h in pairs:
            assert expected[relative(path)] == h, relative(path)
            count += 1
    return expected, count


def verify():
    seal = (P / 'SEALED.sha256').read_text(encoding='ascii').split()[0]
    if sha(P / 'manifest.json') != seal:
        raise RuntimeError('Seal differs from manifest')
    m = read(P / 'manifest.json')
    assert sha(DEST / 'final_evaluation_protocol.md') == m['protocol_sha256']
    verify_hashes(m['referenced_artifacts_sha256'], 'Referenced artifacts')
    verify_hashes(m['sealed_files_sha256'], 'Sealed protocol')
    verify_hashes(m['protected_history_sha256'], 'Protected history')
    sealed_notes = (P / 'report_notes_before.md').read_bytes() + (P / 'report_notes_append.md').read_bytes()
    assert NOTES.read_bytes().startswith(sealed_notes)  # Later append-only chronology is permitted.
    assert hashlib.sha256(sealed_notes).hexdigest() == m['notes_after_sha256']
    print('PASS: protocol seal, immutable references, preserved history/registry and append-only notes verified.', flush=True)
    print('Manifest SHA-256: ' + seal)
    print('STEP9 seal records no final test evaluation; no execution mode exists in this preparer.')


def models():
    entries = []
    for ds in ('simpleqa', 'livecodebench'):
        for method in ('logistic', 'svm', 'distilbert'):
            directory = BASE / f'evidence/models/{ds}'
            metadata = directory / f'{method}_metadata.json'
            meta = read(metadata)  # Training/validation metadata, not test results.
            model = directory / (method if method == 'distilbert' else method + '.joblib')
            entries.append({'id': f'{ds}__EXP000_{method}', 'dataset': ds, 'method': method,
                            'origin': 'EXP-000', 'training_seed': 42, 'checkpoint': relative(model),
                            'metadata': relative(metadata), 'configuration_reference': relative(BASE / 'evidence/configs/experiment.json'),
                            'max_length': meta.get('max_length'), 'selected_C': meta.get('selected_C'),
                            'selected_epoch': meta.get('best_epoch'), 'policy': 'original_argmax',
                            'inference': 'saved pipeline.predict' if method != 'distilbert' else 'local frozen HF model; eval float32; tokenizer prefix truncation; logits argmax',
                            'input': relative(BASE / f'evidence/data/processed/{ds}.json')})
    for seed in SEEDS:
        folder = E / 'EXP-004_distilbert_fixed_denominator' if seed == 42 else E / f'EXP-005_paired_seed_replication/runs/seed-{seed:03d}/B_fixed_denominator'
        meta = read(folder / 'training_metadata.json')
        assert meta['best_epoch'] == (3 if seed == 7 else 2)
        entries.append({'id': f'livecodebench__fixed_denominator_seed_{seed}', 'dataset': 'livecodebench',
                        'method': 'distilbert_fixed_denominator', 'origin': 'EXP-004' if seed == 42 else 'EXP-005_B',
                        'training_seed': seed, 'checkpoint': relative(folder / meta['selected_checkpoint']),
                        'metadata': relative(folder / 'training_metadata.json'),
                        'configuration_reference': relative((E / 'EXP-004_distilbert_fixed_denominator' if seed == 42 else E / 'EXP-005_paired_seed_replication') / 'experiment_config.json'),
                        'max_length': 512, 'selected_C': None, 'selected_epoch': meta['best_epoch'],
                        'policy': 'original_argmax', 'inference': 'local frozen HF model; eval float32; saved tokenizer prefix truncation; logits argmax',
                        'input': relative(BASE / 'evidence/data/processed/livecodebench.json')})
    return entries


def anomaly_ids(audit):
    src = next(r for r in audit['selected_raw_sources'] if r['dataset'] == 'simpleqa' and r['model'] == 'gpt-5')
    split = read(BASE / 'evidence/data/processed/simpleqa_splits.json')
    result = []
    for record in read(ROOT / src['path'])['records']:
        if record['cost'] == 0 and not (record.get('raw_output') or '').strip():
            q = hashlib.sha256(re.sub(r'\s+', ' ', (record.get('origin_query') or record['prompt'])).strip().encode()).hexdigest()
            assert record['score'] == 0
            result.append({'qid': q, 'partition': split[q]['partition'],
                           'negative_completion_tokens': record['completion_tokens'] < 0})
    assert len(result) == 9 and sum(r['negative_completion_tokens'] for r in result) == 5
    assert sorted(r['partition'] for r in result) == ['test'] * 3 + ['train'] * 5 + ['validation']
    return {'definition': 'Frozen audit-identified SimpleQA GPT-5 empty-output + zero-recorded-cost observations; all stored failures',
            'source': src, 'all_dataset_affected_ids': sorted(result, key=lambda x: x['qid']),
            'test_exclusion_ids': sorted(r['qid'] for r in result if r['partition'] == 'test'),
            'sensitivity': 'SimpleQA only; remove whole affected test requests from every model/control, reuse primary predictions, never retrain or alter saved source records',
            'expected_complete_after_exclusion': 652, 'expected_resolved_after_exclusion': 365}


def prepare():
    if DEST.exists():
        raise FileExistsError('Protocol destination exists; use --verify-only; never overwrite/reseal in place.')
    protected, historical_count = validate_prior()
    print('Historical chain verified; preparing protocol without model loading or real-data scoring.', flush=True)
    audit = read(AUDIT / 'audit_results.json')
    candidates = models()
    anomalies = anomaly_ids(audit)
    from final_evaluation_metrics import synthetic_checks
    checks = synthetic_checks()
    packages = {}
    for line in (ROOT / 'requirements.txt').read_text(encoding='utf-8-sig').splitlines():
        if '==' in line:
            name, wanted = line.split('==', 1)
            actual = importlib.metadata.version(name)
            if actual != wanted:
                raise RuntimeError(f'Pinned environment mismatch: {name} {actual} != {wanted}')
            packages[name] = actual
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'], text=True).strip()
    assert gpu == 'NVIDIA GeForce RTX 3050 Laptop GPU, 610.88, 4096 MiB'
    env = {'created_utc': datetime.now(timezone.utc).isoformat(), 'python': platform.python_version(),
           'python_executable': '.venv/Scripts/python.exe', 'platform': platform.platform(), 'packages': packages,
           'gpu_nvidia_smi': gpu, 'preparation': 'No torch/model import or inference; GPU identity queried read-only via nvidia-smi',
           'original_project_git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()}
    P.mkdir(parents=True)
    (P / 'report_notes_before.md').write_bytes(NOTES.read_bytes())
    js(P / 'candidate_matrix.json', candidates)
    js(P / 'anomaly_sensitivity.json', anomalies)
    js(P / 'preparation_environment.json', env)
    js(P / 'synthetic_metric_checks.json', checks)
    js(P / 'historical_manifest_verification.json', {'previous_experiment_artifact_entries_cross_checked': historical_count,
        'previous_audit_references_verified': len(protected), 'method': 'Hash bytes only for classifier predictions/test result files; inspect no performance',
        'previous_audit_manifest': relative(AUDIT / 'manifest.json'), 'previous_audit_manifest_sha256': sha(AUDIT / 'manifest.json')})
    partitions = {}
    for ds in ('simpleqa', 'livecodebench'):
        splits = read(BASE / f'evidence/data/processed/{ds}_splits.json')
        partitions[ds] = {'source': relative(BASE / f'evidence/data/processed/{ds}_splits.json'),
                          'test_question_groups': [{'qid': q, 'group': v['group']} for q, v in sorted(splits.items()) if v['partition'] == 'test'],
                          'already_audited_test_label_counts': next(r for r in audit['distributions'] if r['dataset'] == ds and r['partition'] == 'test')}
    js(P / 'frozen_partitions.json', partitions)
    config = {
        'protocol_id': 'FINAL-PROTOCOL-v1', 'stage': 'SEALED_PREPARATION_ONLY', 'execution_authorized': False,
        'pool': POOL, 'class_indices': {'Easy': 0, 'Medium': 1, 'Hard': 2, 'Unresolved': -1},
        'classification_target': 'minimum observed successful fixed tier; conditional on observed solvability',
        'candidate_order': [r['id'] for r in candidates], 'retained_fixed_denominator_seeds': SEEDS,
        'controls_per_dataset': {'always_small': 0, 'always_medium': 1, 'always_strong': 2},
        'other_classification_control': 'saved EXP-000 majority pipeline only; descriptive; no length model added',
        'routing_policy': 'original_argmax; no EXP-006 rules, thresholds or success calibration',
        'primary_classification_endpoint': 'resolved-request macro_f1 with fixed labels [0,1,2], zero_division=0',
        'primary_contrast': {'id': 'P1', 'dataset': 'livecodebench', 'metric': 'macro_f1',
                             'difference': 'arithmetic mean of four fixed-denominator seed Macro F1 values minus original EXP-000 DistilBERT Macro F1',
                             'direction': 'positive favors fixed-denominator; report both signs'},
        'routing_main_comparison': 'all candidates versus Always Strong on exactly the same complete requests; quality and cost jointly, no single superiority scalar',
        'secondary_comparisons': 'each original SVM/DistilBERT versus Logistic Regression per dataset; each weighted seed and mean versus original DistilBERT; all versus saved majority and constant controls; descriptive only',
        'seed_summary': 'all four per seed plus arithmetic mean, sample SD(ddof=1), min, max, range; never select/ensemble/pool four test datasets',
        'uncertainty': {'method': 'paired original-request-group cluster percentile bootstrap', 'replicates': 10000,
                        'level': .95, 'generator': 'numpy.random.Generator(PCG64)',
                        'seed_rule': 'uint64 big-endian first8 SHA256(FINAL-PROTOCOL-v1|scope)',
                        'scopes': ['simpleqa:primary', 'livecodebench:primary', 'simpleqa:exclude_anomalies'],
                        'pairing': 'same resampled group/question indices for all methods/seeds/controls and endpoint differences within a population',
                        'seed_resampling': False, 'class_stratification': False, 'quantiles': 'linear, [.025,.975]',
                        'empty_resolved_replicate': 'undefined classification metric; record count; no selective retries',
                        'missing_class_replicate': 'retain all three labels, zero_division=0; record missing Medium/Hard replicate counts',
                        'undefined_ratio': 'JSON null with explicit reason, never zero or infinity',
                        'total_cost_CI': 'original population N times bootstrap average cost; group sampling may change resampled row count',
                        'multiple_comparisons': 'one prespecified P1 interval; all other intervals descriptive pointwise, no familywise claim, no p-values',
                        'interpretation': 'conditional request/group variability for fixed datasets/models and four fixed seeds; not scoring noise, seed-population or independent-validation uncertainty'},
        'primary_cost_policy': 'as-recorded finite nonnegative benchmark response bills, including zeros; no repricing/imputation/monetization of compute overhead',
        'sensitivity': {'id': 'S1', 'dataset': 'simpleqa', 'definition_file': 'anomaly_sensitivity.json',
                        'metrics': 'same classification/routing endpoints, differences, CIs and controls on paired filtered requests; no extra inference',
                        'status': 'prospectively specified for later separately authorized execution, not executed in STEP 9',
                        'other_sensitivity_analyses': []},
        'runtime': {'offline': True, 'cpu_threads_torch': 4, 'blas_threads': 1, 'workers': 0,
                    'gpu': 'NVIDIA GeForce RTX 3050 Laptop GPU', 'driver_version': '610.88',
                    'torch_device': 'cuda:0', 'dtype': 'float32', 'autocast': False, 'batch_size': 4,
                    'tokenizer': 'each frozen local tokenizer; padding=True,truncation=True,max_length=matrix.max_length; no pad_to_multiple_of for final prediction',
                    'determinism': 'seed Python/NumPy/Torch=42; cudnn.benchmark=False; deterministic_algorithms=True,warn_only=True; CUBLAS_WORKSPACE_CONFIG=:4096:8; log warnings',
                    'no_auto_fallback': 'GPU unavailable, OOM, incompatible versions or integrity failure => stop; no CPU/batch/precision/checkpoint substitution'},
        'timing': {'isolation': 'fresh subprocess per model/control; one loaded model only; CPU BLAS1, Torch4; GPU synchronize before/after every timed call',
                   'cold_load': 'measure separately and exclude from prediction latency',
                   'prediction_passes': 'warmup once first min(4,N); five sorted-all-test passes and first min(100,N) individual sorted questions once; all predictions must equal first full-pass vector',
                   'batch_latency': 'median across five (elapsed_ms/N); report all five totals',
                   'single_latency': 'median and linear95th percentile; tokenize/feature transform, transfer, forward, argmax and CPU return included',
                   'memory': 'RSS sampled each50ms with end sample, process peak and peak-minus-post-load RSS; CUDA reset after warmup, max allocated/reserved; GPU fields null for classical methods/controls',
                   'scope': 'all complete primary test requests; sensitivity reuses overhead, no misleading remeasurement',
                   'controls': 'time constant-vector allocation/return in CPU-only subprocess; no classifier memory/latency; report as decision overhead',
                   'overhead_money': 'none'},
        'later_output_directory': 'results/final_evaluation/FROZEN-001_confirmation',
        'write_mode': 'exclusive create; source artifacts read-only; no global result/registry/model rewrites',
        'prepared_runner': 'No inference runner is executed or supplied here. The sealed execution plan and pure-array metric implementation fully specify the later mechanical runner.',
        'adaptation': 'no seed/model/policy/threshold/hyperparameter/label changes after results; preserve failures and all candidates; no automatic repeat',
    }
    js(P / 'evaluation_config.json', config)
    history = [
        ['EXP-000', 'Original fitted TF-IDF classifiers, DistilBERT, majority/length controls; original test metrics already exposed.', 'Original LR/SVM/DistilBERT promoted exactly as trained; saved majority descriptive control; length retained historically only.'],
        ['EXP-001', 'Balanced Linear SVM on LiveCodeBench; validation-only controlled class-weight experiment.', 'Preserved methodological evidence; excluded from final candidate matrix.'],
        ['EXP-002', 'Head-and-tail truncation DistilBERT; validation-only.', 'Preserved; excluded. No head-and-tail preprocessing transfer.'],
        ['EXP-003', 'Weighted-mean cross-entropy DistilBERT; validation-only; seed42 Easy collapse.', 'Preserved; approach A and its replication not final candidates.'],
        ['DistilBERT diagnosis', 'Frozen validation probability/logit diagnosis; no training.', 'Preserved evidence; no new decision rule.'],
        ['EXP-004', 'Fixed example-count denominator weighted CE; seed42 checkpoint selected on validation.', 'Selected epoch2 reused as one of four fixed-denominator candidates.'],
        ['EXP-005', 'Three additional paired seeds plus reused seed42; validation-only.', 'All four B checkpoints retained. A replicas preserved, not promoted.'],
        ['EXP-006', 'Exploratory validation calibration/assessment routing rules with prior checkpoint-selection dependence.', 'Rules not promoted. Original argmax only; no threshold refitting.'],
        ['STEP 8', 'All5381 labels verified; nonmonotonic patterns, nine empty/zero-cost GPT-5 records and five negative-token metadata defects.', 'Primary fixed tier; as-recorded costs and prospective S1; eligibility/test-history disclosures.'],
    ]
    js(P / 'history_review.json', history)
    txt(P / 'execution_plan.md', execution_plan())
    txt(DEST / 'final_evaluation_protocol.md', protocol_document(candidates, history, audit))
    # Preserve exact metric implementation, preparer and dependency lock as sealed files.
    for source, name in [('scripts/final_evaluation_metrics.py', 'metric_implementation.py'),
                         ('scripts/seal_final_protocol.py', 'seal_final_protocol.py'),
                         ('requirements.txt', 'requirements.txt')]:
        shutil.copyfile(ROOT / source, P / name)
    references = set()
    for entry in candidates:
        path = ROOT / entry['checkpoint']
        references.update(relative(p) for p in path.rglob('*') if p.is_file()) if path.is_dir() else references.add(relative(path))
        references.update((entry['metadata'], entry['configuration_reference'], entry['input']))
    for ds in ('simpleqa', 'livecodebench'):
        references.add(relative(BASE / f'evidence/data/processed/{ds}_splits.json'))
        references.add(relative(BASE / f'evidence/models/{ds}/majority.joblib'))
        references.add(relative(BASE / f'evidence/models/{ds}/majority_metadata.json'))
    references.update(relative(ROOT / p) for p in ['scripts/final_evaluation_metrics.py', 'scripts/seal_final_protocol.py',
        'src/capability_poc/experiments.py', 'src/capability_poc/neural.py', 'src/capability_poc/data.py', 'src/capability_poc/prepare.py',
        'configs/experiment.json', 'configs/prices.json', 'data/provenance.json', 'requirements.txt', 'pyproject.toml'])
    references.update(r['path'] for r in audit['selected_raw_sources'])
    references.add(relative(BASE / 'evidence/data/processed/selected_pool.json'))
    refs = {p: sha(ROOT / p) for p in sorted(references)}
    js(P / 'artifact_references.json', refs)
    addition = '''\n\n## STEP 9 — Prepared and sealed final evaluation protocol\n\nFINAL-PROTOCOL-v1 freezes the original Logistic Regression, Linear SVM and DistilBERT checkpoints on SimpleQA and LiveCodeBench, plus all four fixed-denominator weighted DistilBERT LiveCodeBench checkpoints (seeds7,21,42,123; previously selected epochs3,2,2,2). No single seed is selected and no weighted SimpleQA model is introduced. Original argmax and Always Small/Medium/Strong routes are fixed; saved majority is a descriptive control. EXP-001/002/003 and EXP-005 approach A, and EXP-006 alternative policies, remain preserved evidence outside the final candidate matrix.\n\nPrimary classification endpoint is resolved-test Macro F1; the primary contrast is mean four-seed fixed-denominator Macro F1 minus original DistilBERT on LiveCodeBench. All-complete routing, including unresolved, separately reports correctness and recorded costs, cost per correct, savings/loss versus Always Strong, tier errors and measured computational overhead. All seed results, mean, sample SD, minimum, maximum and range will be reported. Ten thousand paired original-request-group bootstrap resamples are predefined; seeds are fixed, not independent test samples, and all other comparisons/intervals are descriptive.\n\nPrimary analysis retains original scores, labels and as-recorded bills, including the nine empty-output/zero-cost SimpleQA GPT-5 failures and five invalid token-count records. A prospective S1 sensitivity analysis removes whole affected SimpleQA test requests for all methods/controls, using the same saved predictions; it has not been executed. No actual free-inference or corrected-cost claim is made. Unresolved cases remain failures in routing and are excluded only from three-class classification.\n\nHistorical EXP-000 test exposure and subsequent development informed by its weaknesses preclude a pristine untouched-holdout claim. Upcoming evaluation will be a disclosed frozen confirmation on the existing partition. Full-corpus evaluation availability influenced original pool eligibility while training outcomes drove ranking; this limitation remains explicit. Protocol sealing does not repair either history.\n\nProtocol, exact candidate paths, preprocessing, partitions, metric implementation, uncertainty rules, anomaly IDs, execution/output/failure plan, environment and artifact hashes are sealed under results/final_evaluation/. Prior experiment/audit manifests and the unchanged registry were verified. Pure-array metric checks used synthetic fixtures only. No model was loaded, no test prediction/performance file was parsed, no real-data metric/routing was computed, and no training, inference, label or policy modification occurred. The sole next action is later execution under separate explicit authorization; no methodological choice remains open within this protocol.\n'''
    txt(P / 'report_notes_append.md', addition)
    # Verify no protected file changed during preparation; notes have not yet changed.
    verify_hashes(protected, 'Before seal preservation')
    assert NOTES.read_bytes() == (P / 'report_notes_before.md').read_bytes()
    with NOTES.open('ab') as f:
        f.write(addition.encode('utf-8'))
    sealed = {relative(x): sha(x) for x in sorted(DEST.rglob('*')) if x.is_file()}
    manifest = {'protocol_id': 'FINAL-PROTOCOL-v1', 'sealed_utc': datetime.now(timezone.utc).isoformat(),
                'execution_authorized': False, 'test_inference_runs': 0, 'real_test_metric_computations': 0,
                'protocol_sha256': sha(DEST / 'final_evaluation_protocol.md'),
                'referenced_artifacts_sha256': refs, 'sealed_files_sha256': sealed,
                'protected_history_sha256': protected, 'protected_history_unchanged': True,
                'notes_before_sha256': sha(P / 'report_notes_before.md'), 'notes_after_sha256': sha(NOTES),
                'registry_unchanged_sha256': sha(E / 'experiment_registry.csv'),
                'seal_semantics': 'SHA-256 content-integrity seal; no digital signature or trusted timestamp; retain externally reported manifest digest as integrity anchor'}
    js(P / 'manifest.json', manifest)
    seal = sha(P / 'manifest.json')
    txt(P / 'SEALED.sha256', seal + '  manifest.json\n')
    print('SEALED MANIFEST SHA-256: ' + seal, flush=True)
    print('PROTOCOL DOCUMENT SHA-256: ' + manifest['protocol_sha256'], flush=True)
    print('Preparation complete. No final evaluation executed.', flush=True)


def execution_plan():
    return '''# FROZEN-001: later authorized execution plan (NOT EXECUTED)

1. Obtain a separate explicit instruction to execute FINAL-PROTOCOL-v1. This document and sealer do not authorize inference. Verify SEALED.sha256 against the manifest digest retained in the STEP9 response, then all sealed/ref hashes, prior experiment/audit manifests and notes append. Read only sealed config, candidate matrix, IDs and pure metric code. Do not call legacy global evaluate()/simulate()/training runners. Verify Python/packages/GPU/driver against preparation_environment.json; offline HF/Transformers; no downloads or fallback. Hash the later mechanical runner and synthetic conformance results before any new test inference; implementation may not alter any sealed choice. Log runner identity, start time and explicit authorization in execution_authorization.json.
2. Exclusively create results/final_evaluation/FROZEN-001_confirmation/. Refuse existing output paths. Create primary/{simpleqa,livecodebench}, sensitivity/S1_simpleqa_exclude_anomalies, uncertainty, figures, overhead, failures, provenance and historical_EXP000_reference directories. All writes stay inside this new directory. Do not update experiment_registry.csv, source predictions/models, labels, global results or report_notes automatically.
3. Read only frozen snapshot input rows with partition=test; preserve ascending qid order. Verify IDs/groups equal frozen_partitions.json and row label/score/cost fields equal the hashed snapshots. Check unique IDs, group disjointness, class mapping, valid binary scores, nonnegative finite costs and expected previously audited counts. Keep all complete rows for routing, labels>=0 for classification. Use only text as model input. Costs/outcomes/labels never enter features, seed selection or policy decisions. S1 exclusion IDs are already frozen, not re-detected from outputs. No per-test errors are inspected until every planned prediction vector has been committed and hashed.
4. Evaluate models in candidate_matrix.json order: SimpleQA logistic, svm, original DistilBERT; LiveCodeBench logistic, svm, original DistilBERT, fixed-denominator seeds7,21,42,123. In each fresh subprocess, load the exact checkpoint/pipeline once; never fit. Resolve custom FunctionTransformer helpers from the hashed original capability_poc.experiments source for saved majority only. Saved class order must be0/1/2; neural id2label must match Easy/Medium/Hard. Apply saved TF-IDF transforms exactly. Neural inference uses each saved tokenizer, frozen prefix max length (SimpleQA128, coding512), dynamic padding, batch4, float32 eval/inference_mode, CUDA0, no autocast and no generation. Preserve original sklearn predict behavior and neural first-index argmax ties. No softmax threshold, calibration, head-tail or cost-aware rule. Save raw logits/probabilities (neural), class outputs (all) and one-to-one qid association. These are new outputs; do not load old test predictions for reuse.
5. Time each model per evaluation_config.json: cold load separately, one first-four warmup, reset CUDA peak tracking and post-load RSS baseline, five full-vector timed passes, then one single-request call for each of first min(100,N) sorted IDs. Synchronize CUDA around calls. Use the first full vector for scoring; require all repeated predictions equal it, or stop. Report all times, medians and single-request95th percentile; record RSS50ms sampling plus end sample, GPU allocated/reserved peaks. Process memory includes libraries; sampled RSS is not a perfect instantaneous peak. Neural-only GPU memory; classical/control GPU entries null, not measured0. CPU single timings include feature/token transforms and argmax. GPU calls include transfer/CPU return. Training times are referenced historical metadata with their differing instrumentation, never remeasured. Timing passes add no independent performance observations.
6. For each dataset append saved EXP000 majority pipeline as a descriptive classifier/router control, followed by Always Small, Always Medium, Always Strong constant tier vectors. Constants have no classification-model latency; time vector creation as separate decision overhead. Classification metrics for constants, if shown, must be marked descriptive sanity controls. All decisions must be locked before real scoring. Do not run saved length models, EXP001/002/003, approach A or EXP006 alternatives. Record locks and hashes before step7.
7. Use sealed metric_implementation.py on each committed vector. Save predictions_all_complete.csv and routing_records.csv (qid, group, original label, choice, selected recorded correctness/cost), classification.csv, per_class.csv, confusion_<model>.csv and predicted_counts.csv. Classification excludes unresolved; routing includes all complete and charges original bill even on failure. Undefined cost/correct or savings denominator is JSON null plus reason; no infinity/zero replacement. Save hard-to-easy/medium-to-easy counts and under/over rates among resolved. Non-monotonic success means tier misclassification is not interchangeable with answer failure. Keep zero bills as recorded; no interpretation as verified free inference.
8. Report all four fixed-denominator seeds individually, then arithmetic means, sample SD(ddof1), min, max and range of each scalar. Mean cost/correct is the mean of per-seed ratios, not pooled correct counts or an ensemble; if any ratio is undefined, the aggregate ratio is undefined and count is reported. Per-seed confusion matrices/predicted counts remain primary; any mean cell/count is labeled descriptive and potentially fractional. Never concatenate the same requests as four independent datasets. Never select a best seed or choose a final router on these results.
9. Generate exactly10000 original-group cluster bootstrap draws with paired_cluster_draws from sealed code. Save membership/draw records, scope and RNG metadata in uncertainty/bootstrap_draws_<scope>.jsonl.gz. A cluster is an original frozen request-group ID, sampled with replacement, retaining every member; repeated groups/questions retain multiplicity. Pair draws across all methods, controls, seed checkpoints and metric differences. Use classification mask after each shared draw; use all drawn complete requests for routing. P1 computes mean four seed F1 values minus original DistilBERT F1 on each identical draw. Do not resample seeds. Save per-replicate metrics/differences and effective counts; absent classes keep fixed3 labels/zero_division0, no stratification. If no resolved requests, classification is undefined; no redraw. Report missing Medium/Hard counts and undefined ratios; <95% finite replicates flags interval fragility. 95% percentile linear-quantile intervals are conditional/descriptive; no p-values/multiplicity claims.
10. CI endpoint set is classification accuracy, macroF1 and each class recall; routing correctness rate, average cost, total cost, cost/correct, savings versus Strong, correctness-loss pp and under/over fractions; plus their differences for the frozen comparisons. Total-cost CI uses original-population N times bootstrap average cost because cluster draws can have a different request count. Point estimates always use actual fixed-population totals. Per-class precision/F1 and other metrics get point estimates and seed spread but no additional inferential claims. For undefined seed ratios a replicate's aggregate is undefined; report counts. Apply same draws to the primary seed-mean comparison and originals; no optimistic CI from pooling seed rows.
11. Execute prospective S1 only on SimpleQA after primary tables are committed: filter all methods/controls by the three frozen affected test IDs, excluding whole requests (652 complete/365 resolved expected). Reuse saved primary vectors, no new inference/training; recalculate all primary endpoints, controls and their descriptive paired differences/intervals with scope simpleqa:exclude_anomalies and filtered original groups. AlwaysStrong reference uses the same filtered requests. Overhead references primary timings without claiming filtered remeasurement. S1 is a case-mix sensitivity, not a corrected benchmark, objective replacement or superior-model selection mechanism. No cost imputation, TargetB labeling or extra exclusions.
12. Create seed_specific_results.csv, four_seed_summary.csv, primary_P1_difference.csv, descriptive_comparisons.csv, classification/support/confusion tables, routing quality/cost tables, overhead tables and S1 side-by-side population tables. Produce static confusion matrices (per model/seed), classification MacroF1 with conditional CIs and all four seed points, and quality-cost scatter/frontier plots against constants on the same population. Highlight empirical nondominated strategies without choosing an acceptable quality-loss budget or calling higher F1/higher cost superior. Plot seed means as means of fixed operating points, not deployable ensemble performance. Clearly separate primary and S1 figures and source populations.
13. Only after all new outputs are committed, identify EXP000 previously reported historical classification/routing artifacts by their historical source paths/hashes, under historical_EXP000_reference/index.json. If historical numbers are reproduced in the final report, label them historical and separate from newly executed frozen values, with scope/implementation and uncertainty differences. Discrepancies trigger a documented investigation, not overwrite/retraining/checkpoint switching. Original historical test predictions are not inputs to the new comparison. Historical exposure and partly test-informed development remain explicit; protocol sealing does not produce an independent holdout or restore independence.
14. Verify every sealed/protected source hash again; write final confirmation_report.md and a new output-only checksummed manifest recording protocol/runner hash, environment, commands, all candidate outcomes and any failures. Never overwrite source experiment records. On checksum/version mismatch, OOM, malformed data, wrong IDs/classes or nondeterministic predicted classes, stop and preserve partial outputs plus failure.json; no fallback, rerun, seed dropping or new method. Device/runner/environment changes require a separately versioned amendment and authorization before any further inference; any already observed test outcomes must be disclosed and cannot motivate performance changes. No automatic second confirmation or next experiment.
'''


def protocol_document(candidates, history, audit):
    matrix = '\n'.join(f"| {r['dataset']} | {r['method']} | {r['training_seed']} | {r['selected_epoch'] or '—'} | {r['selected_C'] or '—'} | `{r['checkpoint']}` |" for r in candidates)
    htable = '\n'.join('| ' + ' | '.join(row) + ' |' for row in history)
    counts = '\n'.join(f"| {r['dataset']} | {r['complete']} | {r['resolved']} | {r['easy_n']} | {r['medium_n']} | {r['hard_n']} | {r['unresolved_n']} |" for r in audit['distributions'] if r['partition'] == 'test')
    return f'''# Final evaluation protocol — FINAL-PROTOCOL-v1

Status: prepared and content-hash sealed on 7 December 2026. **Execution is not authorized by this document. No final evaluation was performed in STEP9.** The future run is named FROZEN-001_confirmation. A separate explicit instruction is required before execution.

## Research objective, target and frozen populations

The thesis, “Prediction of LLM Capability Requirements from User Requests for Cost-Efficient Model Routing,” investigates whether request text predicts minimum observed successful LLM tier and supports a favorable routing quality–cost trade-off. Small=`deepseek-v3.1-terminus`, Medium=`deepseek-r1-0528`, Strong=`gpt-5` remain identical across SimpleQA and LiveCodeBench. Labels0/1/2 are Easy (Small passes), Medium (Small fails/Medium passes), Hard (first two fail/Strong passes). All-fail is Unresolved=-1. This is a pool-relative observed-outcome target; non-monotonic successes preclude a guarantee that later tiers succeed. No label change, alternative pool, TargetB label or new dataset is authorized.

Classifier evaluation uses resolved requests only. Routing uses all complete requests, including Unresolved; all selected LLMs' stored outcomes on Unresolved remain zero, and the selected response's cost is still charged. Three-class classifiers have no abstention/fourth-class target and cannot claim to identify requests that none of the pool can solve. Request text is the sole classifier input; outcomes/costs/labels are evaluation metadata only.

Previously audited test construction counts, reproduced here as population definitions rather than performance:

| Dataset | Complete routing n | Resolved classification n | Easy | Medium | Hard | Unresolved |
| --- | --- | --- | --- | --- | --- | --- |
{counts}

Use EXP000 snapshot `evidence/data/processed/{{dataset}}.json` and `{{dataset}}_splits.json`, not regenerated datasets. Label/score/cost/index arrays are frozen in those bytes. Saved question hashes and request-group membership are authoritative. Original upstream release `split=test` names the source corpus, distinct from the later PoC test partition. The pinned release archive/source provenance and all selected six raw evaluations are hashed references. Pool selection used training correctness/costs for ranking, but full-corpus presence/validity for coverage eligibility; this held-out availability conditioning remains a limitation.

## Experimental history and candidate eligibility

| Evidence | Experimental scope | Final treatment |
| --- | --- | --- |
{htable}

Selection for this matrix follows the requested comparison, not a new performance-based search. Unsuccessful experiments remain immutable evidence. No additional classifier is trained, no model is refit on train+validation, no checkpoint is selected again, and no weighted DistilBERT is transferred to SimpleQA.

| Dataset | Classifier | Training seed | Previously selected epoch | Selected C | Frozen checkpoint / pipeline |
| --- | --- | --- | --- | --- | --- |
{matrix}

All original classical models retain saved TF-IDF word unigrams/bigrams, max40000 features, sublinear TF and saved vocabulary/IDF/default preprocessing. Original Logistic Regression C=10 for both datasets; original SVM C=1 for SimpleQA and C=10 for LiveCodeBench. Preserve saved estimator settings, including random_state42, class_weight and max_iter; do not force coding C onto SimpleQA. Frozen joblib pipelines determine every other estimator parameter. Original DistilBERT is unweighted, selected epoch3/max128 on SimpleQA and epoch1/max512 on LiveCodeBench. Its initial model revision was `distilbert/distilbert-base-uncased@12040accade4e8a0f71eabdb258fecc2e7e948be`; evaluation loads local fine-tuned weights only.

Fixed-denominator coding checkpoints use prefix512 and the previously trained class-weighted CE with sum(weighted per-example NLL)/microbatch example count. Training was three epochs, learning rate2e-5, AdamW weight_decay.01, batch4, accumulation4, linear decay/no warmup, seed-specific fresh pretrained initialization and strictly greater validation MacroF1/earliest epoch tie selection. Training weights [0.45571333169937134,2.02402400970459,3.209523916244507] in Easy/Medium/Hard float32 order remain historical configuration, not an inference reweighting. Epoch choices are already fixed: seeds7/21/42/123 → epochs3/2/2/2. Retain every seed; seed42 is reused from EXP004, not retrained or duplicated as another sample.

`candidate_matrix.json` fixes exact references and order; full historical metadata/configs and every checkpoint/tokenizer file are hashed in `artifact_references.json` and the manifest. Saved tokenizers, vocabulary, request/starter-code construction and prefix truncation are unchanged. Final inference is eval/inference_mode float32, batch4, dynamic padding without multiple-of8, and no autocast; training fp16 does not imply fp16 inference. Offline local-only loading is required.

## Routing policies and controls

The sole main policy is original class argmax with0→Small,1→Medium,2→Strong. Logistic Regression and LinearSVM preserve saved `.predict()` behavior/class order, including their own tie behavior; neural ties select the first index as in original argmax. No probability calibration, cost threshold, margin rule, new policy fitting or EXP006 promotion occurs. Neural class softmax is not assumed to be LLM success probability.

Always Small, Always Medium and Always Strong are fixed routing controls on exactly the same requests. Their deterministic tier choices need no classifier. The saved EXP000 majority pipeline is an additional descriptive classification/routing reference, preserving the original train-derived majority without refitting; the length baseline stays historical evidence and is not silently added. No privileged retrospective cost oracle is a deployable primary comparison. Controls may have descriptive classification sanity metrics, clearly separated from fitted candidates.

## Endpoints, signs and denominators

**Primary classification endpoint:** MacroF1 on resolved test requests with fixed labels[0,1,2], arithmetic mean of class F1, zero_division=0, no support weighting. Also report accuracy, macro precision/recall, weightedF1, per-class precision/recall/F1/support, Medium and Hard recall, true-row/prediction-column confusion matrices and predicted counts. Resolved predicted distributions and all-complete route-choice distributions have explicit different denominators. No metric is computed on real test records in this preparation step.

Routing endpoints on all complete requests:

| Metric | Frozen definition |
| --- | --- |
| Correct-answer rate / count | Sum selected recorded binary scores / N, and the numerator count |
| Total / average recorded cost | Sum selected original response bills in USD / total divided by N |
| Cost per correct | Total bill / number correct; undefined if no correct answers |
| Savings versus AlwaysStrong | 1 − total candidate bill / total Strong bill, same population; negative values allowed; undefined if Strong bill zero |
| Correctness loss versus AlwaysStrong | 100×(Strong success rate − candidate success rate), percentage points; negative means gain |
| Under-routing / over-routing | Chosen index less/greater than fixed-tier label, among resolved only; counts and fractions; Unresolved excluded |
| Severe tier errors | Hard→Easy and Medium→Easy counts; per-class recall remains separate |
| Computational overhead | Cold-load time separately; batch/single-request latency, CPU RSS and GPU allocated/reserved memory; definitions in config/plan |

Undefined ratios are null plus reason, never zero or infinity. Under/over-routing describes tier assignment, not actual LLM answer correctness. Non-monotonicity means these notions can disagree. No classifier overhead is converted into USD or added to LLM bills; no independent monetary conversion exists. These are recorded generator-response costs, not deployment invoices, judge expenses or complete system expenditure.

CPU memory is sampled process RSS, reported absolute peak and incremental peak above post-load baseline, including libraries. GPU values describe PyTorch allocation/reservation, not whole-board usage; GPU fields are null for classical models and constants. One-model fresh subprocesses, BLAS1/Torch4, GPU synchronization, warmup, five passes and first100 sorted singles are fixed in evaluation_config.json. All timed repeated predictions must agree. Hardware/versions are frozen to preparation_environment.json; no automatic fallback or altered precision/batch. Latency intervals/quantiles describe this machine and measurement sequence, not population-independent speed claims. Training times are existing historical metadata, with instrumentation caveats, not new measurements.

## Prespecified comparisons and interpretation

**P1, the single primary inferential contrast:** LiveCodeBench arithmetic mean of the four fixed-denominator seed MacroF1 values minus the original EXP000 DistilBERT MacroF1. Compute each seed metric separately on the identical requests and mean the resulting four metrics; do not ensemble logits/predictions or average confusion matrices before F1. Positive favors fixed denominator; negative/null results are retained. The 95% paired cluster-bootstrap interval for this difference is the prespecified uncertainty summary, not proof of pristine independent confirmation.

All matrix candidates' primary endpoint values remain prominently reported on each dataset. Original SVM/DistilBERT versus Logistic Regression on each dataset, each coding weighted seed and its mean versus original DistilBERT, and comparisons with saved majority/constants are secondary/descriptive. Main routing tables compare every method with AlwaysStrong on the same population and show its joint correctness/cost coordinates; weighted-versus-original DistilBERT routing differences are descriptive. No p-values or multiple-testing significance claims are planned. Other intervals are pointwise descriptive and are not simultaneous familywise intervals. P1 compares a developed method with one original unweighted checkpoint; it does not isolate loss normalization as a causal change or estimate baseline training-seed variability. The historical EXP005 matched A/B seed comparison addresses that narrower normalization question on validation data.

Report every fixed-denominator seed, arithmetic mean, sample SD(ddof1), minimum, maximum and range of scalar metrics. Compute the same summaries for seed-specific differences against original DistilBERT. Cost/correct aggregate is the arithmetic mean of per-seed ratios, explicitly labeled; it is not ratio of pooled correct totals. If any seed ratio is undefined, that aggregate is undefined and the count is given. Four seeds are four trained classifiers on one shared test set, not four independent datasets or enough evidence to estimate all possible training-seed variability. No favorable seed becomes a sole representative.

Quality, cost, classificationF1 and cost-effectiveness remain separate conclusions. Identify empirical nondominated strategies using both lower/equal cost and higher/equal correctness, with at least one strict improvement; ties do not dominate. Show all candidates and constants. Seed means describe an average of fixed operating points, not a deployable ensemble. No acceptable quality-loss budget, post hoc threshold, selected frontier winner or superiority-by-F1-alone is introduced.

## Paired uncertainty and small-support limitations

The sealed `metric_implementation.py` defines the exact arithmetic, class order, zero division, cluster draws, percentile interpolation and ratio handling. Exactly10000 paired bootstrap resamples draw original saved request groups with replacement; all questions in a drawn group are retained, including multiplicity. This preserves known near-duplicate clustering rather than pretending related requests are independent. Sampling units are groups, and estimates remain request-weighted. Each draw is reused for all candidates, four seeds and constant controls, and classification/routing masks are then applied. One scope-specific SHA256-derived PCG64 stream is fixed for SimpleQA primary, LiveCodeBench primary and SimpleQA S1. No label stratification or seed resampling occurs.

P1 recomputes each seed MacroF1 on the same draw, averages those four metrics and subtracts original DistilBERT MacroF1 on that draw. Seed-mean routing differences similarly average seed metrics within each draw. Percentile95% intervals use linear2.5/97.5% quantiles. Group sampling may change row count: bootstrap total-cost estimates use original N × bootstrap average cost; point totals use exact observed N. Save the draws and replicate statistics for reproducibility. No cherry-picked redraws. Empty-resolved replicates are undefined; missing-class replicates retain the three-label zero_division0 rule. Record finite/undefined counts and missing Medium/Hard frequencies, flagging intervals with <95% valid replicates.

CI endpoint set: accuracy, MacroF1, each class recall; routing correctness rate, average/total cost, cost/correct, savings, correctness-loss pp, and under/over fractions; plus differences for frozen comparisons. Other requested metrics receive point estimates and seed spread. Uncertainty is conditional on these fixed models, seeds, observed benchmark outcomes and sampled request groups. It does not measure judge error, stochastic LLM-generation uncertainty, generalization to new pools/datasets, or pristine test independence. LiveCodeBench has only24 Medium and11 Hard test requests (aggregate construction facts), so single-question changes can materially shift recall/F1 and bootstrap intervals can be discrete/unstable. SimpleQA's Medium support is66. Report support and confusion matrices without overinterpreting small differences. Four seeds do not multiply minority support.

## Source anomalies and prospective S1 sensitivity

Primary analysis preserves all original labels, scores, costs and partitions. Nine SimpleQA GPT5 records have empty output, cost0 and stored failure/categoryC; five have negative completion-token counts, a confirmed source metadata defect. Zero-cost empty outputs do not prove free inference; their actual charge, runtime cause and counterfactual success cannot be recovered. Original labels agree with stored failures, but those failures need not establish intrinsic inability. No imputation, corrected generation, repricing or exclusion changes the primary benchmark.

**S1 (prospectively specified, not run here):** exclude whole audit-identified affected SimpleQA test request IDs for every candidate/control, keeping all remaining original labels/scores/costs unchanged. Nine affected IDs across splits are frozen in anomaly_sensitivity.json, of which three are in the test partition. Reuse primary predictions, recompute all requested endpoints and the descriptive comparisons on the same filtered population, with its own paired cluster stream. Expected S1 population652 complete and365 resolved; no training/validation rows are removed or refitted. AlwaysStrong denominators also use the filtered population. Memory/latency reference primary measurement with a caveat, rather than claiming filtered timings. Keep primary results authoritative and place S1 separately; it changes case mix and is not a corrected-cost benchmark. It cannot be used for model/policy selection or to replace an unfavorable primary result. No cost imputation, alternative TargetB labels or further sensitivity analyses are approved by this protocol.

## Historical exposure and remaining methodological boundaries

**The existing test partition is not a completely untouched holdout.** EXP000 already reported test metrics, and subsequent development was informed partly by its observed weaknesses. Upcoming evaluation is a disclosed final frozen confirmation on the existing partition, not pristine independent validation. Freezing now prevents additional adaptation; it does not repair historical exposure or adaptive validation reuse. The pool's full-corpus evaluation-availability eligibility is also disclosed. Test construction counts, anomaly IDs and source hashes were used to specify integrity/populations, not to choose a checkpoint, threshold, seed or performance budget.

All later results, including negative effects and failures, must be reported. No test-driven refitting, seed selection, policy/threshold tuning, changes to labels/splits, pricing assumptions or extra sensitivity exclusions are allowed. New methodological choices require a separately versioned prospective protocol and explicit authorization, with already observed outcomes disclosed; no in-place rewrite/reseal. This protocol leaves no methodological choice open for the defined comparison. Actual costs behind zero bills and scoring reliability remain unresolvable evidence limitations, handled explicitly rather than invented corrections.

## Read-only execution plan, outputs and failure handling

`protocol/execution_plan.md` provides the exact ordered implementation steps, frozen input/reference paths, prediction/measurement contract, metrics and uncertainty algorithm, sensitivity, report/figure schema, historical-vs-new labeling and stop rules. `evaluation_config.json` is machine-readable; `candidate_matrix.json`, `frozen_partitions.json`, `anomaly_sensitivity.json`, environment/requirements and artifact checksums complete the contract. No test-capable runner has been executed or supplied in STEP9. A later mechanical implementation must satisfy these sealed choices and synthetic conformance checks before reading performance outputs; it must not introduce a methodological choice.

Future outputs are exclusively under `results/final_evaluation/FROZEN-001_confirmation/`, separately identifying primary datasets, S1, uncertainty, overhead, figures, historical_EXP000_reference and provenance. No source/global model/result, historical registry or labels may be overwritten. Historical original test result files are currently hashed only. If referenced numerically after separately authorized evaluation, they must be clearly labeled historical, separate from fresh values and their changed uncertainty implementation.

Checksum/version mismatch, unexpected IDs/classes, OOM or inconsistent repeated predictions stops execution, preserves partial output/failure evidence and prohibits automatic fallback/retry, model skipping or new experiments. No CPU/batch/precision substitution is allowed. If a future executable runner or environment must change, amendments/authorization happen before further test inference, with any prior exposure disclosed. Raw LLM responses are never regenerated and coding outputs are not executed by this final routing simulation.

## Seal, preservation and verification

`protocol/manifest.json` contains this document's SHA256, every sealed protocol file, exact referenced data/checkpoint/tokenizer/config/code hashes, protected historical hashes, unchanged registry digest and append-only notes digests. `protocol/SEALED.sha256` holds the manifest digest. Retain the manifest digest from the STEP9 final response as an external integrity anchor. This is a SHA256 content-integrity seal, not a digital signature, trusted timestamp or tamper-proof storage; changing both local files cannot preserve the externally retained digest. Files are immutable by protocol policy: no overwrite, in-place amendment or silent reseal.

Verification-only command (safe, no inference):

```powershell
.venv/Scripts/python.exe scripts/seal_final_protocol.py --verify-only
```

The preparer has no final-evaluation execution mode. Preparation verifies prior EXP000–EXP006 and label-audit manifests, performs pure-array synthetic metric checks only, saves no real test predictions/metrics, and appends STEP9 notes while preserving all historical bytes. Separate explicit authorization is required for the subsequent frozen execution. **STOP after protocol sealing and verification.**
'''


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--verify-only', action='store_true')
    args = ap.parse_args()
    verify() if args.verify_only else prepare()
