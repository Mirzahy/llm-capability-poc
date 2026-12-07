"""Render EXP-003 evidence; no training or model inference."""
import json

import run_exp001 as common


def report(out, config, env, classes, pcs, routes, timings, logs, meta, changes):
    a, b = classes
    ra, rb = routes[:2]
    p = {(r['method'], r['class']): r for r in pcs}
    methods = [r['method'] for r in classes]
    rows = []
    for label, key in [('Accuracy', 'accuracy'), ('Macro Precision', 'macro_precision'),
                       ('Macro Recall', 'macro_recall'), ('Macro F1', 'macro_f1'), ('Weighted F1', 'weighted_f1')]:
        rows.append({'Metric': label, 'EXP-000 DistilBERT': a[key], 'EXP-003 DistilBERT': b[key]})
    for cls in ['Medium', 'Hard']:
        for key in ['precision', 'recall']:
            rows.append({'Metric': cls+' '+key, 'EXP-000 DistilBERT': p[(methods[0], cls)][key], 'EXP-003 DistilBERT': p[(methods[1], cls)][key]})
    for label, key in [('Routing correctness', 'correct_answer_rate'), ('Total routing cost (USD)', 'total_cost_usd')]:
        rows.append({'Metric': label, 'EXP-000 DistilBERT': ra[key], 'EXP-003 DistilBERT': rb[key]})
    cost_delta = rb['total_cost_usd']-ra['total_cost_usd']
    quality_delta = 100*(rb['correct_answer_rate']-ra['correct_answer_rate'])
    f1_delta = b['macro_f1']-a['macro_f1']
    minority = [p[(methods[1], cls)] for cls in ['Medium', 'Hard']]
    prediction_counts = {n: b['predicted_'+n.lower()+'_resolved'] for n in ['Easy', 'Medium', 'Hard']}
    interpretation = (
        f"Weighted minus original validation Macro F1 is {f1_delta:+.17g}; routing correctness changes by {quality_delta:+.17g} percentage points, "
        f"and recorded LLM cost changes by ${cost_delta:+.17g} ({100*cost_delta/ra['total_cost_usd']:+.17g}%). "
        f"The selected weighted model assigns resolved requests as {prediction_counts}. "
        f"Medium recall is {minority[0]['recall']!r} and Hard recall is {minority[1]['recall']!r}, versus zero for both in EXP-000. "
        f"Overestimation is {b['overestimation_rate']!r}, compared with {a['overestimation_rate']!r}; "
        "the confusion matrices and per-class precision quantify how many higher-tier assignments are false positives. "
        "Minority recall, overall classification, and recorded routing quality are separate outcomes."
    )
    improved = f1_delta > 0 and quality_delta > 0
    decision = ("Retain weighting as a candidate for independently authorized replication, not as a final selected model. The observed routing quality gain must be assessed against its additional cost."
                if improved else "Do not adopt weighted loss as a demonstrated improvement over the original reference. Preserve this run as evidence; no setting was adjusted in response to the outcome.")
    next_step = ("The single best next experiment is a separately authorized paired-seed replication of original versus weighted loss, with the same partitions and configurations and only a declared new random seed, to assess whether the observed tradeoff is reproducible."
                 if improved else "The single best next experiment is an isolated original-prefix DistilBERT run with a predeclared smaller learning rate (for example 1e-5), restoring unweighted loss and holding all other conditions fixed, to test whether optimization dynamics contribute to collapse. This is a hypothesis for future authorization, not evidence that learning rate caused the failure.")
    sections = [
        '# EXP-003: Class-weighted DistilBERT on LiveCodeBench',
        'STEP 5; 7 December 2026. One three-epoch exploratory validation run. No test inference, scoring, routing, hyperparameter search, or paid LLM calls.',
        '## Hypothesis and motivation',
        'The thesis investigates prediction of LLM capability requirements from requests for cost-efficient routing. Original DistilBERT and the separate head-and-tail experiment predicted Easy throughout validation. Balanced cross-entropy may improve minority-class discrimination by increasing the relative penalty for Medium and Hard errors. This does not assume class imbalance is the sole cause or that classification improvements imply better routing.',
        '## Exact modification and preserved configuration',
        'The sole experimental change is unweighted cross-entropy to PyTorch CrossEntropyLoss with class weights computed from resolved training labels. Prefix-only truncation is restored to the original policy; head-and-tail is not used. No SVM or prior experiment is changed.',
        common.table([{'Class ID': i, 'Class': n, 'Training count': config['training_class_counts'][n], 'Weight N/(3*count)': config['balanced_weights_float64'][i], 'Float32 weight used': config['balanced_weights_float32_used'][i]} for i,n in enumerate(['Easy','Medium','Hard'])]),
        'N=674 and K=3. The criterion uses reduction=mean: each physical microbatch loss is the sum of weighted negative log likelihood divided by the sum of target weights in that microbatch. Original gradient-accumulation scaling, including the final short window, remains unchanged. Balanced global weights therefore do not imply exactly balanced contributions within every small microbatch. Training losses under different objectives are not directly comparable.',
        common.table([{'Condition': k, 'Value': json.dumps(config[k], ensure_ascii=False)} for k in ['initial_model','seed','epochs','learning_rate','optimizer','weight_decay','batch_size','gradient_accumulation','fp16','max_sequence_length','truncation','scheduler','gradient_clip_norm','checkpoint_selection','dynamic_padding','llm_pool','label_rule']]),
        'Original training/validation IDs and labels are frozen. Fitting uses 674 resolved training requests; checkpoint selection and classification use 141 resolved validation requests (113 Easy, 19 Medium, 9 Hard). Routing uses all 158 validation requests, including 17 unresolved. The combined source JSON is read only to filter permitted rows and establish checksums; no test features or outcomes enter training, prediction, metrics, routing, or selection. Full settings and provenance were saved before training in experiment_config.json.',
        '## Training and validation learning curves',
        common.table(logs),
        f"Selected epoch {meta['best_epoch']}, validation Macro F1 {meta['best_validation_macro_f1']!r}; strict improvement with earliest epoch on ties. Per-class epoch metrics and prediction vectors are saved under epochs/ and epoch_per_class_validation.csv. GPU epoch figures are cumulative allocator peaks, not independent per-epoch maxima.",
        '![Training and validation learning curves](learning_curves.png)',
        'The historical unweighted loss and weighted loss use different objectives; their plotted values do not measure an improvement in a common loss. Original epoch Macro Precision/Recall was not saved and is not fabricated.',
        '## Original versus weighted validation classification', common.table(rows),
        'Values are stored as full-precision Python floats in tables, JSON, and CSV, rather than relying on rounded-only comparisons. Undefined class precision/recall uses the unchanged zero convention. Baseline predictions are retrieved from the preserved original checkpoint validation inference recorded in EXP-002, aligned by question ID, partition and label; they reproduce EXP-000 saved validation Macro F1. No baseline fit or additional baseline model inference was performed. Baseline comparison provenance records source checksums.',
        '## Per-class precision, recall and F1', common.table(pcs),
        common.table([{'Method': r['method'], 'Scope': scope, **{n:r['predicted_'+n.lower()+'_'+suffix] for n in ['Easy','Medium','Hard']}} for r in classes for suffix,scope in [('resolved','141 resolved'),('all','158 complete')]]),
        '## Confusion matrices and under-routing',
        'Rows are true class, columns predicted class; only resolved validation examples enter these matrices.',
        '![Validation confusion matrices](confusion_validation.png)',
    ]
    for method in methods:
        sections += ['### '+method, common.table(common.read_csv(out/f'confusion_{method}_validation.csv'))]
    sections += [common.table([{'Method': r['method'], **{k:r[k] for k in ['hard_to_easy','hard_to_medium','medium_to_easy','easy_to_medium','easy_to_hard','underestimation_rate','overestimation_rate']}} for r in classes]),
        f"There are {len(changes)} changed validation predictions; validation_prediction_changes.json records IDs, reference labels and both predictions. More higher-tier predictions alone do not establish minority identification: precision and true-positive counts must also improve. Tier overestimation can increase cost, but model success and realized bills are nonmonotonic, so actual routing outcomes are measured separately.",
        '## Routing correctness and recorded inference cost', common.table(routes),
        'All routing methods use the same 158 validation questions and existing model-specific success/cost records. Always Strong is the comparison for savings and correctness loss. Unresolved questions are retained with their recorded failures. Classifier latency and memory are excluded from LLM bills; no monetary GPU charge is invented. Existing-style question bootstrap intervals use 1000 resamples and seed 42; they condition on these fitted models and do not account for training-seed or checkpoint-selection uncertainty.',
        '## Computational overhead', common.table(timings),
        common.table([meta]),
        'The original prefix latency/memory row was retrieved from measurements performed during EXP-002; the weighted row was measured now. Both use FP32 prediction, batch 4, four warmup requests, five full validation passes and the first 100 single requests, including tokenization/transfers and CUDA synchronization. These are descriptive timings collected at different times, not a controlled speed comparison. The historical original training took 64.99392660000012 seconds, with 1635.7919921875 MiB allocated GPU peak and 1766 MiB reserved. Current training duration includes epoch validation, diagnostics and checkpoint writes; process RSS includes libraries and runtime state. Allocated and reserved VRAM are different measures.',
        '## Findings, interpretation and retention decision', interpretation, decision,
        'Verified findings are the observed predictions, metrics, costs, epoch history and resource measurements above. Possible explanations include small-sample optimization, weak request-only difficulty signal, generic-encoder suitability, prefix information loss, and stochastic or weakly predictable fixed-tier labels. This run cannot identify these as causes, nor show that class imbalance is harmless if weighting fails. Weighting changes the objective; it does not add information to the prompt representation.',
        '## Limitations',
        'This is one seed with three epochs and validation-based checkpoint selection. Only 19 Medium and 9 Hard validation examples make minority metrics unstable. Repeated exploratory use of validation limits confirmatory claims. Baseline test outcomes motivated earlier diagnoses, but the final test set was not evaluated here. Fixed-tier labels, the unchanged selected LLM pool and unresolved-label mismatch constrain generalization. Deterministic algorithms remain warn_only, allowing residual GPU nondeterminism. No alternative losses, sampling, thresholds, truncation policies or hyperparameters were tested.',
        'Environment: '+json.dumps(env, ensure_ascii=False),
        'Captured warnings: '+json.dumps(common.read_json(out/'warnings.json'), ensure_ascii=False),
        '## Single recommended next experiment', next_step,
        '## Preservation and reproducibility',
        'EXP-000, EXP-001 and EXP-002, original models/data/configuration/source files and prior reports are checked by before/after SHA-256. The manifest seals this experiment. The registry and report notes are append-only, with original copies under tracking_before/. Test Macro F1 is blank. Checkpoints are written only to new epoch directories on a strict validation improvement. Synthetic loss tests verify weight ordering and PyTorch normalization; they do not train a classifier.',
        'Read-only verification: `.venv/Scripts/python.exe scripts/run_exp003.py --verify-only`. The runner refuses an existing experiment directory/ID and stops on failure without retries or configuration changes. STOP after EXP-003.'
    ]
    notes = '\n\n'.join(['\n\n## EXP-003: Class-weighted DistilBERT (7 December 2026)',
        'One independently authorized three-epoch validation experiment replaced only original-prefix DistilBERT unweighted CE with balanced weighted CE. Original labels, splits, LLMs, revision, preprocessing and all optimization settings remained fixed. The head-and-tail modification was not combined. Training-only counts 493/111/70 yielded weights '+repr(config['balanced_weights_float64'])+'.',
        common.table(rows), interpretation, decision,
        f"Selected epoch {meta['best_epoch']}; measured training duration {meta['training_seconds']!r} seconds, allocated GPU peak {meta['gpu_peak_allocated_mib']!r} MiB, reserved {meta['gpu_peak_reserved_mib']!r} MiB. Classification uses 141 resolved validation questions; routing uses 158 including 17 unresolved. No test evaluation or API calls. All prior experiment evidence was preserved unchanged. Full per-class metrics, learning curves, confusion matrices, routing, timings, warnings and limitations: experiments/EXP-003_distilbert_weighted_loss/experiment_report.md.",
        next_step, 'Exploratory findings do not establish a final model or test generalization. Stop after EXP-003; the recommendation has not been executed.'])+'\n'
    return '\n\n'.join(sections), notes
