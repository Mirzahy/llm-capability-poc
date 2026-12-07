# EXP-001 — Class-Weighted Linear SVM on LiveCodeBench

STEP 3; 7 December 2026. Exploratory validation experiment only. Final test not evaluated.

## Research hypothesis and baseline motivation

EXP-000 showed poor Medium/Hard coding identification, with dominant Easy training labels. This experiment tests whether altering only class penalties improves minority identification and validation Macro F1. It is not designed to maximize the reported score through a search. One candidate was fitted, with no automatic follow-up change.

## Exact modification and unchanged conditions

The preserved EXP-000 fitted pipeline was cloned, which removes fitted state while retaining every parameter. Only classifier__class_weight changed from None to 'balanced'. No baseline refit was performed. Deep parameter comparison confirms exactly this one difference. The new TF-IDF fit uses the same original training requests and its vocabulary and IDF arrays exactly match the saved baseline vectorizer.

| Condition | Value |
| --- | --- |
| Classifier | LinearSVC; C=10; max_iter=5000; random_state=42; all other saved/default parameters inherited exactly |
| TF-IDF | word unigrams/bigrams; max_features=40000; sublinear_tf=True; training-only fitting; other baseline settings unchanged |
| LLMs | deepseek-v3.1-terminus, deepseek-r1-0528, gpt-5 |
| Labels | Original first-successful fixed tier; no relabeling or pool changes |
| Training | 674 resolved requests; Easy493, Medium111, Hard70; all existing split IDs retained |
| Validation | 141 resolved requests for classification;158 complete requests including17 unresolved for routing |
| Final test | Not transformed, predicted, scored or routed. Combined source JSON read only for partition filtering/hash provenance. |
| Changes not performed | No grid search, resampling, threshold adjustment, new seed, dataset/split change or second fit |

Class weights use n_resolved_training/(3 × class_count), with no validation/test frequencies:

| Class | Original training count | Balanced weight |
| --- | --- | --- |
| Easy | 493 | 0.455713320 |
| Medium | 111 | 2.024024024 |
| Hard | 70 | 3.209523810 |

Configuration and source hashes were saved before fitting in experiment_config.json. Full deep parameters, environment versions, code/worktree provenance, split IDs and training/validation content hashes accompany this report. All new models/predictions/metrics are isolated under EXP-001_svm_balanced; no original global results or model file is overwritten. The only shared-file updates are append-only registry and report notes.

## Original versus weighted validation classification

| Method | Macro F1 | Accuracy (%) | Medium recall (%) | Hard recall (%) | Validation LLM cost USD | Correct answers (%) |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-000_unweighted | 0.4131 | 80.14 | 10.53 | 11.11 | 0.95429049 | 74.05 |
| EXP-001_balanced | 0.4131 | 80.14 | 10.53 | 11.11 | 1.12013849 | 74.05 |

Classification accuracy, precision/recall and F1 below exclude unresolved requests; all three classes are included in macro metrics with undefined values set to zero.

| Method | Macro precision | Macro recall | Weighted F1 | Macro F1 95% CI |
| --- | --- | --- | --- | --- |
| EXP-000_unweighted | 0.573632 | 0.396609 | 0.747878 | [0.299213, 0.541657] |
| EXP-001_balanced | 0.573632 | 0.396609 | 0.747878 | [0.299213, 0.541657] |

The unweighted Macro F1 was reproduced from the preserved checkpoint and agrees with its saved validation value 0.4130577025313868. Other original validation metrics and routes were not saved in EXP-000, so they are reconstructed here by validation-only inference from that unchanged checkpoint. They are not historical test measurements. Candidate metrics are new validation measurements.

### Per-class results

| Method | Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- | --- |
| EXP-000_unweighted | Easy | 0.820896 | 0.973451 | 0.890688 | 113 |
| EXP-000_unweighted | Medium | 0.400000 | 0.105263 | 0.166667 | 19 |
| EXP-000_unweighted | Hard | 0.500000 | 0.111111 | 0.181818 | 9 |
| EXP-001_balanced | Easy | 0.820896 | 0.973451 | 0.890688 | 113 |
| EXP-001_balanced | Medium | 0.400000 | 0.105263 | 0.166667 | 19 |
| EXP-001_balanced | Hard | 0.500000 | 0.111111 | 0.181818 | 9 |

### Prediction counts

| Method | Scope | Easy | Medium | Hard |
| --- | --- | --- | --- | --- |
| EXP-000_unweighted | 141 resolved validation | 134 | 5 | 2 |
| EXP-000_unweighted | 158 all validation | 148 | 7 | 3 |
| EXP-001_balanced | 141 resolved validation | 134 | 5 | 2 |
| EXP-001_balanced | 158 all validation | 148 | 6 | 4 |

### Confusion matrix: EXP-000_unweighted

Rows=true labels; columns=predicted labels, resolved validation only.

| True class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 110 | 3 | 0 |
| Medium | 16 | 2 | 1 |
| Hard | 8 | 0 | 1 |

### Confusion matrix: EXP-001_balanced

Rows=true labels; columns=predicted labels, resolved validation only.

| True class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 110 | 3 | 0 |
| Medium | 16 | 2 | 1 |
| Hard | 8 | 0 | 1 |

## Validation routing: recorded cost and correctness

| Method | LLM cost USD | Correct answers | Correctness (%) | Savings vs Always Strong (%) | Correctness loss vs Strong (pp) | Hard→Easy | Medium→Easy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-000_unweighted | 0.95429049 | 117/158 | 74.0506 | 86.6911 | 11.3924 | 8 | 16 |
| EXP-001_balanced | 1.12013849 | 117/158 | 74.0506 | 84.3781 | 11.3924 | 8 | 16 |
| always_strong | 7.17031200 | 135/158 | 85.4430 | 0.0000 | 0.0000 | 0 | 0 |

The denominator is the same158 original validation requests for all routes; it includes17 unresolved requests. Each selected model's recorded per-question bill and binary correctness are looked up directly. Missing evaluations are not failures; the original validation pool is complete. Unresolved requests remain unsuccessful and are not assigned artificial successful answers. Under/over-routing rates concern resolved labels only. Costs exclude monetary predictor overhead; measured latency is reported separately. No test routing is included.

## Training time, prediction latency and memory

| Model | Training duration provenance | Seconds |
| --- | --- | --- |
| EXP-000 unweighted | Historical selected single fit | 0.546611 |
| EXP-000 unweighted | Historical full3-C search and validation | 1.901488 |
| EXP-001 balanced | New single TF-IDF+LinearSVC pipeline fit, no search | 0.401752 |

| Method | New validation single median (ms) | Single p95 (ms) | Batch-amortized (ms/request) | Inference peak process RSS (MiB) |
| --- | --- | --- | --- | --- |
| EXP-000_unweighted | 1.163950 | 1.868670 | 0.332610 | 164.086 |
| EXP-001_balanced | 1.561200 | 3.410050 | 0.457573 | 169.645 |

Candidate training peak sampled process RSS: 171.559 MiB; serialized model: 2,580,704 bytes. CPU RSS includes both loaded pipelines and libraries and is not isolated model memory. Latency is newly measured for both models using one CPU thread, up to100 first validation requests, plus median of5 full-validation passes; TF-IDF transformation is included. Timing protocol matches the original structure but now uses validation. Historical baseline fit times and the new candidate fit time are not a controlled timing comparison.

Training warnings: []. Classifier iterations: 41. Baseline TF-IDF vocabulary/IDF equality: True (40000 features). No configuration was changed in response to the observed result.

## Interpretation

Validation Macro F1 was unchanged: 0.413058 → 0.413058 (weighted minus original +0.000000). Medium recall was unchanged: 0.105263 → 0.105263; Hard recall was unchanged: 0.111111 → 0.111111. Easy recall changes from 0.973451 to 0.973451. The per-class tables show whether improved minority recall is accompanied by more false-positive higher-tier predictions.

Across the same validation requests, weighted minus unweighted recorded LLM cost is $+0.16584800, and correct-answer rate changes by +0.0000 percentage points. These observed outcomes determine the economic trade-off; higher minority recall alone is not a routing success criterion.

The paired question-bootstrap interval for validation Macro F1 change is [+0.000000, +0.000000], using1000 resamples seed42. This and the original-style intervals in CSVs condition on one fitted pair and noisy benchmark outcomes. They do not measure training-seed or hyperparameter-selection uncertainty; no claim of statistical superiority or generalization to the untouched test is made.

## Limitations and recommended next step

This is one prespecified validation-only ablation on a small, imbalanced set (19 Medium and9 Hard resolved validation examples). The baseline C was already chosen using this validation set, and historical test results have been inspected in earlier steps; this experiment should be described as exploratory. Nonmonotonic LLM success, fixed-tier versus realized-cost differences and unresolved deployment requests remain unchanged. A positive validation result would not prove test improvement or quality-preserving savings; a negative result should be retained rather than repaired with an automatic search.

The next decision is a review of this completed result and its quality/cost trade-off. If further work is authorized, predeclare a separately isolated experiment or decide whether a later frozen test evaluation is warranted; do not automatically tune C, add weighting to other models, change representations or inspect test predictions now. Test evaluation remains deferred.

## Reproducibility and artifact index

The run refuses an existing experiment directory/ID. Only one weighted fit is executed. Training labels determine class weights; complete train/validation IDs are saved in split_ids_used.json. Exact before-fit settings, data/split/baseline/runner hashes and versions are in experiment_config.json; actual duration/warnings/feature equality are in training_metadata.json. Protected EXP-000/global data/config/model/result hashes are checked before and after the run and stored in manifest.json. Tracking documents retain their original bytes as prefixes, with pre-append backups in tracking_before/.

- [Configuration](experiment_config.json), [training metadata](training_metadata.json), [split IDs used](split_ids_used.json)
- [Classification metrics](classification_validation.csv), [per-class metrics](per_class_validation.csv), [validation latency](latency_validation.csv)
- `confusion_*_validation.csv`, `predictions_*_validation.json`
- [Routing metrics](routing_validation.csv), `routing_choices_*_validation.csv`
- [Comparison checks](comparison_checks.json), [protected/output checksums](manifest.json), [model](models/svm_balanced.joblib)

Read-only verification: `.venv/Scripts/python.exe scripts/run_exp001.py --verify-only`. Do not rerun training under the same ID. STOP after EXP-001; no other experiment or test evaluation was performed.
