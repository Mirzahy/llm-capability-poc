# EXP-000: baseline classification audit

Audit date: 2026-12-07. No training or inference performed.

## Provenance

Original CSVs, confusion matrices, predictions, checkpoints and metadata remain byte-preserved under evidence/. Accuracy, macro metrics, per-class metrics and matrices were independently recomputed from saved test predictions and frozen reference labels for verification only. These recalculations are labeled as such in classification_audit.csv, per_class_audit.csv and metric_verification.csv. Existing timing and memory measurements were retrieved, not remeasured. Missing values remain blank, never estimated from the user-supplied F1 table.

Classification comparisons: 186 checks; 0 mismatches; 0 missing-field recomputations.

## Results against reference baselines

| dataset | method | test_resolved_n | accuracy | macro_f1 | weighted_f1 | validation_macro_f1 | training_seconds | single_request_median_ms | single_request_p95_ms | batch_amortized_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| simpleqa | majority | 366 | 0.469945 | 0.213135 | 0.300486 | 0.195777 | 0.12371 | 0.0941 | 0.16294 | 0.0183002 |
| simpleqa | length | 366 | 0.489071 | 0.275607 | 0.367256 | 0.224333 | 0.250236 | 0.61455 | 1.2053 | 0.0184403 |
| simpleqa | logistic | 366 | 0.401639 | 0.324919 | 0.383916 | 0.356378 | 2.81487 | 1.0095 | 1.46159 | 0.0412959 |
| simpleqa | svm | 366 | 0.396175 | 0.321172 | 0.381127 | 0.364351 | 0.66337 | 0.94945 | 1.49952 | 0.033642 |
| simpleqa | distilbert | 366 | 0.453552 | 0.325525 | 0.407164 | 0.331868 | 87.4857 | 10.8159 | 17.6156 | 2.74959 |
| livecodebench | majority | 139 | 0.748201 | 0.285322 | 0.640436 | 0.296588 | 0.172529 | 0.2749 | 0.60575 | 0.170879 |
| livecodebench | length | 139 | 0.733813 | 0.282158 | 0.633332 | 0.295125 | 0.650105 | 0.53985 | 0.840915 | 0.178521 |
| livecodebench | logistic | 139 | 0.741007 | 0.286111 | 0.642206 | 0.331094 | 4.62181 | 1.28755 | 2.13197 | 0.385216 |
| livecodebench | svm | 139 | 0.741007 | 0.348623 | 0.674607 | 0.413058 | 1.90149 | 1.5541 | 2.48428 | 0.516907 |
| livecodebench | distilbert | 139 | 0.748201 | 0.285322 | 0.640436 | 0.296588 | 64.9939 | 17.6477 | 22.82 | 17.457 |

Majority and prompt-length models are existing reference baselines, not newly trained models. The six user-provided reference F1 values are checked to four decimal places; full-precision records and recomputation remain authoritative. Confidence intervals from the original classification_results.csv are preserved; no new significance claim is made.

## simpleqa: comparison with majority

| method | macro_f1 | difference_from_majority | accuracy | difference_in_accuracy |
| --- | --- | --- | --- | --- |
| majority | 0.213135 | 0 | 0.469945 | 0 |
| length | 0.275607 | 0.0624721 | 0.489071 | 0.0191257 |
| logistic | 0.324919 | 0.111784 | 0.401639 | -0.068306 |
| svm | 0.321172 | 0.108037 | 0.396175 | -0.0737705 |
| distilbert | 0.325525 | 0.11239 | 0.453552 | -0.0163934 |

### Per-class precision, recall and F1

| method | class_name | precision | recall | f1 | support |
| --- | --- | --- | --- | --- | --- |
| majority | Easy | 0.469945 | 1 | 0.639405 | 172 |
| majority | Medium | 0 | 0 | 0 | 66 |
| majority | Hard | 0 | 0 | 0 | 128 |
| length | Easy | 0.491071 | 0.959302 | 0.649606 | 172 |
| length | Medium | 0 | 0 | 0 | 66 |
| length | Hard | 0.466667 | 0.109375 | 0.177215 | 128 |
| logistic | Easy | 0.484375 | 0.540698 | 0.510989 | 172 |
| logistic | Medium | 0.192308 | 0.0757576 | 0.108696 | 66 |
| logistic | Hard | 0.331081 | 0.382812 | 0.355072 | 128 |
| svm | Easy | 0.489362 | 0.534884 | 0.511111 | 172 |
| svm | Medium | 0.15625 | 0.0757576 | 0.102041 | 66 |
| svm | Hard | 0.328767 | 0.375 | 0.350365 | 128 |
| distilbert | Easy | 0.486364 | 0.622093 | 0.545918 | 172 |
| distilbert | Medium | 0 | 0 | 0 | 66 |
| distilbert | Hard | 0.40411 | 0.460938 | 0.430657 | 128 |

### simpleqa/majority: confusion matrix

Rows = true class; columns = predicted class; unresolved requests excluded.

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 172 | 0 | 0 |
| Medium | 66 | 0 | 0 |
| Hard | 128 | 0 | 0 |

### simpleqa/length: confusion matrix

Rows = true class; columns = predicted class; unresolved requests excluded.

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 165 | 0 | 7 |
| Medium | 57 | 0 | 9 |
| Hard | 114 | 0 | 14 |

### simpleqa/logistic: confusion matrix

Rows = true class; columns = predicted class; unresolved requests excluded.

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 93 | 11 | 68 |
| Medium | 30 | 5 | 31 |
| Hard | 69 | 10 | 49 |

### simpleqa/svm: confusion matrix

Rows = true class; columns = predicted class; unresolved requests excluded.

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 92 | 13 | 67 |
| Medium | 30 | 5 | 31 |
| Hard | 66 | 14 | 48 |

### simpleqa/distilbert: confusion matrix

Rows = true class; columns = predicted class; unresolved requests excluded.

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 107 | 0 | 65 |
| Medium | 44 | 0 | 22 |
| Hard | 69 | 0 | 59 |

## livecodebench: comparison with majority

| method | macro_f1 | difference_from_majority | accuracy | difference_in_accuracy |
| --- | --- | --- | --- | --- |
| majority | 0.285322 | 0 | 0.748201 | 0 |
| length | 0.282158 | -0.00316468 | 0.733813 | -0.0143885 |
| logistic | 0.286111 | 0.000788752 | 0.741007 | -0.00719424 |
| svm | 0.348623 | 0.0633007 | 0.741007 | -0.00719424 |
| distilbert | 0.285322 | 0 | 0.748201 | 0 |

### Per-class precision, recall and F1

| method | class_name | precision | recall | f1 | support |
| --- | --- | --- | --- | --- | --- |
| majority | Easy | 0.748201 | 1 | 0.855967 | 104 |
| majority | Medium | 0 | 0 | 0 | 24 |
| majority | Hard | 0 | 0 | 0 | 11 |
| length | Easy | 0.744526 | 0.980769 | 0.846473 | 104 |
| length | Medium | 0 | 0 | 0 | 24 |
| length | Hard | 0 | 0 | 0 | 11 |
| logistic | Easy | 0.757353 | 0.990385 | 0.858333 | 104 |
| logistic | Medium | 0 | 0 | 0 | 24 |
| logistic | Hard | 0 | 0 | 0 | 11 |
| svm | Easy | 0.775194 | 0.961538 | 0.858369 | 104 |
| svm | Medium | 0.375 | 0.125 | 0.1875 | 24 |
| svm | Hard | 0 | 0 | 0 | 11 |
| distilbert | Easy | 0.748201 | 1 | 0.855967 | 104 |
| distilbert | Medium | 0 | 0 | 0 | 24 |
| distilbert | Hard | 0 | 0 | 0 | 11 |

### livecodebench/majority: confusion matrix

Rows = true class; columns = predicted class; unresolved requests excluded.

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 104 | 0 | 0 |
| Medium | 24 | 0 | 0 |
| Hard | 11 | 0 | 0 |

### livecodebench/length: confusion matrix

Rows = true class; columns = predicted class; unresolved requests excluded.

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 102 | 0 | 2 |
| Medium | 24 | 0 | 0 |
| Hard | 11 | 0 | 0 |

### livecodebench/logistic: confusion matrix

Rows = true class; columns = predicted class; unresolved requests excluded.

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 103 | 1 | 0 |
| Medium | 24 | 0 | 0 |
| Hard | 9 | 2 | 0 |

### livecodebench/svm: confusion matrix

Rows = true class; columns = predicted class; unresolved requests excluded.

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 100 | 3 | 1 |
| Medium | 20 | 3 | 1 |
| Hard | 9 | 2 | 0 |

### livecodebench/distilbert: confusion matrix

Rows = true class; columns = predicted class; unresolved requests excluded.

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 104 | 0 | 0 |
| Medium | 24 | 0 | 0 |
| Hard | 11 | 0 | 0 |

## Training and validation configurations

| dataset | method | selected_C | best_epoch | max_length | validation_macro_f1 | training_seconds | configuration |
| --- | --- | --- | --- | --- | --- | --- | --- |
| simpleqa | majority | 1 | not recorded | not recorded | 0.19577735124760076 | 0.1237097000000631 | configurations/simpleqa_majority.json |
| simpleqa | length | 0.1 | not recorded | not recorded | 0.22433302190387208 | 0.25023639999994884 | configurations/simpleqa_length.json |
| simpleqa | logistic | 10.0 | not recorded | not recorded | 0.3563782210703596 | 2.8148725000000923 | configurations/simpleqa_logistic.json |
| simpleqa | svm | 1.0 | not recorded | not recorded | 0.3643511143511144 | 0.6633699999999862 | configurations/simpleqa_svm.json |
| simpleqa | distilbert | not recorded | 3 | 128 | 0.33186813186813185 | 87.48571519999996 | configurations/simpleqa_distilbert.json |
| livecodebench | majority | 1 | not recorded | not recorded | 0.29658792650918636 | 0.1725291999998717 | configurations/livecodebench_majority.json |
| livecodebench | length | 0.1 | not recorded | not recorded | 0.2951251646903821 | 0.6501048000000083 | configurations/livecodebench_length.json |
| livecodebench | logistic | 10.0 | not recorded | not recorded | 0.33109354413702236 | 4.621813199999906 | configurations/livecodebench_logistic.json |
| livecodebench | svm | 10.0 | not recorded | not recorded | 0.4130577025313868 | 1.9014881000000514 | configurations/livecodebench_svm.json |
| livecodebench | distilbert | not recorded | 1 | 512 | 0.29658792650918636 | 64.99392660000012 | configurations/livecodebench_distilbert.json |

Each configurations/{dataset}_{method}.json reconstructs the effective configuration from saved metadata and preserved source without changing it. Original metadata, small-grid trials, neural logs, tokenizer, weights, model config, environment and dependency lock are retained. TF-IDF uses word unigrams/bigrams, max 40,000 features, sublinear TF; C candidates .1/1/10 are selected on validation macro F1. DistilBERT uses 3 epochs, 2e-5 learning rate, physical batch 4 and accumulation 4, FP16, lengths 128 (SimpleQA) and 512 (coding), validation-based best checkpoint. No test examples are intentionally used for fitting in the preserved source.

Classical training duration includes all candidate fits/validation, while selected_fit_seconds records the selected candidate fit. Neural duration includes all epochs/validation/checkpoint writes. Historical timing-method caveats are preserved in evidence/results/poc_report.md; the audit does not create replacement timing data.

## Error observations

| dataset | method | hard_to_easy | hard_to_medium | medium_to_easy | easy_to_hard |
| --- | --- | --- | --- | --- | --- |
| simpleqa | majority | 128 | 0 | 66 | 0 |
| simpleqa | length | 114 | 0 | 57 | 7 |
| simpleqa | logistic | 69 | 10 | 30 | 68 |
| simpleqa | svm | 66 | 14 | 30 | 67 |
| simpleqa | distilbert | 69 | 0 | 44 | 65 |
| livecodebench | majority | 11 | 0 | 24 | 0 |
| livecodebench | length | 11 | 0 | 24 | 2 |
| livecodebench | logistic | 9 | 2 | 24 | 0 |
| livecodebench | svm | 9 | 2 | 20 | 1 |
| livecodebench | distilbert | 11 | 0 | 24 | 0 |

All primary coding classifiers miss the Hard class in the saved resolved test predictions. Coding DistilBERT matches the majority baseline. SimpleQA DistilBERT has zero Medium recall. These are minority-class failure patterns, not evidence that high resolved accuracy establishes a useful three-tier predictor. Reproducible request examples remain in evidence/results/misclassified_requests.json.
