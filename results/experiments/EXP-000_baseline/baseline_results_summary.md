# EXP-000 baseline: consolidated results and diagnosis

STEP 2 — 7 December 2026. Retrospective analysis of preserved evidence only.

## Scope and provenance

No model was trained, tuned, loaded for inference, or used to produce additional predictions. Existing model configurations, labels and dataset splits are unchanged. Numbers are retrieved from the preserved EXP-000 CSV/JSON artifacts; STEP 1 independently verified classification metrics and recorded routing sums. Percentages, differences, prediction counts and ranked errors below are arithmetic summaries of those records, not new experimental measurements.

The sealed STEP 1 manifest contains 194 byte-preserved files and its audit checksums cover 36 files. These checksums are verified before creating this addendum and are not replaced. This document is an append-only STEP 2 addition, outside the old checksum list. Source and new-document hashes are recorded separately in [STEP-2_provenance.json](../STEP-2_provenance.json). Full-precision source values remain authoritative; tables round for readability.

## 1. Selected LLMs and selection rationale

| Tier | Exact LLMRouterBench model ID | Published input USD / 1M tokens | Published output USD / 1M tokens |
| --- | --- | --- | --- |
| Small | deepseek-v3.1-terminus | 0.270 | 1.000 |
| Medium | deepseek-r1-0528 | 0.571 | 2.286 |
| Strong | gpt-5 | 1.250 | 10.000 |

Both datasets use the same three models. Their selected-pool coverage is complete: 4,326 SimpleQA and 1,055 LiveCodeBench requests. Selection criteria were at least 90% common coverage; strictly increasing published input/output prices and mean recorded training costs; nondecreasing mean training correctness on each dataset; and at least five training examples per resolved class. Among four eligible pools, the selected pool had the largest mean Small-to-Strong training correctness gain: 22.2659 percentage points. Ties were to prefer lower summed mean cost, then model IDs. This is exploratory training-based pool selection, not proof that these models are universally ordered by capability.

| Dataset | Tier | Training correctness (%) | Mean recorded training cost (USD/request) |
| --- | --- | --- | --- |
| simpleqa | Small | 24.23 | 0.00018510 |
| simpleqa | Medium | 27.07 | 0.00145198 |
| simpleqa | Strong | 47.87 | 0.01329860 |
| livecodebench | Small | 66.89 | 0.00114711 |
| livecodebench | Medium | 80.05 | 0.02940339 |
| livecodebench | Strong | 87.79 | 0.05271904 |

Published prices are the frozen 23 November 2026 OpenRouter snapshot, not inferred historical collection-time prices. Routing uses actual benchmark bills rather than those unit prices or one average bill. The selection source uses training outcomes, but historical execution order is not independently proved by final artifacts. See [preserved selection report](evidence/results/model_selection.md), [candidate pools](evidence/results/model_pool_candidates.json), [fixed criteria](evidence/configs/experiment.json), and [selected pool metadata](evidence/data/processed/selected_pool.json).

## 2. Dataset sizes, labels and exclusions

| Dataset | Partition | All questions | Easy | Medium | Hard | Unresolved | Resolved/classification usable |
| --- | --- | --- | --- | --- | --- | --- | --- |
| simpleqa | all | 4326 | 1058 | 461 | 925 | 1882 | 2444 |
| simpleqa | train | 3025 | 733 | 322 | 655 | 1315 | 1710 |
| simpleqa | validation | 646 | 153 | 73 | 142 | 278 | 368 |
| simpleqa | test | 655 | 172 | 66 | 128 | 289 | 366 |
| livecodebench | all | 1055 | 710 | 154 | 90 | 101 | 954 |
| livecodebench | train | 737 | 493 | 111 | 70 | 63 | 674 |
| livecodebench | validation | 158 | 113 | 19 | 9 | 17 | 141 |
| livecodebench | test | 160 | 104 | 24 | 11 | 21 | 139 |

Unresolved questions account for 43.50% of all SimpleQA requests and 9.57% of all coding requests. They are excluded from three-class supervised training and classification metrics, but retained in routing evaluation. There are no missing selected-model evaluations or missing-cost/unaligned exclusions in the selected full-test pool. A separate intern-s1-new file has 4,326 missing scores; it is outside this pool and is not converted into model failure.

Classification test denominators are 366 SimpleQA and 139 coding requests. Routing denominators are 655 and 160 respectively. Their accuracies describe different events and must not be interchanged. The original official test collections were repartitioned into approximately 70/15/15 request-group splits, seed 42. The nested SimpleQA subset_500 runs were not treated as independent training data. Partitions were frozen before pool-derived labels; label stratification was therefore not used.

Labels are: Easy if Small succeeds; otherwise Medium if Medium succeeds; otherwise Hard if Strong succeeds; otherwise Unresolved. Missing evaluation is separate. Scores are binary correctness, not a universal numeric threshold. SimpleQA uses an existing LLM judge, whereas coding uses all-tests correctness. Requests align through normalized complete-text hashes; coding starter code is retained where available. Answers, model responses, scores, costs and model identity do not enter the predictive text features.

STEP 1 found no duplicate IDs, exact/case-normalized duplicate requests, raw score/cost/index mismatches, label-logic mismatches or split-ID mismatches. Its independent repeat of the original similarity rule found 87 SimpleQA and one coding near-duplicate pairs; none cross partitions. This does not exclude undetected semantic paraphrases or other historical leakage. See [dataset counts](dataset_counts.csv), [label audit](dataset_label_audit.md), [detailed checks](dataset_checks.json), and [split identifiers](evidence/data/processed/).

## 3. Classification results and simple references

F1 values and precision/recall are fractions in [0,1]. Accuracy is displayed as a percentage. All classification metrics concern resolved test requests only.

### simpleqa

| Method | Accuracy (%) | Macro F1 | Weighted F1 | Validation Macro F1 | Saved test Macro F1 95% CI |
| --- | --- | --- | --- | --- | --- |
| Majority | 46.99 | 0.2131 | 0.3005 | 0.1958 | [0.1965, 0.2278] |
| Length-only | 48.91 | 0.2756 | 0.3673 | 0.2243 | [0.2433, 0.3071] |
| Logistic Regression | 40.16 | 0.3249 | 0.3839 | 0.3564 | [0.2800, 0.3721] |
| Linear SVM | 39.62 | 0.3212 | 0.3811 | 0.3644 | [0.2774, 0.3666] |
| DistilBERT | 45.36 | 0.3255 | 0.4072 | 0.3319 | [0.2874, 0.3576] |

#### Per-class metrics (primary classifiers)

| Method | True class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | Easy | 0.4844 | 0.5407 | 0.5110 | 172 |
| Logistic Regression | Medium | 0.1923 | 0.0758 | 0.1087 | 66 |
| Logistic Regression | Hard | 0.3311 | 0.3828 | 0.3551 | 128 |
| Linear SVM | Easy | 0.4894 | 0.5349 | 0.5111 | 172 |
| Linear SVM | Medium | 0.1562 | 0.0758 | 0.1020 | 66 |
| Linear SVM | Hard | 0.3288 | 0.3750 | 0.3504 | 128 |
| DistilBERT | Easy | 0.4864 | 0.6221 | 0.5459 | 172 |
| DistilBERT | Medium | 0.0000 | 0.0000 | 0.0000 | 66 |
| DistilBERT | Hard | 0.4041 | 0.4609 | 0.4307 | 128 |

### livecodebench

| Method | Accuracy (%) | Macro F1 | Weighted F1 | Validation Macro F1 | Saved test Macro F1 95% CI |
| --- | --- | --- | --- | --- | --- |
| Majority | 74.82 | 0.2853 | 0.6404 | 0.2966 | [0.2690, 0.3004] |
| Length-only | 73.38 | 0.2822 | 0.6333 | 0.2951 | [0.2655, 0.2975] |
| Logistic Regression | 74.10 | 0.2861 | 0.6422 | 0.3311 | [0.2701, 0.3013] |
| Linear SVM | 74.10 | 0.3486 | 0.6746 | 0.4131 | [0.2892, 0.4199] |
| DistilBERT | 74.82 | 0.2853 | 0.6404 | 0.2966 | [0.2690, 0.3004] |

#### Per-class metrics (primary classifiers)

| Method | True class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | Easy | 0.7574 | 0.9904 | 0.8583 | 104 |
| Logistic Regression | Medium | 0.0000 | 0.0000 | 0.0000 | 24 |
| Logistic Regression | Hard | 0.0000 | 0.0000 | 0.0000 | 11 |
| Linear SVM | Easy | 0.7752 | 0.9615 | 0.8584 | 104 |
| Linear SVM | Medium | 0.3750 | 0.1250 | 0.1875 | 24 |
| Linear SVM | Hard | 0.0000 | 0.0000 | 0.0000 | 11 |
| DistilBERT | Easy | 0.7482 | 1.0000 | 0.8560 | 104 |
| DistilBERT | Medium | 0.0000 | 0.0000 | 0.0000 | 24 |
| DistilBERT | Hard | 0.0000 | 0.0000 | 0.0000 | 11 |

### Do the classifiers meaningfully exceed simple baselines?

| Dataset | Method | Macro F1 minus majority | Macro F1 minus length-only | Accuracy minus majority (pp) |
| --- | --- | --- | --- | --- |
| simpleqa | Logistic Regression | 0.1118 | 0.0493 | -6.83 |
| simpleqa | Linear SVM | 0.1080 | 0.0456 | -7.38 |
| simpleqa | DistilBERT | 0.1124 | 0.0499 | -1.64 |
| livecodebench | Logistic Regression | 0.0008 | 0.0040 | -0.72 |
| livecodebench | Linear SVM | 0.0633 | 0.0665 | -0.72 |
| livecodebench | DistilBERT | 0.0000 | 0.0032 | 0.00 |

SimpleQA: all three primary methods have higher observed Macro F1 than majority and length-only, but all have lower accuracy than both references. The Macro F1 gains reflect some Hard discrimination while Medium remains weak. DistilBERT (0.3255) and logistic regression (0.3249) differ by only 0.0006; this is not evidence of a practically or statistically important advantage, especially given neural overhead.

Coding: logistic regression improves Macro F1 over majority by only 0.0008 and has zero Medium/Hard recall; DistilBERT exactly matches majority. SVM has the largest observed improvement (+0.0633 over majority), recovering 3/24 Medium requests, but none of the 11 Hard requests. Its test Macro F1 is lower than its validation value (0.3486 versus 0.4131). This gap does not establish overfitting by itself: both held-out sets are small and class-scarce.

These are descriptive comparisons. Existing 95% intervals come from 1,000 question-level bootstrap resamples of fixed predictions; they omit training-seed, pool-selection and label-noise uncertainty. Marginal confidence-interval overlap is not a paired significance test. No new superiority test or statistical claim is introduced here. Full metrics and reference per-class results: [classification audit](classification_audit.csv), [per-class audit](per_class_audit.csv), and [original metrics with intervals](evidence/results/classification_results.csv).

## 4. Confusion matrices and frequent mistakes

Rows are true labels; columns are predicted labels. Counts include only resolved test requests.

### simpleqa — Logistic Regression

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 93 | 11 | 68 |
| Medium | 30 | 5 | 31 |
| Hard | 69 | 10 | 49 |

Largest off-diagonal cells: Hard → Easy: 69; Easy → Hard: 68; Medium → Hard: 31.

### simpleqa — Linear SVM

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 92 | 13 | 67 |
| Medium | 30 | 5 | 31 |
| Hard | 66 | 14 | 48 |

Largest off-diagonal cells: Easy → Hard: 67; Hard → Easy: 66; Medium → Hard: 31.

### simpleqa — DistilBERT

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 107 | 0 | 65 |
| Medium | 44 | 0 | 22 |
| Hard | 69 | 0 | 59 |

Largest off-diagonal cells: Hard → Easy: 69; Easy → Hard: 65; Medium → Easy: 44.

### livecodebench — Logistic Regression

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 103 | 1 | 0 |
| Medium | 24 | 0 | 0 |
| Hard | 9 | 2 | 0 |

Largest off-diagonal cells: Medium → Easy: 24; Hard → Easy: 9; Hard → Medium: 2.

### livecodebench — Linear SVM

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 100 | 3 | 1 |
| Medium | 20 | 3 | 1 |
| Hard | 9 | 2 | 0 |

Largest off-diagonal cells: Medium → Easy: 20; Hard → Easy: 9; Easy → Medium: 3.

### livecodebench — DistilBERT

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 104 | 0 | 0 |
| Medium | 24 | 0 | 0 |
| Hard | 11 | 0 | 0 |

Largest off-diagonal cells: Medium → Easy: 24; Hard → Easy: 11; Easy → Hard: 0.

### Underestimation and overestimation

| Dataset | Method | Hard → Easy | Hard → Medium | Medium → Easy | Easy → Hard |
| --- | --- | --- | --- | --- | --- |
| simpleqa | Logistic Regression | 69 | 10 | 30 | 68 |
| simpleqa | Linear SVM | 66 | 14 | 30 | 67 |
| simpleqa | DistilBERT | 69 | 0 | 44 | 65 |
| livecodebench | Logistic Regression | 9 | 2 | 24 | 0 |
| livecodebench | Linear SVM | 9 | 2 | 20 | 1 |
| livecodebench | DistilBERT | 11 | 0 | 24 | 0 |

For SimpleQA, confusion between Easy and Hard is prominent: the primary classifiers send 65–68 Easy requests to Hard and 66–69 Hard requests to Easy. Logistic regression and SVM each recover only 5/66 Medium labels; DistilBERT recovers none. These errors show weak separation of the selected success patterns rather than merely an inappropriate accuracy threshold.

Coding errors are predominantly Medium/Hard requests assigned Easy. DistilBERT sends all 24 Medium and all 11 Hard resolved requests to Easy. Logistic regression sends 24 Medium and nine Hard to Easy; its other two Hard predictions are Medium. SVM sends 20 Medium and nine Hard to Easy; its other two Hard predictions are also Medium. A tier underestimate does not necessarily identify the realized cheapest-bill error, and an overestimate need not guarantee success because model outcomes are nonmonotonic.

## 5. Routing performance

Routing uses all complete test requests, including unresolved ones. Savings (%) = 100 × (1 − total router cost / Always Strong cost). Correctness loss (pp) = Always Strong correct-answer percentage minus router correct-answer percentage. Negative loss denotes an improvement. Costs exclude any hypothetical monetary predictor charge.

### simpleqa: 655 test requests

| Strategy | Total LLM cost (USD) | Correct answers (%) | Savings vs Strong (%) | Correctness loss vs Strong (pp) |
| --- | --- | --- | --- | --- |
| always_small | 0.12127084 | 26.26 | 98.53 | 21.37 |
| always_medium | 0.89128640 | 27.63 | 89.23 | 20.00 |
| always_strong | 8.27521125 | 47.63 | 0.00 | -0.00 |
| random | 3.15880647 | 32.98 | 61.83 | 14.66 |
| Majority | 0.12127084 | 26.26 | 98.53 | 21.37 |
| oracle | 1.55829074 | 55.88 | 81.17 | -8.24 |
| Length-only | 0.96282488 | 28.85 | 88.36 | 18.78 |
| Logistic Regression | 4.01437539 | 35.27 | 51.49 | 12.37 |
| Linear SVM | 3.91883637 | 35.11 | 52.64 | 12.52 |
| DistilBERT | 3.47258789 | 35.27 | 58.04 | 12.37 |

### livecodebench: 160 test requests

| Strategy | Total LLM cost (USD) | Correct answers (%) | Savings vs Strong (%) | Correctness loss vs Strong (pp) |
| --- | --- | --- | --- | --- |
| always_small | 0.17706498 | 65.00 | 98.01 | 16.25 |
| always_medium | 4.58443010 | 76.88 | 48.44 | 4.37 |
| always_strong | 8.89216600 | 81.25 | 0.00 | -0.00 |
| random | 3.99687233 | 75.00 | 55.05 | 6.25 |
| Majority | 0.17706498 | 65.00 | 98.01 | 16.25 |
| oracle | 2.24499195 | 86.88 | 74.75 | -5.63 |
| Length-only | 0.24821887 | 65.00 | 97.21 | 16.25 |
| Logistic Regression | 0.27625420 | 65.00 | 96.89 | 16.25 |
| Linear SVM | 0.75193583 | 66.88 | 91.54 | 14.38 |
| DistilBERT | 0.17706498 | 65.00 | 98.01 | 16.25 |

Every learned router has lower observed correctness than Always Strong. SimpleQA learned routers lose approximately 12.37–12.52 percentage points while saving 51.49–58.04% of recorded LLM cost. Coding routers lose 14.38–16.25 points while saving 91.54–98.01%. These are cost/quality trade-offs, not demonstrated quality-preserving savings.

On coding, logistic regression and length-only routing obtain the same 65.00% correctness as Always Small but spend more; DistilBERT makes exactly the same choices as Always Small and adds predictor overhead. SVM gains only 1.875 percentage points over Always Small and spends approximately 4.25 times its recorded LLM cost. On SimpleQA, DistilBERT and logistic routing have equal observed correctness, but DistilBERT uses less LLM cost and more measured predictor time. A practical benefit therefore depends on the deployment quality-loss tolerance and actual overhead model, neither of which has been specified.

The oracle is privileged: it uses stored outcomes unavailable at deployment and chooses the actual cheapest successful selected model. For unresolved requests it pays the cheapest recorded bill and receives zero correctness. All 289 unresolved SimpleQA and 21 unresolved coding test requests have zero oracle success. The random policy is one fixed seeded realization, not an average across random routing seeds.

See [routing source with existing quality/difference/savings intervals](evidence/results/routing_results.csv), [STEP 1 verification](routing_verification.csv), and [original quality/cost figure](evidence/results/quality_vs_cost.png). No new routes or LLM calls were generated in STEP 2.

## 6. Recorded training settings, time, latency and memory

TF-IDF uses word unigrams/bigrams, sublinear TF and at most 40,000 features. LogisticRegression uses max_iter=2000; LinearSVC uses max_iter=5000. C candidates {.1,1,10} were selected on validation Macro F1, without validation refitting. Majority and four log-count length features provide the two simple references.

| Dataset | Method | Selected C | Best neural epoch | Neural max length |
| --- | --- | --- | --- | --- |
| simpleqa | Logistic Regression | 10.0 | n/a | n/a |
| simpleqa | Linear SVM | 1.0 | n/a | n/a |
| simpleqa | DistilBERT | n/a | 3 | 128 |
| livecodebench | Logistic Regression | 10.0 | n/a | n/a |
| livecodebench | Linear SVM | 10.0 | n/a | n/a |
| livecodebench | DistilBERT | n/a | 1 | 512 |

DistilBERT: pinned distilbert-base-uncased checkpoint, three classes, 3 epochs, learning rate 2e-5, AdamW with weight decay .01, linear decay/no warmup, clip norm 1, physical batch 4, accumulation 4 (effective batch 16), CUDA FP16, no saved OOM retries or gradient checkpointing. Highest validation Macro F1 wins; strict improvement means the earliest epoch wins ties. Exact source, dependencies and per-method configurations remain preserved under evidence/ and configurations/.

### simpleqa: recorded time and CPU memory

| Method | Training total (s) | Single median (ms) | Single p95 (ms) | Batch-amortized (ms/request) | Training peak process RSS (MiB) | Inference peak process RSS (MiB) | Serialized artifacts (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Majority | 0.124 | 0.094 | 0.163 | 0.018 | 173.22 | 172.97 | 0.001 |
| Length-only | 0.250 | 0.615 | 1.205 | 0.018 | 173.69 | 178.52 | 0.002 |
| Logistic Regression | 2.815 | 1.009 | 1.462 | 0.041 | 202.21 | 186.32 | 1.331 |
| Linear SVM | 0.663 | 0.949 | 1.500 | 0.034 | 186.68 | 191.76 | 1.331 |
| DistilBERT | 87.486 | 10.816 | 17.616 | 2.750 | 2036.50 | 1227.44 | 256.108 |

### livecodebench: recorded time and CPU memory

| Method | Training total (s) | Single median (ms) | Single p95 (ms) | Batch-amortized (ms/request) | Training peak process RSS (MiB) | Inference peak process RSS (MiB) | Serialized artifacts (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Majority | 0.173 | 0.275 | 0.606 | 0.171 | 188.69 | 1232.28 | 0.001 |
| Length-only | 0.650 | 0.540 | 0.841 | 0.179 | 187.74 | 1234.03 | 0.002 |
| Logistic Regression | 4.622 | 1.288 | 2.132 | 0.385 | 227.49 | 1238.20 | 2.461 |
| Linear SVM | 1.901 | 1.554 | 2.484 | 0.517 | 200.16 | 1245.18 | 2.461 |
| DistilBERT | 64.994 | 17.648 | 22.820 | 17.457 | 2116.52 | 1254.41 | 256.108 |

### Neural GPU memory

| Dataset | Training peak allocated VRAM (MiB) | Training peak reserved VRAM (MiB) | Inference peak allocated VRAM (MiB) | Inference peak reserved VRAM (MiB) |
| --- | --- | --- | --- | --- |
| simpleqa | 1349.25 | 1480.00 | 275.71 | 300.00 |
| livecodebench | 1635.79 | 1766.00 | 333.55 | 388.00 |

The original environment was Python 3.13.1, PyTorch 2.9.1+cu128 on an RTX 3050 Laptop GPU with 4 GB, rather than the originally described RTX 3060. CPU RSS includes interpreter, libraries and prior process state; it is not isolated model memory. Later coding classical inference measurements were collected after neural-library loading, so their much larger RSS values do not show that the classical models themselves need approximately 1.2 GB. GPU allocation/reservation and disk footprint are separate quantities.

Single-request latency includes feature extraction/tokenization and synchronized execution, summarized over up to the first 100 test requests. Batch-amortized latency is the median of five whole-test passes divided by test count. Classical training totals cover the small-grid fits and validation; neural totals include all epochs, validation and checkpoint writes. Downloads/imports are excluded. This is not a controlled isolated-process memory benchmark or end-to-end LLM latency evaluation. No new timing measurements or precise dollar GPU cost are asserted. Sources: [original metrics](evidence/results/classification_results.csv), [original overhead](evidence/results/predictor_overhead.csv), [neural metadata](evidence/models/), and [environment](evidence/results/environment.json).

## 7. Diagnosis: verified observations versus explanations

### 7.1 DistilBERT coding collapse

| Dataset | Method | Scope | Easy | Medium | Hard |
| --- | --- | --- | --- | --- | --- |
| livecodebench | Logistic Regression | all test requests | 157 | 3 | 0 |
| livecodebench | Logistic Regression | resolved test only | 136 | 3 | 0 |
| livecodebench | Linear SVM | all test requests | 146 | 11 | 3 |
| livecodebench | Linear SVM | resolved test only | 129 | 8 | 2 |
| livecodebench | DistilBERT | all test requests | 160 | 0 | 0 |
| livecodebench | DistilBERT | resolved test only | 139 | 0 | 0 |

Verified: the saved DistilBERT coding checkpoint predicts Easy for all 160 test requests. On the 139 resolved ones, this yields 104/139 = 74.82% classification accuracy, but zero Medium/Hard recall and Macro F1 0.2853. It routes every complete test request to Small, yielding 104/160 = 65.00% recorded answer correctness. These percentages are not interchangeable.

| Epoch | Mean training loss | Validation Macro F1 | Epoch duration (s) |
| --- | --- | --- | --- |
| 1 | 0.802854 | 0.296588 | 21.547 |
| 2 | 0.729896 | 0.296588 | 21.427 |
| 3 | 0.693230 | 0.296588 | 21.715 |

Verified: training loss falls, so the logs do not support a claim that no learning occurred. Validation Macro F1 stays at 0.296588, equal to the saved majority baseline, and epoch 1 is retained under the tie rule. Scalar equality does not prove every validation prediction was Easy at every epoch: validation prediction vectors, classwise losses, logits, gradients and learning curves beyond these fields were not saved. No OOM or failed epoch is recorded; GPU memory was within available capacity. Hardware failure is therefore not supported as an explanation.

Possible explanations, not causal findings: the unweighted loss and limited minority data favor Easy; the short sequence representation drops information; the generic English encoder may capture programming specifications poorly; one short fine-tuning run may not establish a good boundary. Their separate effects cannot be identified from this single run. Do not attribute collapse solely to imbalance, truncation, domain mismatch or the learning rate without a controlled comparison.

### 7.2 Class imbalance across all classifiers

| Dataset | Partition | Resolved N | Easy (%) | Medium (%) | Hard (%) |
| --- | --- | --- | --- | --- | --- |
| simpleqa | train | 1710 | 42.87 | 18.83 | 38.30 |
| simpleqa | validation | 368 | 41.58 | 19.84 | 38.59 |
| simpleqa | test | 366 | 46.99 | 18.03 | 34.97 |
| livecodebench | train | 674 | 73.15 | 16.47 | 10.39 |
| livecodebench | validation | 141 | 80.14 | 13.48 | 6.38 |
| livecodebench | test | 139 | 74.82 | 17.27 | 7.91 |

Verified: coding training labels are 493 Easy, 111 Medium and 70 Hard; validation has only nine Hard requests and test has eleven. All three primary classifiers have zero Hard coding recall. Logistic regression and DistilBERT have zero Medium coding recall; SVM recovers only three. SimpleQA is less Easy-dominated, but Medium is the smallest training class (322/1,710), and it also has the lowest recall. The saved source uses no class weighting/resampling in the primary classifiers.

Interpretation: all methods face imbalance and display weak minority discrimination, consistent with an imbalance effect. A causal effect on each classifier has not been measured. SimpleQA's Easy and Hard classes are both substantial, yet they are frequently confused; imbalance alone cannot explain all failures.

### 7.3 Coding truncation

| Partition | Requests | Median tokens | p95 tokens | Above 128 (%) | Above 256 (%) | Above 512 (%) |
| --- | --- | --- | --- | --- | --- | --- |
| all | 1055 | 413.0 | 817.5 | 99.53 | 85.88 | 31.37 |
| train | 737 | 410.0 | 818.2 | 99.46 | 85.48 | 29.99 |
| validation | 158 | 416.5 | 828.1 | 99.37 | 86.08 | 35.44 |
| test | 160 | 418.0 | 779.4 | 100.00 | 87.50 | 33.75 |

Verified: coding selected max_length=512; 31.37% of the whole corpus and 33.75% of the full test subset exceed that length. The training truncation rate is 29.99%. At 128 and 256, whole-corpus rates would have been 99.53% and 85.88%; those are measured length comparisons, not trained-model comparisons. The original rule chose the shortest limit preserving at least 95% of training requests, capped at 512; no candidate met that coding coverage target, so the cap applied. SimpleQA has no truncation at 128 in its saved length table (maximum 96 tokens).

Possible consequence: prefix-only truncation can discard later constraints, examples or starter code, so coding DistilBERT and full-input TF-IDF do not use equivalent information. No saved prediction-versus-truncation cross-tab or truncation ablation establishes how much of the error is caused by this. The length summary includes unresolved questions; do not assume 33.75% is specifically the resolved-only test rate. Coding classical models also miss Hard without this neural limit, so truncation cannot explain their failures.

### 7.4 Why Macro F1 is approximately 0.29–0.35

A three-class classifier predicting only Easy has F1_Easy = 2p/(1+p), where p is Easy prevalence, and zero F1 for the other classes. Its Macro F1 is therefore 2p/[3(1+p)], not necessarily 1/3. With p=104/139, that gives the observed coding majority/DistilBERT 0.285322. This is an exact consequence of the saved counts, not evidence of useful three-way discrimination.

SVM coding class F1 values are approximately 0.8584, 0.1875 and 0.0000; their average is 0.3486. SimpleQA logistic class F1 values are approximately 0.5110, 0.1087 and 0.3551, averaging 0.3249. The score range is thus explained arithmetically by reasonable Easy F1 combined with weak or absent minority-class F1. The deeper reasons those boundaries are weak remain hypotheses: sparse topic/length cues may not predict factual knowledge or algorithmic success reliably; labels reflect noisy one-response outcomes of specific models; neural inputs may lose information; and the training sample is limited. The artifacts do not establish an irreducible ceiling near 0.35.

### 7.5 Limits on what this diagnosis proves

Observed Macro F1 gains do not alone demonstrate a useful router. All primary routers lose quality relative to Always Strong, and no acceptable quality-loss budget is specified. One training seed, scarce Hard examples, noisy benchmark scores, excluded unresolved training requests and repeated inspection of the same test split constrain conclusions. Existing saved mistakes and test metrics may guide hypotheses, but may not be used to repeatedly select future hyperparameters. Future validation-only experiments need an eventual independent confirmatory evaluation.

## 8. Label interpretation and thesis alignment

### Fixed-tier success versus lowest realized cost

| Dataset | Nonmonotonic successes | Any realized bill-order reversal | Resolved fixed-tier label not actual cheapest success | Disagreements / all requests (%) | Disagreements / resolved (%) |
| --- | --- | --- | --- | --- | --- |
| simpleqa | 605 | 76 | 3 | 0.07 | 0.12 |
| livecodebench | 59 | 384 | 51 | 4.83 | 5.35 |

The 3 SimpleQA disagreements are all in training. The 51 coding disagreements comprise 30 training, 11 validation and 10 test requests. These are not label-assignment implementation errors under the baseline rule. Fixed tier order is defined globally, whereas recorded bills depend on request-specific token usage and collection/provider pricing. A nominally higher tier can therefore deliver a successful answer with a lower realized bill. A cost-order reversal matters for this comparison only if a cheaper actual alternative also succeeds; this is why the broader 76/384 reversals exceed the narrower 3/51 target disagreements.

One deterministic illustrative record per dataset (first disagreement by question hash; not a representative sample):

| Dataset | Question SHA256 | Partition | Success [S,M,H] | Actual bills [S,M,H] USD | Existing fixed-tier label | Lowest-bill successful model |
| --- | --- | --- | --- | --- | --- | --- |
| simpleqa | 0b4b8512ab34d4d5488ef393b4f1afeeae3a89154d19804ade7bef7b664a0a9c | train | [0, 1, 1] | [0.00091929, 0.026524649999999997, 0.02386625] | Medium | gpt-5 |
| livecodebench | 00c06d4db2c36d289371bd9673275d5647540d298907ee4581e62f4ec442be93 | validation | [0, 1, 1] | [0.00051606, 0.061056099999999995, 0.030448] | Medium | gpt-5 |

No alternative label vector or new evaluation is created here. The table explains the existing audit discrepancy using stored outcomes and bills.

### Are fixed-tier labels appropriate for required capability?

They are defensible as a proxy for the minimum successful tier within an explicitly defined, globally ordered model pool. A stable tier target separates the capability-routing question from fluctuations in output length and billing. However, these tiers are not intrinsic parameter-size or universal ability categories: their ordering is supported only by average training performance/cost, individual successes are nonmonotonic, and one recorded failure does not prove incapability. The appropriate claim is prediction of the lowest successful selected tier in this benchmark, not guaranteed minimum universal LLM capability.

### Consistency with the supplied thesis specification

The supplied task both explicitly maps Small-success → Easy, otherwise Medium-success → Medium, otherwise Strong-success → Hard, and describes the cheapest successful model as the target. The implemented labels match that explicit tier-mapping rule. They do not exactly match a literal lowest-realized-dollar interpretation for the 3/51 questions. For the thesis title 'Prediction of LLM Capability Requirements from User Requests for Cost-Efficient Model Routing,' fixed-tier classification is coherent if the target is defined explicitly and economic performance is evaluated separately. It is only partially consistent if the proposal instead promises exact per-request minimum-dollar labels. A separate formal thesis proposal is not included in the preserved evidence, so alignment with its precise approved wording cannot be certified. That definition should be agreed before any new experiment.

### Later cost-based sensitivity analysis

Yes: a separately authorized study should compare the primary fixed-tier target with the least-realized-cost successful-model target on the same pool and question IDs, while retaining Unresolved and separating missing evaluations. Give that alternative a new label-version hash and experiment ID; never replace EXP-000 labels. It predicts a different operational target, influenced by output length and historical pricing, so its Macro F1 cannot be presented as a direct improvement on the original F1. Report label-transition counts and common downstream cost/correctness measures instead. Determine any weighting, thresholds, model choices or tie rules on training/validation only, not on the ten coding test disagreements. No such sensitivity evaluation has been executed.

## 9. Conclusions and next-step boundary

The baseline supports the technical feasibility of request-only classification and offline routing, but not a reliable quality-preserving router. The clearest failure is majority-tier collapse and zero Hard coding recall across all primary classifiers. Coding prefix truncation and the fixed-tier versus realized-cost distinction also require controlled investigation. The best first model experiment, if separately authorized after the target definition is confirmed, is a training-class-weighted LinearSVC comparison on coding with every other baseline setting fixed. It offers a cheap, interpretable test of imbalance before changing the neural model or input representation. See [STEP-2_diagnosis.md](../STEP-2_diagnosis.md).

STEP 2 ends with analysis and proposals only. No training, tuning, optimization, new inference, relabeling or split changes were performed.

## Source index

- [Preservation manifest](manifest.json) and [STEP 1 audit summary](audit_summary.json)
- [Dataset counts](dataset_counts.csv), [label checks](dataset_checks.json), [selected-pool metadata](evidence/data/processed/selected_pool.json)
- [Classification metrics](classification_audit.csv), [per-class metrics](per_class_audit.csv), [count matrices](confusion_matrices/)
- [Recorded classification intervals/timing/memory](evidence/results/classification_results.csv)
- [Routing costs, correctness and intervals](evidence/results/routing_results.csv)
- [Coding training log](evidence/results/training_log_livecodebench_distilbert.json), [length distributions](evidence/results/token_lengths_livecodebench.csv)
- [Effective configuration index](configuration_index.csv) and [configuration records](configurations/)
- [Saved test predictions](evidence/results/) and [frozen processed requests/labels/splits](evidence/data/processed/)
- [STEP 2 source/output digests](../STEP-2_provenance.json)
