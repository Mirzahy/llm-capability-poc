# EXP-003: Class-weighted DistilBERT on LiveCodeBench

STEP 5; 7 December 2026. One three-epoch exploratory validation run. No test inference, scoring, routing, hyperparameter search, or paid LLM calls.

## Hypothesis and motivation

The thesis investigates prediction of LLM capability requirements from requests for cost-efficient routing. Original DistilBERT and the separate head-and-tail experiment predicted Easy throughout validation. Balanced cross-entropy may improve minority-class discrimination by increasing the relative penalty for Medium and Hard errors. This does not assume class imbalance is the sole cause or that classification improvements imply better routing.

## Exact modification and preserved configuration

The sole experimental change is unweighted cross-entropy to PyTorch CrossEntropyLoss with class weights computed from resolved training labels. Prefix-only truncation is restored to the original policy; head-and-tail is not used. No SVM or prior experiment is changed.

| Class ID | Class | Training count | Weight N/(3*count) | Float32 weight used |
| --- | --- | --- | --- | --- |
| 0 | Easy | 493 | 0.4557133198106829 | 0.45571333169937134 |
| 1 | Medium | 111 | 2.024024024024024 | 2.02402400970459 |
| 2 | Hard | 70 | 3.2095238095238097 | 3.209523916244507 |

N=674 and K=3. The criterion uses reduction=mean: each physical microbatch loss is the sum of weighted negative log likelihood divided by the sum of target weights in that microbatch. Original gradient-accumulation scaling, including the final short window, remains unchanged. Balanced global weights therefore do not imply exactly balanced contributions within every small microbatch. Training losses under different objectives are not directly comparable.

| Condition | Value |
| --- | --- |
| initial_model | {"model": "distilbert/distilbert-base-uncased", "revision": "12040accade4e8a0f71eabdb258fecc2e7e948be", "source": "https://huggingface.co/api/models/distilbert/distilbert-base-uncased"} |
| seed | 42 |
| epochs | 3 |
| learning_rate | 2e-05 |
| optimizer | "torch.optim.AdamW (unchanged defaults except lr=2e-5,weight_decay=.01)" |
| weight_decay | 0.01 |
| batch_size | 4 |
| gradient_accumulation | 4 |
| fp16 | true |
| max_sequence_length | 512 |
| truncation | "original prefix-only; first510 content + CLS/SEP" |
| scheduler | "LambdaLR max(0,1-step/total_updates); no warmup" |
| gradient_clip_norm | 1.0 |
| checkpoint_selection | "strictly greater resolved-validation Macro F1, earliest epoch on tie; no test usage" |
| dynamic_padding | "training/epoch-validation to multiple8; final inference dynamic batch padding as original load_predictor" |
| llm_pool | ["deepseek-v3.1-terminus", "deepseek-r1-0528", "gpt-5"] |
| label_rule | "existing first-successful fixed tier; unresolved excluded for fitting/classification, included for validation routing" |

Original training/validation IDs and labels are frozen. Fitting uses 674 resolved training requests; checkpoint selection and classification use 141 resolved validation requests (113 Easy, 19 Medium, 9 Hard). Routing uses all 158 validation requests, including 17 unresolved. The combined source JSON is read only to filter permitted rows and establish checksums; no test features or outcomes enter training, prediction, metrics, routing, or selection. Full settings and provenance were saved before training in experiment_config.json.

## Training and validation learning curves

| epoch | mean_train_loss | validation_accuracy | validation_macro_precision | validation_macro_recall | validation_macro_f1 | validation_weighted_f1 | validation_balanced_accuracy | selected_as_new_best | epoch_seconds | gpu_peak_allocated_mib_cumulative | gpu_peak_reserved_mib_cumulative | medium_precision | medium_recall | hard_precision | hard_recall | validation_prediction_counts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.0716508104956362 | 0.8014184397163121 | 0.26713947990543735 | 0.3333333333333333 | 0.29658792650918636 | 0.713073099905065 | 0.3333333333333333 | True | 20.294709499999954 | 1632.607421875 | 1766.0 | 0.0 | 0.0 | 0.0 | 0.0 | {'Easy': 141, 'Medium': 0, 'Hard': 0} |
| 2 | 1.0216681516382116 | 0.8014184397163121 | 0.26713947990543735 | 0.3333333333333333 | 0.29658792650918636 | 0.713073099905065 | 0.3333333333333333 | False | 19.45970650000072 | 1635.794921875 | 1766.0 | 0.0 | 0.0 | 0.0 | 0.0 | {'Easy': 141, 'Medium': 0, 'Hard': 0} |
| 3 | 0.9609534747501802 | 0.8014184397163121 | 0.26713947990543735 | 0.3333333333333333 | 0.29658792650918636 | 0.713073099905065 | 0.3333333333333333 | False | 19.449432500000512 | 1635.794921875 | 1766.0 | 0.0 | 0.0 | 0.0 | 0.0 | {'Easy': 141, 'Medium': 0, 'Hard': 0} |

Selected epoch 1, validation Macro F1 0.29658792650918636; strict improvement with earliest epoch on ties. Per-class epoch metrics and prediction vectors are saved under epochs/ and epoch_per_class_validation.csv. GPU epoch figures are cumulative allocator peaks, not independent per-epoch maxima.

![Training and validation learning curves](learning_curves.png)

The historical unweighted loss and weighted loss use different objectives; their plotted values do not measure an improvement in a common loss. Original epoch Macro Precision/Recall was not saved and is not fabricated.

## Original versus weighted validation classification

| Metric | EXP-000 DistilBERT | EXP-003 DistilBERT |
| --- | --- | --- |
| Accuracy | 0.8014184397163121 | 0.8014184397163121 |
| Macro Precision | 0.26713947990543735 | 0.26713947990543735 |
| Macro Recall | 0.3333333333333333 | 0.3333333333333333 |
| Macro F1 | 0.29658792650918636 | 0.29658792650918636 |
| Weighted F1 | 0.713073099905065 | 0.713073099905065 |
| Medium precision | 0.0 | 0.0 |
| Medium recall | 0.0 | 0.0 |
| Hard precision | 0.0 | 0.0 |
| Hard recall | 0.0 | 0.0 |
| Routing correctness | 0.7151898734177216 | 0.7151898734177216 |
| Total routing cost (USD) | 0.16432431 | 0.16432431 |

Values are stored as full-precision Python floats in tables, JSON, and CSV, rather than relying on rounded-only comparisons. Undefined class precision/recall uses the unchanged zero convention. Baseline predictions are retrieved from the preserved original checkpoint validation inference recorded in EXP-002, aligned by question ID, partition and label; they reproduce EXP-000 saved validation Macro F1. No baseline fit or additional baseline model inference was performed. Baseline comparison provenance records source checksums.

## Per-class precision, recall and F1

| method | class | precision | recall | f1-score | support | predicted_count_resolved |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-000_prefix | Easy | 0.8014184397163121 | 1.0 | 0.889763779527559 | 113.0 | 141 |
| EXP-000_prefix | Medium | 0.0 | 0.0 | 0.0 | 19.0 | 0 |
| EXP-000_prefix | Hard | 0.0 | 0.0 | 0.0 | 9.0 | 0 |
| EXP-003_weighted_loss | Easy | 0.8014184397163121 | 1.0 | 0.889763779527559 | 113.0 | 141 |
| EXP-003_weighted_loss | Medium | 0.0 | 0.0 | 0.0 | 19.0 | 0 |
| EXP-003_weighted_loss | Hard | 0.0 | 0.0 | 0.0 | 9.0 | 0 |

| Method | Scope | Easy | Medium | Hard |
| --- | --- | --- | --- | --- |
| EXP-000_prefix | 141 resolved | 141 | 0 | 0 |
| EXP-000_prefix | 158 complete | 158 | 0 | 0 |
| EXP-003_weighted_loss | 141 resolved | 141 | 0 | 0 |
| EXP-003_weighted_loss | 158 complete | 158 | 0 | 0 |

## Confusion matrices and under-routing

Rows are true class, columns predicted class; only resolved validation examples enter these matrices.

![Validation confusion matrices](confusion_validation.png)

### EXP-000_prefix

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 113 | 0 | 0 |
| Medium | 19 | 0 | 0 |
| Hard | 9 | 0 | 0 |

### EXP-003_weighted_loss

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 113 | 0 | 0 |
| Medium | 19 | 0 | 0 |
| Hard | 9 | 0 | 0 |

| Method | hard_to_easy | hard_to_medium | medium_to_easy | easy_to_medium | easy_to_hard | underestimation_rate | overestimation_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-000_prefix | 9 | 0 | 19 | 0 | 0 | 0.19858156028368795 | 0.0 |
| EXP-003_weighted_loss | 9 | 0 | 19 | 0 | 0 | 0.19858156028368795 | 0.0 |

There are 0 changed validation predictions; validation_prediction_changes.json records IDs, reference labels and both predictions. More higher-tier predictions alone do not establish minority identification: precision and true-positive counts must also improve. Tier overestimation can increase cost, but model success and realized bills are nonmonotonic, so actual routing outcomes are measured separately.

## Routing correctness and recorded inference cost

| method | partition | requests | resolved_n | total_cost_usd | correct_n | correct_answer_rate | average_cost_usd | cost_per_correct_usd | savings_vs_strong | quality_delta_vs_strong | correctness_loss_vs_strong_pp | under_routing_resolved | over_routing_resolved | hard_to_easy | medium_to_easy | unresolved_n | unresolved_correct | quality_ci_low | quality_ci_high | quality_delta_ci_low | quality_delta_ci_high | savings_ci_low | savings_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-000_prefix | validation | 158 | 141 | 0.16432431 | 113 | 0.7151898734177216 | 0.0010400272784810126 | 0.0014541974336283185 | 0.9770826834313486 | -0.1392405063291139 | 13.924050632911388 | 0.19858156028368795 | 0.0 | 9 | 19 | 17 | 0 | 0.6455696202531646 | 0.7848101265822784 | -0.2088607594936709 | -0.0759493670886076 | 0.9722627414966287 | 0.9809405354770132 |
| EXP-003_weighted_loss | validation | 158 | 141 | 0.16432431 | 113 | 0.7151898734177216 | 0.0010400272784810126 | 0.0014541974336283185 | 0.9770826834313486 | -0.1392405063291139 | 13.924050632911388 | 0.19858156028368795 | 0.0 | 9 | 19 | 17 | 0 | 0.6455696202531646 | 0.7848101265822784 | -0.2088607594936709 | -0.0759493670886076 | 0.9722627414966287 | 0.9809405354770132 |
| always_strong | validation | 158 | 141 | 7.170312000000001 | 135 | 0.8544303797468354 | 0.045381721518987346 | 0.05311342222222223 | 0.0 | 0.0 | 0.0 | 0.0 | 0.9361702127659575 | 0 | 0 | 17 | 0 | 0.7974683544303798 | 0.9113924050632911 | 0.0 | 0.0 | 0.0 | 0.0 |

All routing methods use the same 158 validation questions and existing model-specific success/cost records. Always Strong is the comparison for savings and correctness loss. Unresolved questions are retained with their recorded failures. Classifier latency and memory are excluded from LLM bills; no monetary GPU charge is invented. Existing-style question bootstrap intervals use 1000 resamples and seed 42; they condition on these fitted models and do not account for training-seed or checkpoint-selection uncertainty.

## Computational overhead

| method | policy | partition | requests | single_request_n | single_request_median_ms | single_request_p95_ms | batch_amortized_ms | process_peak_rss_mib | gpu_peak_allocated_mib | gpu_peak_reserved_mib | protocol |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-000_prefix | prefix | validation | 158.0 | 100.0 | 18.301550000160205 | 22.228200000063225 | 17.243760126578458 | 1141.2578125 | 356.54736328125 | 420.0 | Retrieved EXP-000 prefix timing measured during EXP-002; new validation measurement; batch4; warmup4; 5 full passes and first100 singles; tokenization, transfer and CUDA synchronization included; prediction FP32 as baseline |
| EXP-003_weighted_loss | prefix | validation | 158 | 100 | 18.225799999981973 | 20.52159499994559 | 17.217295569618635 | 1862.125 | 388.54736328125 | 452.0 | new validation measurement; batch4; warmup4; 5 full passes and first100 singles; tokenization, transfer and CUDA synchronization included; prediction FP32 as baseline |

| training_runs | epochs_completed | started_utc | ended_utc | training_seconds | best_epoch | best_validation_macro_f1 | selected_checkpoint | physical_batch_size | gradient_accumulation | effective_batch_size | fp16 | gradient_checkpointing | oom_retries | gpu_peak_allocated_mib | gpu_peak_reserved_mib | training_peak_process_rss_mib | training_rss_delta_mib | duration_caveat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 3 | 2026-12-07T01:46:45.111805+00:00 | 2026-12-07T01:47:44.339012+00:00 | 59.227224999999635 | 1 | 0.29658792650918636 | models/epoch-01 | 4 | 4 | 16 | True | False | 0 | 1635.794921875 | 1766.0 | 1977.71484375 | 1075.2578125 | Includes three epochs, validation, diagnostic metrics and checkpoint writes; excludes downloads/imports/model initialization. Added diagnostics cause some instrumentation overhead versus historical duration. |

The original prefix latency/memory row was retrieved from measurements performed during EXP-002; the weighted row was measured now. Both use FP32 prediction, batch 4, four warmup requests, five full validation passes and the first 100 single requests, including tokenization/transfers and CUDA synchronization. These are descriptive timings collected at different times, not a controlled speed comparison. The historical original training took 64.99392660000012 seconds, with 1635.7919921875 MiB allocated GPU peak and 1766 MiB reserved. Current training duration includes epoch validation, diagnostics and checkpoint writes; process RSS includes libraries and runtime state. Allocated and reserved VRAM are different measures.

## Findings, interpretation and retention decision

Weighted minus original validation Macro F1 is +0; routing correctness changes by +0 percentage points, and recorded LLM cost changes by $+0 (+0%). The selected weighted model assigns resolved requests as {'Easy': 141, 'Medium': 0, 'Hard': 0}. Medium recall is 0.0 and Hard recall is 0.0, versus zero for both in EXP-000. Overestimation is 0.0, compared with 0.0; the confusion matrices and per-class precision quantify how many higher-tier assignments are false positives. Minority recall, overall classification, and recorded routing quality are separate outcomes.

Do not adopt weighted loss as a demonstrated improvement over the original reference. Preserve this run as evidence; no setting was adjusted in response to the outcome.

Verified findings are the observed predictions, metrics, costs, epoch history and resource measurements above. Possible explanations include small-sample optimization, weak request-only difficulty signal, generic-encoder suitability, prefix information loss, and stochastic or weakly predictable fixed-tier labels. This run cannot identify these as causes, nor show that class imbalance is harmless if weighting fails. Weighting changes the objective; it does not add information to the prompt representation.

## Limitations

This is one seed with three epochs and validation-based checkpoint selection. Only 19 Medium and 9 Hard validation examples make minority metrics unstable. Repeated exploratory use of validation limits confirmatory claims. Baseline test outcomes motivated earlier diagnoses, but the final test set was not evaluated here. Fixed-tier labels, the unchanged selected LLM pool and unresolved-label mismatch constrain generalization. Deterministic algorithms remain warn_only, allowing residual GPU nondeterminism. No alternative losses, sampling, thresholds, truncation policies or hyperparameters were tested.

Environment: {"python": "3.13.1", "platform": "Windows-11-10.0.26300-SP0", "torch": "2.9.1+cu128", "torch_cuda_build": "12.8", "gpu": "NVIDIA GeForce RTX 3050 Laptop GPU", "gpu_memory_mib": 4095.5, "nvidia_smi": "name, driver_version, memory.total [MiB], memory.free [MiB]\nNVIDIA GeForce RTX 3050 Laptop GPU, 610.88, 4096 MiB, 3859 MiB\n", "dependencies": {"numpy": "2.5.5", "scipy": "1.18.1", "scikit-learn": "1.9.1", "torch": "2.9.1+cu128", "transformers": "5.24.0", "tokenizers": "0.23.3", "safetensors": "0.8.0"}, "cuda_determinism": "Same seed42 and deterministic algorithms warn_only; some GPU kernels may remain nondeterministic"}

Captured warnings: [{"category": "UserWarning", "message": "Memory Efficient attention defaults to a non-deterministic algorithm. To explicitly enable determinism call torch.use_deterministic_algorithms(True, warn_only=False). (Triggered internally at C:\\actions-runner\\_work\\pytorch\\pytorch\\pytorch\\aten\\src\\ATen\\native\\transformers\\cuda\\attention_backward.cu:899.)"}]

## Single recommended next experiment

The single best next experiment is an isolated original-prefix DistilBERT run with a predeclared smaller learning rate (for example 1e-5), restoring unweighted loss and holding all other conditions fixed, to test whether optimization dynamics contribute to collapse. This is a hypothesis for future authorization, not evidence that learning rate caused the failure.

## Preservation and reproducibility

EXP-000, EXP-001 and EXP-002, original models/data/configuration/source files and prior reports are checked by before/after SHA-256. The manifest seals this experiment. The registry and report notes are append-only, with original copies under tracking_before/. Test Macro F1 is blank. Checkpoints are written only to new epoch directories on a strict validation improvement. Synthetic loss tests verify weight ordering and PyTorch normalization; they do not train a classifier.

Read-only verification: `.venv/Scripts/python.exe scripts/run_exp003.py --verify-only`. The runner refuses an existing experiment directory/ID and stops on failure without retries or configuration changes. STOP after EXP-003.
