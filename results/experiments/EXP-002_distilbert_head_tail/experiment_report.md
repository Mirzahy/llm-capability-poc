# EXP-002 — DistilBERT head-and-tail truncation

STEP 4; 7 December 2026. One controlled LiveCodeBench experiment; validation results only.

## Research objective, motivation and thesis relationship

The thesis investigates request-only prediction of the lowest successful selected LLM tier for cost-aware routing. EXP-000 is the primary reference; its programming DistilBERT had severe minority-class failure. About30% of training requests exceed512 tokens. These facts motivate testing representation loss but do not prove it caused the original failure. EXP-001 is preserved as an independent negative SVM weighting result; its balanced SVM is not adopted or combined here.

Hypothesis: retaining both ends of long programming requests preserves some constraints, examples or starter code that prefix truncation may discard, improving precision/recall/F1 and potentially routing outcomes. This experiment changes only the token-selection policy. No loss reweighting, sampling, architecture change, tuning or final test evaluation is performed.

## Exact modification and unchanged conditions

Requests are tokenized without specials or truncation. If content length exceeds510 (512 including CLS/SEP), keep the first255 and last255 content tokens, then construct CLS/content/SEP. Shorter requests retain every content position, with no overlap or duplicated positions. Content count510 produces exactly512 total tokens unchanged. Both510-content boundary and512-content overflow are tested. Attention masks are1 for retained tokens; dynamic padding supplies0 mask and PAD IDs. Zero token-type IDs are retained where the original tokenizer emits them. The same policy is applied to actual training and validation inputs.

| Condition | Setting |
| --- | --- |
| Dataset/pool/labels | Original LiveCodeBench IDs, partitions and fixed-tier labels; Small deepseek-v3.1-terminus, Medium deepseek-r1-0528, Strong gpt-5 |
| Initial checkpoint | distilbert/distilbert-base-uncased @ 12040accade4e8a0f71eabdb258fecc2e7e948be |
| Tokenizer | Same cached pinned vocabulary/processing; exact prefix encodings match preserved tokenizer on all permitted train/validation requests; local/offline loading |
| Training rows | 674 resolved original training requests; no resampling;141 resolved validation requests for epoch selection |
| Optimization | 3 epochs; seed42; AdamW lr2e-5, weight_decay=.01; original defaults; linear decay/no warmup; gradient norm clip1 |
| Batch/loss | Physical4, accumulation4, effective16; FP16; original unweighted cross entropy; no class weights; no gradient checkpointing |
| Length/padding | Maximum512; original dynamic padding to multiple8 for training/epoch validation; batch4 inference as baseline |
| Selection | Highest validation Macro F1, strictly greater; earliest epoch on ties |
| Failure policy | Stop on OOM/failure; no automatic fallback or setting change |
| Test | Not transformed, predicted, scored, routed, or used for model selection; combined source file read only for filtering/hash provenance |

Full before-training settings, original executed metadata, source/configuration/dataset/checkpoint hashes and versions are in [experiment_config.json](experiment_config.json). Only one3-epoch model training run was executed. A checkpoint save for a new validation maximum is part of that one run, not another experiment. Seven token-policy unit tests cover short/empty, exact length, overflow, positions, specials, masks/padding and determinism, including the actual preserved tokenizer.

## Input lengths, affected requests and content coverage

| Partition | Scope | Requests | Over512 | Affected (%) | Original content tokens | Retained content (both) | Discarded content (both) | Mean request coverage (%) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | all_complete_requests | 737 | 221 | 29.99 | 327014 | 288883 | 38131 | 93.64 |
| train | resolved_actual_classifier_rows | 674 | 190 | 28.19 | 291208 | 260549 | 30659 | 94.30 |
| validation | all_complete_requests | 158 | 56 | 35.44 | 71627 | 62793 | 8834 | 92.86 |
| validation | resolved_actual_classifier_rows | 141 | 44 | 31.21 | 61223 | 54513 | 6710 | 93.88 |

Both policies retain the same number of tokens, but different original positions on affected requests. Prefix covers [0,510); head/tail covers [0,255) plus [L−255,L), discarding the middle [255,L−255), where L is original content length. Coverage fraction is min(L,510)/L, excluding specials; the table averages this fraction per request. Head/tail contributes255 tail tokens per affected request. Auditing737 complete training requests includes63 unresolved rows that are not used for model fitting. Actual fitting uses only674 resolved rows. Routing uses all158 validation requests, while classification uses141 resolved ones.

[token_selection_by_question.json](token_selection_by_question.json) saves original content lengths, retained/discarded counts and exact half-open position ranges by question. Input IDs were checked on every permitted train/validation request: all fitting requests match the original prefix sequence exactly; output sequence length never exceeds512. No token-length optimization on test data occurred.

## Training and validation learning curves

| Epoch | Mean train loss | Validation precision | Validation recall | Validation F1 | New best | Epoch seconds |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.804878 | 0.267139 | 0.333333 | 0.296588 | True | 21.329 |
| 2 | 0.732913 | 0.267139 | 0.333333 | 0.296588 | False | 19.633 |
| 3 | 0.698726 | 0.267139 | 0.333333 | 0.296588 | False | 19.716 |

Selected epoch: 1, validation Macro F1 0.2965879. The original historical baseline selected epoch1. Its historical epoch-level train loss/F1 is plotted alongside EXP-002; original epoch-level precision/recall were not saved and are not invented. EXP-002 saves overall and per-class epoch metrics and validation prediction vectors. ![Training and validation curves](learning_curves.png)

## Overall classification: precision and recall prominently reported

| Metric | Original DistilBERT | EXP-002 DistilBERT |
| --- | --- | --- |
| Accuracy (%) | 80.1418 | 80.1418 |
| Macro Precision | 0.2671 | 0.2671 |
| Macro Recall | 0.3333 | 0.3333 |
| Macro F1 | 0.2966 | 0.2966 |
| Medium Precision | 0.0000 | 0.0000 |
| Medium Recall | 0.0000 | 0.0000 |
| Hard Precision | 0.0000 | 0.0000 |
| Hard Recall | 0.0000 | 0.0000 |
| Routing correctness (%) | 71.5190 | 71.5190 |
| Total routing cost (USD) | 0.16432431 | 0.16432431 |
| Prediction latency: median single (ms) | 18.3016 | 19.0508 |

| Method | Weighted F1 | Balanced accuracy | Macro F1 95% CI |
| --- | --- | --- | --- |
| EXP-000_prefix | 0.713073 | 0.333333 | [0.281421, 0.309252] |
| EXP-002_head_tail | 0.713073 | 0.333333 | [0.281421, 0.309252] |

These are resolved-validation classification metrics, not final test metrics. Baseline validation predictions and metrics were reconstructed from the preserved unchanged best checkpoint and reproduce its saved Macro F1. The baseline was not refitted. EXP-002 is evaluated from the selected saved head/tail checkpoint, reproducing its selected epoch F1. Macro recall equals balanced accuracy here because all three reference classes are present. Existing-style percentile intervals use1000 question-bootstrap resamples seed42; they condition on one fitted pair and do not measure seed or checkpoint-selection uncertainty.

## Per-class precision, recall, F1, support and assigned predictions

| Method | Class | Precision | Recall | F1 | True support | Predicted count (resolved) |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-000_prefix | Easy | 0.801418 | 1.000000 | 0.889764 | 113 | 141 |
| EXP-000_prefix | Medium | 0.000000 | 0.000000 | 0.000000 | 19 | 0 |
| EXP-000_prefix | Hard | 0.000000 | 0.000000 | 0.000000 | 9 | 0 |
| EXP-002_head_tail | Easy | 0.801418 | 1.000000 | 0.889764 | 113 | 141 |
| EXP-002_head_tail | Medium | 0.000000 | 0.000000 | 0.000000 | 19 | 0 |
| EXP-002_head_tail | Hard | 0.000000 | 0.000000 | 0.000000 | 9 | 0 |

Precision asks what fraction of predictions assigned a tier actually belong to that tier; recall asks what fraction of true requests in a tier were recovered. Hard recall measures recovery of true Strong-required requests; Hard precision measures correctness of Strong assignments. The same distinction applies to Medium. More recall can coincide with lower precision, false-positive higher-tier requests and higher routing cost. Undefined precision/recall/F1 is recorded as0 under the unchanged baseline convention.

| Method | Scope | Easy | Medium | Hard |
| --- | --- | --- | --- | --- |
| EXP-000_prefix | 141 resolved validation | 141 | 0 | 0 |
| EXP-000_prefix | 158 complete validation | 158 | 0 | 0 |
| EXP-002_head_tail | 141 resolved validation | 141 | 0 | 0 |
| EXP-002_head_tail | 158 complete validation | 158 | 0 | 0 |

## Confusion matrices and capability errors

Rows=true class; columns=prediction; resolved validation only. ![Validation count matrices](confusion_validation.png)

### EXP-000_prefix

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 113 | 0 | 0 |
| Medium | 19 | 0 | 0 |
| Hard | 9 | 0 | 0 |

### EXP-002_head_tail

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 113 | 0 | 0 |
| Medium | 19 | 0 | 0 |
| Hard | 9 | 0 | 0 |

| Method | Hard→Easy | Hard→Medium | Medium→Easy | Easy→Hard | Easy→Medium |
| --- | --- | --- | --- | --- | --- |
| EXP-000_prefix | 9 | 0 | 19 | 0 | 0 |
| EXP-002_head_tail | 9 | 0 | 19 | 0 | 0 |

Underestimation risks choosing a tier whose recorded response fails when a higher one succeeds; overestimation may spend more on requests a lower tier could answer. These are tier-error interpretations, not guaranteed bill/success outcomes, because model success and realized costs can be nonmonotonic. The actual recorded routing evaluation is therefore essential.

## Length-stratified validation behavior

| Method | Band | Class | Band resolved N | Class support | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-000_prefix | <=512_total_tokens | Easy | 97 | 81 | 0.8351 | 1.0000 | 0.9101 |
| EXP-000_prefix | <=512_total_tokens | Medium | 97 | 12 | 0.0000 | 0.0000 | 0.0000 |
| EXP-000_prefix | <=512_total_tokens | Hard | 97 | 4 | 0.0000 | 0.0000 | 0.0000 |
| EXP-002_head_tail | <=512_total_tokens | Easy | 97 | 81 | 0.8351 | 1.0000 | 0.9101 |
| EXP-002_head_tail | <=512_total_tokens | Medium | 97 | 12 | 0.0000 | 0.0000 | 0.0000 |
| EXP-002_head_tail | <=512_total_tokens | Hard | 97 | 4 | 0.0000 | 0.0000 | 0.0000 |
| EXP-000_prefix | >512_total_tokens | Easy | 44 | 32 | 0.7273 | 1.0000 | 0.8421 |
| EXP-000_prefix | >512_total_tokens | Medium | 44 | 7 | 0.0000 | 0.0000 | 0.0000 |
| EXP-000_prefix | >512_total_tokens | Hard | 44 | 5 | 0.0000 | 0.0000 | 0.0000 |
| EXP-002_head_tail | >512_total_tokens | Easy | 44 | 32 | 0.7273 | 1.0000 | 0.8421 |
| EXP-002_head_tail | >512_total_tokens | Medium | 44 | 7 | 0.0000 | 0.0000 | 0.0000 |
| EXP-002_head_tail | >512_total_tokens | Hard | 44 | 5 | 0.0000 | 0.0000 | 0.0000 |

There are 0 changed validation predictions between the saved classifiers; see validation_prediction_changes.json for question IDs, labels and whether the original request exceeds512. Bands were specified from the512-token budget, not chosen from outcomes. Class supports are shown because minority strata can be too small for reliable comparisons. These descriptive subgroup results are not statistically established treatment effects. The input policy changes model training as well as inference, so even a short unchanged input could receive a different prediction from a differently trained model; a change on long inputs does not by itself prove missing constraints caused it.

## Validation routing correctness and cost

| Method | Total USD | Correct answers (%) | Mean USD/request | USD/correct answer | Savings vs Strong (%) | Correctness loss vs Strong (pp) | Hard→Easy | Medium→Easy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-000_prefix | 0.16432431 | 71.5190 | 0.00104003 | 0.00145420 | 97.7083 | 13.9241 | 9 | 19 |
| EXP-002_head_tail | 0.16432431 | 71.5190 | 0.00104003 | 0.00145420 | 97.7083 | 13.9241 | 9 | 19 |
| always_strong | 7.17031200 | 85.4430 | 0.04538172 | 0.05311342 | 0.0000 | 0.0000 | 0 | 0 |

All routes use the same158 complete validation requests, including17 unresolved requests. Recorded success/bills are looked up per question/model; no paid API is called. Unresolved requests receive zero success, not artificial answers. Classifier overhead is excluded from recorded LLM bills and measured separately. There is no monetary GPU charge asserted. routing_validation.csv includes existing-style bootstrap quality/difference/savings intervals; no test route or metric is produced.

## Computational overhead and warnings

| Method | Median single ms | Single p95 ms | Batch-amortized ms/request | Inference allocated VRAM MiB | Inference reserved VRAM MiB | Peak process RSS MiB |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-000_prefix | 18.3016 | 22.2282 | 17.2438 | 356.55 | 420.00 | 1141.26 |
| EXP-002_head_tail | 19.0508 | 22.6223 | 17.8858 | 388.55 | 452.00 | 1849.70 |

EXP-002 training: 60.705s; peak allocated VRAM 1635.79 MiB, reserved 1766.00 MiB, sampled process RSS 1933.95 MiB. Historical original coding training was64.994s, with1635.79 MiB allocated VRAM; timing is not a controlled old-versus-new speed comparison because new diagnostics/checkpoint writes and machine state differ. New inference timings for both saved models use batch4, five full-validation passes and first100 singles with CUDA synchronization, including tokenization. CPU RSS includes libraries and process state, not just model memory.

Environment: {"python": "3.13.1", "platform": "Windows-11-10.0.26300-SP0", "torch": "2.9.1+cu128", "torch_cuda_build": "12.8", "gpu": "NVIDIA GeForce RTX 3050 Laptop GPU", "gpu_memory_mib": 4095.5, "nvidia_smi": "name, driver_version, memory.total [MiB], memory.free [MiB]\nNVIDIA GeForce RTX 3050 Laptop GPU, 610.88, 4096 MiB, 3861 MiB\n", "dependencies": {"numpy": "2.5.5", "scipy": "1.18.1", "scikit-learn": "1.9.1", "torch": "2.9.1+cu128", "transformers": "5.24.0", "tokenizers": "0.23.3", "safetensors": "0.8.0"}, "cuda_determinism": "Same seed42 and deterministic algorithms warn_only; some GPU kernels may remain nondeterministic"}. No OOM retry or batch/accumulation change occurred. Captured Python warnings: [{"category": "UserWarning", "message": "Memory Efficient attention defaults to a non-deterministic algorithm. To explicitly enable determinism call torch.use_deterministic_algorithms(True, warn_only=False). (Triggered internally at C:\\actions-runner\\_work\\pytorch\\pytorch\\pytorch\\aten\\src\\ATen\\native\\transformers\\cuda\\attention_backward.cu:899.)"}]. Pretrained loading may report expected newly initialized classification-head parameters; the original baseline used the same masked-LM-to-classifier initialization. warn_only deterministic kernels permit residual GPU nondeterminism; exact bitwise equality across runs is not guaranteed.

## Observations, interpretation and decision

Observed head/tail minus original validation changes: Macro precision +0.000000; Macro recall +0.000000; Macro F1 +0.000000; Medium precision +0.000000; Medium recall +0.000000; Hard precision +0.000000; Hard recall +0.000000; routing correctness +0.0000 percentage points; total LLM cost $+0.00000000.

The observed validation results do not justify retaining head/tail as an improvement over the prefix reference.

Possible explanations, not demonstrated causes: the imbalance and limited training sample may dominate the input-policy effect; a generic English encoder may not capture algorithmic difficulty; both policies still discard content; tail information may not help predict the selected models' success; one noisy/stochastic response per LLM/question may give weakly predictable labels. If behavior is similar, this does not prove prefix truncation harmless or establish a universal performance ceiling. If a gain is present, one seed and validation checkpoint selection are insufficient to attribute it conclusively to retained constraints.

## Limitations and next research question

The resolved validation set has only19 Medium and9 Hard examples. Single-seed training and GPU nondeterminism remain; previous baseline test outcomes motivated this exploratory hypothesis, so it is not a pristine confirmatory study. Validation was used for checkpoint selection and cannot support an unbiased final-generalization claim. Fixed-tier versus actual-cheapest-bill labels and unresolved deployment mismatch are unchanged. Existing SimpleQA/coding original test F1 values are historical evidence, not newly evaluated metrics in this experiment.

A separately authorized class-weighted DistilBERT experiment against the original prefix baseline, keeping all other settings fixed, is the most useful next experiment to investigate neural minority collapse. This must not silently combine head/tail and weighting. EXP-001's SVM weighting result does not establish the effect of weighting a neural loss.

## Artifact history and reproduction

Original EXP-000 and EXP-001 files, global models/results, labels, splits and prior reports are protected with before/after hashes. All new artifacts are isolated here; original SVM remains the reference and the balanced SVM remains a preserved negative result. Registry EXP-002 fields explicitly refer to validation; test_macro_f1 is blank. Report notes receive an append-only factual entry. No DOCX or final selected-model claim is created yet.

Read-only verification: `.venv/Scripts/python.exe scripts/run_exp002.py --verify-only`. The runner refuses an existing experiment ID/directory and has no automatic retry. Configuration/environment/source hashes, checkpoints/tokenizer, epoch logs/predictions, full-validation predictions, per-class metrics, matrices, token-position coverage, routing choices/bills, timings, warnings and protected checksums accompany this report.

STOP after EXP-002. No hyperparameter search, class-weighted DistilBERT, new encoder, relabeling, new SVM experiment, combined modification or final test evaluation was performed.
