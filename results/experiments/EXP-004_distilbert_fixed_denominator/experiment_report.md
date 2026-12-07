# EXP-004: Fixed-denominator weighted cross-entropy

STEP 6; 7 December 2026. One three-epoch LiveCodeBench training run, validation evaluation only.

## Hypothesis and motivation

The previous diagnosis found minority ranking information despite Easy-only argmax predictions. EXP-003 weighted mean normalized each microbatch by its sum of target weights. Exact analytical expected target coefficients for a uniformly sampled full microbatch of four were approximately 0.4781744400 Easy, 0.2927611921 Medium and 0.2290643679 Hard. The hypothesis is that a fixed example-count denominator reduces this residual majority preference and permits useful minority predictions. This is not a guarantee of improvement or a claim that the old implementation was incorrect.

## Exact mathematical modification

```text
EXP-003: L_B = sum_i w[y_i] * NLL_i / sum_i w[y_i]
EXP-004: L_B = sum_i w[y_i] * NLL_i / |B|
```

EXP-004 uses CrossEntropyLoss(weight=training_weights, reduction="none") followed by mean(). In a single-class batch, EXP-003 weights cancel; EXP-004 retains their multiplier. With uniform sampling, p_i*w_i=1/3 in expectation, although actual gradients also depend on logits, features, optimizer state and clipping. This changes the loss objective and its scale; the isolated intervention is the denominator, not simply a post-hoc decision offset.

| Class ID | Class | Training N | Float64 weight | Float32 weight used |
| --- | --- | --- | --- | --- |
| 0 | Easy | 493 | 0.4557133198106829 | 0.45571333169937134 |
| 1 | Medium | 111 | 2.024024024024024 | 2.02402400970459 |
| 2 | Hard | 70 | 3.2095238095238097 | 3.209523916244507 |

The weights are computed solely from 674 resolved training labels (493/111/70) and match EXP-003 exactly. Gradient accumulation retains loss/window_size, with the same final short window. There are 169 microbatches per epoch: 168 full batches of four plus one final batch of two. The final window contains that single partial batch and divides by one; its per-example denominator is two. Mathematical tests cover all three single-class cases, mixed classes, a two-example batch, gradients, accumulation equivalence and unchanged weight order.

## Unchanged conditions and initialization

| Condition | Setting |
| --- | --- |
| initial_model | {"model": "distilbert/distilbert-base-uncased", "revision": "12040accade4e8a0f71eabdb258fecc2e7e948be", "source": "https://huggingface.co/api/models/distilbert/distilbert-base-uncased"} |
| initialization_policy | "fresh original pinned pretrained DistilBERT, not EXP-003 fine-tuned weights" |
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

This run starts afresh from the original pinned pretrained model, not the fine-tuned EXP-003 checkpoint. Training order, random seed, prefix-only preprocessing, label IDs, group/split identifiers and all optimizer/scheduler settings are preserved. Epoch validation and selection use the original 141 resolved requests (113 Easy,19 Medium,9 Hard); final routing uses the same 158 validation requests including 17 unresolved. No test request is transformed, predicted, scored or routed. The combined JSON is read only for filtering/provenance. Complete before-training configuration, dependency versions, source hashes and before/after artifact hashes accompany this report.

## Training history and unchanged checkpoint selection

| epoch | mean_train_loss | validation_accuracy | validation_macro_precision | validation_macro_recall | validation_macro_f1 | validation_weighted_f1 | validation_balanced_accuracy | selected_as_new_best | epoch_seconds | gpu_peak_allocated_mib_cumulative | gpu_peak_reserved_mib_cumulative | medium_precision | medium_recall | hard_precision | hard_recall | probability_diagnostics | validation_prediction_counts |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.1058600447939697 | 0.7659574468085106 | 0.30723905723905726 | 0.3526712553261226 | 0.32819349962207106 | 0.7071066724562165 | 0.3526712553261226 | True | 20.837868100000378 | 1632.607421875 | 1766.0 | 0.0 | 0.0 | 0.1111111111111111 | 0.1111111111111111 | {'method': 'EXP-004_epoch_1', 'resolved_n': 141, 'mean_p_Easy': 0.3558133439906718, 'mean_p_Medium': 0.3159271401405516, 'mean_p_Hard': 0.32825951586877655, 'OVR_AUC_Easy': 0.707016434892541, 'OVR_AUC_Medium': 0.5483175150992234, 'OVR_AUC_Hard': 0.8543771043771043, 'mean_Easy_minus_Medium_logit': 0.11860278948599882, 'mean_Easy_minus_Hard_logit': 0.08085782360037828, 'min_Easy_minus_Medium_logit': 0.031197233125567436, 'min_Easy_minus_Hard_logit': -0.059577133506536484, 'NLL': 1.0493811461177844} | {'Easy': 132, 'Medium': 0, 'Hard': 9} |
| 2 | 1.073220023918434 | 0.7092198581560284 | 0.4525852585258526 | 0.47991167693077336 | 0.45939280778715813 | 0.7315287052958931 | 0.47991167693077336 | True | 20.051873800000067 | 1635.794921875 | 1766.0 | 0.26666666666666666 | 0.42105263157894735 | 0.2 | 0.2222222222222222 | {'method': 'EXP-004_epoch_2', 'resolved_n': 141, 'mean_p_Easy': 0.37200629614282277, 'mean_p_Medium': 0.33943247928205283, 'mean_p_Hard': 0.2885612245751244, 'OVR_AUC_Easy': 0.7123893805309733, 'OVR_AUC_Medium': 0.5957722174288179, 'OVR_AUC_Hard': 0.8181818181818181, 'mean_Easy_minus_Medium_logit': 0.08902821387540993, 'mean_Easy_minus_Hard_logit': 0.25611845411670703, 'min_Easy_minus_Medium_logit': -0.1867000013589859, 'min_Easy_minus_Hard_logit': -0.30070820450782776, 'NLL': 1.0017446667868908} | {'Easy': 101, 'Medium': 30, 'Hard': 10} |
| 3 | 1.0241387253682288 | 0.7092198581560284 | 0.4548459925818416 | 0.47511601028135725 | 0.43072407045009786 | 0.7241218026120387 | 0.47511601028135725 | False | 19.97458109999934 | 1635.794921875 | 1766.0 | 0.3333333333333333 | 0.15789473684210525 | 0.15384615384615385 | 0.4444444444444444 | {'method': 'EXP-004_epoch_3', 'resolved_n': 141, 'mean_p_Easy': 0.3935744442641865, 'mean_p_Medium': 0.31945072546441544, 'mean_p_Hard': 0.2869748302713981, 'OVR_AUC_Easy': 0.7079646017699115, 'OVR_AUC_Medium': 0.6082830025884383, 'OVR_AUC_Hard': 0.8013468013468014, 'mean_Easy_minus_Medium_logit': 0.20240823661657512, 'mean_Easy_minus_Hard_logit': 0.32693593857928793, 'min_Easy_minus_Medium_logit': -0.1923043131828308, 'min_Easy_minus_Hard_logit': -0.6429579555988312, 'NLL': 0.9576112272680609} | {'Easy': 106, 'Medium': 9, 'Hard': 26} |

Selected epoch 2, validation Macro F1 0.45939280778715813. Selection remains strictly greater Macro F1, with the earliest epoch retained on ties. Probabilities and AUC do not affect selection. Every epoch's 141 resolved-validation logits, probabilities, labels and predictions are saved, including epochs without a new checkpoint. Training losses across different normalization objectives are not directly comparable.

![Learning curves](learning_curves.png)

## EXP-000 versus EXP-003 versus EXP-004 classification

| Metric | EXP-000 | EXP-003 | EXP-004 |
| --- | --- | --- | --- |
| Accuracy | 0.8014184397163121 | 0.8014184397163121 | 0.7092198581560284 |
| Macro Precision | 0.26713947990543735 | 0.26713947990543735 | 0.4525852585258526 |
| Macro Recall | 0.3333333333333333 | 0.3333333333333333 | 0.47991167693077336 |
| Macro F1 | 0.29658792650918636 | 0.29658792650918636 | 0.45939280778715813 |
| Weighted F1 | 0.713073099905065 | 0.713073099905065 | 0.7315287052958931 |
| Medium precision | 0.0 | 0.0 | 0.26666666666666666 |
| Medium recall | 0.0 | 0.0 | 0.42105263157894735 |
| Medium f1-score | 0.0 | 0.0 | 0.32653061224489793 |
| Hard precision | 0.0 | 0.0 | 0.2 |
| Hard recall | 0.0 | 0.0 | 0.2222222222222222 |
| Hard f1-score | 0.0 | 0.0 | 0.21052631578947367 |
| Routing correctness | 0.7151898734177216 | 0.7151898734177216 | 0.7848101265822784 |
| Total routing cost USD | 0.16432431 | 0.16432431 | 3.76868998 |

Full precision values are retained in tables and CSV/JSON. Macro metrics give equal class weight; weighted F1 uses reference support. Undefined metrics use the original zero convention. Historical comparison predictions/metrics are retrieved from sealed validation artifacts, not refitted. Previous checkpoint probability scores come from the preserved diagnostic inference; EXP-004 comparison scores use its selected epoch resolved-validation pass. Epoch padding is to a multiple of eight, while prior diagnostic inference used original final-inference dynamic padding; small floating-point differences are possible.

## Per-class metrics, distributions and confusion errors

| method | class | precision | recall | f1-score | support | predicted_count_resolved |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-000_prefix | Easy | 0.8014184397163121 | 1.0 | 0.889763779527559 | 113.0 | 141 |
| EXP-000_prefix | Medium | 0.0 | 0.0 | 0.0 | 19.0 | 0 |
| EXP-000_prefix | Hard | 0.0 | 0.0 | 0.0 | 9.0 | 0 |
| EXP-003_weighted_loss | Easy | 0.8014184397163121 | 1.0 | 0.889763779527559 | 113.0 | 141 |
| EXP-003_weighted_loss | Medium | 0.0 | 0.0 | 0.0 | 19.0 | 0 |
| EXP-003_weighted_loss | Hard | 0.0 | 0.0 | 0.0 | 9.0 | 0 |
| EXP-004_fixed_denominator | Easy | 0.8910891089108911 | 0.7964601769911505 | 0.8411214953271028 | 113.0 | 101 |
| EXP-004_fixed_denominator | Medium | 0.26666666666666666 | 0.42105263157894735 | 0.32653061224489793 | 19.0 | 30 |
| EXP-004_fixed_denominator | Hard | 0.2 | 0.2222222222222222 | 0.21052631578947367 | 9.0 | 10 |

| Method | Scope | Easy | Medium | Hard |
| --- | --- | --- | --- | --- |
| EXP-000_prefix | 141 resolved | 141 | 0 | 0 |
| EXP-000_prefix | 158 complete | 158 | 0 | 0 |
| EXP-003_weighted_loss | 141 resolved | 141 | 0 | 0 |
| EXP-003_weighted_loss | 158 complete | 158 | 0 | 0 |
| EXP-004_fixed_denominator | 141 resolved | 101 | 30 | 10 |
| EXP-004_fixed_denominator | 158 complete | 108 | 34 | 16 |

Rows=true class; columns=prediction. Resolved validation only. ![Confusion matrices](confusion_validation.png)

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

### EXP-004_fixed_denominator

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 90 | 17 | 6 |
| Medium | 9 | 8 | 2 |
| Hard | 2 | 5 | 2 |

| Method | hard_to_easy | hard_to_medium | medium_to_easy | easy_to_medium | easy_to_hard | underestimation_rate | overestimation_rate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-000_prefix | 9 | 0 | 19 | 0 | 0 | 0.19858156028368795 | 0.0 |
| EXP-003_weighted_loss | 9 | 0 | 19 | 0 | 0 | 0.19858156028368795 | 0.0 |
| EXP-004_fixed_denominator | 2 | 5 | 9 | 17 | 6 | 0.11347517730496454 | 0.1773049645390071 |

Minority recall must be assessed alongside precision, false-positive higher-tier assignments and changes in Easy recall. More Medium/Hard assignments do not establish better classification or routing.

## Probability ranking and true-class-conditioned scores

| Method | mean_p_Easy | mean_p_Medium | mean_p_Hard | OVR_AUC_Easy | OVR_AUC_Medium | OVR_AUC_Hard |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-000 | 0.7693433143893613 | 0.1366353277415918 | 0.09402135786904692 | 0.6877370417193427 | 0.6307161345987919 | 0.7870370370370371 |
| EXP-003 | 0.44960790949917895 | 0.2935048600636032 | 0.2568872304372179 | 0.736725663716814 | 0.6863675582398618 | 0.8038720538720538 |
| EXP-004 | 0.37200629614282277 | 0.33943247928205283 | 0.2885612245751244 | 0.7123893805309733 | 0.5957722174288179 | 0.8181818181818181 |

| Epoch | method | resolved_n | mean_p_Easy | mean_p_Medium | mean_p_Hard | OVR_AUC_Easy | OVR_AUC_Medium | OVR_AUC_Hard | mean_Easy_minus_Medium_logit | mean_Easy_minus_Hard_logit | min_Easy_minus_Medium_logit | min_Easy_minus_Hard_logit | NLL |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | EXP-004_epoch_1 | 141 | 0.3558133439906718 | 0.3159271401405516 | 0.32825951586877655 | 0.707016434892541 | 0.5483175150992234 | 0.8543771043771043 | 0.11860278948599882 | 0.08085782360037828 | 0.031197233125567436 | -0.059577133506536484 | 1.0493811461177844 |
| 2 | EXP-004_epoch_2 | 141 | 0.37200629614282277 | 0.33943247928205283 | 0.2885612245751244 | 0.7123893805309733 | 0.5957722174288179 | 0.8181818181818181 | 0.08902821387540993 | 0.25611845411670703 | -0.1867000013589859 | -0.30070820450782776 | 1.0017446667868908 |
| 3 | EXP-004_epoch_3 | 141 | 0.3935744442641865 | 0.31945072546441544 | 0.2869748302713981 | 0.7079646017699115 | 0.6082830025884383 | 0.8013468013468014 | 0.20240823661657512 | 0.32693593857928793 | -0.1923043131828308 | -0.6429579555988312 | 0.9576112272680609 |

| method | actual_class | n | mean_p_Easy | mean_p_Medium | mean_p_Hard | std_p_Easy | std_p_Medium | std_p_Hard | mean_logit_Easy | mean_logit_Medium | mean_logit_Hard |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-004_epoch_2 | Easy | 113 | 0.3764719670975657 | 0.33844893287172917 | 0.28507910003070513 | 0.0319906051549968 | 0.016062445321082537 | 0.030804637453963342 | 0.14666156020773724 | 0.04271380636840801 | -0.13343252904663702 |
| EXP-004_epoch_2 | Medium | 19 | 0.36180132275871313 | 0.34511430643928803 | 0.29308437080199884 | 0.030315107649223946 | 0.017433386714613024 | 0.03154596588585915 | 0.1050362345321398 | 0.059961296323882904 | -0.10788080762875707 |
| EXP-004_epoch_2 | Hard | 9 | 0.3374811490775047 | 0.339786482435287 | 0.3227323684872083 | 0.017070398872666977 | 0.023936205953043847 | 0.024704400822028495 | 0.0259725127576126 | 0.03147716313186619 | -0.02032150320398311 |

![True-class-conditioned probability distributions by epoch](probability_distributions_by_epoch.png)

One-versus-rest AUC measures ranking, not argmax recovery or calibration. Mean score shifts across epochs are saved even if label metrics tie. The selected epoch table includes means and standard deviations by actual class; the distributions and raw logits show overlap. Actual minority requests receiving higher relevant scores can coexist with predominantly Easy decisions. Raw logits and Easy-minus-minority margins are saved for all epoch validation requests; selected full-158 validation scores are additionally saved for routing provenance. No offsets, thresholds or calibrators were fitted.

## Validation routing cost and quality

| method | partition | requests | resolved_n | total_cost_usd | correct_n | correct_answer_rate | average_cost_usd | cost_per_correct_usd | savings_vs_strong | quality_delta_vs_strong | correctness_loss_vs_strong_pp | under_routing_resolved | over_routing_resolved | hard_to_easy | medium_to_easy | unresolved_n | unresolved_correct | quality_ci_low | quality_ci_high | quality_delta_ci_low | quality_delta_ci_high | savings_ci_low | savings_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-000_prefix | validation | 158 | 141 | 0.16432431 | 113 | 0.7151898734177216 | 0.0010400272784810126 | 0.0014541974336283185 | 0.9770826834313486 | -0.1392405063291139 | 13.924050632911388 | 0.19858156028368795 | 0.0 | 9 | 19 | 17 | 0 | 0.6455696202531646 | 0.7848101265822784 | -0.2088607594936709 | -0.0759493670886076 | 0.9722627414966287 | 0.9809405354770132 |
| EXP-003_weighted_loss | validation | 158 | 141 | 0.16432431 | 113 | 0.7151898734177216 | 0.0010400272784810126 | 0.0014541974336283185 | 0.9770826834313486 | -0.1392405063291139 | 13.924050632911388 | 0.19858156028368795 | 0.0 | 9 | 19 | 17 | 0 | 0.6455696202531646 | 0.7848101265822784 | -0.2088607594936709 | -0.0759493670886076 | 0.9722627414966287 | 0.9809405354770132 |
| EXP-004_fixed_denominator | validation | 158 | 141 | 3.76868998 | 124 | 0.7848101265822784 | 0.0238524682278481 | 0.03039266112903226 | 0.47440362706671624 | -0.069620253164557 | 6.9620253164556996 | 0.11347517730496454 | 0.1773049645390071 | 2 | 9 | 17 | 0 | 0.7215189873417721 | 0.8481012658227848 | -0.12025316455696203 | -0.012658227848101266 | 0.34260236992399035 | 0.6300399340497604 |
| always_strong | validation | 158 | 141 | 7.170312000000001 | 135 | 0.8544303797468354 | 0.045381721518987346 | 0.05311342222222223 | 0.0 | 0.0 | 0.0 | 0.0 | 0.9361702127659575 | 0 | 0 | 17 | 0 | 0.7974683544303798 | 0.9113924050632911 | 0.0 | 0.0 | 0.0 | 0.0 |

All methods use recorded benchmark responses and bills for the same 158 questions, including 17 unresolved questions. Always Strong supplies the savings/correctness-loss reference. Hard-to-Easy and Medium-to-Easy errors concern resolved labels; routing outcomes use actual recorded model success, which need not be monotonic across tiers. No paid LLM call occurs. Classifier overhead is excluded from the LLM dollar bills. Existing-style bootstrap intervals condition on these fitted models and do not represent training-seed uncertainty.

## Computation and overhead

| method | policy | partition | requests | single_request_n | single_request_median_ms | single_request_p95_ms | batch_amortized_ms | process_peak_rss_mib | gpu_peak_allocated_mib | gpu_peak_reserved_mib | protocol |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| EXP-000_prefix | prefix | validation | 158.0 | 100.0 | 18.301550000160205 | 22.228200000063225 | 17.243760126578458 | 1141.2578125 | 356.54736328125 | 420.0 | Retrieved EXP-000 prefix timing measured during EXP-002; new validation measurement; batch4; warmup4; 5 full passes and first100 singles; tokenization, transfer and CUDA synchronization included; prediction FP32 as baseline |
| EXP-003_weighted_loss | prefix | validation | 158 | 100 | 18.225799999981973 | 20.52159499994559 | 17.217295569618635 | 1862.125 | 388.54736328125 | 452.0 | Retrieved historical EXP-003 validation measurement; new validation measurement; batch4; warmup4; 5 full passes and first100 singles; tokenization, transfer and CUDA synchronization included; prediction FP32 as baseline |
| EXP-004_fixed_denominator | prefix | validation | 158 | 100 | 19.375749999653635 | 22.86571500003447 | 17.83256835442789 | 1862.14453125 | 388.54736328125 | 452.0 | new validation measurement; batch4; warmup4; 5 full passes and first100 singles; tokenization, transfer and CUDA synchronization included; prediction FP32 as baseline |

| training_runs | epochs_completed | started_utc | ended_utc | training_seconds | best_epoch | best_validation_macro_f1 | selected_checkpoint | physical_batch_size | gradient_accumulation | effective_batch_size | fp16 | gradient_checkpointing | oom_retries | gpu_peak_allocated_mib | gpu_peak_reserved_mib | training_peak_process_rss_mib | training_rss_delta_mib | duration_caveat |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 3 | 2026-12-07T02:05:03.482322+00:00 | 2026-12-07T02:06:04.390858+00:00 | 60.90859879999971 | 2 | 0.45939280778715813 | models/epoch-02 | 4 | 4 | 16 | True | False | 0 | 1635.794921875 | 1766.0 | 1981.921875 | 1079.87890625 | Includes three epochs, validation, diagnostic metrics and checkpoint writes; excludes downloads/imports/model initialization. Added diagnostics cause some instrumentation overhead versus historical duration. |

EXP-000/EXP-003 latency and inference memory are retrieved historical measurements; EXP-004 is measured now with the same FP32 prediction protocol, batch4, warmup4, five full validation passes and the first100 single requests. Timings include tokenization, transfer and CUDA synchronization. They are descriptive, not a controlled speed comparison across machine states. Training duration includes validation, score diagnostics and checkpoint writes. GPU peak memory is reported as allocated and reserved; epoch peaks are cumulative. Process RSS includes the runtime and libraries.

Environment: {"python": "3.13.1", "platform": "Windows-11-10.0.26300-SP0", "torch": "2.9.1+cu128", "torch_cuda_build": "12.8", "gpu": "NVIDIA GeForce RTX 3050 Laptop GPU", "gpu_memory_mib": 4095.5, "nvidia_smi": "name, driver_version, memory.total [MiB], memory.free [MiB]\nNVIDIA GeForce RTX 3050 Laptop GPU, 610.88, 4096 MiB, 3796 MiB\n", "dependencies": {"numpy": "2.5.5", "scipy": "1.18.1", "scikit-learn": "1.9.1", "torch": "2.9.1+cu128", "transformers": "5.24.0", "tokenizers": "0.23.3", "safetensors": "0.8.0"}, "cuda_determinism": "Same seed42 and deterministic algorithms warn_only; some GPU kernels may remain nondeterministic"}

Captured warnings: [{"category": "UserWarning", "message": "Memory Efficient attention defaults to a non-deterministic algorithm. To explicitly enable determinism call torch.use_deterministic_algorithms(True, warn_only=False). (Triggered internally at C:\\actions-runner\\_work\\pytorch\\pytorch\\pytorch\\aten\\src\\ATen\\native\\transformers\\cuda\\attention_backward.cu:899.)"}]

## Findings, interpretation and retention decision

EXP-004 minus direct reference EXP-003: Macro F1 +0.16280488127797177; routing correctness +6.9620253164556889 percentage points; total recorded cost $+3.60436567 (+2193.4464048563477%). Selected resolved prediction counts are {'Easy': 101, 'Medium': 30, 'Hard': 10}. These are observed validation outcomes, not test results.

Retain fixed-denominator loss as a candidate for controlled replication; this is not a final model selection.

The hypothesis concerns normalization, not guaranteed class balance in every gradient or guaranteed capability separability. Changes in probability ranking must be reported separately from changed decisions and routing. If classification improves but routing does not, the experiment does not demonstrate deployment benefit. Any extra routing cost must be assessed against actual answer-quality gain. A negative result does not invalidate the analytical denominator effect, and does not prove class imbalance, truncation or encoder choice irrelevant.

## Limitations and single next step

One seed, three epochs, only 19 Medium and 9 Hard validation examples, and repeated exploratory validation reuse limit inference. Validation also selects the checkpoint, so these are not unbiased final-generalization estimates. The original warn_only deterministic setting permits residual GPU nondeterminism. Prior score comparisons use independently collected inference passes; later-epoch prior checkpoints are unavailable. Fixed-tier labels, one observed response per selected LLM/question and unresolved deployment mismatch remain unchanged. No additional hyperparameter, threshold, learning-rate or input-policy experiment was run.

The single best next step is a separately authorized paired-seed replication of EXP-003 versus EXP-004 under the same settings, to assess whether the observed classification/routing tradeoff is reproducible.

## Preservation and audit

All EXP-000 through EXP-003 artifacts, prior diagnostics, global models/data/configurations, original source files and historical reports are protected by SHA-256. Only new EXP-004 paths receive outputs; registry and report notes receive append-only entries backed up under tracking_before/. Test Macro F1 remains blank. The runner refuses an existing experiment ID/directory and stops on failure without automatic retraining or configuration fallback. Verify with `.venv/Scripts/python.exe scripts/run_exp004.py --verify-only`. STOP after EXP-004.

