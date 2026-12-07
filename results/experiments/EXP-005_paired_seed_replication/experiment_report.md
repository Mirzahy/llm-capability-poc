# EXP-005: Paired-seed replication of DistilBERT

7 December 2026. Six new three-epoch fits at seeds7,21,123; original seed42 evidence reused. Validation results only.

## Hypothesis and controlled comparison

The hypothesis is that fixed-denominator weighted cross-entropy improves minority-class classification more reliably than PyTorch weighted-mean normalization, rather than the seed42 outcome reflecting one stochastic initialization/training order. A is the EXP-003 objective; B is the EXP-004 objective. Models in every pair independently start from the identical original pinned pretrained checkpoint with the paired seed, never from a fine-tuned model.

```text
A: sum_i w[y_i] * NLL_i / sum_i w[y_i]
B: sum_i w[y_i] * NLL_i / actual_microbatch_n
```

Training-only balanced weights remain N/(3*count_i) for counts493/111/70 (674 resolved training requests): Easy0.4557133198106829, Medium2.024024024024024, Hard3.2095238095238097. Fixed prefix-only truncation512, 3 epochs, AdamW lr2e-5/weight_decay.01, physicalbatch4/accumulation4, FP16, linear decay/no warmup, clip1, final short-window handling, label order and LLM pool are unchanged. Only the predeclared training seed varies across pairs; only the loss denominator varies within pairs. All defaults are inherited from the pinned dependency versions and original executed code.

| Setting | Value |
| --- | --- |
| initial_model | {"model": "distilbert/distilbert-base-uncased", "revision": "12040accade4e8a0f71eabdb258fecc2e7e948be", "source": "https://huggingface.co/api/models/distilbert/distilbert-base-uncased"} |
| epochs | 3 |
| learning_rate | 2e-05 |
| optimizer | "torch.optim.AdamW (unchanged defaults except lr=2e-5,weight_decay=.01)" |
| weight_decay | 0.01 |
| batch_size | 4 |
| gradient_accumulation | 4 |
| fp16 | true |
| max_sequence_length | 512 |
| scheduler | "LambdaLR max(0,1-step/total_updates); no warmup" |
| gradient_clip_norm | 1.0 |
| checkpoint_selection | "strictly greater resolved-validation Macro F1, earliest epoch on tie; no test usage" |
| dynamic_padding | "training/epoch-validation to multiple8; final inference dynamic batch padding as original load_predictor" |
| num_workers | 0 |
| cpu_threads | 4 |
| llm_pool | ["deepseek-v3.1-terminus", "deepseek-r1-0528", "gpt-5"] |
| label_rule | "existing first-successful fixed tier; unresolved excluded for fitting/classification, included for validation routing" |
| training_text_label_hash | "f092e2d6fd3e6a0f769f78a2ff6e517a4ff5594ef1b7dcd2712dab63766b6658" |
| validation_text_label_hash | "12ab9d5777361fed8822fe8e735e3a1f102a6aa304d78251b0acad5bc5080ac4" |
| data_sha256 | "8e697387b6360e99b5d22278a392e88f36ff375870f5e4e7a0c9d4b56b3059e3" |
| split_ids_sha256 | "3dec1322e8f74b598a0a816c903ee011ef809bc7ae0935cc59edb3d52780600a" |
| balanced_weights_float64 | [0.4557133198106829, 2.024024024024024, 3.2095238095238097] |
| balanced_weights_float32_used | [0.45571333169937134, 2.02402400970459, 3.209523916244507] |
| truncation | "original prefix-only; first510 content + CLS/SEP" |
| training_class_counts | {"Easy": 493, "Medium": 111, "Hard": 70} |
| class_weight_order | ["Easy", "Medium", "Hard"] |
| gradient_checkpointing | false |
| effective_batch_size | 16 |
| num_labels | 3 |
| weight_formula | "N/(3*count_i), resolved training labels only" |

Seeds control Python, NumPy, Torch CPU/CUDA and the independent training DataLoader generator. The initial randomly initialized classification/pre-classification head tensors are hashed before training; the paired hashes match for each new seed. The same source data order and shuffle generator seed ensure matched training permutations. GPU deterministic algorithms retain the original warn_only setting; bitwise reproducibility is not guaranteed. Runs execute A then B for each seed, so resource timing has an order/machine-state confound.

## Evaluation scope, selection and reused evidence

Classification and epoch selection use the same141 resolved validation requests (113 Easy,19 Medium,9 Hard). Routing and final predictions use all158 validation requests including17 unresolved. The original strict maximum validation Macro F1 selection rule is retained, with earliest epoch on ties. Per-epoch logits/probabilities are saved for all six new fits but never influence selection. No thresholds, hyperparameters or extra epochs were searched. No test feature transform, inference, metric or routing was performed; the mixed-partition source JSON is read only for filtering/hash provenance.

Seed42 results are retrieved from EXP-003 (A) and EXP-004 (B), with validation predictions aligned by question ID/label and reconstructed checks against saved classification/routing values. Checkpoints remain at their original protected paths; references and checksums are saved under reused_seed42/. No seed42 refit or new seed42 model inference is performed. Statistical comparisons use the same frozen data, settings and evaluation definitions; historical resource measurements differ in instrumentation/time and are descriptive, not controlled speed effects.

## Every individual classification result

| Seed | Configuration | Source | Selected epoch | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Medium recall | Hard recall | Predicted E/M/H |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | A | new | 1 | 0.8014184397163121 | 0.26713947990543735 | 0.3333333333333333 | 0.29658792650918636 | 0.713073099905065 | 0.0 | 0.0 | 141/0/0 |
| 7 | B | new | 3 | 0.5673758865248227 | 0.4178710178710179 | 0.528075350618434 | 0.4142180432382377 | 0.6218810126256138 | 0.3157894736842105 | 0.6666666666666666 | 78/30/33 |
| 21 | A | new | 1 | 0.8014184397163121 | 0.26713947990543735 | 0.3333333333333333 | 0.29658792650918636 | 0.713073099905065 | 0.0 | 0.0 | 141/0/0 |
| 21 | B | new | 2 | 0.6170212765957447 | 0.40077021822849807 | 0.39288240266349256 | 0.3786019536019536 | 0.6493303977346531 | 0.3684210526315789 | 0.1111111111111111 | 95/41/5 |
| 42 | A | historical | 1 | 0.8014184397163121 | 0.26713947990543735 | 0.3333333333333333 | 0.29658792650918636 | 0.713073099905065 | 0.0 | 0.0 | 141/0/0 |
| 42 | B | historical | 2 | 0.7092198581560284 | 0.4525852585258526 | 0.47991167693077336 | 0.45939280778715813 | 0.7315287052958931 | 0.42105263157894735 | 0.2222222222222222 | 101/30/10 |
| 123 | A | new | 3 | 0.7446808510638298 | 0.3 | 0.3438216978039987 | 0.3204100786946791 | 0.692706725223004 | 0.0 | 0.1111111111111111 | 130/1/10 |
| 123 | B | new | 2 | 0.7021276595744681 | 0.4378750614854894 | 0.4672669875278166 | 0.44681020733652316 | 0.7144100580270794 | 0.2631578947368421 | 0.3333333333333333 | 107/19/15 |

## Per-class precision, recall and F1 for every run

| seed | approach | method | class | precision | recall | f1-score | support | predicted_count_resolved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | A | EXP-003_weighted_loss | Easy | 0.8014184397163121 | 1.0 | 0.889763779527559 | 113.0 | 141 |
| 42 | A | EXP-003_weighted_loss | Medium | 0.0 | 0.0 | 0.0 | 19.0 | 0 |
| 42 | A | EXP-003_weighted_loss | Hard | 0.0 | 0.0 | 0.0 | 9.0 | 0 |
| 42 | B | EXP-004_fixed_denominator | Easy | 0.8910891089108911 | 0.7964601769911505 | 0.8411214953271028 | 113.0 | 101 |
| 42 | B | EXP-004_fixed_denominator | Medium | 0.26666666666666666 | 0.42105263157894735 | 0.32653061224489793 | 19.0 | 30 |
| 42 | B | EXP-004_fixed_denominator | Hard | 0.2 | 0.2222222222222222 | 0.21052631578947367 | 9.0 | 10 |
| 7 | A | EXP-005_seed-007_A | Easy | 0.8014184397163121 | 1.0 | 0.889763779527559 | 113.0 | 141 |
| 7 | A | EXP-005_seed-007_A | Medium | 0.0 | 0.0 | 0.0 | 19.0 | 0 |
| 7 | A | EXP-005_seed-007_A | Hard | 0.0 | 0.0 | 0.0 | 9.0 | 0 |
| 7 | B | EXP-005_seed-007_B | Easy | 0.8717948717948718 | 0.6017699115044248 | 0.7120418848167539 | 113.0 | 78 |
| 7 | B | EXP-005_seed-007_B | Medium | 0.2 | 0.3157894736842105 | 0.24489795918367346 | 19.0 | 30 |
| 7 | B | EXP-005_seed-007_B | Hard | 0.18181818181818182 | 0.6666666666666666 | 0.2857142857142857 | 9.0 | 33 |
| 21 | A | EXP-005_seed-021_A | Easy | 0.8014184397163121 | 1.0 | 0.889763779527559 | 113.0 | 141 |
| 21 | A | EXP-005_seed-021_A | Medium | 0.0 | 0.0 | 0.0 | 19.0 | 0 |
| 21 | A | EXP-005_seed-021_A | Hard | 0.0 | 0.0 | 0.0 | 9.0 | 0 |
| 21 | B | EXP-005_seed-021_B | Easy | 0.8315789473684211 | 0.6991150442477876 | 0.7596153846153846 | 113.0 | 95 |
| 21 | B | EXP-005_seed-021_B | Medium | 0.17073170731707318 | 0.3684210526315789 | 0.23333333333333334 | 19.0 | 41 |
| 21 | B | EXP-005_seed-021_B | Hard | 0.2 | 0.1111111111111111 | 0.14285714285714285 | 9.0 | 5 |
| 123 | A | EXP-005_seed-123_A | Easy | 0.8 | 0.9203539823008849 | 0.8559670781893004 | 113.0 | 130 |
| 123 | A | EXP-005_seed-123_A | Medium | 0.0 | 0.0 | 0.0 | 19.0 | 1 |
| 123 | A | EXP-005_seed-123_A | Hard | 0.1 | 0.1111111111111111 | 0.10526315789473684 | 9.0 | 10 |
| 123 | B | EXP-005_seed-123_B | Easy | 0.8504672897196262 | 0.8053097345132744 | 0.8272727272727273 | 113.0 | 107 |
| 123 | B | EXP-005_seed-123_B | Medium | 0.2631578947368421 | 0.2631578947368421 | 0.2631578947368421 | 19.0 | 19 |
| 123 | B | EXP-005_seed-123_B | Hard | 0.2 | 0.3333333333333333 | 0.25 | 9.0 | 15 |

Undefined class metrics use the original zero convention. Minority recovery can improve while accuracy falls; more minority predictions are not sufficient without considering precision and true-positive counts. The Easy class is retained in all per-class results.

## Confusion matrices and prediction distributions

Rows=true class; columns=predicted class. Counts below refer to resolved validation requests. Full158 predicted distributions and capability errors are also saved in individual_results.csv. ![All paired confusion matrices](confusion_all_seeds.png)

### Seed 7, configuration A

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 113 | 0 | 0 |
| Medium | 19 | 0 | 0 |
| Hard | 9 | 0 | 0 |

### Seed 7, configuration B

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 68 | 22 | 23 |
| Medium | 9 | 6 | 4 |
| Hard | 1 | 2 | 6 |

### Seed 21, configuration A

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 113 | 0 | 0 |
| Medium | 19 | 0 | 0 |
| Hard | 9 | 0 | 0 |

### Seed 21, configuration B

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 79 | 31 | 3 |
| Medium | 11 | 7 | 1 |
| Hard | 5 | 3 | 1 |

### Seed 42, configuration A

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 113 | 0 | 0 |
| Medium | 19 | 0 | 0 |
| Hard | 9 | 0 | 0 |

### Seed 42, configuration B

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 90 | 17 | 6 |
| Medium | 9 | 8 | 2 |
| Hard | 2 | 5 | 2 |

### Seed 123, configuration A

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 104 | 1 | 8 |
| Medium | 18 | 0 | 1 |
| Hard | 8 | 0 | 1 |

### Seed 123, configuration B

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 91 | 12 | 10 |
| Medium | 12 | 5 | 2 |
| Hard | 4 | 2 | 3 |

## Routing correctness and recorded cost for every run

| Seed | Configuration | correct_n | correct_answer_rate | total_cost_usd | average_cost_usd | cost_per_correct_usd | savings_vs_strong | correctness_loss_vs_strong_pp | hard_to_easy | medium_to_easy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | A | 113 | 0.7151898734177216 | 0.16432431 | 0.0010400272784810126 | 0.0014541974336283185 | 0.9770826834313486 | 13.924050632911388 | 9 | 19 |
| 7 | B | 127 | 0.8037974683544303 | 4.66011228 | 0.029494381518987343 | 0.03669379748031496 | 0.35008235624893325 | 5.063291139240511 | 1 | 9 |
| 21 | A | 113 | 0.7151898734177216 | 0.16432431 | 0.0010400272784810126 | 0.0014541974336283185 | 0.9770826834313486 | 13.924050632911388 | 9 | 19 |
| 21 | B | 122 | 0.7721518987341772 | 1.9219916500000003 | 0.012164504113924052 | 0.015754029918032788 | 0.7319514618052883 | 8.227848101265822 | 5 | 11 |
| 42 | A | 113 | 0.7151898734177216 | 0.16432431 | 0.0010400272784810126 | 0.0014541974336283185 | 0.9770826834313486 | 13.924050632911388 | 9 | 19 |
| 42 | B | 124 | 0.7848101265822784 | 3.76868998 | 0.0238524682278481 | 0.03039266112903226 | 0.47440362706671624 | 6.9620253164556996 | 2 | 9 |
| 123 | A | 114 | 0.7215189873417721 | 1.63929944 | 0.010375312911392405 | 0.014379819649122808 | 0.7713768326957042 | 13.291139240506332 | 8 | 18 |
| 123 | B | 122 | 0.7721518987341772 | 3.07430806 | 0.019457645949367088 | 0.025199246393442624 | 0.5712448691214553 | 8.227848101265822 | 4 | 12 |

Always Strong answers135/158 correctly (0.8544303797468354), at recorded total cost7.170312000000001 USD. All routes use existing benchmark scores/bills; no paid LLM calls occur. Cost savings is1-cost/AlwaysStrongCost and correctness loss is100*(AlwaysStrongRate-routeRate), in percentage points. Unresolved records remain failures. Classifier overhead is excluded from recorded LLM bills.

## Matched B-minus-A differences

| Seed | Macro F1 B-A | Medium recall B-A | Hard recall B-A | Correct answers B-A | Routing correctness B-A (pp) | Total USD B-A | Cost ratio B/A | Incremental USD/additional correct | Observed comparison |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | 0.11763011672905133 | 0.3157894736842105 | 0.6666666666666666 | 14 | 8.860759493670878 | 4.49578797 | 28.359238386578344 | 0.3211277121428572 | cost-quality tradeoff |
| 21 | 0.08201402709276723 | 0.3684210526315789 | 0.1111111111111111 | 9 | 5.696202531645566 | 1.7576673400000002 | 11.696331784384187 | 0.19529637111111114 | cost-quality tradeoff |
| 42 | 0.16280488127797177 | 0.42105263157894735 | 0.2222222222222222 | 11 | 6.962025316455689 | 3.60436567 | 22.934464048563477 | 0.32766960636363635 | cost-quality tradeoff |
| 123 | 0.12640012864184408 | 0.2631578947368421 | 0.2222222222222222 | 8 | 5.063291139240511 | 1.4350086199999998 | 1.8753791924677286 | 0.17937607749999998 | cost-quality tradeoff |

Cost ratios and incremental USD per additional correct answer describe observed tradeoffs; they do not establish an acceptable budget. When quality gain is nonpositive, incremental cost per additional correct answer is undefined. Improvements in classification, routing correctness and cost efficiency are distinct outcomes. No additional router/policy or randomized mixture was evaluated.

![Paired F1 and routing quality-cost outcomes](paired_outcomes.png)

## Mean, sample standard deviation and range

The following statistics retain every selected run. Sample standard deviation uses ddof=1. “all_four_seeds” contains7,21,42,123; “new_three_seeds” contains only7,21,123. The latter excludes the hypothesis-generating original pair. Minimum/maximum and numeric range are reported explicitly. Means over routing cost/correctness are per alternative trained router on the same validation set, not pooled costs of one combined deployment.

| scope | approach | metric | n | mean | sample_sd | minimum | maximum | range |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_four_seeds | A | accuracy | 4 | 0.7872340425531915 | 0.028368794326241176 | 0.7446808510638298 | 0.8014184397163121 | 0.05673758865248235 |
| all_four_seeds | A | macro_precision | 4 | 0.275354609929078 | 0.01643026004728132 | 0.26713947990543735 | 0.3 | 0.03286052009456264 |
| all_four_seeds | A | macro_recall | 4 | 0.3359554244509997 | 0.005244182235332684 | 0.3333333333333333 | 0.3438216978039987 | 0.010488364470665368 |
| all_four_seeds | A | macro_f1 | 4 | 0.3025434645555595 | 0.011911076092746359 | 0.29658792650918636 | 0.3204100786946791 | 0.023822152185492718 |
| all_four_seeds | A | weighted_f1 | 4 | 0.7079815062345497 | 0.010183187341030464 | 0.692706725223004 | 0.713073099905065 | 0.020366374682060928 |
| all_four_seeds | A | hard_to_easy | 4 | 8.75 | 0.5 | 8.0 | 9.0 | 1.0 |
| all_four_seeds | A | medium_to_easy | 4 | 18.75 | 0.5 | 18.0 | 19.0 | 1.0 |
| all_four_seeds | A | predicted_easy_resolved | 4 | 138.25 | 5.5 | 130.0 | 141.0 | 11.0 |
| all_four_seeds | A | predicted_medium_resolved | 4 | 0.25 | 0.5 | 0.0 | 1.0 | 1.0 |
| all_four_seeds | A | predicted_hard_resolved | 4 | 2.5 | 5.0 | 0.0 | 10.0 | 10.0 |
| all_four_seeds | A | easy_precision | 4 | 0.8010638297872341 | 0.0007092198581560294 | 0.8 | 0.8014184397163121 | 0.0014184397163120588 |
| all_four_seeds | A | easy_recall | 4 | 0.9800884955752213 | 0.03982300884955753 | 0.9203539823008849 | 1.0 | 0.07964601769911506 |
| all_four_seeds | A | easy_f1 | 4 | 0.8813146041929943 | 0.016898350669129314 | 0.8559670781893004 | 0.889763779527559 | 0.03379670133825863 |
| all_four_seeds | A | medium_precision | 4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| all_four_seeds | A | medium_recall | 4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| all_four_seeds | A | medium_f1 | 4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| all_four_seeds | A | hard_precision | 4 | 0.025 | 0.05 | 0.0 | 0.1 | 0.1 |
| all_four_seeds | A | hard_recall | 4 | 0.027777777777777776 | 0.05555555555555555 | 0.0 | 0.1111111111111111 | 0.1111111111111111 |
| all_four_seeds | A | hard_f1 | 4 | 0.02631578947368421 | 0.05263157894736842 | 0.0 | 0.10526315789473684 | 0.10526315789473684 |
| all_four_seeds | A | correct_answer_rate | 4 | 0.7167721518987341 | 0.003164556962025278 | 0.7151898734177216 | 0.7215189873417721 | 0.006329113924050556 |
| all_four_seeds | A | total_cost_usd | 4 | 0.5330680925 | 0.737487565 | 0.16432431 | 1.63929944 | 1.47497513 |
| all_four_seeds | A | cost_per_correct_usd | 4 | 0.004685602987501941 | 0.006462811107747245 | 0.0014541974336283185 | 0.014379819649122808 | 0.01292562221549449 |
| all_four_seeds | A | savings_vs_strong | 4 | 0.9256562207474375 | 0.1028529253678222 | 0.7713768326957042 | 0.9770826834313486 | 0.2057058507356444 |
| all_four_seeds | A | correctness_loss_vs_strong_pp | 4 | 13.765822784810124 | 0.316455696202528 | 13.291139240506332 | 13.924050632911388 | 0.632911392405056 |
| all_four_seeds | A | training_seconds | 4 | 59.73602042499965 | 0.5635885379144051 | 59.227224999999635 | 60.523397199998726 | 1.2961721999990914 |
| all_four_seeds | A | training_gpu_peak_allocated_mib | 4 | 1635.595703125 | 1.3218525288673153 | 1633.669921875 | 1636.498046875 | 2.828125 |
| all_four_seeds | A | inference_single_request_median_ms | 4 | 18.608099999823935 | 0.27541330147236687 | 18.225799999981973 | 18.845999999939522 | 0.6201999999575492 |
| all_four_seeds | A | inference_gpu_peak_allocated_mib | 4 | 388.54736328125 | 0.0 | 388.54736328125 | 388.54736328125 | 0.0 |
| all_four_seeds | B | accuracy | 4 | 0.6489361702127661 | 0.06863939073738995 | 0.5673758865248227 | 0.7092198581560284 | 0.14184397163120566 |
| all_four_seeds | B | macro_precision | 4 | 0.42727538902771445 | 0.02268559620973504 | 0.40077021822849807 | 0.4525852585258526 | 0.05181504029735451 |
| all_four_seeds | B | macro_recall | 4 | 0.46703410443512916 | 0.05594757879526155 | 0.39288240266349256 | 0.528075350618434 | 0.13519294795494147 |
| all_four_seeds | B | macro_f1 | 4 | 0.4247557529909681 | 0.036181676054363156 | 0.3786019536019536 | 0.45939280778715813 | 0.08079085418520454 |
| all_four_seeds | B | weighted_f1 | 4 | 0.6792875434208099 | 0.05213978129965539 | 0.6218810126256138 | 0.7315287052958931 | 0.1096476926702793 |
| all_four_seeds | B | hard_to_easy | 4 | 3.0 | 1.8257418583505538 | 1.0 | 5.0 | 4.0 |
| all_four_seeds | B | medium_to_easy | 4 | 10.25 | 1.5 | 9.0 | 12.0 | 3.0 |
| all_four_seeds | B | predicted_easy_resolved | 4 | 95.25 | 12.5 | 78.0 | 107.0 | 29.0 |
| all_four_seeds | B | predicted_medium_resolved | 4 | 30.0 | 8.981462390204987 | 19.0 | 41.0 | 22.0 |
| all_four_seeds | B | predicted_hard_resolved | 4 | 15.75 | 12.203141671990318 | 5.0 | 33.0 | 28.0 |
| all_four_seeds | B | easy_precision | 4 | 0.8612325544484525 | 0.025808291494747927 | 0.8315789473684211 | 0.8910891089108911 | 0.05951016154247002 |
| all_four_seeds | B | easy_recall | 4 | 0.7256637168141593 | 0.09558614599421622 | 0.6017699115044248 | 0.8053097345132744 | 0.20353982300884954 |
| all_four_seeds | B | easy_f1 | 4 | 0.785012873007992 | 0.060287838229844556 | 0.7120418848167539 | 0.8411214953271028 | 0.12907961051034889 |
| all_four_seeds | B | medium_precision | 4 | 0.22513906718014548 | 0.04747668295720355 | 0.17073170731707318 | 0.26666666666666666 | 0.09593495934959348 |
| all_four_seeds | B | medium_recall | 4 | 0.3421052631578947 | 0.06794707624925293 | 0.2631578947368421 | 0.42105263157894735 | 0.15789473684210525 |
| all_four_seeds | B | medium_f1 | 4 | 0.2669799498746867 | 0.041555579696620305 | 0.23333333333333334 | 0.32653061224489793 | 0.0931972789115646 |
| all_four_seeds | B | hard_precision | 4 | 0.19545454545454544 | 0.009090909090909094 | 0.18181818181818182 | 0.2 | 0.018181818181818188 |
| all_four_seeds | B | hard_recall | 4 | 0.3333333333333333 | 0.24002743327436518 | 0.1111111111111111 | 0.6666666666666666 | 0.5555555555555556 |
| all_four_seeds | B | hard_f1 | 4 | 0.22227443609022557 | 0.06120579005701104 | 0.14285714285714285 | 0.2857142857142857 | 0.14285714285714285 |
| all_four_seeds | B | correct_answer_rate | 4 | 0.7832278481012659 | 0.014955112741305697 | 0.7721518987341772 | 0.8037974683544303 | 0.03164556962025311 |
| all_four_seeds | B | total_cost_usd | 4 | 3.3562754925 | 1.1556746733381058 | 1.9219916500000003 | 4.66011228 | 2.7381206299999996 |
| all_four_seeds | B | cost_per_correct_usd | 4 | 0.027009933730205656 | 0.008854264905416203 | 0.015754029918032788 | 0.03669379748031496 | 0.020939767562282174 |
| all_four_seeds | B | savings_vs_strong | 4 | 0.5319205785605983 | 0.1611749493380631 | 0.35008235624893325 | 0.7319514618052883 | 0.381869105556355 |
| all_four_seeds | B | correctness_loss_vs_strong_pp | 4 | 7.1202531645569636 | 1.4955112741305698 | 5.063291139240511 | 8.227848101265822 | 3.164556962025311 |
| all_four_seeds | B | training_seconds | 4 | 60.0821162499999 | 0.5734533218731439 | 59.69312560000071 | 60.90859879999971 | 1.2154731999989963 |
| all_four_seeds | B | training_gpu_peak_allocated_mib | 4 | 1635.615234375 | 1.33856193240171 | 1633.669921875 | 1636.498046875 | 2.828125 |
| all_four_seeds | B | inference_single_request_median_ms | 4 | 18.975999999952364 | 0.26923463723334135 | 18.802350000441947 | 19.375749999653635 | 0.5733999992116878 |
| all_four_seeds | B | inference_gpu_peak_allocated_mib | 4 | 388.54736328125 | 0.0 | 388.54736328125 | 388.54736328125 | 0.0 |
| new_three_seeds | A | accuracy | 3 | 0.7825059101654847 | 0.03275746208168094 | 0.7446808510638298 | 0.8014184397163121 | 0.05673758865248235 |
| new_three_seeds | A | macro_precision | 3 | 0.27809298660362486 | 0.018972030122306846 | 0.26713947990543735 | 0.3 | 0.03286052009456264 |
| new_three_seeds | A | macro_recall | 3 | 0.3368294548235551 | 0.006055460050497557 | 0.3333333333333333 | 0.3438216978039987 | 0.010488364470665368 |
| new_three_seeds | A | macro_f1 | 3 | 0.3045286439043506 | 0.013753725976970452 | 0.29658792650918636 | 0.3204100786946791 | 0.023822152185492718 |
| new_three_seeds | A | weighted_f1 | 3 | 0.706284308344378 | 0.011758531905104655 | 0.692706725223004 | 0.713073099905065 | 0.020366374682060928 |
| new_three_seeds | A | hard_to_easy | 3 | 8.666666666666666 | 0.5773502691896257 | 8.0 | 9.0 | 1.0 |
| new_three_seeds | A | medium_to_easy | 3 | 18.666666666666668 | 0.5773502691896258 | 18.0 | 19.0 | 1.0 |
| new_three_seeds | A | predicted_easy_resolved | 3 | 137.33333333333334 | 6.350852961085883 | 130.0 | 141.0 | 11.0 |
| new_three_seeds | A | predicted_medium_resolved | 3 | 0.3333333333333333 | 0.5773502691896258 | 0.0 | 1.0 | 1.0 |
| new_three_seeds | A | predicted_hard_resolved | 3 | 3.3333333333333335 | 5.773502691896257 | 0.0 | 10.0 | 10.0 |
| new_three_seeds | A | easy_precision | 3 | 0.8009456264775414 | 0.0008189365520420235 | 0.8 | 0.8014184397163121 | 0.0014184397163120588 |
| new_three_seeds | A | easy_recall | 3 | 0.9734513274336284 | 0.04598364975846578 | 0.9203539823008849 | 1.0 | 0.07964601769911506 |
| new_three_seeds | A | easy_f1 | 3 | 0.8784982124148062 | 0.019512534615365004 | 0.8559670781893004 | 0.889763779527559 | 0.03379670133825863 |
| new_three_seeds | A | medium_precision | 3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| new_three_seeds | A | medium_recall | 3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| new_three_seeds | A | medium_f1 | 3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| new_three_seeds | A | hard_precision | 3 | 0.03333333333333333 | 0.05773502691896258 | 0.0 | 0.1 | 0.1 |
| new_three_seeds | A | hard_recall | 3 | 0.037037037037037035 | 0.06415002990995841 | 0.0 | 0.1111111111111111 | 0.1111111111111111 |
| new_three_seeds | A | hard_f1 | 3 | 0.03508771929824561 | 0.06077371254627639 | 0.0 | 0.10526315789473684 | 0.10526315789473684 |
| new_three_seeds | A | correct_answer_rate | 3 | 0.7172995780590717 | 0.003654115627782397 | 0.7151898734177216 | 0.7215189873417721 | 0.006329113924050556 |
| new_three_seeds | A | total_cost_usd | 3 | 0.6559826866666667 | 0.8515772883535033 | 0.16432431 | 1.63929944 | 1.47497513 |
| new_three_seeds | A | cost_per_correct_usd | 3 | 0.005762738172126482 | 0.00746261146555915 | 0.0014541974336283185 | 0.014379819649122808 | 0.01292562221549449 |
| new_three_seeds | A | savings_vs_strong | 3 | 0.9085140665194672 | 0.11876432829610527 | 0.7713768326957042 | 0.9770826834313486 | 0.2057058507356444 |
| new_three_seeds | A | correctness_loss_vs_strong_pp | 3 | 13.71308016877637 | 0.36541156277823994 | 13.291139240506332 | 13.924050632911388 | 0.632911392405056 |
| new_three_seeds | A | training_seconds | 3 | 59.90561889999966 | 0.5512406042453516 | 59.46395669999947 | 60.523397199998726 | 1.0594404999992548 |
| new_three_seeds | A | training_gpu_peak_allocated_mib | 3 | 1635.529296875 | 1.6107397126398169 | 1633.669921875 | 1636.498046875 | 2.828125 |
| new_three_seeds | A | inference_single_request_median_ms | 3 | 18.735533333104588 | 0.1278405387807558 | 18.595499999719323 | 18.845999999939522 | 0.2505000002201996 |
| new_three_seeds | A | inference_gpu_peak_allocated_mib | 3 | 388.54736328125 | 0.0 | 388.54736328125 | 388.54736328125 | 0.0 |
| new_three_seeds | B | accuracy | 3 | 0.6288416075650118 | 0.06814910309881594 | 0.5673758865248227 | 0.7021276595744681 | 0.13475177304964536 |
| new_three_seeds | B | macro_precision | 3 | 0.4188387658616684 | 0.01857134218120838 | 0.40077021822849807 | 0.4378750614854894 | 0.037104843256991316 |
| new_three_seeds | B | macro_recall | 3 | 0.4627415802699144 | 0.06770999023278827 | 0.39288240266349256 | 0.528075350618434 | 0.13519294795494147 |
| new_three_seeds | B | macro_f1 | 3 | 0.4132100680589048 | 0.034115296860081246 | 0.3786019536019536 | 0.44681020733652316 | 0.06820825373456957 |
| new_three_seeds | B | weighted_f1 | 3 | 0.661873822795782 | 0.04752272293255867 | 0.6218810126256138 | 0.7144100580270794 | 0.09252904540146556 |
| new_three_seeds | B | hard_to_easy | 3 | 3.3333333333333335 | 2.081665999466133 | 1.0 | 5.0 | 4.0 |
| new_three_seeds | B | medium_to_easy | 3 | 10.666666666666666 | 1.5275252316519468 | 9.0 | 12.0 | 3.0 |
| new_three_seeds | B | predicted_easy_resolved | 3 | 93.33333333333333 | 14.571661996262929 | 78.0 | 107.0 | 29.0 |
| new_three_seeds | B | predicted_medium_resolved | 3 | 30.0 | 11.0 | 19.0 | 41.0 | 22.0 |
| new_three_seeds | B | predicted_hard_resolved | 3 | 17.666666666666668 | 14.189197769195175 | 5.0 | 33.0 | 28.0 |
| new_three_seeds | B | easy_precision | 3 | 0.8512803696276396 | 0.02012028748728781 | 0.8315789473684211 | 0.8717948717948718 | 0.04021592442645072 |
| new_three_seeds | B | easy_recall | 3 | 0.7020648967551623 | 0.10180197006924717 | 0.6017699115044248 | 0.8053097345132744 | 0.20353982300884954 |
| new_three_seeds | B | easy_f1 | 3 | 0.7663099989016219 | 0.05790639134507916 | 0.7120418848167539 | 0.8272727272727273 | 0.11523084245597337 |
| new_three_seeds | B | medium_precision | 3 | 0.21129653401797177 | 0.047237260619694674 | 0.17073170731707318 | 0.2631578947368421 | 0.09242618741976891 |
| new_three_seeds | B | medium_recall | 3 | 0.31578947368421045 | 0.05263157894736842 | 0.2631578947368421 | 0.3684210526315789 | 0.10526315789473684 |
| new_three_seeds | B | medium_f1 | 3 | 0.2471297290846163 | 0.015037011451614374 | 0.23333333333333334 | 0.2631578947368421 | 0.029824561403508754 |
| new_three_seeds | B | hard_precision | 3 | 0.19393939393939394 | 0.010497277621629563 | 0.18181818181818182 | 0.2 | 0.018181818181818188 |
| new_three_seeds | B | hard_recall | 3 | 0.3703703703703703 | 0.27962349760262034 | 0.1111111111111111 | 0.6666666666666666 | 0.5555555555555556 |
| new_three_seeds | B | hard_f1 | 3 | 0.2261904761904762 | 0.07434521426664759 | 0.14285714285714285 | 0.2857142857142857 | 0.14285714285714285 |
| new_three_seeds | B | correct_answer_rate | 3 | 0.7827004219409283 | 0.018270578138912176 | 0.7721518987341772 | 0.8037974683544303 | 0.03164556962025311 |
| new_three_seeds | B | total_cost_usd | 3 | 3.218803996666667 | 1.3747674177448277 | 1.9219916500000003 | 4.66011228 | 2.7381206299999996 |
| new_three_seeds | B | cost_per_correct_usd | 3 | 0.02588235793059679 | 0.010486584163575194 | 0.015754029918032788 | 0.03669379748031496 | 0.020939767562282174 |
| new_three_seeds | B | savings_vs_strong | 3 | 0.5510928957252256 | 0.19173048784276436 | 0.35008235624893325 | 0.7319514618052883 | 0.381869105556355 |
| new_three_seeds | B | correctness_loss_vs_strong_pp | 3 | 7.172995780590718 | 1.8270578138912177 | 5.063291139240511 | 8.227848101265822 | 3.164556962025311 |
| new_three_seeds | B | training_seconds | 3 | 59.80662206666663 | 0.19465558879267605 | 59.69312560000071 | 60.03138729999955 | 0.3382616999988386 |
| new_three_seeds | B | training_gpu_peak_allocated_mib | 3 | 1635.5553385416667 | 1.6328187300519104 | 1633.669921875 | 1636.498046875 | 2.828125 |
| new_three_seeds | B | inference_single_request_median_ms | 3 | 18.84275000005194 | 0.04687813977192276 | 18.802350000441947 | 18.894150000051013 | 0.09179999960906571 |
| new_three_seeds | B | inference_gpu_peak_allocated_mib | 3 | 388.54736328125 | 0.0 | 388.54736328125 | 388.54736328125 | 0.0 |

## Aggregate paired differences

| scope | metric | n | mean | sample_sd | minimum | maximum | range | positive_B_minus_A | zero_B_minus_A | negative_B_minus_A |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all_four_seeds | accuracy | 4 | -0.13829787234042554 | 0.08676477212057955 | -0.23404255319148937 | -0.04255319148936165 | 0.19148936170212771 | 0 | 0 | 4 |
| all_four_seeds | macro_precision | 4 | 0.15192077909863647 | 0.023502820130417768 | 0.13363073832306072 | 0.18544577862041522 | 0.05181504029735451 | 4 | 0 | 0 |
| all_four_seeds | macro_recall | 4 | 0.13107867998412948 | 0.056178328964105635 | 0.05954906933015924 | 0.1947420172851007 | 0.13519294795494147 | 4 | 0 | 0 |
| all_four_seeds | macro_f1 | 4 | 0.1222122884354086 | 0.03317726687454622 | 0.08201402709276723 | 0.16280488127797177 | 0.08079085418520454 | 4 | 0 | 0 |
| all_four_seeds | weighted_f1 | 4 | -0.0286939628137399 | 0.0574380793541768 | -0.09119208727945116 | 0.021703332804075326 | 0.11289542008352649 | 2 | 0 | 2 |
| all_four_seeds | hard_to_easy | 4 | -5.75 | 2.0615528128088303 | -8.0 | -4.0 | 4.0 | 0 | 0 | 4 |
| all_four_seeds | medium_to_easy | 4 | -8.5 | 1.9148542155126762 | -10.0 | -6.0 | 4.0 | 0 | 0 | 4 |
| all_four_seeds | predicted_easy_resolved | 4 | -43.0 | 16.51262143533445 | -63.0 | -23.0 | 40.0 | 0 | 0 | 4 |
| all_four_seeds | predicted_medium_resolved | 4 | 29.75 | 9.394147114027968 | 18.0 | 41.0 | 23.0 | 4 | 0 | 0 |
| all_four_seeds | predicted_hard_resolved | 4 | 13.25 | 13.375973484822204 | 5.0 | 33.0 | 28.0 | 4 | 0 | 0 |
| all_four_seeds | easy_precision | 4 | 0.06016872466121845 | 0.025620128479766854 | 0.03016050765210898 | 0.089670669194579 | 0.05951016154247002 | 4 | 0 | 0 |
| all_four_seeds | easy_recall | 4 | -0.25442477876106195 | 0.12227663484933685 | -0.3982300884955752 | -0.11504424778761058 | 0.2831858407079646 | 0 | 0 | 4 |
| all_four_seeds | easy_f1 | 4 | -0.09630173118500224 | 0.0698021499851819 | -0.17772189471080513 | -0.02869435091657313 | 0.149027543794232 | 0 | 0 | 4 |
| all_four_seeds | medium_precision | 4 | 0.22513906718014548 | 0.04747668295720355 | 0.17073170731707318 | 0.26666666666666666 | 0.09593495934959348 | 4 | 0 | 0 |
| all_four_seeds | medium_recall | 4 | 0.3421052631578947 | 0.06794707624925293 | 0.2631578947368421 | 0.42105263157894735 | 0.15789473684210525 | 4 | 0 | 0 |
| all_four_seeds | medium_f1 | 4 | 0.2669799498746867 | 0.041555579696620305 | 0.23333333333333334 | 0.32653061224489793 | 0.0931972789115646 | 4 | 0 | 0 |
| all_four_seeds | hard_precision | 4 | 0.17045454545454544 | 0.047745306838147664 | 0.1 | 0.2 | 0.1 | 4 | 0 | 0 |
| all_four_seeds | hard_recall | 4 | 0.3055555555555555 | 0.24637286473426057 | 0.1111111111111111 | 0.6666666666666666 | 0.5555555555555556 | 4 | 0 | 0 |
| all_four_seeds | hard_f1 | 4 | 0.19595864661654136 | 0.06760605173571753 | 0.14285714285714285 | 0.2857142857142857 | 0.14285714285714285 | 4 | 0 | 0 |
| all_four_seeds | correct_answer_rate | 4 | 0.06645569620253161 | 0.016745261462434068 | 0.05063291139240511 | 0.08860759493670878 | 0.03797468354430367 | 4 | 0 | 0 |
| all_four_seeds | total_cost_usd | 4 | 2.8232074 | 1.4685827043092954 | 1.4350086199999998 | 4.49578797 | 3.0607793500000007 | 4 | 0 | 0 |
| all_four_seeds | cost_per_correct_usd | 4 | 0.022324330742703718 | 0.011651985871084753 | 0.010819426744319816 | 0.035239600046686644 | 0.02442017330236683 | 4 | 0 | 0 |
| all_four_seeds | savings_vs_strong | 4 | -0.39373564218683926 | 0.2048143378292737 | -0.6270003271824154 | -0.2001319635742489 | 0.4268683636081665 | 0 | 0 | 4 |
| all_four_seeds | correctness_loss_vs_strong_pp | 4 | -6.645569620253161 | 1.6745261462434065 | -8.860759493670876 | -5.06329113924051 | 3.7974683544303662 | 0 | 0 | 4 |
| all_four_seeds | training_seconds | 4 | 0.3460958250002477 | 0.9389408933944234 | -0.4920098999991751 | 1.681373800000074 | 2.173383699999249 | 2 | 0 | 2 |
| all_four_seeds | training_gpu_peak_allocated_mib | 4 | 0.01953125 | 0.0390625 | 0.0 | 0.078125 | 0.078125 | 1 | 3 | 0 |
| all_four_seeds | inference_single_request_median_ms | 4 | 0.3679000001284294 | 0.5293477902966783 | -0.014250000276661012 | 1.1499499996716622 | 1.1641999999483232 | 3 | 0 | 1 |
| all_four_seeds | inference_gpu_peak_allocated_mib | 4 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 4 | 0 |
| new_three_seeds | accuracy | 3 | -0.1536643026004728 | 0.09937517521032488 | -0.23404255319148937 | -0.04255319148936165 | 0.19148936170212771 | 0 | 0 | 3 |
| new_three_seeds | macro_precision | 3 | 0.14074577925804355 | 0.008904499003349102 | 0.13363073832306072 | 0.15073153796558053 | 0.017100799642519815 | 3 | 0 | 0 |
| new_three_seeds | macro_recall | 3 | 0.1259121254463593 | 0.06763022440483532 | 0.05954906933015924 | 0.1947420172851007 | 0.13519294795494147 | 3 | 0 | 0 |
| new_three_seeds | macro_f1 | 3 | 0.10868142415455422 | 0.02350725051501952 | 0.08201402709276723 | 0.12640012864184408 | 0.04438610154907685 | 3 | 0 | 0 |
| new_three_seeds | weighted_f1 | 3 | -0.04441048554859591 | 0.058878221088901735 | -0.09119208727945116 | 0.021703332804075326 | 0.11289542008352649 | 1 | 0 | 2 |
| new_three_seeds | hard_to_easy | 3 | -5.333333333333333 | 2.309401076758503 | -8.0 | -4.0 | 4.0 | 0 | 0 | 3 |
| new_three_seeds | medium_to_easy | 3 | -8.0 | 2.0 | -10.0 | -6.0 | 4.0 | 0 | 0 | 3 |
| new_three_seeds | predicted_easy_resolved | 3 | -44.0 | 20.074859899884732 | -63.0 | -23.0 | 40.0 | 0 | 0 | 3 |
| new_three_seeds | predicted_medium_resolved | 3 | 29.666666666666668 | 11.503622617824933 | 18.0 | 41.0 | 23.0 | 3 | 0 | 0 |
| new_three_seeds | predicted_hard_resolved | 3 | 14.333333333333334 | 16.165807537309522 | 5.0 | 33.0 | 28.0 | 3 | 0 | 0 |
| new_three_seeds | easy_precision | 3 | 0.05033474315009826 | 0.02010828985302627 | 0.03016050765210898 | 0.0703764320785597 | 0.04021592442645072 | 3 | 0 | 0 |
| new_three_seeds | easy_recall | 3 | -0.2713864306784661 | 0.14387903714757758 | -0.3982300884955752 | -0.11504424778761058 | 0.2831858407079646 | 0 | 0 | 3 |
| new_three_seeds | easy_f1 | 3 | -0.11218821351318424 | 0.07611982848935558 | -0.17772189471080513 | -0.02869435091657313 | 0.149027543794232 | 0 | 0 | 3 |
| new_three_seeds | medium_precision | 3 | 0.21129653401797177 | 0.047237260619694674 | 0.17073170731707318 | 0.2631578947368421 | 0.09242618741976891 | 3 | 0 | 0 |
| new_three_seeds | medium_recall | 3 | 0.31578947368421045 | 0.05263157894736842 | 0.2631578947368421 | 0.3684210526315789 | 0.10526315789473684 | 3 | 0 | 0 |
| new_three_seeds | medium_f1 | 3 | 0.2471297290846163 | 0.015037011451614374 | 0.23333333333333334 | 0.2631578947368421 | 0.029824561403508754 | 3 | 0 | 0 |
| new_three_seeds | hard_precision | 3 | 0.1606060606060606 | 0.05326786615529378 | 0.1 | 0.2 | 0.1 | 3 | 0 | 0 |
| new_three_seeds | hard_recall | 3 | 0.3333333333333333 | 0.2939723678960656 | 0.1111111111111111 | 0.6666666666666666 | 0.5555555555555556 | 3 | 0 | 0 |
| new_three_seeds | hard_f1 | 3 | 0.19110275689223055 | 0.08194137756256464 | 0.14285714285714285 | 0.2857142857142857 | 0.14285714285714285 | 3 | 0 | 0 |
| new_three_seeds | correct_answer_rate | 3 | 0.06540084388185652 | 0.020345254770027275 | 0.05063291139240511 | 0.08860759493670878 | 0.03797468354430367 | 3 | 0 | 0 |
| new_three_seeds | total_cost_usd | 3 | 2.56282131 | 1.6817542162580348 | 1.4350086199999998 | 4.49578797 | 3.0607793500000007 | 3 | 0 | 0 |
| new_three_seeds | cost_per_correct_usd | 3 | 0.02011961975847031 | 0.01320941554217829 | 0.010819426744319816 | 0.035239600046686644 | 0.02442017330236683 | 3 | 0 | 0 |
| new_three_seeds | savings_vs_strong | 3 | -0.35742117079424157 | 0.23454407789480208 | -0.6270003271824154 | -0.2001319635742489 | 0.4268683636081665 | 0 | 0 | 3 |
| new_three_seeds | correctness_loss_vs_strong_pp | 3 | -6.540084388185651 | 2.034525477002727 | -8.860759493670876 | -5.06329113924051 | 3.7974683544303662 | 0 | 0 | 3 |
| new_three_seeds | training_seconds | 3 | -0.09899683333302771 | 0.3657460251586965 | -0.4920098999991751 | 0.23139660000015283 | 0.7234064999993279 | 1 | 0 | 2 |
| new_three_seeds | training_gpu_peak_allocated_mib | 3 | 0.026041666666666668 | 0.04510548978043951 | 0.0 | 0.078125 | 0.078125 | 1 | 2 | 0 |
| new_three_seeds | inference_single_request_median_ms | 3 | 0.10721666694735177 | 0.11215535407453335 | -0.014250000276661012 | 0.20685000072262483 | 0.22110000099928584 | 2 | 0 | 1 |
| new_three_seeds | inference_gpu_peak_allocated_mib | 3 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0 | 3 | 0 |

All changes are B-A. Positive cost/time/error differences mean increases, not improvements. Paired standard deviation describes variability of within-seed changes, not the difference between marginal standard deviations. Full aggregate_statistics.csv, paired_differences.csv and paired_difference_statistics.csv include every collected numeric outcome, including all prediction counts, latency/resource measures and per-class metrics. No significance claim is based on four seeds; they share the same validation questions and do not constitute four independent datasets. No favorable-only subset or best-seed summary is substituted.

## Training time, prediction latency and memory

| Seed | Configuration | training_seconds | inference_single_request_median_ms | inference_single_request_p95_ms | inference_batch_amortized_ms | training_gpu_peak_allocated_mib | training_gpu_peak_reserved_mib | inference_gpu_peak_allocated_mib | inference_gpu_peak_reserved_mib | inference_process_peak_rss_mib |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | A | 60.523397199998726 | 18.595499999719323 | 21.897230000286072 | 17.85156772152559 | 1636.419921875 | 1790.0 | 388.54736328125 | 452.0 | 1882.671875 |
| 7 | B | 60.03138729999955 | 18.802350000441947 | 22.007290000055946 | 17.68362594936627 | 1636.498046875 | 1794.0 | 388.54736328125 | 452.0 | 1927.4921875 |
| 21 | A | 59.46395669999947 | 18.845999999939522 | 21.170905000690254 | 17.68610759492869 | 1633.669921875 | 1758.0 | 388.54736328125 | 452.0 | 1756.50390625 |
| 21 | B | 59.695353299999624 | 18.83174999966286 | 21.545165000316047 | 17.907837974672486 | 1633.669921875 | 1758.0 | 388.54736328125 | 452.0 | 1757.6328125 |
| 42 | A | 59.227224999999635 | 18.225799999981973 | 20.52159499994559 | 17.217295569618635 | 1635.794921875 | 1766.0 | 388.54736328125 | 452.0 | 1862.125 |
| 42 | B | 60.90859879999971 | 19.375749999653635 | 22.86571500003447 | 17.83256835442789 | 1635.794921875 | 1766.0 | 388.54736328125 | 452.0 | 1862.14453125 |
| 123 | A | 59.72950280000077 | 18.76509999965492 | 22.215294999023172 | 17.79745126581866 | 1636.498046875 | 1794.0 | 388.54736328125 | 452.0 | 1848.10546875 |
| 123 | B | 59.69312560000071 | 18.894150000051013 | 22.32670500061431 | 17.986265822780954 | 1636.498046875 | 1794.0 | 388.54736328125 | 452.0 | 1849.171875 |

Training timing includes validation, diagnostic metrics and checkpoint writes but excludes initialization/imports. Inference is FP32, batch4, warmup4, five full158 passes and first100 single requests, with tokenization/transfers/CUDA synchronization included. Training uses FP16 autocast/GradScaler. GPU allocated/reserved peaks differ; epoch peaks are cumulative. Process RSS includes libraries/runtime. Seed42 values are historical and instrumentation/machine state differ; timing differences are not causal speed claims.

Environment: {"date": "2026-12-07", "python": "3.13.1", "platform": "Windows-11-10.0.26300-SP0", "gpu": "NVIDIA GeForce RTX 3050 Laptop GPU", "torch_cuda": "12.8", "total_gpu_memory_mib": 4095.5, "dependencies": {"numpy": "2.5.5", "scikit-learn": "1.9.1", "torch": "2.9.1+cu128", "transformers": "5.24.0", "tokenizers": "0.23.3", "safetensors": "0.8.0"}, "nvidia_smi": "name, driver_version, memory.total [MiB], memory.free [MiB]\nNVIDIA GeForce RTX 3050 Laptop GPU, 610.88, 4096 MiB, 3806 MiB\n", "determinism": "matched seed for Python/NumPy/Torch/CUDA/train DataLoader; cudnn benchmark=False; deterministic algorithms warn_only; residual GPU nondeterminism permitted"}

## Reproducibility assessment and retention decision

B improves selected validation Macro F1 in 4/4 total paired seeds and 3/3 newly trained pairs. Medium recall improves in 4/4 pairs and Hard recall in 4/4. Recorded routing correctness improves in 4/4 pairs. These comparisons retain zero and negative differences. Consistency of class recovery must be distinguished from stability in its magnitude and from favorable routing cost.

The direction of the seed-42 classification improvement is replicated across all three additional seeds. Fixed-denominator loss is supported as a candidate rather than a chance result confined to seed42; variability and cost still preclude a final deployment/generalization claim.

Whether routing tradeoffs are favorable depends on a predeclared quality target and cost budget. The measured cost/quality tables and per-pair marginal costs must accompany any claim of improved classification. A positive average is not equivalent to improvement in every seed, and a consistent sign does not establish a stable effect size or generalization.

## Limitations and recommended next step

Only three new random seeds and one historical seed are studied, all selected in advance; no seed was dropped. Training initialization, dropout and shuffle vary jointly with seed, so their effects are not separated. Only19 Medium and9 Hard validation examples make recall/precision coarse. Validation repeatedly motivated interventions and selects checkpoints; this is exploratory replication, not an unbiased final-test result. Seed42 motivated the hypothesis and is reported separately from new-only statistics. Original warn_only GPU determinism permits residual numerical variation. The fixed-tier labels, selected LLM pool, recorded-response noise, unresolved deployment mismatch and prefix truncation limitations remain.

The single best next step is a separately authorized, predeclared routing decision-rule study on frozen checkpoints, using a stratified calibration/assessment division within the existing validation set and an explicit quality target or cost budget fixed before fitting. Assess class offsets only on calibration data and report costs, correctness and minority errors on the held-out assessment portion; keep original corpus partitions and the final test untouched. Aggregate across the same seed-defined checkpoints rather than selecting the most favorable seed. The earlier repeated inspection of validation means this remains exploratory. Do not execute it as part of EXP-005.

## Preservation, artifacts and registry

Historical EXP-000 through EXP-004, diagnostic artifacts, source/configuration/model/data files and prior reports passed before/after SHA-256 checks. Each new run has a unique directory, exact configuration, initial-head hash, environment, epoch metrics/logits/predictions, selected checkpoints, full-validation predictions, per-class metrics, confusion matrix, routing choices, timing/memory and its own manifest. The parent manifest seals all outputs. Six unique child run IDs are appended to the registry under parent EXP-005; seed42 is referenced rather than registered again. Registry test_macro_f1 remains blank. Previous registry/report-note bytes are preserved as backups and receive append-only additions.

Read-only verification: `.venv/Scripts/python.exe scripts/run_exp005.py --verify-only`. The runner refuses an existing EXP-005 path/ID and has no automatic training retry or fallback. Exactly six new fits were executed. STOP after EXP-005; no additional inference experiments, optimization, labels/splits changes, test evaluation or publication was performed.
