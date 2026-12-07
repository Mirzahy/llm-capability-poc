# Notes for the final thesis PoC report

STEP 1 baseline preservation and experimental audit, 2026-12-07. These are factual source notes for a future DOCX document; no DOCX is created in this step.

## Initial research objective

Investigate whether the minimum selected LLM tier required for a recorded successful response can be predicted from the request alone before inference, comparing TF-IDF logistic regression, TF-IDF LinearSVC and DistilBERT. Assess classification quality, predictor overhead and cost/quality routing behavior. Hybrid LLM and RouteLLM motivate learned routing, but their complete algorithms are not reproduced.

## Evidence and baseline preservation

EXP-000_baseline stores original results, trained artifacts, raw/processed data, split identifiers, configurations and relevant source as byte-identical evidence, with SHA256 manifest. The audit retrieves existing measurements and independently verifies prediction-based metrics; it does not train or run inference. Source: experiments/EXP-000_baseline/manifest.json and audit_summary.json. Original experiment date is reported as 2026-11-23; exact per-fit absolute timestamps were not saved.

## Dataset and label methodology

Official archived LLMRouterBench SimpleQA (4,326 questions) and LiveCodeBench (1,055 questions). Selected fixed tiers are deepseek-v3.1-terminus, deepseek-r1-0528 and gpt-5. Pool choice uses training-only average correctness/cost criteria and common coverage. Four eligible pools were recorded; no new pool is selected in STEP 1. Requests align using normalized complete-text hashes, with coding starter code retained. Scores are verified binary correctness: an LLM grader for SimpleQA and all-tests execution for coding. Model responses, answers, scores, bills and model IDs are excluded from predictive features.

Labels identify the first successful tier in Small/Medium/Strong order. All-fail questions are Unresolved; missing evaluations are not failures. This fixed-tier label is not always the actual cheapest per-request successful bill. The actual-cost oracle is a separate theoretical comparison. Original splits remain unchanged, approximately 70/15/15 at near-duplicate group level, seed 42; they were deliberately not label-stratified before pool-derived labels existed.

| dataset | routing_usable | classification_usable | unresolved | excluded_missing_or_unaligned | tier_vs_actual_cheapest_disagreements |
| --- | --- | --- | --- | --- | --- |
| simpleqa | 4326 | 2444 | 1882 | 0 | 3 |
| livecodebench | 1055 | 954 | 101 | 0 | 51 |

## Baseline configurations

TF-IDF: word unigrams/bigrams, maximum 40,000 features, sublinear TF. LogisticRegression max_iter=2000; LinearSVC max_iter=5000; C in {.1,1,10}, selected on validation macro F1, no validation refit. Length reference: four log-count features, StandardScaler and logistic regression. Majority reference: most frequent resolved training label. DistilBERT: pinned distilbert-base-uncased, 3 classes, 3 epochs, AdamW 2e-5, weight decay .01, linear decay, gradient clipping 1, batch 4 × accumulation 4, CUDA FP16, training-length-based limits 128/512, checkpoint selected on validation macro F1. Full exact settings and selected C/epochs: experiments/EXP-000_baseline/configurations/ and configuration_index.csv.

## Baseline classification results

| dataset | method | accuracy | macro_f1 | validation_macro_f1 | training_seconds | single_request_median_ms |
| --- | --- | --- | --- | --- | --- | --- |
| simpleqa | majority | 0.469945 | 0.213135 | 0.195777 | 0.12371 | 0.0941 |
| simpleqa | length | 0.489071 | 0.275607 | 0.224333 | 0.250236 | 0.61455 |
| simpleqa | logistic | 0.401639 | 0.324919 | 0.356378 | 2.81487 | 1.0095 |
| simpleqa | svm | 0.396175 | 0.321172 | 0.364351 | 0.66337 | 0.94945 |
| simpleqa | distilbert | 0.453552 | 0.325525 | 0.331868 | 87.4857 | 10.8159 |
| livecodebench | majority | 0.748201 | 0.285322 | 0.296588 | 0.172529 | 0.2749 |
| livecodebench | length | 0.733813 | 0.282158 | 0.295125 | 0.650105 | 0.53985 |
| livecodebench | logistic | 0.741007 | 0.286111 | 0.331094 | 4.62181 | 1.28755 |
| livecodebench | svm | 0.741007 | 0.348623 | 0.413058 | 1.90149 | 1.5541 |
| livecodebench | distilbert | 0.748201 | 0.285322 | 0.296588 | 64.9939 | 17.6477 |

The six original reference F1 values agree with full-precision saved records after rounding. Per-class results and confusion matrices are in the classification audit. Performance is conditional on resolved examples; routing uses all complete test requests.

## Baseline routing results

| dataset | strategy | total_cost_usd | correct_answer_rate | savings_vs_strong | correctness_loss_vs_strong_pp | hard_to_easy |
| --- | --- | --- | --- | --- | --- | --- |
| simpleqa | always_small | 0.121271 | 0.262595 | 0.985345 | 21.374 | 128 |
| simpleqa | always_medium | 0.891286 | 0.276336 | 0.892294 | 20 | 0 |
| simpleqa | always_strong | 8.27521 | 0.476336 | 0 | 0 | 0 |
| simpleqa | majority | 0.121271 | 0.262595 | 0.985345 | 21.374 | 128 |
| simpleqa | oracle | 1.55829 | 0.558779 | 0.811692 | -8.24427 | 0 |
| simpleqa | logistic | 4.01438 | 0.352672 | 0.514891 | 12.3664 | 69 |
| simpleqa | svm | 3.91884 | 0.351145 | 0.526437 | 12.5191 | 66 |
| simpleqa | distilbert | 3.47259 | 0.352672 | 0.580363 | 12.3664 | 69 |
| livecodebench | always_small | 0.177065 | 0.65 | 0.980088 | 16.25 | 11 |
| livecodebench | always_medium | 4.58443 | 0.76875 | 0.484442 | 4.375 | 0 |
| livecodebench | always_strong | 8.89217 | 0.8125 | 0 | 0 | 0 |
| livecodebench | majority | 0.177065 | 0.65 | 0.980088 | 16.25 | 11 |
| livecodebench | oracle | 2.24499 | 0.86875 | 0.747531 | -5.625 | 0 |
| livecodebench | logistic | 0.276254 | 0.65 | 0.968933 | 16.25 | 9 |
| livecodebench | svm | 0.751936 | 0.66875 | 0.915438 | 14.375 | 9 |
| livecodebench | distilbert | 0.177065 | 0.65 | 0.980088 | 16.25 | 11 |

## Important observations

No learned router preserves Always Strong correctness in the observed baseline, despite lower LLM costs. Coding DistilBERT collapses to Easy and matches majority prediction. All primary coding classifiers have zero Hard recall. SimpleQA DistilBERT has zero Medium recall. The actual RTX 3050 Laptop 4 GB differed from the originally described RTX 3060; both neural runs completed with no saved OOM retries. These observations should be reported even when unfavorable.

## Problems requiring investigation and limitations

1. The classification target is first successful fixed tier, not necessarily the cheapest realized successful bill. Quantified disagreements are reported in dataset_checks.json. Do not silently redefine this target in later comparisons.

2. Unresolved examples are excluded from supervised classification but occur at deployment; three-class accuracy conditions on answerability, whereas routing evaluates all complete test requests.

3. Coding DistilBERT predicts only Easy on saved test requests; all three primary classifiers have zero Hard coding recall. The 11 Hard coding test examples make minority-class conclusions imprecise.

4. SimpleQA DistilBERT has zero Medium recall; TF-IDF Medium recall is low. High overall accuracy does not establish useful tier discrimination.

5. At length 512, 31.3744% of all coding requests (33.75% of the test subset) exceed the limit. The length policy used training lengths only, but classical models retain the full request.

6. The public price snapshot dates to 2026-11-23, while benchmark collection filenames date to 2025. Published prices support tier selection, not reconstruction of historical bills; recorded costs drive routing.

7. Pool selection uses training outcomes in source code and four alternatives are saved. This remains exploratory pool selection; no preregistered selection log or independent external confirmation exists.

8. The test set has already been inspected. Future tuning must use validation only; repeatedly using this test set for design decisions creates adaptive test-set bias. An independently frozen confirmatory evaluation will eventually be needed.

9. SimpleQA uses an LLM judge; coding uses all-tests correctness. Stored outcomes have not been rejudged or re-executed. The coding evaluator contains an empty-test/decode-fallback edge case, so scores are not assumed infallible.

10. Only one training seed is recorded. Existing bootstrap intervals condition on saved predictions and do not measure training-seed variation or label noise. warn_only deterministic settings permit some GPU nondeterminism.

11. Latency observations are machine-specific, measured on up to the first 100 test requests for single-request statistics. Batch latency is the median of five full-test passes; total process RSS is not isolated model memory. In the original evaluation process, later classical measurements retain imported neural libraries, complicating RSS comparisons.

12. Training durations include different work: classical values cover small-grid fit/validation; neural values include epochs, validation and checkpoint writes. They exclude downloads/imports. Absolute training start/stop timestamps and classical validation predictions are not saved.

13. No model inference was performed during this audit. Checkpoint/prediction association is supported by saved metadata, hashes and source, not newly reproduced model outputs. The original pinned source-dataset revision for LiveCodeBench is not independently encoded; benchmark archive revision is the reproducible reference.

14. The historical runner writes results/ and models/ in place. Do not use it for future experiments until a separately authorized change isolates each experiment's output. STEP 1 adds tracking rules but does not modify the original training/evaluation pipeline.

## Next work, subject to explicit authorization

First resolve the research-target interpretation (fixed tier versus actual per-request cheapest success), class imbalance/minority-class collapse, coding truncation and validation/test discipline. Then design a single controlled experiment and isolate output directories before execution. These are investigation priorities, not implemented changes. No alternative pool, weighting, representation change, extra seed or training run was performed in STEP 1.

## Future DOCX structure

Research objective; benchmark provenance; selection/label methodology; EXP-000 baseline and audit; later authorized experiments in registry order; comparative classification and routing findings; overhead and uncertainty; limitations; conclusion. Each future numerical claim should cite a finalized experiment artifact and distinguish retrieved measurements, audit recomputations and interpretation.

STEP 1 is complete and work stops pending explicit authorization for the next step.


## EXP-001 — Class-Weighted Linear SVM on LiveCodeBench (7 December 2026)

Exploratory validation experiment with one modification, LinearSVC class_weight='balanced'. C=10, max_iter=5000, seed42, TF-IDF (word1–2grams, max40000, sublinear TF), selected LLMs, fixed-tier labels and split IDs remained unchanged. Weights used only 674 resolved training labels. One candidate pipeline was fitted; the preserved unweighted checkpoint was not refitted. The baseline validation Macro F1 0.4130577 reproduced its saved record. On141 resolved validation requests, weighted Macro F1 was 0.4130577 (change +0.0000000); accuracy 80.14% → 80.14%. Medium recall 10.53% → 10.53%; Hard recall 11.11% → 11.11%. On all158 validation requests (17 unresolved), recorded LLM cost was $0.95429049 → $1.12013849, and correctness 74.05% → 74.05%. Weighted training took 0.4018s; timing is one new fit, while baseline fit timing is historical. Only validation predictions/routes were generated; no final test prediction, metric or routing was computed. This is one-seed exploratory evidence, not statistical superiority or guaranteed routing benefit. Full configuration, class weights, predictions, per-class metrics/matrices, routing choices, uncertainty, timing and protected-artifact checksums are in experiments/EXP-001_svm_balanced/. Registry test_macro_f1 is blank; its EXP-001 cost/correctness fields explicitly refer to validation. Stop after EXP-001; any next run requires new authorization.


### EXP-001 interpretation addendum ? negative validation result

All141 resolved validation predictions were unchanged by balanced weighting. Medium recall remained2/19, Hard recall1/9, Macro F1 0.4130577025 and accuracy80.14%. The only changed prediction was an Unresolved validation request routed from Medium to Strong: both failed, but its bill rose from$0.069321 to$0.235169. Consequently routing correctness stayed117/158 (74.05%), while total recorded cost increased by$0.16584800 (17.38%). Savings versus Always Strong decreased from86.69% to84.38%. This is a retained negative result at fixed C=10, not proof that imbalance never matters. No further fit, tuning, inference or test evaluation was performed. See experiments/EXP-001_svm_balanced/interpretation_addendum.md.


## EXP-002 — DistilBERT head-and-tail truncation (7 December 2026)

One independently authorized, controlled validation experiment changed only prefix-only truncation to head255+tail255 for overlong coding requests. Original LLMs, fixed-tier labels, partitions, pretrained revision/tokenizer, seed42, unweighted loss, 3 epochs, lr2e-5, AdamW weight_decay.01, batch4/accumulation4, FP16, 512-token budget, linear decay/clip1 and validation tie rule remained unchanged. EXP-001 SVM weighting was not combined.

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

Training completed three epochs in 60.705 seconds; selected epoch 1. Peak allocated GPU memory was 1635.79 MiB, reserved 1766.00 MiB. No OOM retry or configuration change occurred. Macro Precision, Macro Recall, per-class Precision/Recall/F1, support/prediction counts, all required confusion errors, length-stratified behavior and computational overhead are preserved in the experiment report and CSVs. Classification uses 141 resolved validation requests; routing uses 158 including 17 unresolved. Test metrics remain blank and no final test inference/routing occurred.

The observed numbers, limitations, retention decision and single next proposed experiment are in experiments/EXP-002_distilbert_head_tail/experiment_report.md. These are exploratory one-seed validation findings, not final-test results or proof that truncation is the causal reason for prior failures. EXP-000 and EXP-001 evidence is retained unchanged. Stop after EXP-002; no additional experiment is authorized.


## EXP-003: Class-weighted DistilBERT (7 December 2026)

One independently authorized three-epoch validation experiment replaced only original-prefix DistilBERT unweighted CE with balanced weighted CE. Original labels, splits, LLMs, revision, preprocessing and all optimization settings remained fixed. The head-and-tail modification was not combined. Training-only counts 493/111/70 yielded weights [0.4557133198106829, 2.024024024024024, 3.2095238095238097].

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

Weighted minus original validation Macro F1 is +0; routing correctness changes by +0 percentage points, and recorded LLM cost changes by $+0 (+0%). The selected weighted model assigns resolved requests as {'Easy': 141, 'Medium': 0, 'Hard': 0}. Medium recall is 0.0 and Hard recall is 0.0, versus zero for both in EXP-000. Overestimation is 0.0, compared with 0.0; the confusion matrices and per-class precision quantify how many higher-tier assignments are false positives. Minority recall, overall classification, and recorded routing quality are separate outcomes.

Do not adopt weighted loss as a demonstrated improvement over the original reference. Preserve this run as evidence; no setting was adjusted in response to the outcome.

Selected epoch 1; measured training duration 59.227224999999635 seconds, allocated GPU peak 1635.794921875 MiB, reserved 1766.0 MiB. Classification uses 141 resolved validation questions; routing uses 158 including 17 unresolved. No test evaluation or API calls. All prior experiment evidence was preserved unchanged. Full per-class metrics, learning curves, confusion matrices, routing, timings, warnings and limitations: experiments/EXP-003_distilbert_weighted_loss/experiment_report.md.

The single best next experiment is an isolated original-prefix DistilBERT run with a predeclared smaller learning rate (for example 1e-5), restoring unweighted loss and holding all other conditions fixed, to test whether optimization dynamics contribute to collapse. This is a hypothesis for future authorization, not evidence that learning rate caused the failure.

Exploratory findings do not establish a final model or test generalization. Stop after EXP-003; the recommendation has not been executed.



## Post-EXP-003 DistilBERT probability and loss-normalization diagnosis (7 December 2026)

Read-only saved-checkpoint inference used only the 141 resolved LiveCodeBench validation requests. No training, calibration, threshold fitting, model modification, test evaluation or new experiment registration occurred. Predictions reproduced the saved Easy-only outputs for EXP-000, EXP-002 and EXP-003.

| Checkpoint | Mean P(Easy) | Mean P(Medium) | Mean P(Hard) | Combined minority P | Mean entropy (nats) |
| --- | --- | --- | --- | --- | --- |
| EXP-000 | 0.7693433143893613 | 0.1366353277415918 | 0.09402135786904692 | 0.2306566856106387 | 0.6932387991520584 |
| EXP-002 | 0.770065107249577 | 0.13507161200364742 | 0.09486328074677555 | 0.22993489275042295 | 0.6932618936700771 |
| EXP-003 | 0.44960790949917895 | 0.2935048600636032 | 0.2568872304372179 | 0.550392090500821 | 1.067653821426874 |

Unchanged classification/routing outcomes conceal changed probability behavior: EXP-003 assigns about 55.04% combined probability to Medium and Hard, although neither individually beats Easy. Medium/Hard one-versus-rest validation AUC is 0.6307161345987919/0.7870370370370371 for EXP-000, 0.6496980155306299/0.8249158249158248 for EXP-002 and 0.6863675582398618/0.8038720538720538 for EXP-003. This supports some ranking information, especially for Hard, but is exploratory evidence from only 19 Medium and 9 Hard examples. Large positive Easy logit margins prevent minority argmax decisions; the final bias parameters alone do not explain those margins. The joint encoder/head cannot be causally separated without further controlled work.

An analytical audit of EXP-003 weighted mean normalization in physical batches of four gives expected normalized target coefficients [0.47817444003520787, 0.29276119209700335, 0.22906436786778883] for Easy/Medium/Hard, rather than equal thirds. Weights cancel on an all-Easy microbatch, whose exact sampling probability is 0.28531384085069267. Gradient accumulation of separately normalized microbatch losses does not remove this effect. This is a property of the valid specified objective, not an invalidation or rewrite of EXP-003. It does not prove the cause of collapse.

The previous suggestion of a learning rate 1e-5 is revised as a research priority, not executed: the current evidence does not identify excessive learning rate. The single recommended next experiment is fixed-denominator balanced cross-entropy against EXP-003: reduction="none" followed by mean over examples, keeping all other settings including learning rate 2e-5, prefix-only policy and original selection rule unchanged. Save per-epoch scores, examine precision/recall/Macro F1 and routing quality/cost separately, and retain validation-only status. No experiment is authorized by this recommendation.

Full report: experiments/distilbert_training_diagnosis.md. Supporting probabilities/logits, group summaries, head diagnostics, ranking uncertainty, normalization derivation and preservation checksums: experiments/distilbert_training_diagnosis_artifacts/. Later-epoch checkpoints are unavailable, so their probability evolution cannot be reconstructed. All prior findings and artifacts remain preserved; stop after diagnosis.


## EXP-004: Fixed-denominator weighted cross-entropy (7 December 2026)

One authorized three-epoch original-prefix DistilBERT run from the original pinned pretrained checkpoint changed only EXP-003 loss normalization from sum-of-target-weights to actual example count. Training-only class weights, seed42, learning rate2e-5, optimizer, scheduler, FP16, batch4/accumulation4, final partial-batch handling, labels/splits/pool and original validation selection rule were unchanged.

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

| Method | mean_p_Easy | mean_p_Medium | mean_p_Hard | OVR_AUC_Easy | OVR_AUC_Medium | OVR_AUC_Hard |
| --- | --- | --- | --- | --- | --- | --- |
| EXP-000 | 0.7693433143893613 | 0.1366353277415918 | 0.09402135786904692 | 0.6877370417193427 | 0.6307161345987919 | 0.7870370370370371 |
| EXP-003 | 0.44960790949917895 | 0.2935048600636032 | 0.2568872304372179 | 0.736725663716814 | 0.6863675582398618 | 0.8038720538720538 |
| EXP-004 | 0.37200629614282277 | 0.33943247928205283 | 0.2885612245751244 | 0.7123893805309733 | 0.5957722174288179 | 0.8181818181818181 |

Selected epoch 2; training 60.90859879999971s; allocated GPU peak 1635.794921875 MiB, reserved 1766.0 MiB. Macro F1 change versus EXP-003 +0.16280488127797177; routing correctness change +6.9620253164556889 pp; routing cost change $+3.60436567. Resolved predicted class counts: {'Easy': 101, 'Medium': 30, 'Hard': 10}. Retain fixed-denominator loss as a candidate for controlled replication; this is not a final model selection.

All per-epoch logits/probabilities, classification metrics, per-class distributions, confusion matrices, selected scores, routing choices and computational measurements are preserved in experiments/EXP-004_distilbert_fixed_denominator/. Classification uses141 resolved validation rows; routing uses158 including17 unresolved. Previous experiments/diagnostics are unchanged, test metrics remain blank, and no paid calls or further changes occurred. Small minority counts, one seed, repeated exploratory validation and selection limit conclusions.

The single best next step is a separately authorized paired-seed replication of EXP-003 versus EXP-004 under the same settings, to assess whether the observed classification/routing tradeoff is reproducible.

Complete report: experiments/EXP-004_distilbert_fixed_denominator/experiment_report.md. This recommendation has not been executed. Stop after EXP-004.



## EXP-005: Paired-seed DistilBERT replication (7 December 2026)

Six new independent pretrained-start three-epoch fits compare A (EXP-003 weighted mean) and B (EXP-004 fixed denominator) at predeclared seeds7,21,123. Original seed42 A/B outcomes are reused, not refitted. All other conditions, data/labels/pool, original validation selection and original test protection remain unchanged.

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

| Seed | Macro F1 B-A | Medium recall B-A | Hard recall B-A | Correct answers B-A | Routing correctness B-A (pp) | Total USD B-A | Cost ratio B/A | Incremental USD/additional correct | Observed comparison |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 7 | 0.11763011672905133 | 0.3157894736842105 | 0.6666666666666666 | 14 | 8.860759493670878 | 4.49578797 | 28.359238386578344 | 0.3211277121428572 | cost-quality tradeoff |
| 21 | 0.08201402709276723 | 0.3684210526315789 | 0.1111111111111111 | 9 | 5.696202531645566 | 1.7576673400000002 | 11.696331784384187 | 0.19529637111111114 | cost-quality tradeoff |
| 42 | 0.16280488127797177 | 0.42105263157894735 | 0.2222222222222222 | 11 | 6.962025316455689 | 3.60436567 | 22.934464048563477 | 0.32766960636363635 | cost-quality tradeoff |
| 123 | 0.12640012864184408 | 0.2631578947368421 | 0.2222222222222222 | 8 | 5.063291139240511 | 1.4350086199999998 | 1.8753791924677286 | 0.17937607749999998 | cost-quality tradeoff |

B improves selected validation Macro F1 in 4/4 total paired seeds and 3/3 newly trained pairs. Medium recall improves in 4/4 pairs and Hard recall in 4/4. Recorded routing correctness improves in 4/4 pairs. These comparisons retain zero and negative differences. Consistency of class recovery must be distinguished from stability in its magnitude and from favorable routing cost.

The direction of the seed-42 classification improvement is replicated across all three additional seeds. Fixed-denominator loss is supported as a candidate rather than a chance result confined to seed42; variability and cost still preclude a final deployment/generalization claim.

Mean/sample SD(ddof=1)/minimum/maximum/range and B-A paired summaries are saved for both all four seeds and the three new seeds. All per-class P/R/F1, confusion matrices, predictions, routing records, logits, exact configurations/checkpoints, resource measurements and integrity manifests are retained. Costs are recorded LLM bills and exclude classifier overhead. No test evaluation, tuning, extra seed selection or paid call occurred. Small validation minority counts, shared repeated validation and one historical hypothesis-generating pair limit generalization.

The single best next step is a separately authorized, predeclared routing decision-rule study on frozen checkpoints, using a stratified calibration/assessment division within the existing validation set and an explicit quality target or cost budget fixed before fitting. Assess class offsets only on calibration data and report costs, correctness and minority errors on the held-out assessment portion; keep original corpus partitions and the final test untouched. Aggregate across the same seed-defined checkpoints rather than selecting the most favorable seed. The earlier repeated inspection of validation means this remains exploratory. Do not execute it as part of EXP-005.

Full report and artifacts: experiments/EXP-005_paired_seed_replication/experiment_report.md. All historical evidence remains unchanged. Stop after EXP-005; recommended work has not been executed.


## EXP-006: Cost-aware frozen routing decision rules (7 December 2026)

Zero classifier fits. A protocol saved before fitting used deterministic question-ID-hash stratification of the original validation data:77 calibration (56 Easy,9 Medium,4 Hard,8 unresolved),81 assessment (57 Easy,10 Medium,5 Hard,9 unresolved). These are disjoint policy-fitting subsets, not a genuinely pristine assessment: all validation questions had already informed checkpoint selection and earlier analyses.

Four frozen B checkpoints at seeds7,21,42,123 were retained. Five rules were fixed in advance: original argmax, lowest-tier margin0.05, and cost-aware penalties0/1/5 probability per USD. Success estimates are separate calibration-only empirical rates per LLM/predicted-tier bin with fixed shrinkage10; costs are pooled calibration-only means. No raw class probability was assumed to be LLM success, and no assessment realized cost entered decisions. Parameters and assessment decisions were saved/hashed before assessment metrics. All fixed operating points are retained without selecting a favorable seed/policy.

| seed | policy | macro_f1 | correct_n | correct_answer_rate | total_cost_usd | cost_per_correct_usd | savings_vs_strong |
| --- | --- | --- | --- | --- | --- | --- | --- |
| shared | always_small | 0.29457364341085274 | 57 | 0.7037037037037037 | 0.0821838 | 0.001441821052631579 | 0.9778293516315903 |
| shared | always_medium | 0.08130081300813008 | 67 | 0.8271604938271605 | 2.2633581499999997 | 0.03378146492537313 | 0.38941594723748374 |
| shared | always_strong | 0.04329004329004329 | 68 | 0.8395061728395061 | 3.706874 | 0.05451285294117647 | 0.0 |
| 7 | argmax | 0.40769323671497587 | 65 | 0.8024691358024691 | 2.6623677799999994 | 0.040959504307692296 | 0.2817754852201614 |
| 7 | margin_005 | 0.42702973127501426 | 63 | 0.7777777777777778 | 2.19975408 | 0.03491673142857143 | 0.4065743588802857 |
| 7 | cost_lambda_0 | 0.11099176512710347 | 70 | 0.8641975308641975 | 3.4618648 | 0.04945521142857143 | 0.06609590722533332 |
| 7 | cost_lambda_1 | 0.1308876811594203 | 68 | 0.8395061728395061 | 3.44865875 | 0.05071556985294118 | 0.06965849122468148 |
| 7 | cost_lambda_5 | 0.20377928949357518 | 60 | 0.7407407407407407 | 0.86847477 | 0.0144745795 | 0.7657123576361107 |
| 21 | argmax | 0.46241830065359474 | 65 | 0.8024691358024691 | 1.4170234399999997 | 0.02180036061538461 | 0.6177308859162735 |
| 21 | margin_005 | 0.44685714285714284 | 60 | 0.7407407407407407 | 0.23687321999999997 | 0.003947887 | 0.9360989286390635 |
| 21 | cost_lambda_0 | 0.04329004329004329 | 68 | 0.8395061728395061 | 3.706874 | 0.05451285294117647 | 0.0 |
| 21 | cost_lambda_1 | 0.09886363636363636 | 70 | 0.8641975308641975 | 2.8727221999999997 | 0.04103888857142857 | 0.22502836621908384 |
| 21 | cost_lambda_5 | 0.1712842712842713 | 60 | 0.7407407407407407 | 1.3831502100000002 | 0.0230525035 | 0.6268688361136634 |
| 42 | argmax | 0.5045566778900112 | 64 | 0.7901234567901234 | 2.31173436 | 0.036120849375 | 0.37636554142385203 |
| 42 | margin_005 | 0.2916666666666667 | 57 | 0.7037037037037037 | 1.1085780299999999 | 0.01944873736842105 | 0.7009399213461261 |
| 42 | cost_lambda_0 | 0.10970996216897856 | 67 | 0.8271604938271605 | 3.5267325 | 0.05263779850746269 | 0.04859660727610382 |
| 42 | cost_lambda_1 | 0.10970996216897856 | 67 | 0.8271604938271605 | 3.5267325 | 0.05263779850746269 | 0.04859660727610382 |
| 42 | cost_lambda_5 | 0.328929539295393 | 58 | 0.7160493827160493 | 0.5817582099999999 | 0.01003031396551724 | 0.843059621125509 |
| 123 | argmax | 0.4713948332369385 | 63 | 0.7777777777777778 | 1.8540395299999997 | 0.029429198888888883 | 0.4998374560343838 |
| 123 | margin_005 | 0.3372365339578454 | 59 | 0.7283950617283951 | 1.3227641499999998 | 0.0224197313559322 | 0.6431591281494866 |
| 123 | cost_lambda_0 | 0.07132867132867134 | 67 | 0.8271604938271605 | 3.4480440499999996 | 0.05146334402985074 | 0.06982431828003877 |
| 123 | cost_lambda_1 | 0.07132867132867134 | 67 | 0.8271604938271605 | 3.4480440499999996 | 0.05146334402985074 | 0.06982431828003877 |
| 123 | cost_lambda_5 | 0.13111573111573113 | 61 | 0.7530864197530864 | 1.43142187 | 0.023465932295081968 | 0.6138466346576656 |

| seed | nondominated_policies |
| --- | --- |
| 7 | always_small, always_medium, margin_005, cost_lambda_0, cost_lambda_1, cost_lambda_5 |
| 21 | always_small, always_medium, argmax, margin_005, cost_lambda_1 |
| 42 | always_small, always_medium, always_strong, cost_lambda_5 |
| 123 | always_small, always_medium, always_strong, argmax, margin_005, cost_lambda_5 |

Observed cost/quality Pareto improvement versus same-seed argmax appears in 0/16 fixed nonbaseline seed-policy cases. This is descriptive, not reliable independent confirmation. One assessment Hard request changes recall by20 points. Full per-class precision/recall/F1, confusion matrices, paired intervals, success calibration diagnostics, all actual bills, seed summaries and classifier/decision timing measurements are preserved in experiments/EXP-006_routing_decision_rules/experiment_report.md and associated files.

The PoC can be finalized as an exploratory reproducible demonstration. Further methodological investigation is needed before claiming a reliable cost-aware gain or selecting a deployment policy: predeclare an external utility/quality objective and a prospectively untouched assessment protocol. This recommendation does not authorize new data or final-test use. Historical evidence remains unchanged; registry entries explicitly describe72-resolved/81-total assessment and zero training. No model, label, corpus split or preprocessing change, threshold search, paid API call or final-test evaluation occurred. Stop after EXP-006.



## STEP 8 — Read-only label quality and target-definition audit

An independent raw-evaluation reconstruction verified all 5,381 saved labels and selected score/cost/index vectors, request hashes, split/group membership and current-versus-EXP-000 dataset bytes. Selected evaluations had no missing scores, invalid costs, duplicated or contradictory question evaluations, or label mismatches. However, nine original SimpleQA GPT-5 records contain zero cost and empty output (five train, one validation, three test), all scored 0/category C; five have negative completion-token counts, a confirmed metadata defect. Seven affected questions are Unresolved and two Easy. These failures do not enter the cheapest-successful comparison; their true bill/cause and counterfactual capability are unknown. Retain them unchanged and disclose as-recorded analysis and cost uncertainty. The same fixed Small/Medium/Strong pool remains deepseek-v3.1-terminus / deepseek-r1-0528 / gpt-5 for both datasets. All prior experiments, registry entries, models and labels were preserved; this paragraph is an append-only methodological record, not a new training experiment.

Overall SimpleQA labels are Easy 1,058; Medium 461; Hard 925; Unresolved 1,882 (4,326 total; 2,444 resolved). LiveCodeBench labels are Easy 710; Medium 154; Hard 90; Unresolved 101 (1,055 total; 954 resolved). Non-monotonic success occurs on 605/4,326 SimpleQA and 59/1,055 LiveCodeBench questions. First-successful-tier labels differ from minimum recorded cost among successful models on 3/2,444 (0.123%) and 51/954 (5.346%) resolved questions respectively. These differences concern target definitions rather than implementation defects. Split-specific counts/percentages, all eight patterns, disagreement directions and source checksums are preserved in the audit artifacts.

Retain minimum observed successful fixed tier as the primary pool-relative capability target. A realized-cost target is appropriate only as a separately authorized future sensitivity analysis. One recorded stochastic answer, scoring/harness limitations and non-monotonic success prevent interpreting labels as intrinsic difficulty or guaranteed success probabilities. Classification is conditional on observed solvability; routing includes unresolved requests, charges the selected bill and records failure. Actual upstream scoring error rates were not measured.

Selection provenance requires qualification: training correctness and costs drove pool ranking, but full-corpus evaluation availability/validity drove coverage eligibility; it was not exclusively training-only in every respect. The published selection-price snapshot postdates the benchmark runs and differs from provider/fallback accounting. Historical EXP-000 already exposed test performance, while later comparisons were validation-driven; future final evaluation must disclose that history. These are methodological limitations, distinct from the observed source metadata defect/anomalies and with no observed label-construction defect. This audit used test records solely for construction/provenance and aggregate label/pattern/cost-definition checks, with no classifier test predictions parsed, no per-question test examples, no model selection, inference, training or routing simulation.

Recommended next step: prepare and seal one preregistered final evaluation protocol specifying frozen models/seeds/policies, primary endpoints, populations, unresolved and cost treatment, uncertainty reporting, preservation hashes and a strict no-adaptation rule, while disclosing held-out-availability conditioning and historical test exposure. No final performance evaluation was conducted or authorized by this audit. Full evidence: results/experiments/label_quality_review.md and label_quality_review_artifacts/.


## STEP 9 — Prepared and sealed final evaluation protocol

FINAL-PROTOCOL-v1 freezes the original Logistic Regression, Linear SVM and DistilBERT checkpoints on SimpleQA and LiveCodeBench, plus all four fixed-denominator weighted DistilBERT LiveCodeBench checkpoints (seeds7,21,42,123; previously selected epochs3,2,2,2). No single seed is selected and no weighted SimpleQA model is introduced. Original argmax and Always Small/Medium/Strong routes are fixed; saved majority is a descriptive control. EXP-001/002/003 and EXP-005 approach A, and EXP-006 alternative policies, remain preserved evidence outside the final candidate matrix.

Primary classification endpoint is resolved-test Macro F1; the primary contrast is mean four-seed fixed-denominator Macro F1 minus original DistilBERT on LiveCodeBench. All-complete routing, including unresolved, separately reports correctness and recorded costs, cost per correct, savings/loss versus Always Strong, tier errors and measured computational overhead. All seed results, mean, sample SD, minimum, maximum and range will be reported. Ten thousand paired original-request-group bootstrap resamples are predefined; seeds are fixed, not independent test samples, and all other comparisons/intervals are descriptive.

Primary analysis retains original scores, labels and as-recorded bills, including the nine empty-output/zero-cost SimpleQA GPT-5 failures and five invalid token-count records. A prospective S1 sensitivity analysis removes whole affected SimpleQA test requests for all methods/controls, using the same saved predictions; it has not been executed. No actual free-inference or corrected-cost claim is made. Unresolved cases remain failures in routing and are excluded only from three-class classification.

Historical EXP-000 test exposure and subsequent development informed by its weaknesses preclude a pristine untouched-holdout claim. Upcoming evaluation will be a disclosed frozen confirmation on the existing partition. Full-corpus evaluation availability influenced original pool eligibility while training outcomes drove ranking; this limitation remains explicit. Protocol sealing does not repair either history.

Protocol, exact candidate paths, preprocessing, partitions, metric implementation, uncertainty rules, anomaly IDs, execution/output/failure plan, environment and artifact hashes are sealed under results/final_evaluation/. Prior experiment/audit manifests and the unchanged registry were verified. Pure-array metric checks used synthetic fixtures only. No model was loaded, no test prediction/performance file was parsed, no real-data metric/routing was computed, and no training, inference, label or policy modification occurred. The sole next action is later execution under separate explicit authorization; no methodological choice remains open within this protocol.


## STEP 10 — FROZEN-001 final confirmation

One expressly authorized execution followed FINAL-PROTOCOL-v1 (manifest b2d8d31d78383c8be40312d3be124ea39ea298b5ab304c6d5536f399937212a0) with unchanged checkpoints, labels, splits, argmax policies and recorded costs. All ten main checkpoints, saved majority and constant controls were retained. Classification used366 SimpleQA and139 LiveCodeBench resolved requests; routing used655 and160 complete requests including unresolved. No fitting, seed selection, new LLM generation or paid APIs occurred.

Highest measured fitted-candidate Macro F1: SimpleQA ['Original DistilBERT'] = 0.325525; LiveCodeBench ['Weighted DistilBERT seed 123'] = 0.392233. This is descriptive ranking, not selection or universal superiority. LiveCodeBench fixed-denominator seeds7/21/42/123 Macro F1 values: [0.3664711093282522, 0.26471406530591596, 0.3327272727272727, 0.39223337049424006]; mean 0.339036, sample SD 0.055215. P1 mean-seed F1 minus original DistilBERT = 0.053714, conditional95% paired original-group bootstrap interval [0.004899,0.100487].

Weighted seed routing correctness fractions: [0.73125, 0.675, 0.70625, 0.7]; total recorded USD costs: [5.52393717, 2.78760473, 4.32392918, 3.48073248]. Cost/quality tables, constant-baseline dominance, severe tier errors and latency/CPU/GPU memory are reported separately; classifier overhead was not monetized. Exactly10000 paired group bootstrap replicates per prespecified population retained all four fixed seeds without seed resampling. S1 excluded only the three frozen anomalous SimpleQA test IDs for every method/control, reusing predictions (652 complete,365 resolved); maximum absolute Macro F1 effect 0.000991. Original as-recorded analysis remained primary.

All original baseline point metrics reconciled with historical EXP-000 within1e-12, but the test partition was previously exposed and later development partly reflected its weaknesses. This remains disclosed frozen confirmation rather than pristine independent validation. Small minority support, source scoring/accounting anomalies, non-monotonic successes, conditional classification and historical/provider costs limit deployment/generalization claims. All protected artifacts, registry and sealed protocol verified unchanged; this explicit STEP10 append preserves historical notes. Full report and evidence: results/final_evaluation/FROZEN-001_confirmation/final_evaluation_report.md. No final DOCX, retraining, new policy or additional experiment was created; stop after FROZEN-001.
