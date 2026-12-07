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
