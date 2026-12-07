# Master's thesis proof of concept



Prediction of LLM Capability Requirements from User Requests for Cost-Efficient Model Routing



## Research objective



Predict which of three fixed models is the lowest-cost tier with a recorded successful response, using only the original request before routing. Labels describe success in this selected pool and this benchmark run, rather than an intrinsic universal difficulty or guaranteed capability.



## Execution status



All numbers below are computed from saved benchmark outcomes and actual local experiment artifacts. No model API calls or newly generated LLM answers were used.



Environment: {"python": "3.13.1", "platform": "Windows-11-10.0.26200-SP0", "torch": "2.9.1+cu128", "torch_cuda_build": "12.8", "cuda_available": true, "logical_cpus": 12, "determinism": "Seed 42, deterministic algorithms warn_only; hardware/version changes can alter results.", "gpu": "NVIDIA GeForce RTX 3050 Laptop GPU", "gpu_total_mib": 4095.5, "compute_capability": [8, 6], "nvidia_smi": "name, driver_version, memory.total [MiB]\nNVIDIA GeForce RTX 3050 Laptop GPU, 610.88, 4096 MiB\n"}



The requested hardware was an RTX 3060 Laptop; the detected GPU is recorded above. Python 3.13.1 was available. An isolated .venv and exact installed dependency lock are provided.



## Methodology



Official LLMRouterBench release, pinned archive hash and repository revision: see dataset_inspection.md and experiment_config.json. Release JSON was selectively extracted from the verified 1.28 GB gzip archive, which is retained locally. All 68 target files were audited before training.



The same Small/Medium/Strong pool is used on both datasets: deepseek-v3.1-terminus, deepseek-r1-0528, gpt-5. Selection uses only frozen training-partition outcomes, exact public catalog prices, increasing average correctness and measured cost on each training dataset, >=90% coverage, and >=5 training examples per resolved class. Alternatives and selection scores are saved. See model_selection.md for price provenance and limitations.



Requests are aligned by SHA256 of whitespace-normalized complete request text. Local indices are checked but never used alone as join keys. origin_query is preferred; coding starter code is recovered from the formatted prompt if present. Generated responses, answers, scores, costs and model IDs are excluded from predictive features.



Easy = Small succeeds; Medium = Small fails and Medium succeeds; Hard = only Strong succeeds. Nonmonotonic success is preserved. Missing scores are excluded separately from failure. All-fail requests remain Unresolved and are excluded from three-class training/metrics, while remaining in routing evaluation.



Question partitions are frozen before selecting the pool: seed 42, 70/15/15 group shuffle. Connected components of >=.95 character-5gram cosine similarity stay together; the grouping uses a fixed hashing vectorizer without outcomes. No label stratification is used because labels depend on the later training-only pool selection. Realized fractions can differ due to group sizes. Official test splits contain no suitable independent training split, so the official test collection is repartitioned. SimpleQA subset_500 runs are audited but not used as independent training data.



All methods use identical resolved training/validation/test rows within each dataset. Predictive TF-IDF fits training requests only, word unigrams/bigrams, sublinear term frequency, at most 40,000 features. Logistic regression and LinearSVC tune C in {0.1,1,10} on validation macro F1; ties prefer the earlier/lower C. Models are not refitted on validation. Majority and log prompt-length features supply reference baselines. No test rebalance is performed.



DistilBERT uses the pinned distilbert-base-uncased checkpoint, three classes, 3 epochs, AdamW at 2e-5, effective batch 16, CUDA FP16 when available, and validation macro-F1 checkpoint selection. Sequence length uses training lengths only: shortest of 128/256/512 retaining >=95%, otherwise 512. GPU OOM retries reduce physical batches and enable gradient checkpointing; actual settings and any failures are recorded.



## Dataset and label results



| dataset | partition | label | count |
| --- | --- | --- | --- |
| simpleqa | train | Easy | 733 |
| simpleqa | train | Medium | 322 |
| simpleqa | train | Hard | 655 |
| simpleqa | train | Unresolved | 1315 |
| simpleqa | validation | Easy | 153 |
| simpleqa | validation | Medium | 73 |
| simpleqa | validation | Hard | 142 |
| simpleqa | validation | Unresolved | 278 |
| simpleqa | test | Easy | 172 |
| simpleqa | test | Medium | 66 |
| simpleqa | test | Hard | 128 |
| simpleqa | test | Unresolved | 289 |
| livecodebench | train | Easy | 493 |
| livecodebench | train | Medium | 111 |
| livecodebench | train | Hard | 70 |
| livecodebench | train | Unresolved | 63 |
| livecodebench | validation | Easy | 113 |
| livecodebench | validation | Medium | 19 |
| livecodebench | validation | Hard | 9 |
| livecodebench | validation | Unresolved | 17 |
| livecodebench | test | Easy | 104 |
| livecodebench | test | Medium | 24 |
| livecodebench | test | Hard | 11 |
| livecodebench | test | Unresolved | 21 |



Audit diagnostics:



```json
{
  "alignment": [
    {
      "dataset": "simpleqa",
      "indices_with_multiple_texts": 0,
      "unique_requests_union": 4326,
      "models": 13
    },
    {
      "dataset": "livecodebench",
      "indices_with_multiple_texts": 0,
      "unique_requests_union": 1055,
      "models": 13
    }
  ],
  "labeling": [
    {
      "dataset": "simpleqa",
      "union": 4326,
      "complete": 4326,
      "excluded_missing_or_ambiguous": 0,
      "unresolved": 1882,
      "unresolved_rate": 0.4350439204808137,
      "nonmonotonic": 605,
      "actual_cost_order_violations": 76
    },
    {
      "dataset": "livecodebench",
      "union": 1055,
      "complete": 1055,
      "excluded_missing_or_ambiguous": 0,
      "unresolved": 101,
      "unresolved_rate": 0.09573459715639811,
      "nonmonotonic": 59,
      "actual_cost_order_violations": 384
    }
  ],
  "splitting": "Seed 42, 70/15/15 group shuffle on union requests before pool selection. Unstratified intentionally: labels do not exist until training-only pool selection. Group sizes may alter fractions. No label resampling. All methods use the same saved rows.",
  "leakage": "Complete request hashes unique; connected near-duplicate components disjoint across partitions. Selection uses training outcomes only. Held-out metrics are reported only after model fitting."
}
```



The paper's >400K instances, 21 datasets, and 33 models concern the full benchmark. This two-dataset audit includes 29 distinct SimpleQA model/split runs (500 or 4,326 records) and 38 LiveCodeBench runs (1,055 records). The file-level summary includes duplicate/latest-run handling and a scoreless file; advertised totals must not be interpreted as complete three-model question coverage. The selected pool has complete coverage of both full test collections.



## Classification results



Metrics below concern only resolved test requests. Percentile 95% confidence intervals use 1,000 question-level bootstrap resamples, seed 42, fixed trained predictions. They do not capture training-seed variance, label noise, or model-pool selection uncertainty. Rare classes can be absent from individual bootstrap resamples; macro F1 always includes all three classes with zero undefined scores.



### simpleqa



| method | test_n | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | macro_f1_ci_low | macro_f1_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| majority | 366 | 0.46995 | 0.15665 | 0.33333 | 0.21314 | 0.30049 | 0.19653 | 0.22782 |
| length | 366 | 0.48907 | 0.31925 | 0.35623 | 0.27561 | 0.36726 | 0.24335 | 0.30712 |
| logistic | 366 | 0.40164 | 0.33592 | 0.33309 | 0.32492 | 0.38392 | 0.27997 | 0.37209 |
| svm | 366 | 0.39617 | 0.32479 | 0.32855 | 0.32117 | 0.38113 | 0.27741 | 0.36665 |
| distilbert | 366 | 0.45355 | 0.29682 | 0.36101 | 0.32553 | 0.40716 | 0.28738 | 0.35761 |



Highest observed learned-model macro F1 is 0.3255 (distilbert); majority is 0.2131. This descriptive ranking is not a supported claim of statistical superiority.



### livecodebench



| method | test_n | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | macro_f1_ci_low | macro_f1_ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| majority | 139 | 0.7482 | 0.2494 | 0.33333 | 0.28532 | 0.64044 | 0.26896 | 0.3004 |
| length | 139 | 0.73381 | 0.24818 | 0.32692 | 0.28216 | 0.63333 | 0.26551 | 0.29748 |
| logistic | 139 | 0.74101 | 0.25245 | 0.33013 | 0.28611 | 0.64221 | 0.27011 | 0.30133 |
| svm | 139 | 0.74101 | 0.3834 | 0.36218 | 0.34862 | 0.67461 | 0.28921 | 0.41987 |
| distilbert | 139 | 0.7482 | 0.2494 | 0.33333 | 0.28532 | 0.64044 | 0.26896 | 0.3004 |



Highest observed learned-model macro F1 is 0.3486 (svm); majority is 0.2853. This descriptive ranking is not a supported claim of statistical superiority.



simpleqa Hard recall: logistic 38.3%; svm 37.5%; distilbert 46.1%.



livecodebench Hard recall: logistic 0.0%; svm 0.0%; distilbert 0.0%.



simpleqa DistilBERT route counts across all test requests, including unresolved: Easy=383, Medium=0, Hard=272. Minority-class recall and these counts expose collapse toward dominant tiers that overall accuracy can conceal.



livecodebench DistilBERT route counts across all test requests, including unresolved: Easy=160, Medium=0, Hard=0. Minority-class recall and these counts expose collapse toward dominant tiers that overall accuracy can conceal.



Per-class precision, recall, F1 and supports: per_class_results.csv. Count matrices and figures: confusion_*.csv/png. Summary: classification_comparison.png.



### Error analysis



Underestimation selects a lower tier than the label; overestimation selects a higher one. Tier errors do not necessarily imply an incorrect answer or higher realized bill because outcomes and request costs are nonmonotonic. The following counts are computed directly from resolved test confusion matrices.



| dataset | method | Hard→Easy | Hard→Medium | Medium→Easy | Easy→Hard |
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



Reproducible SVM Hard→Easy example (simpleqa, `9303a45595e924faaf5d6c01e76e487b93b1f457a06fb8dac846baae4dba6360`), request excerpt (up to 600 characters; full request in JSON):



> Which Bard subclass was included in the 2022 Expert Classes Unearthed Arcana for Dungeons & Dragons?



Reproducible SVM Hard→Easy example (livecodebench, `a4a8b0fd387ca27f42ae2bbf4811c07335af23438976d9b01a232f35f470c60b`), request excerpt (up to 600 characters; full request in JSON):



> There are N squares arranged in a row, labeled 1, 2, \ldots, N from left to right. You are given M pairs of integers (L_1, R_1), \ldots, (L_M, R_M). A square j is defined to be bad if and only if there exists some i such that L_i \leq j \leq R_i. Determine whether you can move from square 1 to square N by repeatedly performing the following action:  - Let your current square be x. Choose an integer i that satisfies all of the following conditions, and move to square x + i. - A \leq i \leq B - x + i \leq N - Square x + i is not bad.  Input  The input is given from Standard Input in the followin



misclassified_requests.json contains up to three requests for each listed error type, sampled with seed 42 per dataset/method, with request hash and labels but no answers. Easy/Hard failures may reflect factual topic overlap or coding problem complexity that the request representation does not capture; this is a hypothesis, not a manual validation finding. No additional judge or blinded validation was run.



### Predictor overhead



| dataset | method | training_seconds | serialized_bytes | training_peak_rss_mib | single_request_median_ms | single_request_p95_ms | batch_amortized_ms | inference_peak_rss_mib |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| simpleqa | majority | 0.12371 | 985 | 173.22 | 0.0941 | 0.16294 | 0.0183 | 172.97 |
| simpleqa | length | 0.25024 | 1809 | 173.69 | 0.61455 | 1.2053 | 0.01844 | 178.52 |
| simpleqa | logistic | 2.8149 | 1395812 | 202.21 | 1.0095 | 1.4616 | 0.041296 | 186.32 |
| simpleqa | svm | 0.66337 | 1395680 | 186.68 | 0.94945 | 1.4995 | 0.033642 | 191.76 |
| simpleqa | distilbert | 87.486 | 268548323 | 2036.5 | 10.816 | 17.616 | 2.7496 | 1227.4 |
| livecodebench | majority | 0.17253 | 985 | 188.69 | 0.2749 | 0.60575 | 0.17088 | 1232.3 |
| livecodebench | length | 0.6501 | 1809 | 187.74 | 0.53985 | 0.84091 | 0.17852 | 1234 |
| livecodebench | logistic | 4.6218 | 2580820 | 227.49 | 1.2876 | 2.132 | 0.38522 | 1238.2 |
| livecodebench | svm | 1.9015 | 2580704 | 200.16 | 1.5541 | 2.4843 | 0.51691 | 1245.2 |
| livecodebench | distilbert | 64.994 | 268548323 | 2116.5 | 17.648 | 22.82 | 17.457 | 1254.4 |



Training time includes candidate fits/validation for classical models and all epochs/validation/checkpoint writes for DistilBERT; it excludes first imports and downloads. Serialized bytes are disk footprint, while sampled process RSS includes the interpreter and loaded libraries; RSS is not model-only resident memory. RSS sampled every 50 ms can miss brief peaks. Neural GPU peak allocated/reserved memory appears in model metadata and distilbert_status_*.json. Inference includes text feature extraction/tokenization, CUDA transfer and synchronized execution. Median and p95 use up to the first 100 test requests; batch time averages five full-test passes. These are machine-specific measurements, not deployment guarantees.



## Routing simulation



Each route uses its request's actual stored outcome and cost. All complete test requests, including Unresolved, are evaluated. Under/over-routing frequencies are conditional on resolved requests because unresolved requests have no successful tier. Majority uses resolved training labels; random routing is one seeded realization. The oracle uses final evaluation information unavailable at deployment and is only theoretical. It chooses the actual cheapest successful selected model; for all-fail requests it pays the cheapest recorded bill and still receives zero correctness. There is no artificial success or free unresolved request.



### simpleqa



| strategy | test_n | total_cost_usd | correct_answer_rate | average_cost_usd | cost_per_correct_usd | savings_vs_strong | quality_delta_vs_strong | under_routing_resolved | over_routing_resolved | nondominated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always_small | 655 | 0.12127 | 0.2626 | 0.00018515 | 0.00070506 | 0.98535 | -0.21374 | 0.53005 | 0 | True |
| always_medium | 655 | 0.89129 | 0.27634 | 0.0013607 | 0.0049242 | 0.89229 | -0.2 | 0.34973 | 0.46995 | True |
| always_strong | 655 | 8.2752 | 0.47634 | 0.012634 | 0.026523 | 0 | 0 | 0 | 0.65027 | False |
| random | 655 | 3.1588 | 0.32977 | 0.0048226 | 0.014624 | 0.61828 | -0.14656 | 0.31967 | 0.37705 | False |
| majority | 655 | 0.12127 | 0.2626 | 0.00018515 | 0.00070506 | 0.98535 | -0.21374 | 0.53005 | 0 | True |
| oracle | 655 | 1.5583 | 0.55878 | 0.0023791 | 0.0042576 | 0.81169 | 0.082443 | 0 | 0 | True |
| length | 655 | 0.96282 | 0.28855 | 0.00147 | 0.0050943 | 0.88365 | -0.18779 | 0.46721 | 0.043716 | True |
| logistic | 655 | 4.0144 | 0.35267 | 0.0061288 | 0.017378 | 0.51489 | -0.12366 | 0.29781 | 0.30055 | False |
| svm | 655 | 3.9188 | 0.35115 | 0.005983 | 0.017038 | 0.52644 | -0.12519 | 0.30055 | 0.30328 | False |
| distilbert | 655 | 3.4726 | 0.35267 | 0.0053017 | 0.015033 | 0.58036 | -0.12366 | 0.30874 | 0.2377 | False |



Nondominated strategies in the observed sample: always_small, always_medium, majority, oracle, length.



Observed frontier excluding the privileged oracle: always_small, always_medium, always_strong, random, majority, length, distilbert.



logistic: recorded inference savings 51.5%, correctness change -12.37 percentage points versus Always Strong (paired 95% bootstrap interval -15.88 to -9.01 points).



svm: recorded inference savings 52.6%, correctness change -12.52 percentage points versus Always Strong (paired 95% bootstrap interval -16.03 to -9.31 points).



distilbert: recorded inference savings 58.0%, correctness change -12.37 percentage points versus Always Strong (paired 95% bootstrap interval -15.73 to -9.31 points).



### livecodebench



| strategy | test_n | total_cost_usd | correct_answer_rate | average_cost_usd | cost_per_correct_usd | savings_vs_strong | quality_delta_vs_strong | under_routing_resolved | over_routing_resolved | nondominated |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| always_small | 160 | 0.17706 | 0.65 | 0.0011067 | 0.0017025 | 0.98009 | -0.1625 | 0.2518 | 0 | True |
| always_medium | 160 | 4.5844 | 0.76875 | 0.028653 | 0.037272 | 0.48444 | -0.04375 | 0.079137 | 0.7482 | False |
| always_strong | 160 | 8.8922 | 0.8125 | 0.055576 | 0.068401 | 0 | 0 | 0 | 0.92086 | False |
| random | 160 | 3.9969 | 0.75 | 0.02498 | 0.033307 | 0.55052 | -0.0625 | 0.093525 | 0.61151 | False |
| majority | 160 | 0.17706 | 0.65 | 0.0011067 | 0.0017025 | 0.98009 | -0.1625 | 0.2518 | 0 | True |
| oracle | 160 | 2.245 | 0.86875 | 0.014031 | 0.016151 | 0.74753 | 0.05625 | 0 | 0.071942 | True |
| length | 160 | 0.24822 | 0.65 | 0.0015514 | 0.0023867 | 0.97209 | -0.1625 | 0.2518 | 0.014388 | False |
| logistic | 160 | 0.27625 | 0.65 | 0.0017266 | 0.0026563 | 0.96893 | -0.1625 | 0.2518 | 0.0071942 | False |
| svm | 160 | 0.75194 | 0.66875 | 0.0046996 | 0.0070274 | 0.91544 | -0.14375 | 0.22302 | 0.035971 | True |
| distilbert | 160 | 0.17706 | 0.65 | 0.0011067 | 0.0017025 | 0.98009 | -0.1625 | 0.2518 | 0 | True |



Nondominated strategies in the observed sample: always_small, majority, oracle, svm, distilbert.



Observed frontier excluding the privileged oracle: always_small, always_medium, always_strong, random, majority, svm, distilbert.



logistic: recorded inference savings 96.9%, correctness change -16.25 percentage points versus Always Strong (paired 95% bootstrap interval -24.38 to -8.75 points).



svm: recorded inference savings 91.5%, correctness change -14.38 percentage points versus Always Strong (paired 95% bootstrap interval -21.88 to -7.50 points).



distilbert: recorded inference savings 98.0%, correctness change -16.25 percentage points versus Always Strong (paired 95% bootstrap interval -24.38 to -8.75 points).



Every learned router has lower observed correctness than Always Strong on both datasets. This run does not demonstrate quality-preserving savings.



routing_results.csv includes quality intervals and paired question-bootstrap intervals for quality differences and savings versus Always Strong. They condition on the saved pool, outcomes, and route choices. quality_vs_cost.png shows recorded LLM costs alone; ties can produce multiple identical frontier strategies.



Predictor time/memory is reported separately. No precise monetary GPU cost is asserted. overhead_sensitivity.csv adds hypothetical predictor charges of $0, $0.000001, $0.00001, $0.0001, and $0.001 per request, with break-even charges against Always Strong. These are scenarios, not measured electricity or hardware costs. LLM inference latency is unavailable in comparable per-question form here, so no end-to-end latency advantage is claimed.



## Token length and truncation



| dataset | partition | n | median | p90 | p95 | max | truncated_at_128 | truncated_at_256 | truncated_at_512 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| simpleqa | all | 4326 | 22 | 35 | 41 | 96 | 0 | 0 | 0 |
| simpleqa | train | 3025 | 22 | 35 | 41.8 | 96 | 0 | 0 | 0 |
| simpleqa | validation | 646 | 22 | 35 | 39 | 72 | 0 | 0 | 0 |
| simpleqa | test | 655 | 22 | 34 | 40 | 78 | 0 | 0 | 0 |



{
  "selected_max_length": 128,
  "selection": "Shortest of 128/256/512 with <=5% training truncation, otherwise 512. Fixed before training.",
  "coding_limitation": "At 512, longer requests retain only the beginning. Full statements remain in the classical input. Any remaining truncation is a material neural-model limitation, not silently discarded."
}



| dataset | partition | n | median | p90 | p95 | max | truncated_at_128 | truncated_at_256 | truncated_at_512 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| livecodebench | all | 1055 | 413 | 684.2 | 817.5 | 1533 | 0.99526 | 0.85877 | 0.31374 |
| livecodebench | train | 737 | 410 | 685.4 | 818.2 | 1533 | 0.99457 | 0.85482 | 0.29986 |
| livecodebench | validation | 158 | 416.5 | 657.9 | 828.1 | 1415 | 0.99367 | 0.86076 | 0.35443 |
| livecodebench | test | 160 | 418 | 701.4 | 779.45 | 1118 | 1 | 0.875 | 0.3375 |



{
  "selected_max_length": 512,
  "selection": "Shortest of 128/256/512 with <=5% training truncation, otherwise 512. Fixed before training.",
  "coding_limitation": "At 512, longer requests retain only the beginning. Full statements remain in the classical input. Any remaining truncation is a material neural-model limitation, not silently discarded."
}



Long coding requests can lose constraints and examples at 512 tokens. This limits comparability with full-input TF-IDF. A later sliding-window, long-context, or hierarchical experiment is needed; the present PoC does not silently treat truncation as harmless.



## Scientific validity checks



1. Exact request hashes and near-duplicate components are disjoint across partitions; real-split invariant tests enforce this. Near-duplicate grouping is heuristic and may miss paraphrases.

2. File model/dataset/split metadata is checked against paths; alignment uses consistent request text, with local-index diagnostics.

3. Null evaluations, ambiguous duplicate outcomes, and unavailable costs are excluded separately. Binary failure remains a valid observed result.

4. Nonmonotonic success counts and realized cost-order reversals are explicitly saved; tier labels and actual-cost oracle are distinguished.

5. Class supports and majority references expose imbalance; no test resampling or class reweighting is used.

6. SimpleQA's LLM grader and LiveCodeBench's all-tests execution have different error modes. Scores are noisy benchmark evidence, not perfectly reliable truth. The collector turns grader parse failures into a non-correct category; the code evaluator's empty-test/decode behavior also warrants later validation.

7. Token lengths and 128/256/512 truncation rates are recorded per dataset/partition, with training-only length selection.

8. Pool search uses only training correctness; the audit nevertheless exposes overall descriptive results. This is transparent exploratory work, not a preregistered confirmatory study.

9. All classifiers use identical saved resolved examples, and routing includes identical complete test requests. Classical and neural representations have different input limits. The oracle has privileged outcomes.

10. Data/model revisions, hashes, fixed seeds, dependencies, checkpoints, prediction IDs and logs support rerunning. Single-seed training and hardware nondeterminism limit exact replication.



Automated tests cover label assignment, strict scores/costs, text-based alignment, duplicate conflicts, starter code retention, deterministic grouped splitting, per-question costs, unresolved oracle behavior, and saved real-split invariants. See tests_output.txt for the actual test execution status.



## Discussion and limitations



Request-only classification is technically executable on this laptop and can be evaluated without paid inference. The empirical task is difficult: recorded success depends on the selected models, stochastic responses, factual knowledge or coding execution, and evaluation noise. A classifier may achieve high accuracy by predicting the dominant tier while failing to identify scarce Hard requests; macro F1, per-class recall and under-routing counts are therefore essential.



Classification is conditional on at least one model succeeding. Deployment inputs do not reveal that condition, so unresolved requests create distribution mismatch. The full-test routing tables, rather than resolved-only classifier accuracy, are the relevant evidence for cost/quality behavior. Cheaper routing can save money while reducing correctness; a savings figure alone is not a favorable routing result.



Historical recorded costs include varying generation lengths and provider behavior, not a universal pricing equation. Current public prices serve only transparent tier selection; they do not reconstruct historical bills. Selected tier order holds for mean training costs, not every request. More costly choices can fail where cheaper choices succeed. A single benchmark response per model/question does not establish the minimum model that would always succeed.



The two tasks cover factual QA and programming, not arbitrary production traffic. Coding has few Hard test examples, potentially broad intervals and substantial truncation. No multi-seed neural study, alternative-pool rerun, original LLM re-evaluation, human validation, or out-of-distribution deployment evaluation was performed. Hybrid LLM and RouteLLM motivate cost-aware classification; their complete algorithms are not reproduced.



## Conclusion



This PoC provides a reproducible experiment and real feasibility evidence for continuing the thesis. It does not establish a universally reliable minimum-capability predictor or a quality-preserving cost advantage. The measured trade-offs should guide the next study: validate score reliability, repeat training seeds, test alternative frozen model pools, improve long coding representations, and define an acceptable quality-loss budget before choosing a router.



## Reproduction



From llm-capability-poc in PowerShell, after the documented .venv setup:



```powershell
.\scripts\run_pipeline.ps1 -PrepareData
```



With data already prepared: `.\scripts\run_pipeline.ps1`. Independent phase commands and CPU fallback are documented in README.md. All status, measured CSV tables, figures and metadata live under results/; fitted artifacts live under models/.



## References



- LLMRouterBench official repository: https://github.com/ynulihao/LLMRouterBench

- Official archived release: https://huggingface.co/datasets/NPULH/LLMRouterBench

- Li et al. (2026), LLMRouterBench: https://aclanthology.org/2026.findings-acl.1881/

- Hybrid LLM and RouteLLM are methodological inspiration only; see references.md for verified primary references.