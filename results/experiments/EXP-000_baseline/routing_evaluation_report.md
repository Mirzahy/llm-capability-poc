# EXP-000: baseline routing audit

Audit date: 2026-12-07. Existing recorded model outcomes and bills only; no inference or new routing experiment.

## Definitions

All complete test requests are included: 655 SimpleQA and 160 coding requests, including 289 and 21 unresolved requests respectively. Correct-answer rate is recorded success divided by all requests. Savings = 1 - router total cost / Always Strong total cost. Correctness loss in percentage points = 100 × (Always Strong correctness - router correctness); negative values indicate an improvement. Hard-to-Easy counts refer only to resolved Hard labels; fixed/random/oracle rows show the analogous tier choice, not a learned classification error.

| dataset | strategy | test_n | total_cost_usd | correct_answer_rate | savings_vs_strong | correctness_loss_vs_strong_pp | hard_to_easy | single_request_median_ms |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| simpleqa | always_small | 655 | 0.121271 | 0.262595 | 0.985345 | 21.374 | 128 | not recorded |
| simpleqa | always_medium | 655 | 0.891286 | 0.276336 | 0.892294 | 20 | 0 | not recorded |
| simpleqa | always_strong | 655 | 8.27521 | 0.476336 | 0 | 0 | 0 | not recorded |
| simpleqa | random | 655 | 3.15881 | 0.329771 | 0.618281 | 14.6565 | 49 | not recorded |
| simpleqa | majority | 655 | 0.121271 | 0.262595 | 0.985345 | 21.374 | 128 | 0.0941 |
| simpleqa | oracle | 655 | 1.55829 | 0.558779 | 0.811692 | -8.24427 | 0 | not recorded |
| simpleqa | length | 655 | 0.962825 | 0.28855 | 0.88365 | 18.7786 | 114 | 0.61455 |
| simpleqa | logistic | 655 | 4.01438 | 0.352672 | 0.514891 | 12.3664 | 69 | 1.0095 |
| simpleqa | svm | 655 | 3.91884 | 0.351145 | 0.526437 | 12.5191 | 66 | 0.94945 |
| simpleqa | distilbert | 655 | 3.47259 | 0.352672 | 0.580363 | 12.3664 | 69 | 10.8159 |
| livecodebench | always_small | 160 | 0.177065 | 0.65 | 0.980088 | 16.25 | 11 | not recorded |
| livecodebench | always_medium | 160 | 4.58443 | 0.76875 | 0.484442 | 4.375 | 0 | not recorded |
| livecodebench | always_strong | 160 | 8.89217 | 0.8125 | 0 | 0 | 0 | not recorded |
| livecodebench | random | 160 | 3.99687 | 0.75 | 0.550518 | 6.25 | 4 | not recorded |
| livecodebench | majority | 160 | 0.177065 | 0.65 | 0.980088 | 16.25 | 11 | 0.2749 |
| livecodebench | oracle | 160 | 2.24499 | 0.86875 | 0.747531 | -5.625 | 0 | not recorded |
| livecodebench | length | 160 | 0.248219 | 0.65 | 0.972086 | 16.25 | 11 | 0.53985 |
| livecodebench | logistic | 160 | 0.276254 | 0.65 | 0.968933 | 16.25 | 9 | 1.28755 |
| livecodebench | svm | 160 | 0.751936 | 0.66875 | 0.915438 | 14.375 | 9 | 1.5541 |
| livecodebench | distilbert | 160 | 0.177065 | 0.65 | 0.980088 | 16.25 | 11 | 17.6477 |

## Verification and provenance

100 routing metric checks; 0 mismatches. routing_verification.csv compares saved numbers against independent sums of existing per-question outcomes/costs. No prediction time was remeasured.

Classifier routes are taken from saved test predictions. Constant routes and the existing actual-cost oracle are independently reconstructed only for verification. The random routing choice vector was not saved, so its original documented default_rng(42) sequence is reconstructed; this is weaker provenance than an independently saved vector. No seed is tuned or changed.

The oracle uses evaluation outcomes unavailable at deployment and is theoretical. It chooses the cheapest actual successful bill; if every model fails, it pays the cheapest recorded bill and receives zero success. All unresolved success totals remain zero. Fixed-tier labels differ from the actual-cost oracle on some requests.

## Predictor overhead

| dataset | strategy | single_request_median_ms | batch_amortized_ms | inference_peak_rss_mib |
| --- | --- | --- | --- | --- |
| simpleqa | always_small | not recorded | not recorded | not recorded |
| simpleqa | always_medium | not recorded | not recorded | not recorded |
| simpleqa | always_strong | not recorded | not recorded | not recorded |
| simpleqa | random | not recorded | not recorded | not recorded |
| simpleqa | majority | 0.0941 | 0.0183002 | 172.973 |
| simpleqa | oracle | not recorded | not recorded | not recorded |
| simpleqa | length | 0.61455 | 0.0184403 | 178.516 |
| simpleqa | logistic | 1.0095 | 0.0412959 | 186.324 |
| simpleqa | svm | 0.94945 | 0.033642 | 191.762 |
| simpleqa | distilbert | 10.8159 | 2.74959 | 1227.44 |
| livecodebench | always_small | not recorded | not recorded | not recorded |
| livecodebench | always_medium | not recorded | not recorded | not recorded |
| livecodebench | always_strong | not recorded | not recorded | not recorded |
| livecodebench | random | not recorded | not recorded | not recorded |
| livecodebench | majority | 0.2749 | 0.170879 | 1232.28 |
| livecodebench | oracle | not recorded | not recorded | not recorded |
| livecodebench | length | 0.53985 | 0.178521 | 1234.03 |
| livecodebench | logistic | 1.28755 | 0.385216 | 1238.2 |
| livecodebench | svm | 1.5541 | 0.516907 | 1245.18 |
| livecodebench | distilbert | 17.6477 | 17.457 | 1254.41 |

Only existing classifier overhead measurements are available. Missing overhead for fixed policies/oracle/random is not assumed to be measured zero. CPU RSS includes libraries and prior process state, not just the model. Neural VRAM measurements and all original overhead CSVs are preserved. There is no justified measured dollar predictor charge; existing overhead_sensitivity.csv provides hypothetical per-request charges, not actual GPU/electricity prices.

## Interpretation

Every learned router reduces recorded LLM cost and also has lower observed correctness than Always Strong on both datasets. This baseline does not establish quality-preserving cost savings. The original confidence intervals, nondominance flags and plots remain preserved in evidence/results/. Those intervals are conditional on the saved pool, one set of model outputs and one training seed.
