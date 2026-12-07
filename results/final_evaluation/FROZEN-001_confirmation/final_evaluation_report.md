# FROZEN-001 — Frozen final confirmation

Protocol FINAL-PROTOCOL-v1, sealed manifest `b2d8d31d78383c8be40312d3be124ea39ea298b5ab304c6d5536f399937212a0`. One separately authorized execution. All ten main checkpoints, two saved majority references and six constant controls were retained; no fitting, new LLM generation, paid API call, policy adaptation or seed selection occurred.

**The test partition was previously exposed in EXP-000.** Subsequent development was informed partly by its weaknesses. This is a disclosed frozen confirmation on the existing partition, not pristine independent validation. Sealing does not repair earlier exposure, validation reuse or held-out-availability conditioning in model-pool eligibility.

The fixed routing pool is deepseek-v3.1-terminus / deepseek-r1-0528 / gpt-5. The target remains minimum observed successful fixed tier. Classifier input is request text only; routing decisions use original class argmax and the sealed mapping. Unresolved requests are excluded only from classification and remain failures with selected costs in routing.

## simpleqa: primary as-recorded confirmation

Classification n=366; routing n=655. Highest measured fitted-candidate Macro F1: Original DistilBERT (0.325525). This descriptive ranking does not select a seed or establish superiority.

| Method | Accuracy | Macro precision | Macro recall | Macro F1 | 95% conditional F1 interval | Weighted F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.401639 | 0.335921 | 0.333089 | 0.324919 | [0.278361, 0.371260] | 0.383916 |
| Linear SVM | 0.396175 | 0.324793 | 0.328547 | 0.321172 | [0.275470, 0.366623] | 0.381127 |
| Original DistilBERT | 0.453552 | 0.296824 | 0.361010 | 0.325525 | [0.289897, 0.359939] | 0.407164 |
| Saved majority | 0.469945 | 0.156648 | 0.333333 | 0.213135 | [0.196477, 0.228228] | 0.300486 |
| Always small | 0.469945 | 0.156648 | 0.333333 | 0.213135 | [0.196477, 0.228228] | 0.300486 |
| Always medium | 0.180328 | 0.060109 | 0.333333 | 0.101852 | [0.082344, 0.120664] | 0.055100 |
| Always strong | 0.349727 | 0.116576 | 0.333333 | 0.172740 | [0.154472, 0.190476] | 0.181235 |

Saved majority and constant-vector classification rows are descriptive sanity controls, not additional trained candidate selection.

| Method | Class | Support | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | Easy | 172 | 0.484375 | 0.540698 | 0.510989 |
| Logistic Regression | Medium | 66 | 0.192308 | 0.075758 | 0.108696 |
| Logistic Regression | Hard | 128 | 0.331081 | 0.382812 | 0.355072 |
| Linear SVM | Easy | 172 | 0.489362 | 0.534884 | 0.511111 |
| Linear SVM | Medium | 66 | 0.156250 | 0.075758 | 0.102041 |
| Linear SVM | Hard | 128 | 0.328767 | 0.375000 | 0.350365 |
| Original DistilBERT | Easy | 172 | 0.486364 | 0.622093 | 0.545918 |
| Original DistilBERT | Medium | 66 | 0.000000 | 0.000000 | 0.000000 |
| Original DistilBERT | Hard | 128 | 0.404110 | 0.460938 | 0.430657 |
| Saved majority | Easy | 172 | 0.469945 | 1.000000 | 0.639405 |
| Saved majority | Medium | 66 | 0.000000 | 0.000000 | 0.000000 |
| Saved majority | Hard | 128 | 0.000000 | 0.000000 | 0.000000 |
| Always small | Easy | 172 | 0.469945 | 1.000000 | 0.639405 |
| Always small | Medium | 66 | 0.000000 | 0.000000 | 0.000000 |
| Always small | Hard | 128 | 0.000000 | 0.000000 | 0.000000 |
| Always medium | Easy | 172 | 0.000000 | 0.000000 | 0.000000 |
| Always medium | Medium | 66 | 0.180328 | 1.000000 | 0.305556 |
| Always medium | Hard | 128 | 0.000000 | 0.000000 | 0.000000 |
| Always strong | Easy | 172 | 0.000000 | 0.000000 | 0.000000 |
| Always strong | Medium | 66 | 0.000000 | 0.000000 | 0.000000 |
| Always strong | Hard | 128 | 0.349727 | 1.000000 | 0.518219 |

| Method | Resolved predicted E/M/H | All-complete chosen E/M/H | Hard→Easy | Medium→Easy | Under / over resolved n |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | [192, 26, 148] | [322, 48, 285] | 69 | 30 | 109 / 110 |
| Linear SVM | [188, 32, 146] | [316, 60, 279] | 66 | 30 | 110 / 111 |
| Original DistilBERT | [220, 0, 146] | [383, 0, 272] | 69 | 44 | 113 / 87 |
| Saved majority | [366, 0, 0] | [655, 0, 0] | 128 | 66 | 194 / 0 |
| Always small | [366, 0, 0] | [655, 0, 0] | 128 | 66 | 194 / 0 |
| Always medium | [0, 366, 0] | [0, 655, 0] | 0 | 0 | 128 / 172 |
| Always strong | [0, 0, 366] | [0, 0, 655] | 0 | 0 | 0 / 238 |

| Method | Correct / N | Correct % | Total USD | Average USD | USD / correct | Savings vs Strong % | Correctness loss pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 231 / 655 | 35.267176 | 4.014375 | 0.006129 | 0.017378 | 51.489149 | 12.366412 |
| Linear SVM | 230 / 655 | 35.114504 | 3.918836 | 0.005983 | 0.017038 | 52.643670 | 12.519084 |
| Original DistilBERT | 231 / 655 | 35.267176 | 3.472588 | 0.005302 | 0.015033 | 58.036263 | 12.366412 |
| Saved majority | 172 / 655 | 26.259542 | 0.121271 | 0.000185 | 0.000705 | 98.534529 | 21.374046 |
| Always small | 172 / 655 | 26.259542 | 0.121271 | 0.000185 | 0.000705 | 98.534529 | 21.374046 |
| Always medium | 181 / 655 | 27.633588 | 0.891286 | 0.001361 | 0.004924 | 89.229442 | 20.000000 |
| Always strong | 312 / 655 | 47.633588 | 8.275211 | 0.012634 | 0.026523 | 0.000000 | 0.000000 |

Negative correctness loss denotes higher recorded correctness than Always Strong. Savings use the same complete-request population. Bills exclude unmonetized classifier, judging and execution overhead.

| Method | Empirical nondominated | Constant dominators |
| --- | --- | --- |
| Logistic Regression | False | None |
| Linear SVM | False | None |
| Original DistilBERT | True | None |
| Saved majority | True | None |
| Always small | True | None |
| Always medium | True | None |
| Always strong | True | None |

Dominance is descriptive for observed cost and correctness; pointwise intervals do not establish frontier membership in new populations. More powerful selections, higher F1 and lower cost per correct answer are distinct conclusions.

Fitted candidates dominated by at least one constant router: none on these observed requests.

### Confusion matrices (true rows; predicted columns)

**Logistic Regression**

| True / Predicted | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 93 | 11 | 68 |
| Medium | 30 | 5 | 31 |
| Hard | 69 | 10 | 49 |

**Linear SVM**

| True / Predicted | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 92 | 13 | 67 |
| Medium | 30 | 5 | 31 |
| Hard | 66 | 14 | 48 |

**Original DistilBERT**

| True / Predicted | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 107 | 0 | 65 |
| Medium | 44 | 0 | 22 |
| Hard | 69 | 0 | 59 |

**Saved majority**

| True / Predicted | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 172 | 0 | 0 |
| Medium | 66 | 0 | 0 |
| Hard | 128 | 0 | 0 |

**Always small**

| True / Predicted | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 172 | 0 | 0 |
| Medium | 66 | 0 | 0 |
| Hard | 128 | 0 | 0 |

**Always medium**

| True / Predicted | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 0 | 172 | 0 |
| Medium | 0 | 66 | 0 |
| Hard | 0 | 128 | 0 |

**Always strong**

| True / Predicted | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 0 | 0 | 172 |
| Medium | 0 | 0 | 66 |
| Hard | 0 | 0 | 128 |

## livecodebench: primary as-recorded confirmation

Classification n=139; routing n=160. Highest measured fitted-candidate Macro F1: Weighted DistilBERT seed 123 (0.392233). This descriptive ranking does not select a seed or establish superiority.

| Method | Accuracy | Macro precision | Macro recall | Macro F1 | 95% conditional F1 interval | Weighted F1 |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.741007 | 0.252451 | 0.330128 | 0.286111 | [0.269504, 0.301075] | 0.642206 |
| Linear SVM | 0.741007 | 0.383398 | 0.362179 | 0.348623 | [0.284924, 0.417038] | 0.674607 |
| Original DistilBERT | 0.748201 | 0.249400 | 0.333333 | 0.285322 | [0.268908, 0.300133] | 0.640436 |
| Weighted DistilBERT seed 7 | 0.539568 | 0.378676 | 0.402195 | 0.366471 | [0.287531, 0.447196] | 0.583477 |
| Weighted DistilBERT seed 21 | 0.482014 | 0.274585 | 0.268162 | 0.264714 | [0.218276, 0.314994] | 0.510767 |
| Weighted DistilBERT seed 42 | 0.604317 | 0.335349 | 0.333333 | 0.332727 | [0.276668, 0.390717] | 0.621269 |
| Weighted DistilBERT seed 123 | 0.690647 | 0.406746 | 0.388209 | 0.392233 | [0.310297, 0.479546] | 0.674655 |
| Saved majority | 0.748201 | 0.249400 | 0.333333 | 0.285322 | [0.268908, 0.300133] | 0.640436 |
| Always small | 0.748201 | 0.249400 | 0.333333 | 0.285322 | [0.268908, 0.300133] | 0.640436 |
| Always medium | 0.172662 | 0.057554 | 0.333333 | 0.098160 | [0.067114, 0.127341] | 0.050845 |
| Always strong | 0.079137 | 0.026379 | 0.333333 | 0.048889 | [0.023474, 0.074534] | 0.011607 |

Saved majority and constant-vector classification rows are descriptive sanity controls, not additional trained candidate selection.

| Method | Class | Support | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | Easy | 104 | 0.757353 | 0.990385 | 0.858333 |
| Logistic Regression | Medium | 24 | 0.000000 | 0.000000 | 0.000000 |
| Logistic Regression | Hard | 11 | 0.000000 | 0.000000 | 0.000000 |
| Linear SVM | Easy | 104 | 0.775194 | 0.961538 | 0.858369 |
| Linear SVM | Medium | 24 | 0.375000 | 0.125000 | 0.187500 |
| Linear SVM | Hard | 11 | 0.000000 | 0.000000 | 0.000000 |
| Original DistilBERT | Easy | 104 | 0.748201 | 1.000000 | 0.855967 |
| Original DistilBERT | Medium | 24 | 0.000000 | 0.000000 | 0.000000 |
| Original DistilBERT | Hard | 11 | 0.000000 | 0.000000 | 0.000000 |
| Weighted DistilBERT seed 7 | Easy | 104 | 0.814815 | 0.634615 | 0.713514 |
| Weighted DistilBERT seed 7 | Medium | 24 | 0.200000 | 0.208333 | 0.204082 |
| Weighted DistilBERT seed 7 | Hard | 11 | 0.121212 | 0.363636 | 0.181818 |
| Weighted DistilBERT seed 21 | Easy | 104 | 0.712644 | 0.596154 | 0.649215 |
| Weighted DistilBERT seed 21 | Medium | 24 | 0.111111 | 0.208333 | 0.144928 |
| Weighted DistilBERT seed 21 | Hard | 11 | 0.000000 | 0.000000 | 0.000000 |
| Weighted DistilBERT seed 42 | Easy | 104 | 0.812500 | 0.750000 | 0.780000 |
| Weighted DistilBERT seed 42 | Medium | 24 | 0.193548 | 0.250000 | 0.218182 |
| Weighted DistilBERT seed 42 | Hard | 11 | 0.000000 | 0.000000 | 0.000000 |
| Weighted DistilBERT seed 123 | Easy | 104 | 0.803571 | 0.865385 | 0.833333 |
| Weighted DistilBERT seed 123 | Medium | 24 | 0.333333 | 0.208333 | 0.256410 |
| Weighted DistilBERT seed 123 | Hard | 11 | 0.083333 | 0.090909 | 0.086957 |
| Saved majority | Easy | 104 | 0.748201 | 1.000000 | 0.855967 |
| Saved majority | Medium | 24 | 0.000000 | 0.000000 | 0.000000 |
| Saved majority | Hard | 11 | 0.000000 | 0.000000 | 0.000000 |
| Always small | Easy | 104 | 0.748201 | 1.000000 | 0.855967 |
| Always small | Medium | 24 | 0.000000 | 0.000000 | 0.000000 |
| Always small | Hard | 11 | 0.000000 | 0.000000 | 0.000000 |
| Always medium | Easy | 104 | 0.000000 | 0.000000 | 0.000000 |
| Always medium | Medium | 24 | 0.172662 | 1.000000 | 0.294479 |
| Always medium | Hard | 11 | 0.000000 | 0.000000 | 0.000000 |
| Always strong | Easy | 104 | 0.000000 | 0.000000 | 0.000000 |
| Always strong | Medium | 24 | 0.000000 | 0.000000 | 0.000000 |
| Always strong | Hard | 11 | 0.079137 | 1.000000 | 0.146667 |

| Method | Resolved predicted E/M/H | All-complete chosen E/M/H | Hard→Easy | Medium→Easy | Under / over resolved n |
| --- | --- | --- | --- | --- | --- |
| Logistic Regression | [136, 3, 0] | [157, 3, 0] | 9 | 24 | 35 / 1 |
| Linear SVM | [129, 8, 2] | [146, 11, 3] | 9 | 20 | 31 / 5 |
| Original DistilBERT | [139, 0, 0] | [160, 0, 0] | 11 | 24 | 35 / 0 |
| Weighted DistilBERT seed 7 | [81, 25, 33] | [86, 27, 47] | 5 | 10 | 17 / 47 |
| Weighted DistilBERT seed 21 | [87, 45, 7] | [99, 49, 12] | 7 | 18 | 29 / 43 |
| Weighted DistilBERT seed 42 | [96, 31, 12] | [102, 35, 23] | 5 | 13 | 24 / 31 |
| Weighted DistilBERT seed 123 | [112, 15, 12] | [118, 20, 22] | 6 | 16 | 26 / 17 |
| Saved majority | [139, 0, 0] | [160, 0, 0] | 11 | 24 | 35 / 0 |
| Always small | [139, 0, 0] | [160, 0, 0] | 11 | 24 | 35 / 0 |
| Always medium | [0, 139, 0] | [0, 160, 0] | 0 | 0 | 11 / 104 |
| Always strong | [0, 0, 139] | [0, 0, 160] | 0 | 0 | 0 / 128 |

| Method | Correct / N | Correct % | Total USD | Average USD | USD / correct | Savings vs Strong % | Correctness loss pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 104 / 160 | 65.000000 | 0.276254 | 0.001727 | 0.002656 | 96.893286 | 16.250000 |
| Linear SVM | 107 / 160 | 66.875000 | 0.751936 | 0.004700 | 0.007027 | 91.543839 | 14.375000 |
| Original DistilBERT | 104 / 160 | 65.000000 | 0.177065 | 0.001107 | 0.001703 | 98.008753 | 16.250000 |
| Weighted DistilBERT seed 7 | 117 / 160 | 73.125000 | 5.523937 | 0.034525 | 0.047213 | 37.878609 | 8.125000 |
| Weighted DistilBERT seed 21 | 108 / 160 | 67.500000 | 2.787605 | 0.017423 | 0.025811 | 68.651004 | 13.750000 |
| Weighted DistilBERT seed 42 | 113 / 160 | 70.625000 | 4.323929 | 0.027025 | 0.038265 | 51.373724 | 10.625000 |
| Weighted DistilBERT seed 123 | 112 / 160 | 70.000000 | 3.480732 | 0.021755 | 0.031078 | 60.856191 | 11.250000 |
| Saved majority | 104 / 160 | 65.000000 | 0.177065 | 0.001107 | 0.001703 | 98.008753 | 16.250000 |
| Always small | 104 / 160 | 65.000000 | 0.177065 | 0.001107 | 0.001703 | 98.008753 | 16.250000 |
| Always medium | 123 / 160 | 76.875000 | 4.584430 | 0.028653 | 0.037272 | 48.444169 | 4.375000 |
| Always strong | 130 / 160 | 81.250000 | 8.892166 | 0.055576 | 0.068401 | 0.000000 | 0.000000 |

Negative correctness loss denotes higher recorded correctness than Always Strong. Savings use the same complete-request population. Bills exclude unmonetized classifier, judging and execution overhead.

| Method | Empirical nondominated | Constant dominators |
| --- | --- | --- |
| Logistic Regression | False | livecodebench__always_small |
| Linear SVM | True | None |
| Original DistilBERT | True | None |
| Weighted DistilBERT seed 7 | False | livecodebench__always_medium |
| Weighted DistilBERT seed 21 | True | None |
| Weighted DistilBERT seed 42 | True | None |
| Weighted DistilBERT seed 123 | True | None |
| Saved majority | True | None |
| Always small | True | None |
| Always medium | True | None |
| Always strong | True | None |

Dominance is descriptive for observed cost and correctness; pointwise intervals do not establish frontier membership in new populations. More powerful selections, higher F1 and lower cost per correct answer are distinct conclusions.

Fitted candidates dominated by at least one constant router: Logistic Regression by livecodebench__always_small; Weighted DistilBERT seed 7 by livecodebench__always_medium.

### Confusion matrices (true rows; predicted columns)

**Logistic Regression**

| True / Predicted | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 103 | 1 | 0 |
| Medium | 24 | 0 | 0 |
| Hard | 9 | 2 | 0 |

**Linear SVM**

| True / Predicted | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 100 | 3 | 1 |
| Medium | 20 | 3 | 1 |
| Hard | 9 | 2 | 0 |

**Original DistilBERT**

| True / Predicted | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 104 | 0 | 0 |
| Medium | 24 | 0 | 0 |
| Hard | 11 | 0 | 0 |

**Weighted DistilBERT seed 7**

| True / Predicted | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 66 | 18 | 20 |
| Medium | 10 | 5 | 9 |
| Hard | 5 | 2 | 4 |

**Weighted DistilBERT seed 21**

| True / Predicted | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 62 | 36 | 6 |
| Medium | 18 | 5 | 1 |
| Hard | 7 | 4 | 0 |

**Weighted DistilBERT seed 42**

| True / Predicted | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 78 | 19 | 7 |
| Medium | 13 | 6 | 5 |
| Hard | 5 | 6 | 0 |

**Weighted DistilBERT seed 123**

| True / Predicted | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 90 | 6 | 8 |
| Medium | 16 | 5 | 3 |
| Hard | 6 | 4 | 1 |

**Saved majority**

| True / Predicted | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 104 | 0 | 0 |
| Medium | 24 | 0 | 0 |
| Hard | 11 | 0 | 0 |

**Always small**

| True / Predicted | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 104 | 0 | 0 |
| Medium | 24 | 0 | 0 |
| Hard | 11 | 0 | 0 |

**Always medium**

| True / Predicted | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 0 | 104 | 0 |
| Medium | 0 | 24 | 0 |
| Hard | 0 | 11 | 0 |

**Always strong**

| True / Predicted | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 0 | 0 | 104 |
| Medium | 0 | 0 | 24 |
| Hard | 0 | 0 | 11 |

## Four-seed results and primary P1

| Metric | Mean | Sample SD | Min | Max | Range |
| --- | --- | --- | --- | --- | --- |
| accuracy | 0.579137 | 0.089568 | 0.482014 | 0.690647 | 0.208633 |
| macro_precision | 0.348839 | 0.057559 | 0.274585 | 0.406746 | 0.132161 |
| macro_recall | 0.347975 | 0.060945 | 0.268162 | 0.402195 | 0.134033 |
| macro_f1 | 0.339036 | 0.055215 | 0.264714 | 0.392233 | 0.127519 |
| weighted_f1 | 0.597542 | 0.068889 | 0.510767 | 0.674655 | 0.163888 |
| easy_recall | 0.711538 | 0.121626 | 0.596154 | 0.865385 | 0.269231 |
| medium_recall | 0.218750 | 0.020833 | 0.208333 | 0.250000 | 0.041667 |
| hard_recall | 0.113636 | 0.172088 | 0.000000 | 0.363636 | 0.363636 |
| correct_answer_rate | 0.703125 | 0.023105 | 0.675000 | 0.731250 | 0.056250 |
| correct_n | 112.500000 | 3.696846 | 108.000000 | 117.000000 | 9.000000 |
| total_recorded_llm_cost_usd | 4.029051 | 1.178061 | 2.787605 | 5.523937 | 2.736332 |
| average_cost_usd_per_request | 0.025182 | 0.007363 | 0.017423 | 0.034525 | 0.017102 |
| cost_per_correct_usd | 0.035592 | 0.009278 | 0.025811 | 0.047213 | 0.021402 |
| savings_vs_always_strong | 0.546899 | 0.132483 | 0.378786 | 0.686510 | 0.307724 |
| correctness_loss_vs_always_strong_pp | 10.937500 | 2.310528 | 8.125000 | 13.750000 | 5.625000 |
| hard_to_easy_n | 5.750000 | 0.957427 | 5.000000 | 7.000000 | 2.000000 |
| medium_to_easy_n | 14.250000 | 3.500000 | 10.000000 | 18.000000 | 8.000000 |

| P1 contrast | Difference Macro F1 | 95% paired cluster interval | Finite replicates |
| --- | --- | --- | --- |
| Four-seed mean − original DistilBERT | 0.053714 | [0.004899, 0.100487] | 10000 |

All four checkpoints are reported. Macro F1 improved over original DistilBERT in 3/4 seeds; routing correctness improved in 4/4. Seed-specific F1 differences are [0.08114874993181875, -0.02060829409051751, 0.04740491333083924, 0.1069110110978066]; correctness differences in percentage points are [8.124999999999993, 2.500000000000002, 5.625000000000002, 4.999999999999993].

The four-seed mean is the arithmetic mean of seed-specific metrics, not ensemble predictions or four independent test datasets. Cost-per-correct summary is a mean of ratios. Seed variability is descriptive with four fixed seeds. P1 compares a developed weighted method with one original unweighted checkpoint and does not isolate normalization causally; EXP-005 provided the matched A/B validation evidence.

## S1 — predefined SimpleQA anomaly exclusion

Primary analysis retained all original records and bills. S1 excludes the three preidentified affected test requests for every method/control: 652 complete and 365 resolved. It reuses locked primary predictions, with no new inference. All remaining labels, scores and costs are unchanged; Always Strong uses the same filtered denominator. No training/validation rows were changed. The nine source anomalies across all splits include five negative completion-token metadata defects; zero bills/empty outputs do not establish free inference or intrinsic inability.

| Method | Primary F1 | S1 F1 | Δ F1 | Primary correct % | S1 correct % | Δ pp | Primary USD | S1 USD | Δ USD |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic Regression | 0.324919 | 0.325819 | 0.000900 | 35.267176 | 35.429448 | 0.162272 | 4.014375 | 4.013365 | -0.001011 |
| Linear SVM | 0.321172 | 0.322075 | 0.000902 | 35.114504 | 35.276074 | 0.161570 | 3.918836 | 3.917826 | -0.001011 |
| Original DistilBERT | 0.325525 | 0.326516 | 0.000991 | 35.267176 | 35.429448 | 0.162272 | 3.472588 | 3.472488 | -0.000100 |
| Saved majority | 0.213135 | 0.212687 | -0.000449 | 26.259542 | 26.226994 | -0.032548 | 0.121271 | 0.120407 | -0.000864 |
| Always small | 0.213135 | 0.212687 | -0.000449 | 26.259542 | 26.226994 | -0.032548 | 0.121271 | 0.120407 | -0.000864 |
| Always medium | 0.101852 | 0.102088 | 0.000236 | 27.633588 | 27.607362 | -0.026226 | 0.891286 | 0.886673 | -0.004613 |
| Always strong | 0.172740 | 0.173090 | 0.000350 | 47.633588 | 47.852761 | 0.219173 | 8.275211 | 8.275211 | 0.000000 |

Maximum absolute F1 change across listed methods/controls is 0.000991; maximum absolute routing-correctness change is 0.219173 percentage points. S1 is a case-mix sensitivity, not corrected costs or a replacement target. Full filtered metrics, per-class tables, confusion matrices and intervals are saved separately. Primary overhead measurements are referenced, not remeasured on the filtered requests.

## Prediction overhead and historical training duration

| Method | Cold load s | Batch median ms/request | Single median ms | Single p95 ms | CPU RSS peak MiB | RSS delta MiB | GPU allocated / reserved MiB | Historical training s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| simpleqa__EXP000_logistic | 2.945782 | 0.031673 | 0.727650 | 0.806800 | 149.312500 | 0.214844 | Not applicable | 2.814873 |
| simpleqa__EXP000_svm | 2.679614 | 0.029922 | 0.735350 | 0.906665 | 149.632812 | 0.269531 | Not applicable | 0.663370 |
| simpleqa__EXP000_distilbert | 4.538612 | 3.075567 | 9.339550 | 15.672275 | 1109.449219 | 89.609375 | 299.5859375 / 332.0 | 87.485715 |
| simpleqa__majority | 5.728778 | 0.014958 | 0.083250 | 0.091365 | 168.007812 | 0.242188 | Not applicable | 0.123710 |
| simpleqa__always_small | Undefined | 0.000008 | 0.001800 | 0.001900 | 39.519531 | 0.128906 | Not applicable | Undefined |
| simpleqa__always_medium | Undefined | 0.000007 | 0.001800 | 0.002000 | 39.734375 | 0.128906 | Not applicable | Undefined |
| simpleqa__always_strong | Undefined | 0.000007 | 0.001800 | 0.001900 | 39.656250 | 0.128906 | Not applicable | Undefined |
| livecodebench__EXP000_logistic | 2.920522 | 0.329914 | 1.101600 | 1.499215 | 156.531250 | 0.558594 | Not applicable | 4.621813 |
| livecodebench__EXP000_svm | 2.818010 | 0.337149 | 1.125450 | 1.423685 | 156.355469 | 0.667969 | Not applicable | 1.901488 |
| livecodebench__EXP000_distilbert | 4.026792 | 16.377439 | 16.488700 | 18.809920 | 1040.480469 | 20.035156 | 356.54736328125 / 424.0 | 64.993927 |
| livecodebench__fixed_denominator_seed_7 | 3.768824 | 16.413953 | 16.501600 | 19.128340 | 1041.683594 | 20.742188 | 356.54736328125 / 424.0 | 60.031387 |
| livecodebench__fixed_denominator_seed_21 | 3.607589 | 16.428903 | 16.579550 | 18.825570 | 1041.074219 | 20.039062 | 356.54736328125 / 424.0 | 59.695353 |
| livecodebench__fixed_denominator_seed_42 | 3.687246 | 16.416017 | 16.890050 | 19.135795 | 1041.179688 | 20.011719 | 356.54736328125 / 424.0 | 60.908599 |
| livecodebench__fixed_denominator_seed_123 | 3.536555 | 16.428359 | 16.926950 | 19.050440 | 1041.144531 | 20.011719 | 356.54736328125 / 424.0 | 59.693126 |
| livecodebench__majority | 3.024919 | 0.151929 | 0.202450 | 0.289515 | 167.625000 | 0.085938 | Not applicable | 0.172529 |
| livecodebench__always_small | Undefined | 0.000026 | 0.001700 | 0.001900 | 36.687500 | 0.128906 | Not applicable | Undefined |
| livecodebench__always_medium | Undefined | 0.000023 | 0.001800 | 0.003105 | 36.765625 | 0.171875 | Not applicable | Undefined |
| livecodebench__always_strong | Undefined | 0.000038 | 0.002900 | 0.003605 | 36.761719 | 0.203125 | Not applicable | Undefined |

Measurements follow the sealed fresh-subprocess procedure on the pinned RTX3050 Laptop GPU and software environment. Five full passes and first100 sorted single-request calls follow one first-four warmup. RSS is sampled every50ms with an end sample; absolute process memory includes libraries and is not an exact instantaneous peak. GPU allocation/reservation are PyTorch values after warmup, not total-board usage. Classical/control GPU values are null. Constant-vector timings measure decision allocation/return, not a classifier. Historical training durations have different instrumentation and are not new training measurements. No computational overhead is monetized or added to recorded LLM bills.

## Paired uncertainty, historical reconciliation and limitations

Exactly10000 original-request-group bootstrap draws per primary dataset and S1 were shared across candidates, controls and the four fixed seeds; all group member questions and multiplicities were retained. Classification masks were applied after each draw. Seeds were not resampled. Total-cost intervals scale bootstrap mean cost to original population size. Fixed three-class zero-division rules and undefined-ratio/null handling were preserved; missing-class/undefined replicate counts and full draw/replicate evidence accompany the intervals. Only P1 is the predefined primary inferential contrast; other comparisons/intervals are descriptive pointwise, without p-values or simultaneous familywise claims.

| Original baseline | Historical EXP-000 F1 | New FROZEN-001 F1 | Difference |
| --- | --- | --- | --- |
| simpleqa__EXP000_logistic | 0.324919 | 0.324919 | 0.000000 |
| simpleqa__EXP000_svm | 0.321172 | 0.321172 | 0.000000 |
| simpleqa__EXP000_distilbert | 0.325525 | 0.325525 | 0.000000 |
| livecodebench__EXP000_logistic | 0.286111 | 0.286111 | 0.000000 |
| livecodebench__EXP000_svm | 0.348623 | 0.348623 | 0.000000 |
| livecodebench__EXP000_distilbert | 0.285322 | 0.285322 | 0.000000 |

Historical baseline test artifacts are indexed separately under historical_EXP000_reference/. Old predictions were not reused. Historical/new original-baseline point metrics reconcile within1e-12; their uncertainty procedures differ. This agreement does not restore holdout independence.

LiveCodeBench has only24 Medium and11 Hard test requests; SimpleQA Medium support is66. Small-support recall/F1 and intervals can be unstable. Four seeds do not multiply that support. Other limits include conditional resolved-only classification, unresolved requests in deployment, non-monotonic LLM successes, one recorded stochastic answer, scoring/harness uncertainty, source empty-output/accounting anomalies, provider/historical cost comparability and possible benchmark exposure in pretraining. Full-corpus evaluation availability influenced original pool eligibility even though training outcomes drove ranking. Conditional bootstrap intervals do not quantify all these uncertainties.

## Research conclusions supported by the complete history

The PoC implements reproducible request-only prediction of an empirical, fixed-pool capability target and separates classification from routing quality/cost. Original baselines, unsuccessful weighting/truncation experiments, probability diagnosis, controlled loss-normalization experiment and paired-seed validation replication are preserved alongside this frozen confirmation. The measured seed-level tables establish the direction and variability of the retained improvement on this previously exposed partition; they do not establish universal capability prediction or a deployable optimal policy. Any gain in minority identification must be read with its actual routing correctness and expenditure. Empirical constant-baseline dominance and feasible frontiers identify trade-offs without selecting a favorable seed or inventing an acceptable quality-loss budget.

No final DOCX, retraining, policy adjustment, new sensitivity, repricing, changed labels or further experiment was performed. All original models/data, experiments, registry, diagnosis/audit evidence and the sealed protocol remain protected by pre/post hashes. STEP10 expressly authorizes an append-only factual report-notes entry, separately recorded from the plan prohibition on automatic notes updates. The final output manifest records the protocol and runner identities, execution evidence and preserved-source checks.

Machine-readable classification/per-class/routing/confusion/predicted-count tables, all four seed summaries/differences, primary_P1_difference.csv, descriptive comparisons, paired draws/replicate metrics, S1 effects, latency/memory records, scientific PNG/SVG figures and provenance are retained in this confirmation directory. STOP after FROZEN-001.
