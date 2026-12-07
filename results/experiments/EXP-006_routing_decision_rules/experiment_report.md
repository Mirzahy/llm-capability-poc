# EXP-006: Cost-aware routing decision rules

7 December 2026. Exploratory frozen-classifier study. Zero classifier training runs; no final-test evaluation.

## Research objective and principal methodological limitation

This experiment evaluates whether lightweight decisions applied to existing fixed-denominator DistilBERT scores improve the observed quality-cost tradeoff over each frozen model’s original argmax router. Four retained seeds7,21,42,123 are all reported, without seed selection. Seed42 is the EXP-004 checkpoint referenced by EXP-005; the other three are EXP-005 B checkpoints.

**The assessment subset is disjoint from new policy calibration, but is not a genuinely untouched independent holdout.** The full validation set previously selected these classifier checkpoints and informed EXP-004/EXP-005/diagnosis. Splitting it now cannot undo that reuse. There are only5 resolved Hard assessment examples and4 Hard calibration examples. Consequently, this study cannot establish a reliable independent improvement or confirmatory deployment superiority, even when observed cost/quality points are favorable.

## Protocol fixed before parameter fitting

| subset | total | resolved | Easy | Medium | Hard | Unresolved |
| --- | --- | --- | --- | --- | --- | --- |
| calibration | 77 | 69 | 56 | 9 | 4 | 8 |
| assessment | 81 | 72 | 57 | 10 | 5 | 9 |

Within each original label(-1 unresolved,0 Easy,1 Medium,2 Hard), question IDs are ordered by SHA256("EXP-006-fixed-question-split-v1|"+qid). The first floor(n/2) are calibration, the remainder assessment. There are158 distinct question groups, and calibration/assessment question and group sets are disjoint. The same fixed IDs are used for every seed, policy and control. The original corpus partitions and labels are unchanged; fixed_question_partitions.csv and split_ids.json save the exact allocation. Stratification uses labels only to ensure coverage; it does not use costs, successes or classifier outcomes to select favorable subsets.

Calibration contains77 requests, including69 resolved and8 unresolved. Assessment contains81, including72 resolved and9 unresolved. Classification excludes unresolved labels; routing retains all81. One assessment Hard request changes Hard recall by20 percentage points, and one Medium request changes Medium recall by10 points. These denominators preclude precise minority assessment.

experiment_config.json was saved before any policy fit. Every seed’s fitted table and outcome-free assessment choices were then saved and hashed before any assessment metrics were computed; see all_calibration_parameters_locked.json. No candidates were added, penalties changed or seeds dropped after assessment. Five policies per seed and three shared constant controls were predeclared.

## Decision rules and fixed operating points

| Policy | Definition |
| --- | --- |
| argmax | Highest original frozen class probability; primary same-seed reference |
| margin_005 | Lowest fixed tier whose class score is within0.05 of the largest score; fixed threshold, no tuning |
| cost_lambda_0 | Maximize estimated correctness; lambda=0 probability per USD |
| cost_lambda_1 | Maximize estimated correctness minus1 times estimated USD cost |
| cost_lambda_5 | Maximize estimated correctness minus5 times estimated USD cost |
| always_small / always_medium / always_strong | Shared constant controls on exactly the same81 assessment requests |

For cost-aware rules, maximizing q_j-lambda*c_j is equivalent to maximizing the estimated gain over Small, (q_j-q_Small)-lambda*(c_j-c_Small). Ties choose lower estimated cost, then lower tier index. Lambda values0,1,5 are predetermined sensitivity points, not inferred acceptable quality-loss budgets. All are reported. The margin rule prefers a lower capability tier, which need not be the lowest realized-cost model. No assessment outcome, cost, label, threshold or best-policy criterion enters the decision function.

## Calibration-only success and cost estimation

DistilBERT outputs probabilities of the fixed capability labels, not calibrated probabilities that each LLM will answer correctly. They are not substituted directly for LLM success. For each frozen seed, calibration requests are grouped into three bins using the original classifier argmax. For each of the three LLMs j, calibration recorded binary successes define the global rate g_j=(S_j+1)/(77+2). The success estimate in bin b is q_bj=(S_bj+10*g_j)/(n_b+10). Shrinkage strength10 and the global Beta(1,1) smoothing are fixed, not tuned; an empty bin falls back to the global rate.

This is a small empirical bin-calibration table (three outcomes in three bins), not a trained neural classifier, temperature fit or assumption of calibrated raw class scores. It does not impose monotonic LLM success. Per-LLM expected costs are the mean recorded bills across calibration only; these pooled costs ignore request-specific output-length variation. Assessment realized costs are used solely after choices are locked to compute routing bills, never as decision inputs. The replay has all three recorded outcomes per calibration question, enabling this counterfactual lookup; such evidence would require appropriate collection in a deployment.

Assumptions: calibration binary successes generalize within predicted-tier bins; records are representative; past realized cost averages predict future cost. These assumptions are weakly supported with77 calibration records and tiny minority classes. The parameter tables save bin counts, successes, global rates and all expected costs. In-sample calibration Brier scores are optimistic and do not demonstrate calibration. The following separately measured assessment diagnostics evaluate the locked estimates without refitting:

| seed | LLM_tier | assessment_n | estimated_mean_success | observed_mean_success | assessment_brier |
| --- | --- | --- | --- | --- | --- |
| 7 | Easy | 81 | 0.7211872937767609 | 0.7037037037037037 | 0.20571376341130534 |
| 7 | Medium | 81 | 0.8359456984242108 | 0.8271604938271605 | 0.13733864993791065 |
| 7 | Hard | 81 | 0.8652012934713358 | 0.8395061728395061 | 0.1337259069284847 |
| 21 | Easy | 81 | 0.7268993478347552 | 0.7037037037037037 | 0.22079030157453303 |
| 21 | Medium | 81 | 0.8419971226403201 | 0.8271604938271605 | 0.14426671662817817 |
| 21 | Hard | 81 | 0.8691815963159665 | 0.8395061728395061 | 0.13326717936325416 |
| 42 | Easy | 81 | 0.7328034250365866 | 0.7037037037037037 | 0.1806937446077158 |
| 42 | Medium | 81 | 0.848439993962732 | 0.8271604938271605 | 0.1300024118503414 |
| 42 | Hard | 81 | 0.8697818257749494 | 0.8395061728395061 | 0.1298456625758313 |
| 123 | Easy | 81 | 0.7356369426503985 | 0.7037037037037037 | 0.19638758645388948 |
| 123 | Medium | 81 | 0.8558924396613586 | 0.8271604938271605 | 0.13701643033748703 |
| 123 | Hard | 81 | 0.874190930019383 | 0.8395061728395061 | 0.13462710109674417 |

## Per-seed classification on the disjoint policy-assessment subset

| seed | policy | accuracy | macro_precision | macro_recall | macro_f1 | weighted_f1 | hard_to_easy | medium_to_easy | predicted_easy_resolved | predicted_medium_resolved | predicted_hard_resolved |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| shared | always_small | 0.7916666666666666 | 0.2638888888888889 | 0.3333333333333333 | 0.29457364341085274 | 0.6996124031007752 | 5 | 10 | 72 | 0 | 0 |
| shared | always_medium | 0.1388888888888889 | 0.0462962962962963 | 0.3333333333333333 | 0.08130081300813008 | 0.03387533875338753 | 0 | 0 | 0 | 72 | 0 |
| shared | always_strong | 0.06944444444444445 | 0.02314814814814815 | 0.3333333333333333 | 0.04329004329004329 | 0.009018759018759018 | 0 | 0 | 0 | 0 | 72 |
| 7 | argmax | 0.5694444444444444 | 0.42507122507122513 | 0.47134502923976607 | 0.40769323671497587 | 0.6337786835748793 | 1 | 3 | 39 | 15 | 18 |
| 7 | margin_005 | 0.6527777777777778 | 0.4271284271284271 | 0.4456140350877193 | 0.42702973127501426 | 0.6865440966266438 | 3 | 4 | 49 | 12 | 11 |
| 7 | cost_lambda_0 | 0.09722222222222222 | 0.06604506604506605 | 0.3666666666666667 | 0.11099176512710347 | 0.03162668576202411 | 0 | 0 | 0 | 39 | 33 |
| 7 | cost_lambda_1 | 0.125 | 0.08024691358024691 | 0.3666666666666667 | 0.1308876811594203 | 0.042459239130434784 | 0 | 0 | 0 | 54 | 18 |
| 7 | cost_lambda_5 | 0.3472222222222222 | 0.24786324786324787 | 0.2286549707602339 | 0.20377928949357518 | 0.40404383975812547 | 4 | 7 | 33 | 39 | 0 |
| 21 | argmax | 0.6527777777777778 | 0.4907407407407407 | 0.5005847953216375 | 0.46241830065359474 | 0.6872957516339869 | 2 | 3 | 45 | 24 | 3 |
| 21 | margin_005 | 0.8333333333333334 | 0.5294117647058824 | 0.43333333333333335 | 0.44685714285714284 | 0.7815238095238095 | 4 | 7 | 68 | 4 | 0 |
| 21 | cost_lambda_0 | 0.06944444444444445 | 0.02314814814814815 | 0.3333333333333333 | 0.04329004329004329 | 0.009018759018759018 | 0 | 0 | 0 | 0 | 72 |
| 21 | cost_lambda_1 | 0.08333333333333333 | 0.059259259259259255 | 0.3 | 0.09886363636363636 | 0.028172348484848484 | 0 | 0 | 0 | 45 | 27 |
| 21 | cost_lambda_5 | 0.2777777777777778 | 0.23209876543209876 | 0.19941520467836257 | 0.1712842712842713 | 0.3355880230880231 | 3 | 7 | 27 | 45 | 0 |
| 42 | argmax | 0.7361111111111112 | 0.48954248366013076 | 0.535672514619883 | 0.5045566778900112 | 0.7536756453423119 | 2 | 3 | 51 | 15 | 6 |
| 42 | margin_005 | 0.7777777777777778 | 0.2629107981220657 | 0.32748538011695905 | 0.2916666666666667 | 0.6927083333333334 | 5 | 10 | 71 | 1 | 0 |
| 42 | cost_lambda_0 | 0.08333333333333333 | 0.06722689075630252 | 0.3 | 0.10970996216897856 | 0.029686843211433375 | 0 | 0 | 0 | 51 | 21 |
| 42 | cost_lambda_1 | 0.08333333333333333 | 0.06722689075630252 | 0.3 | 0.10970996216897856 | 0.029686843211433375 | 0 | 0 | 0 | 51 | 21 |
| 42 | cost_lambda_5 | 0.75 | 0.3232323232323232 | 0.3432748538011696 | 0.328929539295393 | 0.6996104336043361 | 4 | 9 | 66 | 6 | 0 |
| 123 | argmax | 0.7222222222222222 | 0.4746632996632996 | 0.47485380116959064 | 0.4713948332369385 | 0.7335978166570272 | 4 | 4 | 55 | 9 | 8 |
| 123 | margin_005 | 0.75 | 0.35512820512820514 | 0.3432748538011696 | 0.3372365339578454 | 0.7076827998959146 | 4 | 8 | 65 | 4 | 3 |
| 123 | cost_lambda_0 | 0.06944444444444445 | 0.04385026737967914 | 0.20000000000000004 | 0.07132867132867134 | 0.023407148407148408 | 0 | 0 | 0 | 55 | 17 |
| 123 | cost_lambda_1 | 0.06944444444444445 | 0.04385026737967914 | 0.20000000000000004 | 0.07132867132867134 | 0.023407148407148408 | 0 | 0 | 0 | 55 | 17 |
| 123 | cost_lambda_5 | 0.19444444444444445 | 0.22032085561497328 | 0.19181286549707602 | 0.13111573111573113 | 0.23105798105798106 | 1 | 6 | 17 | 55 | 0 |

All metrics use the original definitions and class ordering, with undefined class metrics set to0. Each row uses the identical72 resolved assessment requests. A route decision is also treated as a predicted capability tier for classification diagnostics, although the cost-aware policies optimize estimated utility rather than label accuracy. Full158 validation numbers from previous experiments are not directly compared with these subset values.

## Per-class precision, recall and F1

| seed | policy | analysis_subset | method | class | precision | recall | f1-score | support |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| shared | always_small | assessment | seed-shared_always_small | Easy | 0.7916666666666666 | 1.0 | 0.8837209302325582 | 57.0 |
| shared | always_small | assessment | seed-shared_always_small | Medium | 0.0 | 0.0 | 0.0 | 10.0 |
| shared | always_small | assessment | seed-shared_always_small | Hard | 0.0 | 0.0 | 0.0 | 5.0 |
| shared | always_medium | assessment | seed-shared_always_medium | Easy | 0.0 | 0.0 | 0.0 | 57.0 |
| shared | always_medium | assessment | seed-shared_always_medium | Medium | 0.1388888888888889 | 1.0 | 0.24390243902439024 | 10.0 |
| shared | always_medium | assessment | seed-shared_always_medium | Hard | 0.0 | 0.0 | 0.0 | 5.0 |
| shared | always_strong | assessment | seed-shared_always_strong | Easy | 0.0 | 0.0 | 0.0 | 57.0 |
| shared | always_strong | assessment | seed-shared_always_strong | Medium | 0.0 | 0.0 | 0.0 | 10.0 |
| shared | always_strong | assessment | seed-shared_always_strong | Hard | 0.06944444444444445 | 1.0 | 0.12987012987012986 | 5.0 |
| 7 | argmax | assessment | seed-7_argmax | Easy | 0.8974358974358975 | 0.6140350877192983 | 0.7291666666666666 | 57.0 |
| 7 | argmax | assessment | seed-7_argmax | Medium | 0.26666666666666666 | 0.4 | 0.32 | 10.0 |
| 7 | argmax | assessment | seed-7_argmax | Hard | 0.1111111111111111 | 0.4 | 0.17391304347826086 | 5.0 |
| 7 | margin_005 | assessment | seed-7_margin_005 | Easy | 0.8571428571428571 | 0.7368421052631579 | 0.7924528301886793 | 57.0 |
| 7 | margin_005 | assessment | seed-7_margin_005 | Medium | 0.3333333333333333 | 0.4 | 0.36363636363636365 | 10.0 |
| 7 | margin_005 | assessment | seed-7_margin_005 | Hard | 0.09090909090909091 | 0.2 | 0.125 | 5.0 |
| 7 | cost_lambda_0 | assessment | seed-7_cost_lambda_0 | Easy | 0.0 | 0.0 | 0.0 | 57.0 |
| 7 | cost_lambda_0 | assessment | seed-7_cost_lambda_0 | Medium | 0.07692307692307693 | 0.3 | 0.12244897959183673 | 10.0 |
| 7 | cost_lambda_0 | assessment | seed-7_cost_lambda_0 | Hard | 0.12121212121212122 | 0.8 | 0.21052631578947367 | 5.0 |
| 7 | cost_lambda_1 | assessment | seed-7_cost_lambda_1 | Easy | 0.0 | 0.0 | 0.0 | 57.0 |
| 7 | cost_lambda_1 | assessment | seed-7_cost_lambda_1 | Medium | 0.12962962962962962 | 0.7 | 0.21875 | 10.0 |
| 7 | cost_lambda_1 | assessment | seed-7_cost_lambda_1 | Hard | 0.1111111111111111 | 0.4 | 0.17391304347826086 | 5.0 |
| 7 | cost_lambda_5 | assessment | seed-7_cost_lambda_5 | Easy | 0.6666666666666666 | 0.38596491228070173 | 0.4888888888888889 | 57.0 |
| 7 | cost_lambda_5 | assessment | seed-7_cost_lambda_5 | Medium | 0.07692307692307693 | 0.3 | 0.12244897959183673 | 10.0 |
| 7 | cost_lambda_5 | assessment | seed-7_cost_lambda_5 | Hard | 0.0 | 0.0 | 0.0 | 5.0 |
| 21 | argmax | assessment | seed-21_argmax | Easy | 0.8888888888888888 | 0.7017543859649122 | 0.7843137254901961 | 57.0 |
| 21 | argmax | assessment | seed-21_argmax | Medium | 0.25 | 0.6 | 0.35294117647058826 | 10.0 |
| 21 | argmax | assessment | seed-21_argmax | Hard | 0.3333333333333333 | 0.2 | 0.25 | 5.0 |
| 21 | margin_005 | assessment | seed-21_margin_005 | Easy | 0.8382352941176471 | 1.0 | 0.912 | 57.0 |
| 21 | margin_005 | assessment | seed-21_margin_005 | Medium | 0.75 | 0.3 | 0.42857142857142855 | 10.0 |
| 21 | margin_005 | assessment | seed-21_margin_005 | Hard | 0.0 | 0.0 | 0.0 | 5.0 |
| 21 | cost_lambda_0 | assessment | seed-21_cost_lambda_0 | Easy | 0.0 | 0.0 | 0.0 | 57.0 |
| 21 | cost_lambda_0 | assessment | seed-21_cost_lambda_0 | Medium | 0.0 | 0.0 | 0.0 | 10.0 |
| 21 | cost_lambda_0 | assessment | seed-21_cost_lambda_0 | Hard | 0.06944444444444445 | 1.0 | 0.12987012987012986 | 5.0 |
| 21 | cost_lambda_1 | assessment | seed-21_cost_lambda_1 | Easy | 0.0 | 0.0 | 0.0 | 57.0 |
| 21 | cost_lambda_1 | assessment | seed-21_cost_lambda_1 | Medium | 0.06666666666666667 | 0.3 | 0.10909090909090909 | 10.0 |
| 21 | cost_lambda_1 | assessment | seed-21_cost_lambda_1 | Hard | 0.1111111111111111 | 0.6 | 0.1875 | 5.0 |
| 21 | cost_lambda_5 | assessment | seed-21_cost_lambda_5 | Easy | 0.6296296296296297 | 0.2982456140350877 | 0.40476190476190477 | 57.0 |
| 21 | cost_lambda_5 | assessment | seed-21_cost_lambda_5 | Medium | 0.06666666666666667 | 0.3 | 0.10909090909090909 | 10.0 |
| 21 | cost_lambda_5 | assessment | seed-21_cost_lambda_5 | Hard | 0.0 | 0.0 | 0.0 | 5.0 |
| 42 | argmax | assessment | seed-42_argmax | Easy | 0.9019607843137255 | 0.8070175438596491 | 0.8518518518518519 | 57.0 |
| 42 | argmax | assessment | seed-42_argmax | Medium | 0.4 | 0.6 | 0.48 | 10.0 |
| 42 | argmax | assessment | seed-42_argmax | Hard | 0.16666666666666666 | 0.2 | 0.18181818181818182 | 5.0 |
| 42 | margin_005 | assessment | seed-42_margin_005 | Easy | 0.7887323943661971 | 0.9824561403508771 | 0.875 | 57.0 |
| 42 | margin_005 | assessment | seed-42_margin_005 | Medium | 0.0 | 0.0 | 0.0 | 10.0 |
| 42 | margin_005 | assessment | seed-42_margin_005 | Hard | 0.0 | 0.0 | 0.0 | 5.0 |
| 42 | cost_lambda_0 | assessment | seed-42_cost_lambda_0 | Easy | 0.0 | 0.0 | 0.0 | 57.0 |
| 42 | cost_lambda_0 | assessment | seed-42_cost_lambda_0 | Medium | 0.058823529411764705 | 0.3 | 0.09836065573770492 | 10.0 |
| 42 | cost_lambda_0 | assessment | seed-42_cost_lambda_0 | Hard | 0.14285714285714285 | 0.6 | 0.23076923076923078 | 5.0 |
| 42 | cost_lambda_1 | assessment | seed-42_cost_lambda_1 | Easy | 0.0 | 0.0 | 0.0 | 57.0 |
| 42 | cost_lambda_1 | assessment | seed-42_cost_lambda_1 | Medium | 0.058823529411764705 | 0.3 | 0.09836065573770492 | 10.0 |
| 42 | cost_lambda_1 | assessment | seed-42_cost_lambda_1 | Hard | 0.14285714285714285 | 0.6 | 0.23076923076923078 | 5.0 |
| 42 | cost_lambda_5 | assessment | seed-42_cost_lambda_5 | Easy | 0.803030303030303 | 0.9298245614035088 | 0.8617886178861789 | 57.0 |
| 42 | cost_lambda_5 | assessment | seed-42_cost_lambda_5 | Medium | 0.16666666666666666 | 0.1 | 0.125 | 10.0 |
| 42 | cost_lambda_5 | assessment | seed-42_cost_lambda_5 | Hard | 0.0 | 0.0 | 0.0 | 5.0 |
| 123 | argmax | assessment | seed-123_argmax | Easy | 0.8545454545454545 | 0.8245614035087719 | 0.8392857142857143 | 57.0 |
| 123 | argmax | assessment | seed-123_argmax | Medium | 0.4444444444444444 | 0.4 | 0.42105263157894735 | 10.0 |
| 123 | argmax | assessment | seed-123_argmax | Hard | 0.125 | 0.2 | 0.15384615384615385 | 5.0 |
| 123 | margin_005 | assessment | seed-123_margin_005 | Easy | 0.8153846153846154 | 0.9298245614035088 | 0.8688524590163934 | 57.0 |
| 123 | margin_005 | assessment | seed-123_margin_005 | Medium | 0.25 | 0.1 | 0.14285714285714285 | 10.0 |
| 123 | margin_005 | assessment | seed-123_margin_005 | Hard | 0.0 | 0.0 | 0.0 | 5.0 |
| 123 | cost_lambda_0 | assessment | seed-123_cost_lambda_0 | Easy | 0.0 | 0.0 | 0.0 | 57.0 |
| 123 | cost_lambda_0 | assessment | seed-123_cost_lambda_0 | Medium | 0.07272727272727272 | 0.4 | 0.12307692307692308 | 10.0 |
| 123 | cost_lambda_0 | assessment | seed-123_cost_lambda_0 | Hard | 0.058823529411764705 | 0.2 | 0.09090909090909091 | 5.0 |
| 123 | cost_lambda_1 | assessment | seed-123_cost_lambda_1 | Easy | 0.0 | 0.0 | 0.0 | 57.0 |
| 123 | cost_lambda_1 | assessment | seed-123_cost_lambda_1 | Medium | 0.07272727272727272 | 0.4 | 0.12307692307692308 | 10.0 |
| 123 | cost_lambda_1 | assessment | seed-123_cost_lambda_1 | Hard | 0.058823529411764705 | 0.2 | 0.09090909090909091 | 5.0 |
| 123 | cost_lambda_5 | assessment | seed-123_cost_lambda_5 | Easy | 0.5882352941176471 | 0.17543859649122806 | 0.2702702702702703 | 57.0 |
| 123 | cost_lambda_5 | assessment | seed-123_cost_lambda_5 | Medium | 0.07272727272727272 | 0.4 | 0.12307692307692308 | 10.0 |
| 123 | cost_lambda_5 | assessment | seed-123_cost_lambda_5 | Hard | 0.0 | 0.0 | 0.0 | 5.0 |

## Confusion matrices

Rows=true class, columns=chosen tier;72 resolved assessment records. ![Per-seed policy confusion matrices](confusion_assessment.png)

### Seed 7: argmax

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 35 | 9 | 13 |
| Medium | 3 | 4 | 3 |
| Hard | 1 | 2 | 2 |

### Seed 7: margin_005

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 42 | 7 | 8 |
| Medium | 4 | 4 | 2 |
| Hard | 3 | 1 | 1 |

### Seed 7: cost_lambda_0

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 0 | 35 | 22 |
| Medium | 0 | 3 | 7 |
| Hard | 0 | 1 | 4 |

### Seed 7: cost_lambda_1

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 0 | 44 | 13 |
| Medium | 0 | 7 | 3 |
| Hard | 0 | 3 | 2 |

### Seed 7: cost_lambda_5

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 22 | 35 | 0 |
| Medium | 7 | 3 | 0 |
| Hard | 4 | 1 | 0 |

### Seed 21: argmax

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 40 | 16 | 1 |
| Medium | 3 | 6 | 1 |
| Hard | 2 | 2 | 1 |

### Seed 21: margin_005

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 57 | 0 | 0 |
| Medium | 7 | 3 | 0 |
| Hard | 4 | 1 | 0 |

### Seed 21: cost_lambda_0

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 0 | 0 | 57 |
| Medium | 0 | 0 | 10 |
| Hard | 0 | 0 | 5 |

### Seed 21: cost_lambda_1

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 0 | 40 | 17 |
| Medium | 0 | 3 | 7 |
| Hard | 0 | 2 | 3 |

### Seed 21: cost_lambda_5

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 17 | 40 | 0 |
| Medium | 7 | 3 | 0 |
| Hard | 3 | 2 | 0 |

### Seed 42: argmax

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 46 | 7 | 4 |
| Medium | 3 | 6 | 1 |
| Hard | 2 | 2 | 1 |

### Seed 42: margin_005

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 56 | 1 | 0 |
| Medium | 10 | 0 | 0 |
| Hard | 5 | 0 | 0 |

### Seed 42: cost_lambda_0

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 0 | 46 | 11 |
| Medium | 0 | 3 | 7 |
| Hard | 0 | 2 | 3 |

### Seed 42: cost_lambda_1

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 0 | 46 | 11 |
| Medium | 0 | 3 | 7 |
| Hard | 0 | 2 | 3 |

### Seed 42: cost_lambda_5

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 53 | 4 | 0 |
| Medium | 9 | 1 | 0 |
| Hard | 4 | 1 | 0 |

### Seed 123: argmax

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 47 | 5 | 5 |
| Medium | 4 | 4 | 2 |
| Hard | 4 | 0 | 1 |

### Seed 123: margin_005

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 53 | 2 | 2 |
| Medium | 8 | 1 | 1 |
| Hard | 4 | 1 | 0 |

### Seed 123: cost_lambda_0

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 0 | 47 | 10 |
| Medium | 0 | 4 | 6 |
| Hard | 0 | 4 | 1 |

### Seed 123: cost_lambda_1

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 0 | 47 | 10 |
| Medium | 0 | 4 | 6 |
| Hard | 0 | 4 | 1 |

### Seed 123: cost_lambda_5

| true_class | Easy | Medium | Hard |
| --- | --- | --- | --- |
| Easy | 10 | 47 | 0 |
| Medium | 6 | 4 | 0 |
| Hard | 1 | 4 | 0 |

## Actual recorded routing quality and cost

| seed | policy | correct_n | correct_answer_rate | total_cost_usd | cost_per_correct_usd | savings_vs_strong | correctness_loss_vs_strong_pp |
| --- | --- | --- | --- | --- | --- | --- | --- |
| shared | always_small | 57 | 0.7037037037037037 | 0.0821838 | 0.001441821052631579 | 0.9778293516315903 | 13.58024691358024 |
| shared | always_medium | 67 | 0.8271604938271605 | 2.2633581499999997 | 0.03378146492537313 | 0.38941594723748374 | 1.2345679012345623 |
| shared | always_strong | 68 | 0.8395061728395061 | 3.706874 | 0.05451285294117647 | 0.0 | 0.0 |
| 7 | argmax | 65 | 0.8024691358024691 | 2.6623677799999994 | 0.040959504307692296 | 0.2817754852201614 | 3.703703703703698 |
| 7 | margin_005 | 63 | 0.7777777777777778 | 2.19975408 | 0.03491673142857143 | 0.4065743588802857 | 6.172839506172833 |
| 7 | cost_lambda_0 | 70 | 0.8641975308641975 | 3.4618648 | 0.04945521142857143 | 0.06609590722533332 | -2.4691358024691357 |
| 7 | cost_lambda_1 | 68 | 0.8395061728395061 | 3.44865875 | 0.05071556985294118 | 0.06965849122468148 | 0.0 |
| 7 | cost_lambda_5 | 60 | 0.7407407407407407 | 0.86847477 | 0.0144745795 | 0.7657123576361107 | 9.876543209876543 |
| 21 | argmax | 65 | 0.8024691358024691 | 1.4170234399999997 | 0.02180036061538461 | 0.6177308859162735 | 3.703703703703698 |
| 21 | margin_005 | 60 | 0.7407407407407407 | 0.23687321999999997 | 0.003947887 | 0.9360989286390635 | 9.876543209876543 |
| 21 | cost_lambda_0 | 68 | 0.8395061728395061 | 3.706874 | 0.05451285294117647 | 0.0 | 0.0 |
| 21 | cost_lambda_1 | 70 | 0.8641975308641975 | 2.8727221999999997 | 0.04103888857142857 | 0.22502836621908384 | -2.4691358024691357 |
| 21 | cost_lambda_5 | 60 | 0.7407407407407407 | 1.3831502100000002 | 0.0230525035 | 0.6268688361136634 | 9.876543209876543 |
| 42 | argmax | 64 | 0.7901234567901234 | 2.31173436 | 0.036120849375 | 0.37636554142385203 | 4.938271604938271 |
| 42 | margin_005 | 57 | 0.7037037037037037 | 1.1085780299999999 | 0.01944873736842105 | 0.7009399213461261 | 13.58024691358024 |
| 42 | cost_lambda_0 | 67 | 0.8271604938271605 | 3.5267325 | 0.05263779850746269 | 0.04859660727610382 | 1.2345679012345623 |
| 42 | cost_lambda_1 | 67 | 0.8271604938271605 | 3.5267325 | 0.05263779850746269 | 0.04859660727610382 | 1.2345679012345623 |
| 42 | cost_lambda_5 | 58 | 0.7160493827160493 | 0.5817582099999999 | 0.01003031396551724 | 0.843059621125509 | 12.345679012345679 |
| 123 | argmax | 63 | 0.7777777777777778 | 1.8540395299999997 | 0.029429198888888883 | 0.4998374560343838 | 6.172839506172833 |
| 123 | margin_005 | 59 | 0.7283950617283951 | 1.3227641499999998 | 0.0224197313559322 | 0.6431591281494866 | 11.111111111111105 |
| 123 | cost_lambda_0 | 67 | 0.8271604938271605 | 3.4480440499999996 | 0.05146334402985074 | 0.06982431828003877 | 1.2345679012345623 |
| 123 | cost_lambda_1 | 67 | 0.8271604938271605 | 3.4480440499999996 | 0.05146334402985074 | 0.06982431828003877 | 1.2345679012345623 |
| 123 | cost_lambda_5 | 61 | 0.7530864197530864 | 1.43142187 | 0.023465932295081968 | 0.6138466346576656 | 8.64197530864197 |

Always Strong answers 68/81 correctly (0.8395061728395061) at $3.706874. Savings and correctness loss use this same-assessment Strong reference, not the earlier full158 totals. All bills are benchmark-recorded LLM costs, excluding classifier/decision overhead. No paid API call is made. Success can be nonmonotonic across LLM tiers, so capability classification error and actual routing failure need not coincide.

## Paired comparison against each seed’s argmax

| seed | policy | comparison_vs_argmax | correct_answers_delta | correctness_delta_pp | cost_delta_usd |
| --- | --- | --- | --- | --- | --- |
| 7 | margin_005 | quality-cost tradeoff | -2 | -2.4691358024691357 | -0.4626137 |
| 7 | cost_lambda_0 | quality-cost tradeoff | 5 | 6.172839506172839 | 0.79949702 |
| 7 | cost_lambda_1 | quality-cost tradeoff | 3 | 3.7037037037037033 | 0.7862909699999998 |
| 7 | cost_lambda_5 | quality-cost tradeoff | -5 | -6.172839506172839 | -1.79389301 |
| 21 | margin_005 | quality-cost tradeoff | -5 | -6.172839506172839 | -1.18015022 |
| 21 | cost_lambda_0 | quality-cost tradeoff | 3 | 3.7037037037037033 | 2.28985056 |
| 21 | cost_lambda_1 | quality-cost tradeoff | 5 | 6.172839506172839 | 1.45569876 |
| 21 | cost_lambda_5 | quality-cost tradeoff | -5 | -6.172839506172839 | -0.03387323000000023 |
| 42 | margin_005 | quality-cost tradeoff | -7 | -8.641975308641975 | -1.2031563299999999 |
| 42 | cost_lambda_0 | quality-cost tradeoff | 3 | 3.7037037037037033 | 1.2149981399999998 |
| 42 | cost_lambda_1 | quality-cost tradeoff | 3 | 3.7037037037037033 | 1.2149981399999998 |
| 42 | cost_lambda_5 | quality-cost tradeoff | -6 | -7.4074074074074066 | -1.72997615 |
| 123 | margin_005 | quality-cost tradeoff | -4 | -4.938271604938271 | -0.53127538 |
| 123 | cost_lambda_0 | quality-cost tradeoff | 4 | 4.938271604938271 | 1.5940045199999997 |
| 123 | cost_lambda_1 | quality-cost tradeoff | 4 | 4.938271604938271 | 1.5940045199999997 |
| 123 | cost_lambda_5 | quality-cost tradeoff | -2 | -2.4691358024691357 | -0.42261766 |

There are 0/16 nonbaseline seed-policy cases that improve at least one of observed cost/quality without worsening the other, relative to same-seed argmax. This counts fixed operating-point cases, not independent confirmations or an estimate of generalization. The full paired_vs_argmax_assessment.csv includes2000 paired question-bootstrap intervals (seed2026), conditioning on the already fitted parameters. These intervals omit classifier/checkpoint-selection history, calibration-table estimation and policy multiplicity; they cannot repair the lack of a pristine holdout.

## Nondominated observed strategies

| seed | nondominated_policies |
| --- | --- |
| 7 | always_small, always_medium, margin_005, cost_lambda_0, cost_lambda_1, cost_lambda_5 |
| 21 | always_small, always_medium, argmax, margin_005, cost_lambda_1 |
| 42 | always_small, always_medium, always_strong, cost_lambda_5 |
| 123 | always_small, always_medium, always_strong, argmax, margin_005, cost_lambda_5 |

Descriptive frontier of mean cost/correctness across the four seeds: argmax, cost_lambda_1, cost_lambda_5, always_small, always_medium.

A strategy is dominated when another has no greater total recorded cost and no fewer correct answers, with at least one strict improvement. Equivalent points are retained and labelled nondominated together. The frontier includes the three constant controls, which can dominate more elaborate policies. Per-seed details are saved in pareto_assessment.csv. The mean frontier is descriptive: the four seeds share the same81 questions, constant controls are a single shared observation, and no seed or policy is selected from assessment for deployment.

![Observed cost-quality tradeoffs](routing_frontiers.png)

## Across-seed summaries

| policy | metric | seeds | mean | sample_sd | minimum | maximum |
| --- | --- | --- | --- | --- | --- | --- |
| argmax | accuracy | 4 | 0.670138888888889 | 0.07638888888888892 | 0.5694444444444444 | 0.7361111111111112 |
| argmax | macro_f1 | 4 | 0.46151576212388007 | 0.04019865376366818 | 0.40769323671497587 | 0.5045566778900112 |
| argmax | hard_to_easy | 4 | 2.25 | 1.2583057392117916 | 1.0 | 4.0 |
| argmax | medium_to_easy | 4 | 3.25 | 0.5 | 3.0 | 4.0 |
| argmax | correct_answer_rate | 4 | 0.7932098765432098 | 0.011820087750078253 | 0.7777777777777778 | 0.8024691358024691 |
| argmax | total_cost_usd | 4 | 2.0612912774999996 | 0.5422327399153934 | 1.4170234399999997 | 2.6623677799999994 |
| argmax | cost_per_correct_usd | 4 | 0.03207747829674144 | 0.008324096895844386 | 0.02180036061538461 | 0.040959504307692296 |
| argmax | savings_vs_strong | 4 | 0.4439273421486677 | 0.14627762905224012 | 0.2817754852201614 | 0.6177308859162735 |
| margin_005 | accuracy | 4 | 0.7534722222222222 | 0.07554244848185519 | 0.6527777777777778 | 0.8333333333333334 |
| margin_005 | macro_f1 | 4 | 0.3756975186891673 | 0.07357336383686804 | 0.2916666666666667 | 0.44685714285714284 |
| margin_005 | hard_to_easy | 4 | 4.0 | 0.816496580927726 | 3.0 | 5.0 |
| margin_005 | medium_to_easy | 4 | 7.25 | 2.5 | 4.0 | 10.0 |
| margin_005 | correct_answer_rate | 4 | 0.7376543209876544 | 0.030864197530864192 | 0.7037037037037037 | 0.7777777777777778 |
| margin_005 | total_cost_usd | 4 | 1.2169923699999998 | 0.806100792994865 | 0.23687321999999997 | 2.19975408 |
| margin_005 | cost_per_correct_usd | 4 | 0.02018327178823117 | 0.012730591036388303 | 0.003947887 | 0.03491673142857143 |
| margin_005 | savings_vs_strong | 4 | 0.6716930842537405 | 0.21746107178039095 | 0.4065743588802857 | 0.9360989286390635 |
| cost_lambda_0 | accuracy | 4 | 0.0798611111111111 | 0.013297598718838028 | 0.06944444444444445 | 0.09722222222222222 |
| cost_lambda_0 | macro_f1 | 4 | 0.08383011047869916 | 0.032697121357659925 | 0.04329004329004329 | 0.11099176512710347 |
| cost_lambda_0 | hard_to_easy | 4 | 0.0 | 0.0 | 0.0 | 0.0 |
| cost_lambda_0 | medium_to_easy | 4 | 0.0 | 0.0 | 0.0 | 0.0 |
| cost_lambda_0 | correct_answer_rate | 4 | 0.8395061728395062 | 0.01745942669596411 | 0.8271604938271605 | 0.8641975308641975 |
| cost_lambda_0 | total_cost_usd | 4 | 3.5358788375 | 0.11904624973833625 | 3.4480440499999996 | 3.706874 |
| cost_lambda_0 | cost_per_correct_usd | 4 | 0.05201730172676533 | 0.0021200603721494146 | 0.04945521142857143 | 0.05451285294117647 |
| cost_lambda_0 | savings_vs_strong | 4 | 0.046129208195368976 | 0.03211499763367632 | 0.0 | 0.06982431828003877 |
| cost_lambda_1 | accuracy | 4 | 0.09027777777777776 | 0.024056261216234408 | 0.06944444444444445 | 0.125 |
| cost_lambda_1 | macro_f1 | 4 | 0.10269748775517663 | 0.02478280897493995 | 0.07132867132867134 | 0.1308876811594203 |
| cost_lambda_1 | hard_to_easy | 4 | 0.0 | 0.0 | 0.0 | 0.0 |
| cost_lambda_1 | medium_to_easy | 4 | 0.0 | 0.0 | 0.0 | 0.0 |
| cost_lambda_1 | correct_answer_rate | 4 | 0.8395061728395062 | 0.01745942669596411 | 0.8271604938271605 | 0.8641975308641975 |
| cost_lambda_1 | total_cost_usd | 4 | 3.324039375 | 0.3031384960814076 | 2.8727221999999997 | 3.5267325 |
| cost_lambda_1 | cost_per_correct_usd | 4 | 0.0489639002404208 | 0.005342249966639638 | 0.04103888857142857 | 0.05263779850746269 |
| cost_lambda_1 | savings_vs_strong | 4 | 0.10327694574997698 | 0.08177739412815421 | 0.04859660727610382 | 0.22502836621908384 |
| cost_lambda_5 | accuracy | 4 | 0.3923611111111111 | 0.24647071587920588 | 0.19444444444444445 | 0.75 |
| cost_lambda_5 | macro_f1 | 4 | 0.20877720779724265 | 0.08543728148088164 | 0.13111573111573113 | 0.328929539295393 |
| cost_lambda_5 | hard_to_easy | 4 | 3.0 | 1.4142135623730951 | 1.0 | 4.0 |
| cost_lambda_5 | medium_to_easy | 4 | 7.25 | 1.2583057392117916 | 6.0 | 9.0 |
| cost_lambda_5 | correct_answer_rate | 4 | 0.7376543209876543 | 0.01553463875570115 | 0.7160493827160493 | 0.7530864197530864 |
| cost_lambda_5 | total_cost_usd | 4 | 1.066201265 | 0.41134882375582293 | 0.5817582099999999 | 1.43142187 |
| cost_lambda_5 | cost_per_correct_usd | 4 | 0.0177558323151498 | 0.006610855245444966 | 0.01003031396551724 | 0.023465932295081968 |
| cost_lambda_5 | savings_vs_strong | 4 | 0.7123718623832371 | 0.11096919500253397 | 0.6138466346576656 | 0.843059621125509 |

Sample standard deviation uses ddof=1. These summaries describe four frozen classifiers on the same assessment questions; they do not provide four independent data replications. Per-seed results remain primary and no best-seed result is substituted.

## Classifier and decision-rule overhead

| policy | partition | requests | single_request_n | single_request_median_ms | single_request_p95_ms | batch_amortized_ms | process_peak_rss_mib | gpu_peak_allocated_mib | gpu_peak_reserved_mib | protocol | seed | analysis_subset | timing_only_replay_argmax_mismatches | policy_evaluation_source |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prefix | validation | 81 | 81 | 17.76350000000093 | 21.016799999415525 | 17.313812345682777 | 1118.734375 | 356.54736328125 | 420.0 | new validation measurement; batch4; warmup4; 5 full passes and first100 singles; tokenization, transfer and CUDA synchronization included; prediction FP32 as baseline | 7 | assessment | 0 | stored probabilities remain authoritative; timing replay never changes decisions |
| prefix | validation | 81 | 81 | 17.975599999772385 | 21.377799999754643 | 17.335412345683263 | 1123.8125 | 356.54736328125 | 420.0 | new validation measurement; batch4; warmup4; 5 full passes and first100 singles; tokenization, transfer and CUDA synchronization included; prediction FP32 as baseline | 21 | assessment | 0 | stored probabilities remain authoritative; timing replay never changes decisions |
| prefix | validation | 81 | 81 | 18.02520000092045 | 21.32760000131384 | 17.42057901234754 | 1125.34765625 | 356.54736328125 | 420.0 | new validation measurement; batch4; warmup4; 5 full passes and first100 singles; tokenization, transfer and CUDA synchronization included; prediction FP32 as baseline | 42 | assessment | 0 | stored probabilities remain authoritative; timing replay never changes decisions |
| prefix | validation | 81 | 81 | 18.241600000692415 | 20.905600000332925 | 17.471580246920993 | 1125.484375 | 356.54736328125 | 420.0 | new validation measurement; batch4; warmup4; 5 full passes and first100 singles; tokenization, transfer and CUDA synchronization included; prediction FP32 as baseline | 123 | assessment | 0 | stored probabilities remain authoritative; timing replay never changes decisions |

| policy | requests | batch_repetitions | single_repetitions_per_question | softmax_and_rule_single_median_us | softmax_and_rule_single_p95_us | softmax_and_rule_batch_amortized_us | protocol | seed | analysis_subset |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| argmax | 81 | 1000 | 3 | 70.3 | 94.54999999999998 | 0.6901234567901234 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 7 | assessment |
| margin_005 | 81 | 1000 | 3 | 84.4 | 128.9799999999996 | 0.7938271604938272 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 7 | assessment |
| cost_lambda_0 | 81 | 1000 | 3 | 192.6 | 219.73 | 5.908641975308642 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 7 | assessment |
| cost_lambda_1 | 81 | 1000 | 3 | 100.7 | 175.70999999999992 | 6.578395061728395 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 7 | assessment |
| cost_lambda_5 | 81 | 1000 | 3 | 100.9 | 145.82999999999996 | 5.798148148148148 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 7 | assessment |
| argmax | 81 | 1000 | 3 | 41.9 | 62.399999999999956 | 0.662962962962963 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 21 | assessment |
| margin_005 | 81 | 1000 | 3 | 72.7 | 138.28999999999996 | 0.7845679012345679 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 21 | assessment |
| cost_lambda_0 | 81 | 1000 | 3 | 142.7 | 221.75 | 6.896913580246913 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 21 | assessment |
| cost_lambda_1 | 81 | 1000 | 3 | 110.6 | 202.1 | 7.222222222222222 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 21 | assessment |
| cost_lambda_5 | 81 | 1000 | 3 | 184.3 | 307.9899999999998 | 5.597530864197531 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 21 | assessment |
| argmax | 81 | 1000 | 3 | 43.4 | 78.04999999999998 | 0.737037037037037 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 42 | assessment |
| margin_005 | 81 | 1000 | 3 | 76.6 | 132.05999999999983 | 0.782716049382716 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 42 | assessment |
| cost_lambda_0 | 81 | 1000 | 3 | 131.5 | 193.76 | 5.393827160493827 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 42 | assessment |
| cost_lambda_1 | 81 | 1000 | 3 | 101.5 | 173.98999999999998 | 7.1197530864197525 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 42 | assessment |
| cost_lambda_5 | 81 | 1000 | 3 | 178.2 | 354.68999999999994 | 8.672839506172838 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 42 | assessment |
| argmax | 81 | 1000 | 3 | 83.4 | 103.32 | 0.7469135802469136 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 123 | assessment |
| margin_005 | 81 | 1000 | 3 | 80.0 | 134.14 | 0.8351851851851851 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 123 | assessment |
| cost_lambda_0 | 81 | 1000 | 3 | 177.7 | 317.49 | 5.788271604938272 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 123 | assessment |
| cost_lambda_1 | 81 | 1000 | 3 | 100.5 | 160.57999999999996 | 7.680246913580247 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 123 | assessment |
| cost_lambda_5 | 81 | 1000 | 3 | 165.8 | 202.5 | 6.212962962962964 | CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question | 123 | assessment |

Classifier timing is a new assessment-only replay of each unchanged checkpoint, using FP32 inference, batch4, warmup4, five full81-request passes and the first81 single requests. It includes tokenization, transfers, standard argmax and CUDA synchronization. Stored original probabilities remain authoritative for policy decisions; replay mismatches, if any, are recorded and do not replace them. No weight or tokenizer is saved/modified. The CPU decision timings separately include float64 softmax from stored logits, table lookup, rule selection and input checks, over1000 batch calls and3 single calls per question. These timings are not paid LLM inference. They should not be presented as a measured end-to-end pipeline sum: classifier timing already includes its standard argmax path, and the components were timed separately. No GPU work is added by the lightweight CPU rule.

## Interpretation: distinct outcomes

Classification metrics describe recovery of fixed-tier labels; routing correctness describes actual selected-model success; total cost describes spending; cost per correct answer describes a ratio. None alone establishes superiority. A low cost-per-correct ratio can coexist with a large loss in absolute correctness. Higher F1 or higher-tier use can incur additional cost without useful quality gain. Observed nondominance expresses tradeoffs without inventing an acceptable quality-loss budget. Shared-calibration bin estimates and mean costs can fail on assessment; their failures are retained rather than triggering more search.

## Limitations and recommendation

The policy-assessment split prevents direct new parameter fitting on assessment IDs, but all81 assessment questions previously contributed to validation analyses and classifier checkpoint selection. Five Hard and ten Medium labels offer inadequate support for a reliable independent minority-performance claim. Classifier seeds are not independent question samples. The empirical success table has potentially sparse predicted bins, uses a fixed empirical prior, ignores within-bin score variation and cannot guarantee calibrated probabilities. Mean calibration costs omit request-specific bill variation. Multiple predeclared operating points and repeated exploratory validation create selection risk even without a search. No final test result or deployed quality guarantee follows.

**Recommendation: finalize the current PoC as an exploratory, reproducible demonstration, while preserving the observed tradeoffs and unsuccessful policies. Further methodological investigation is required before claiming a reliable cost-aware improvement or choosing a deployment policy.** The single next methodological step is to freeze one externally specified utility/quality objective and design a prospectively untouched assessment protocol for it. Any new data collection or final-test use requires separate explicit authorization; neither is performed here. Do not choose a favorable seed or a frontier point as “best” from this assessment.

## Preservation and reproducibility

EXP-000 through EXP-005 and all prior diagnoses, sources, labels/splits, model weights and reports are protected by SHA-256 before/after checks. New outputs are isolated here. The protocol, exact fixed IDs, calibration-only parameters, pre-assessment decision locks, per-seed predictions/confusions, success diagnostics, actual routing bills, Pareto tables and overhead measurements are retained. The registry receives20 unique seed-policy rows with training_time=0, blank test_macro_f1 and explicit assessment scope; report notes receive an append-only entry with prior byte backups. No classifier is retrained, no threshold is tuned, and no final test data is used for optimization or evaluation.

Read-only verification: `.venv/Scripts/python.exe scripts/run_exp006.py --verify-only`. The runner refuses an existing experiment directory/ID and has no automatic retry or expanded search. STOP after EXP-006.
