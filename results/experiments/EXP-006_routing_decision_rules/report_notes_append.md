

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

