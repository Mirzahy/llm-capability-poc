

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
