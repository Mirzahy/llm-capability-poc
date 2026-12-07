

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

