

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

