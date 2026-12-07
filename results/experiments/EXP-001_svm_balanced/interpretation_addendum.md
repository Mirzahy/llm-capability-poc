# EXP-001: interpretation addendum

7 December 2026. Post-run analysis of saved validation predictions and routing records only. No additional fit or inference.

The class-weighted SVM did **not improve minority-class recall, Macro F1, accuracy, or routing correctness** in this single controlled validation experiment. It increased recorded routing cost by **17.38%**, with no additional correct answer. This is an unfavorable validation outcome and is retained without tuning or an automatic retry.

All 141 resolved validation predictions are identical between the original and weighted SVMs. Both have Macro F1 0.4130577025, accuracy 80.14%, Medium recall 2/19 (10.53%), and Hard recall 1/9 (11.11%). Hard-to-Easy errors remain 8, and Medium-to-Easy errors remain 16. The aggregate equality is therefore supported by question-level prediction equality, not just rounded metric agreement.

Only one of the 158 complete validation routes changed:

| Field | Original unweighted SVM | Weighted SVM |
| --- | --- | --- |
| Question SHA256 | b4020a5b4c0434f5461da83b88d559643c29c51a8d885a4cb43c27656d77863b | same request |
| Existing reference label | Unresolved (-1) | unchanged |
| Selected tier | Medium (DeepSeek R1 0528) | Strong (GPT-5) |
| Recorded cost (USD) | 0.069321 | 0.235169 |
| Recorded success | 0 | 0 |

This single unresolved request accounts for the entire **$0.16584800** increase: total cost $0.95429049 becomes $1.12013849. Both routers remain correct on 117/158 requests (74.05%). Savings relative to validation Always Strong fall from 86.69% to 84.38%. The unresolved request was excluded from classification metrics, but correctly retained in routing, which explains why classification metrics are unchanged while routing cost increases.

The [main experiment report](experiment_report.md) contains complete configuration, per-class metrics, confusion matrices, latency, training time, and routing comparison. [comparison_checks.json](comparison_checks.json) records zero changed resolved predictions and one changed overall prediction. Per-question route files identify the exact bills and successes.

The paired Macro F1 bootstrap difference interval [0, 0] follows mechanically from identical resolved prediction vectors. It is not proof that class weighting has zero population effect or that imbalance is irrelevant. This result supports only the narrower conclusion: balanced weights at fixed C=10 and the preserved TF-IDF representation provided no observed minority-class identification gain on this validation set. The learned parameters can change without crossing the same validation argmax boundaries.

No convergence warning occurred. The trained vectorizer exactly matches the baseline vocabulary and IDF values; the class-weight setting is the only deep estimator-parameter change. One candidate fit was executed, and the baseline checkpoint was not refitted.

Recommended next step: retain the negative result and review the remaining representation/label-target hypotheses before proposing another separately authorized, isolated experiment. This run provides no validation evidence for promoting the weighted SVM to final-test evaluation as an improvement. Do not respond by automatically tuning C, altering labels or adding further changes. Final test predictions, classification metrics and routing were not evaluated.

The initial EXP-001 manifest and main report are unchanged. This separately hashed addendum extends interpretation only; it does not replace any measured artifact. STOP after EXP-001.
