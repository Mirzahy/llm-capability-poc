# STEP 2: diagnosis and prioritized improvement proposals

7 December 2026. Existing EXP-000 evidence only; no improvements executed.

## Decision and evidentiary limits

The consolidated [baseline results summary](EXP-000_baseline/baseline_results_summary.md) contains the measured tables and detailed provenance. All six reference F1 values remain unchanged. The three recommendations below test different hypotheses and must be isolated; do not combine weighting, input changes, relabeling and hyperparameter tuning in one run.

Verified outcomes are not causal explanations. Coding DistilBERT predicts Easy on all 160 saved test requests; all three primary classifiers have zero Hard coding recall. Class imbalance, truncation, representation suitability and stochastic/noisy success labels are candidate contributors. There is no ablation identifying their causal shares, no saved validation prediction vector at each neural epoch, and no multi-seed estimate. Scalar validation F1 matching majority does not independently prove every epoch's validation choices were Easy.

Before any run, confirm the primary estimand: lowest successful fixed tier in this pool, with monetary routing quality assessed separately. This agrees with the supplied explicit Easy/Medium/Hard mapping but requires qualification of 'cheapest' wording; formal proposal text was not included in preserved evidence. This clarification is a methodological prerequisite, not permission to relabel.

## Priority 1 — Test class weighting with the existing coding LinearSVC

| Item | Plan |
| --- | --- |
| Evidence | Coding resolved training counts: 493 Easy / 111 Medium / 70 Hard. Unweighted SVM test Macro F1 0.3486; Medium recall 0.125, Hard recall 0. It is the strongest observed coding baseline but still misses every Hard request. Coding logistic/DistilBERT also have zero Hard recall. |
| Single proposed modification | Set LinearSVC class_weight='balanced', computed only from resolved training labels. Freeze C=10, the baseline selected value. Do not retune C, alter thresholds, oversample, or change features in this experiment. |
| Hypothesis | The unweighted decision objective favors the dominant class; increasing minority error weights can improve Medium/Hard decision boundaries while keeping the representation fixed. Imbalance is not assumed to be the only cause. |
| Expected metrics, not promised results | Primary: validation Macro F1. Secondary: validation Medium/Hard recall and per-class F1, balanced accuracy/macro recall, confusion counts, prediction distribution. Also report overall accuracy, precision, under/over-routing, full-test recorded cost/correctness and overhead. Accuracy or routing cost may worsen; minority recall alone is not sufficient. |
| Leakage-safe evaluation | Predeclare this one weighted configuration before fitting. Use training counts only for weights; compare to saved unweighted validation Macro F1 0.4130577. Do not search settings using baseline test errors. Execute the frozen test evaluation once after validation analysis is locked and report it even if unfavorable; no subsequent test-guided tweaks. |
| Fair-comparison invariants | Same coding question IDs and group partitions, fixed-tier label vector, three LLMs, unresolved exclusion/retention rules, tokenizer/vectorizer settings, max 40,000 features, ngrams (1,2), sublinear TF, C=10, max_iter=5000, seed 42 and metrics. Fit TF-IDF only on the same training rows. Save outputs separately from EXP-000. |

This is the single best next experiment because it changes one inexpensive component and tests a weakness shared by all three coding classifiers. It is not guaranteed to improve routing: predicting higher tiers can spend more, and nonmonotonic success can reduce the expected benefit. A later neural weighting experiment should have its own ID, rather than silently extending this one.

## Priority 2 — Test information retention at the same DistilBERT token budget

| Item | Plan |
| --- | --- |
| Evidence | At 512 tokens, 29.99% of coding training requests, 35.44% of validation and 33.75% of the full test subset exceed the limit. The whole-corpus rate is 31.37%. The saved policy retains only the prefix; test predictions collapse to Easy. Loss decreases but validation Macro F1 is flat across three epochs. |
| Single proposed modification | Replace prefix-only selection with a predetermined head-and-tail policy at the same total limit of 512. For a single DistilBERT sequence with two special tokens, retain 255 initial and 255 final content tokens when truncation is necessary; retain the original sequence when it fits. This is a future proposal, not a policy applied now. |
| Hypothesis | Retaining late constraints/examples/starter code improves request representation compared with prefix-only truncation. The policy still discards middle content; no assumption is made that the tail is always the most useful part. |
| Expected metrics, not promised results | Primary: validation Macro F1; secondary: minority recall/F1, prediction diversity, validation error rates by training-defined length bands, full-test routing correctness/cost, unchanged token budget, measured time/VRAM. Overall gain may be masked by majority collapse; a null result does not prove truncation harmless. |
| Leakage-safe evaluation | Fix the head/tail rule from this hypothesis and training/validation information before evaluation. Do not choose token positions from observed test mistakes or add a search over many truncation policies. Use validation Macro F1 to select the checkpoint under the original tie rule; evaluate the frozen test once. Record length-stratified results with bands fixed on training only. |
| Fair-comparison invariants | Same coding IDs, partitions, labels, pretrained checkpoint revision, tokenizer, seed, three-class head, unweighted loss, 3 epochs, 2e-5 learning rate, AdamW, physical/effective batch, FP16 and checkpoint selection. No class weighting or architecture change in this ablation. Use EXP-000 as its comparator, not a mixture of priority-1 changes. |

This is an input-policy ablation, not a long-context model replacement. The saved classical failures show that full text alone does not guarantee minority discrimination. More epochs, a new encoder, gradient changes and larger grids would confound the intended comparison and are not part of this proposal.

## Priority 3 — Evaluate target-definition sensitivity without replacing baseline labels

| Item | Plan |
| --- | --- |
| Evidence | Fixed-tier labels differ from cheapest realized successful bills on 3/2,444 resolved SimpleQA questions (0.12%) and 51/954 resolved coding questions (5.35%). Coding differences are 30 train / 11 validation / 10 test. These are narrower than all cost-order reversals and follow from request-specific bills, not failures of the preserved assignment rule. |
| Proposed modification | In a separately authorized label-version study, retain the fixed-tier target as primary and create a separate sensitivity target that identifies the selected successful model with the lowest recorded per-question cost. Predeclare ties by fixed tier order; leave Unresolved as Unresolved and exclude missing evaluations separately. Keep both label versions and provenance; never rewrite EXP-000. |
| Hypothesis | Target definition changes some coding decisions and cost/quality trade-offs. Lowest-realized-cost labels may better match a literal billing objective, while fixed tiers may offer a more stable capability proxy. Neither is assumed to be easier to predict or universally superior. |
| Metrics | First quantify label transitions, class balance and conditional disagreement counts. If later authorized to fit matched routers, report validation/test classification scores for each target with explicit version labels, plus common downstream actual cost, correctness, cost per correct answer, under/over-routing defined for the chosen target and predictor overhead. No numerical improvement is guaranteed; F1 across different targets is not a direct performance comparison. |
| Leakage-safe evaluation | Version labels using the predetermined benchmark rule, not test-driven model selection. Any weighting/model settings must be chosen on that target's training/validation data only. Test outcomes necessarily define evaluation reference labels, but must never choose the rule, pool, hyperparameters or preferred target. Keep the original test untouched for further design decisions and plan a separate confirmatory evaluation later. |
| Fair-comparison invariants | Same three LLMs, raw recorded outcomes/costs, original question/group partition IDs, resolved set, request-only features and matched classifier settings/seed when comparing target versions. Only the target version changes; labels, configs and output hashes must be distinct. Deployment bills and correctness must use the same test requests and records. |

Capability and billing should not be conflated. An expensive reasoning model can use fewer billable tokens on a particular request than a nominally cheaper tier, and realized length is unknown at routing time. A response that failed once does not prove the model lacks the capability. A literal lowest-dollar objective therefore differs from minimum ordered capability, even when both are useful research targets. No alternative labels have been generated or evaluated in STEP 2.

## Evaluation discipline and execution prerequisites

The baseline test outcomes are already inspected, so these are exploratory hypotheses, not a pristine preregistered study. Future training/validation selection must not revisit test results for iterative tweaks. A single final test pass per frozen plan limits additional adaptivity but does not erase existing inspection. Strong confirmatory claims ultimately require independent frozen evaluation evidence; no new dataset or split is created or downloaded now.

Before a later authorized run: reserve a unique unused experiment ID, save the complete plan/configuration and hashes, and isolate its result/model paths. The historical runner still writes results/ and models/ in place; output isolation is a required implementation prerequisite, not a model optimization performed in this step. Do not execute it against live baseline output paths. Registry rows should be appended only for actually executed experiments; STEP 2 is analysis, so the existing EXP-000 registry is unchanged and no EXP-001 result is claimed.

No quality-loss tolerance has been supplied. Before deployment-oriented selection, define a quality budget and validation rule; judge cost savings jointly with correctness. Preserve all adverse outcomes, uncertainty, minority-class metrics and unresolved handling. Do not select a model because its test Macro F1 is the highest among repeated trials.

## Single best next experiment

Subject to explicit authorization and confirmation of the fixed-tier primary target: coding LinearSVC with class_weight='balanced', C=10 and every other EXP-000 setting unchanged, compared against the unweighted baseline using validation Macro F1 and minority recall before one frozen test evaluation. It tests a shared, measurable weakness at low computational cost. No retraining, tuning, relabeling or new inference has been performed here.

STOP: STEP 2 is complete. The recommendations are proposals, not authorization to execute STEP 3 or another experiment.
