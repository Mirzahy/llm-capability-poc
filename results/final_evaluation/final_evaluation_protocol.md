# Final evaluation protocol — FINAL-PROTOCOL-v1

Status: prepared and content-hash sealed on 7 December 2026. **Execution is not authorized by this document. No final evaluation was performed in STEP9.** The future run is named FROZEN-001_confirmation. A separate explicit instruction is required before execution.

## Research objective, target and frozen populations

The thesis, “Prediction of LLM Capability Requirements from User Requests for Cost-Efficient Model Routing,” investigates whether request text predicts minimum observed successful LLM tier and supports a favorable routing quality–cost trade-off. Small=`deepseek-v3.1-terminus`, Medium=`deepseek-r1-0528`, Strong=`gpt-5` remain identical across SimpleQA and LiveCodeBench. Labels0/1/2 are Easy (Small passes), Medium (Small fails/Medium passes), Hard (first two fail/Strong passes). All-fail is Unresolved=-1. This is a pool-relative observed-outcome target; non-monotonic successes preclude a guarantee that later tiers succeed. No label change, alternative pool, TargetB label or new dataset is authorized.

Classifier evaluation uses resolved requests only. Routing uses all complete requests, including Unresolved; all selected LLMs' stored outcomes on Unresolved remain zero, and the selected response's cost is still charged. Three-class classifiers have no abstention/fourth-class target and cannot claim to identify requests that none of the pool can solve. Request text is the sole classifier input; outcomes/costs/labels are evaluation metadata only.

Previously audited test construction counts, reproduced here as population definitions rather than performance:

| Dataset | Complete routing n | Resolved classification n | Easy | Medium | Hard | Unresolved |
| --- | --- | --- | --- | --- | --- | --- |
| simpleqa | 655 | 366 | 172 | 66 | 128 | 289 |
| livecodebench | 160 | 139 | 104 | 24 | 11 | 21 |

Use EXP000 snapshot `evidence/data/processed/{dataset}.json` and `{dataset}_splits.json`, not regenerated datasets. Label/score/cost/index arrays are frozen in those bytes. Saved question hashes and request-group membership are authoritative. Original upstream release `split=test` names the source corpus, distinct from the later PoC test partition. The pinned release archive/source provenance and all selected six raw evaluations are hashed references. Pool selection used training correctness/costs for ranking, but full-corpus presence/validity for coverage eligibility; this held-out availability conditioning remains a limitation.

## Experimental history and candidate eligibility

| Evidence | Experimental scope | Final treatment |
| --- | --- | --- |
| EXP-000 | Original fitted TF-IDF classifiers, DistilBERT, majority/length controls; original test metrics already exposed. | Original LR/SVM/DistilBERT promoted exactly as trained; saved majority descriptive control; length retained historically only. |
| EXP-001 | Balanced Linear SVM on LiveCodeBench; validation-only controlled class-weight experiment. | Preserved methodological evidence; excluded from final candidate matrix. |
| EXP-002 | Head-and-tail truncation DistilBERT; validation-only. | Preserved; excluded. No head-and-tail preprocessing transfer. |
| EXP-003 | Weighted-mean cross-entropy DistilBERT; validation-only; seed42 Easy collapse. | Preserved; approach A and its replication not final candidates. |
| DistilBERT diagnosis | Frozen validation probability/logit diagnosis; no training. | Preserved evidence; no new decision rule. |
| EXP-004 | Fixed example-count denominator weighted CE; seed42 checkpoint selected on validation. | Selected epoch2 reused as one of four fixed-denominator candidates. |
| EXP-005 | Three additional paired seeds plus reused seed42; validation-only. | All four B checkpoints retained. A replicas preserved, not promoted. |
| EXP-006 | Exploratory validation calibration/assessment routing rules with prior checkpoint-selection dependence. | Rules not promoted. Original argmax only; no threshold refitting. |
| STEP 8 | All5381 labels verified; nonmonotonic patterns, nine empty/zero-cost GPT-5 records and five negative-token metadata defects. | Primary fixed tier; as-recorded costs and prospective S1; eligibility/test-history disclosures. |

Selection for this matrix follows the requested comparison, not a new performance-based search. Unsuccessful experiments remain immutable evidence. No additional classifier is trained, no model is refit on train+validation, no checkpoint is selected again, and no weighted DistilBERT is transferred to SimpleQA.

| Dataset | Classifier | Training seed | Previously selected epoch | Selected C | Frozen checkpoint / pipeline |
| --- | --- | --- | --- | --- | --- |
| simpleqa | logistic | 42 | — | 10.0 | `results/experiments/EXP-000_baseline/evidence/models/simpleqa/logistic.joblib` |
| simpleqa | svm | 42 | — | 1.0 | `results/experiments/EXP-000_baseline/evidence/models/simpleqa/svm.joblib` |
| simpleqa | distilbert | 42 | 3 | — | `results/experiments/EXP-000_baseline/evidence/models/simpleqa/distilbert` |
| livecodebench | logistic | 42 | — | 10.0 | `results/experiments/EXP-000_baseline/evidence/models/livecodebench/logistic.joblib` |
| livecodebench | svm | 42 | — | 10.0 | `results/experiments/EXP-000_baseline/evidence/models/livecodebench/svm.joblib` |
| livecodebench | distilbert | 42 | 1 | — | `results/experiments/EXP-000_baseline/evidence/models/livecodebench/distilbert` |
| livecodebench | distilbert_fixed_denominator | 7 | 3 | — | `results/experiments/EXP-005_paired_seed_replication/runs/seed-007/B_fixed_denominator/models/epoch-03` |
| livecodebench | distilbert_fixed_denominator | 21 | 2 | — | `results/experiments/EXP-005_paired_seed_replication/runs/seed-021/B_fixed_denominator/models/epoch-02` |
| livecodebench | distilbert_fixed_denominator | 42 | 2 | — | `results/experiments/EXP-004_distilbert_fixed_denominator/models/epoch-02` |
| livecodebench | distilbert_fixed_denominator | 123 | 2 | — | `results/experiments/EXP-005_paired_seed_replication/runs/seed-123/B_fixed_denominator/models/epoch-02` |

All original classical models retain saved TF-IDF word unigrams/bigrams, max40000 features, sublinear TF and saved vocabulary/IDF/default preprocessing. Original Logistic Regression C=10 for both datasets; original SVM C=1 for SimpleQA and C=10 for LiveCodeBench. Preserve saved estimator settings, including random_state42, class_weight and max_iter; do not force coding C onto SimpleQA. Frozen joblib pipelines determine every other estimator parameter. Original DistilBERT is unweighted, selected epoch3/max128 on SimpleQA and epoch1/max512 on LiveCodeBench. Its initial model revision was `distilbert/distilbert-base-uncased@12040accade4e8a0f71eabdb258fecc2e7e948be`; evaluation loads local fine-tuned weights only.

Fixed-denominator coding checkpoints use prefix512 and the previously trained class-weighted CE with sum(weighted per-example NLL)/microbatch example count. Training was three epochs, learning rate2e-5, AdamW weight_decay.01, batch4, accumulation4, linear decay/no warmup, seed-specific fresh pretrained initialization and strictly greater validation MacroF1/earliest epoch tie selection. Training weights [0.45571333169937134,2.02402400970459,3.209523916244507] in Easy/Medium/Hard float32 order remain historical configuration, not an inference reweighting. Epoch choices are already fixed: seeds7/21/42/123 → epochs3/2/2/2. Retain every seed; seed42 is reused from EXP004, not retrained or duplicated as another sample.

`candidate_matrix.json` fixes exact references and order; full historical metadata/configs and every checkpoint/tokenizer file are hashed in `artifact_references.json` and the manifest. Saved tokenizers, vocabulary, request/starter-code construction and prefix truncation are unchanged. Final inference is eval/inference_mode float32, batch4, dynamic padding without multiple-of8, and no autocast; training fp16 does not imply fp16 inference. Offline local-only loading is required.

## Routing policies and controls

The sole main policy is original class argmax with0→Small,1→Medium,2→Strong. Logistic Regression and LinearSVM preserve saved `.predict()` behavior/class order, including their own tie behavior; neural ties select the first index as in original argmax. No probability calibration, cost threshold, margin rule, new policy fitting or EXP006 promotion occurs. Neural class softmax is not assumed to be LLM success probability.

Always Small, Always Medium and Always Strong are fixed routing controls on exactly the same requests. Their deterministic tier choices need no classifier. The saved EXP000 majority pipeline is an additional descriptive classification/routing reference, preserving the original train-derived majority without refitting; the length baseline stays historical evidence and is not silently added. No privileged retrospective cost oracle is a deployable primary comparison. Controls may have descriptive classification sanity metrics, clearly separated from fitted candidates.

## Endpoints, signs and denominators

**Primary classification endpoint:** MacroF1 on resolved test requests with fixed labels[0,1,2], arithmetic mean of class F1, zero_division=0, no support weighting. Also report accuracy, macro precision/recall, weightedF1, per-class precision/recall/F1/support, Medium and Hard recall, true-row/prediction-column confusion matrices and predicted counts. Resolved predicted distributions and all-complete route-choice distributions have explicit different denominators. No metric is computed on real test records in this preparation step.

Routing endpoints on all complete requests:

| Metric | Frozen definition |
| --- | --- |
| Correct-answer rate / count | Sum selected recorded binary scores / N, and the numerator count |
| Total / average recorded cost | Sum selected original response bills in USD / total divided by N |
| Cost per correct | Total bill / number correct; undefined if no correct answers |
| Savings versus AlwaysStrong | 1 − total candidate bill / total Strong bill, same population; negative values allowed; undefined if Strong bill zero |
| Correctness loss versus AlwaysStrong | 100×(Strong success rate − candidate success rate), percentage points; negative means gain |
| Under-routing / over-routing | Chosen index less/greater than fixed-tier label, among resolved only; counts and fractions; Unresolved excluded |
| Severe tier errors | Hard→Easy and Medium→Easy counts; per-class recall remains separate |
| Computational overhead | Cold-load time separately; batch/single-request latency, CPU RSS and GPU allocated/reserved memory; definitions in config/plan |

Undefined ratios are null plus reason, never zero or infinity. Under/over-routing describes tier assignment, not actual LLM answer correctness. Non-monotonicity means these notions can disagree. No classifier overhead is converted into USD or added to LLM bills; no independent monetary conversion exists. These are recorded generator-response costs, not deployment invoices, judge expenses or complete system expenditure.

CPU memory is sampled process RSS, reported absolute peak and incremental peak above post-load baseline, including libraries. GPU values describe PyTorch allocation/reservation, not whole-board usage; GPU fields are null for classical models and constants. One-model fresh subprocesses, BLAS1/Torch4, GPU synchronization, warmup, five passes and first100 sorted singles are fixed in evaluation_config.json. All timed repeated predictions must agree. Hardware/versions are frozen to preparation_environment.json; no automatic fallback or altered precision/batch. Latency intervals/quantiles describe this machine and measurement sequence, not population-independent speed claims. Training times are existing historical metadata, with instrumentation caveats, not new measurements.

## Prespecified comparisons and interpretation

**P1, the single primary inferential contrast:** LiveCodeBench arithmetic mean of the four fixed-denominator seed MacroF1 values minus the original EXP000 DistilBERT MacroF1. Compute each seed metric separately on the identical requests and mean the resulting four metrics; do not ensemble logits/predictions or average confusion matrices before F1. Positive favors fixed denominator; negative/null results are retained. The 95% paired cluster-bootstrap interval for this difference is the prespecified uncertainty summary, not proof of pristine independent confirmation.

All matrix candidates' primary endpoint values remain prominently reported on each dataset. Original SVM/DistilBERT versus Logistic Regression on each dataset, each coding weighted seed and its mean versus original DistilBERT, and comparisons with saved majority/constants are secondary/descriptive. Main routing tables compare every method with AlwaysStrong on the same population and show its joint correctness/cost coordinates; weighted-versus-original DistilBERT routing differences are descriptive. No p-values or multiple-testing significance claims are planned. Other intervals are pointwise descriptive and are not simultaneous familywise intervals. P1 compares a developed method with one original unweighted checkpoint; it does not isolate loss normalization as a causal change or estimate baseline training-seed variability. The historical EXP005 matched A/B seed comparison addresses that narrower normalization question on validation data.

Report every fixed-denominator seed, arithmetic mean, sample SD(ddof1), minimum, maximum and range of scalar metrics. Compute the same summaries for seed-specific differences against original DistilBERT. Cost/correct aggregate is the arithmetic mean of per-seed ratios, explicitly labeled; it is not ratio of pooled correct totals. If any seed ratio is undefined, that aggregate is undefined and the count is given. Four seeds are four trained classifiers on one shared test set, not four independent datasets or enough evidence to estimate all possible training-seed variability. No favorable seed becomes a sole representative.

Quality, cost, classificationF1 and cost-effectiveness remain separate conclusions. Identify empirical nondominated strategies using both lower/equal cost and higher/equal correctness, with at least one strict improvement; ties do not dominate. Show all candidates and constants. Seed means describe an average of fixed operating points, not a deployable ensemble. No acceptable quality-loss budget, post hoc threshold, selected frontier winner or superiority-by-F1-alone is introduced.

## Paired uncertainty and small-support limitations

The sealed `metric_implementation.py` defines the exact arithmetic, class order, zero division, cluster draws, percentile interpolation and ratio handling. Exactly10000 paired bootstrap resamples draw original saved request groups with replacement; all questions in a drawn group are retained, including multiplicity. This preserves known near-duplicate clustering rather than pretending related requests are independent. Sampling units are groups, and estimates remain request-weighted. Each draw is reused for all candidates, four seeds and constant controls, and classification/routing masks are then applied. One scope-specific SHA256-derived PCG64 stream is fixed for SimpleQA primary, LiveCodeBench primary and SimpleQA S1. No label stratification or seed resampling occurs.

P1 recomputes each seed MacroF1 on the same draw, averages those four metrics and subtracts original DistilBERT MacroF1 on that draw. Seed-mean routing differences similarly average seed metrics within each draw. Percentile95% intervals use linear2.5/97.5% quantiles. Group sampling may change row count: bootstrap total-cost estimates use original N × bootstrap average cost; point totals use exact observed N. Save the draws and replicate statistics for reproducibility. No cherry-picked redraws. Empty-resolved replicates are undefined; missing-class replicates retain the three-label zero_division0 rule. Record finite/undefined counts and missing Medium/Hard frequencies, flagging intervals with <95% valid replicates.

CI endpoint set: accuracy, MacroF1, each class recall; routing correctness rate, average/total cost, cost/correct, savings, correctness-loss pp, and under/over fractions; plus differences for frozen comparisons. Other requested metrics receive point estimates and seed spread. Uncertainty is conditional on these fixed models, seeds, observed benchmark outcomes and sampled request groups. It does not measure judge error, stochastic LLM-generation uncertainty, generalization to new pools/datasets, or pristine test independence. LiveCodeBench has only24 Medium and11 Hard test requests (aggregate construction facts), so single-question changes can materially shift recall/F1 and bootstrap intervals can be discrete/unstable. SimpleQA's Medium support is66. Report support and confusion matrices without overinterpreting small differences. Four seeds do not multiply minority support.

## Source anomalies and prospective S1 sensitivity

Primary analysis preserves all original labels, scores, costs and partitions. Nine SimpleQA GPT5 records have empty output, cost0 and stored failure/categoryC; five have negative completion-token counts, a confirmed source metadata defect. Zero-cost empty outputs do not prove free inference; their actual charge, runtime cause and counterfactual success cannot be recovered. Original labels agree with stored failures, but those failures need not establish intrinsic inability. No imputation, corrected generation, repricing or exclusion changes the primary benchmark.

**S1 (prospectively specified, not run here):** exclude whole audit-identified affected SimpleQA test request IDs for every candidate/control, keeping all remaining original labels/scores/costs unchanged. Nine affected IDs across splits are frozen in anomaly_sensitivity.json, of which three are in the test partition. Reuse primary predictions, recompute all requested endpoints and the descriptive comparisons on the same filtered population, with its own paired cluster stream. Expected S1 population652 complete and365 resolved; no training/validation rows are removed or refitted. AlwaysStrong denominators also use the filtered population. Memory/latency reference primary measurement with a caveat, rather than claiming filtered timings. Keep primary results authoritative and place S1 separately; it changes case mix and is not a corrected-cost benchmark. It cannot be used for model/policy selection or to replace an unfavorable primary result. No cost imputation, alternative TargetB labels or further sensitivity analyses are approved by this protocol.

## Historical exposure and remaining methodological boundaries

**The existing test partition is not a completely untouched holdout.** EXP000 already reported test metrics, and subsequent development was informed partly by its observed weaknesses. Upcoming evaluation is a disclosed final frozen confirmation on the existing partition, not pristine independent validation. Freezing now prevents additional adaptation; it does not repair historical exposure or adaptive validation reuse. The pool's full-corpus evaluation-availability eligibility is also disclosed. Test construction counts, anomaly IDs and source hashes were used to specify integrity/populations, not to choose a checkpoint, threshold, seed or performance budget.

All later results, including negative effects and failures, must be reported. No test-driven refitting, seed selection, policy/threshold tuning, changes to labels/splits, pricing assumptions or extra sensitivity exclusions are allowed. New methodological choices require a separately versioned prospective protocol and explicit authorization, with already observed outcomes disclosed; no in-place rewrite/reseal. This protocol leaves no methodological choice open for the defined comparison. Actual costs behind zero bills and scoring reliability remain unresolvable evidence limitations, handled explicitly rather than invented corrections.

## Read-only execution plan, outputs and failure handling

`protocol/execution_plan.md` provides the exact ordered implementation steps, frozen input/reference paths, prediction/measurement contract, metrics and uncertainty algorithm, sensitivity, report/figure schema, historical-vs-new labeling and stop rules. `evaluation_config.json` is machine-readable; `candidate_matrix.json`, `frozen_partitions.json`, `anomaly_sensitivity.json`, environment/requirements and artifact checksums complete the contract. No test-capable runner has been executed or supplied in STEP9. A later mechanical implementation must satisfy these sealed choices and synthetic conformance checks before reading performance outputs; it must not introduce a methodological choice.

Future outputs are exclusively under `results/final_evaluation/FROZEN-001_confirmation/`, separately identifying primary datasets, S1, uncertainty, overhead, figures, historical_EXP000_reference and provenance. No source/global model/result, historical registry or labels may be overwritten. Historical original test result files are currently hashed only. If referenced numerically after separately authorized evaluation, they must be clearly labeled historical, separate from fresh values and their changed uncertainty implementation.

Checksum/version mismatch, unexpected IDs/classes, OOM or inconsistent repeated predictions stops execution, preserves partial output/failure evidence and prohibits automatic fallback/retry, model skipping or new experiments. No CPU/batch/precision substitution is allowed. If a future executable runner or environment must change, amendments/authorization happen before further test inference, with any prior exposure disclosed. Raw LLM responses are never regenerated and coding outputs are not executed by this final routing simulation.

## Seal, preservation and verification

`protocol/manifest.json` contains this document's SHA256, every sealed protocol file, exact referenced data/checkpoint/tokenizer/config/code hashes, protected historical hashes, unchanged registry digest and append-only notes digests. `protocol/SEALED.sha256` holds the manifest digest. Retain the manifest digest from the STEP9 final response as an external integrity anchor. This is a SHA256 content-integrity seal, not a digital signature, trusted timestamp or tamper-proof storage; changing both local files cannot preserve the externally retained digest. Files are immutable by protocol policy: no overwrite, in-place amendment or silent reseal.

Verification-only command (safe, no inference):

```powershell
.venv/Scripts/python.exe scripts/seal_final_protocol.py --verify-only
```

The preparer has no final-evaluation execution mode. Preparation verifies prior EXP000–EXP006 and label-audit manifests, performs pure-array synthetic metric checks only, saves no real test predictions/metrics, and appends STEP9 notes while preserving all historical bytes. Separate explicit authorization is required for the subsequent frozen execution. **STOP after protocol sealing and verification.**
