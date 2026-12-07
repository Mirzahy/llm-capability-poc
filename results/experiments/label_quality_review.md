# Label quality and research-target audit

## 1. Executive summary and scope

This non-training methodological audit independently reconstructs labels from the preserved original benchmark observations. No label-construction defects were found: all 5,381 saved labels, selected score/cost/index vectors, request hashes and saved partitions agree with the independent reconstruction. All selected evaluations have complete binary scores and finite nonnegative recorded costs. However, nine SimpleQA GPT-5 records have empty output and zero cost; five also have impossible negative completion-token counts. These are confirmed source metadata anomalies and a capability/cost interpretation concern. No historical artifacts or registry entries were changed. Report notes were appended with the previous bytes retained.

Observed non-monotonic success is simpleqa: 605/4326 (13.99%); livecodebench: 59/1055 (5.59%). Fixed-tier and cheapest-successful-response labels disagree on 3/2,444 resolved SimpleQA requests (0.123%) and 51/954 LiveCodeBench requests (5.346%). These are different target definitions, rather than evidence of incorrectly implemented labels.

Retain **Target A: minimum observed successful fixed tier** as the primary thesis target. Interpret capability relative to this fixed pool and these recorded evaluations. Keep routing correctness and recorded cost as separate downstream outcomes. Target B is a justified future sensitivity analysis, requiring separate authorization and an explicit evaluation protocol.

Further qualifications matter before final evaluation: pool eligibility used evaluation availability/validity across the full corpus, although ranking used training outcomes; and EXP-000 already reported test results historically. Therefore neither completely training-only pool eligibility nor an entirely never-observed final test set should be claimed. These are methodological limitations, distinct from the source metadata anomalies and from label/split corruption (none observed).

Only source evaluations, label records, metadata and methodology code were parsed. Test-partition reads were restricted to construction/provenance and aggregate label, success-pattern and cost-definition checks. No classifier predictions, classifier test errors or performance files were parsed. No training, inference, classifier scoring, routing simulation, repricing or model selection was performed. Historical classifier artifacts were read only as opaque bytes for checksums.

## 2. Research target definition

The thesis asks whether request text predicts the LLM capability level needed for cost-efficient routing. The operational target is the earliest successful observation in a preselected tier order. It is a pool-relative empirical proxy, conditional on at least one selected model succeeding; it is not a measurement of intrinsic difficulty or a guarantee of future success.

| Dimension | Target A: minimum observed successful fixed tier | Target B: minimum recorded cost among successful responses |
| --- | --- | --- |
| Definition | First success in Small → Medium → Strong | Minimum bill among models with score 1; earlier tier breaks ties |
| Thesis capability objective | Direct operational match, with pool-relative qualification | Predicts the cheapest observed successful model, with weaker capability interpretation |
| Cost-efficient routing | Capability prediction supports a router; efficiency must be measured separately | Direct retrospective per-request bill objective, not an ex ante cost guarantee |
| Non-monotonic success | Keeps first success; later failures remain visible | Compares all successful models; later failure simply disqualifies that response |
| Dependence on pool | Strong; changing pool/order changes labels | Strong; changing pool or available observations changes labels |
| Dependence on token bills | No dependence once order is frozen | Direct dependence on output length, tokenization, provider charges and price regime |
| Reproducibility | Frozen order, observations and hashes reproduce labels | Frozen observations, costs and tie rule reproduce labels |
| Deployment limitation | One observed success is not a calibrated success probability | The realized output bill and success are unknown before generation |

Primary Target A should be described as **minimum observed successful fixed capability tier**. Target B can later test sensitivity to a different objective, while retaining the original labels and reporting the analyses separately. It should not be substituted post hoc because it gives more favorable results. No alternative labels have been written to the processed datasets.

## 3. Exact labeling implementation and independent verification

`src/capability_poc/data.py` accepts correctness only as numeric 0 or 1; `None` remains missing. `label()` returns `None` for any missing selected result, otherwise the first index with score 1, or -1 when all fail. Easy=0, Medium=1, Hard=2, Unresolved=-1. Missing results are not failures. Costs must be finite, numeric and nonnegative; zero is accepted by the original predicate. Nine zero costs are observed in SimpleQA GPT-5 records. Token-count validity and empty-output status are not complete-case criteria in the original implementation; this is an important qualification to “complete.”

`prepare.aligned_records()` joins on SHA-256 of whitespace-normalized request text, rather than relying only on local row indices. For coding requests the starter-code block is recovered from the formatted prompt and appended to the original problem text; generated answers, costs and correctness are not input features. Duplicate question hashes with contradictory score/cost observations are flagged as ambiguous and excluded, not averaged. Complete eligibility requires all three valid evaluations. Non-demo release runs use the lexicographically latest filename per dataset/source-split/model; this is a fixed run-selection policy, not a best-outcome search.

The independent standard-library auditor `scripts/audit_label_quality.py` imports no application label function or classifier. It reconstructs requests, hashes, binary vectors and first-successful labels from the EXP-000 raw snapshot and compares against both the saved snapshot and byte-identical current processed data. It checks all extracted raw-file checksums against provenance and original preservation records, split membership/group IDs, original indices, complete eligibility, and selected-pool training summaries.

| Dataset | Available / complete / excluded | Missing evaluations / scores | Invalid / zero costs | Duplicate / contradictory rows | Label mismatches | Other construction mismatches |
| --- | --- | --- | --- | --- | --- | --- |
| simpleqa | 4326 / 4326 / 0 | 0 / 0 | 0 / 9 | 0 / 0 | 0 | 0 |
| livecodebench | 1055 / 1055 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 0 | 0 |

Every individual construction-check count is saved in `label_quality_review_artifacts/audit_results.json`. Saved group assignments are disjoint across partitions; saved near-duplicate pair endpoints remain in the same partition. Exact request hashes are unique within each dataset, and case-normalized text does not cross partitions. Cross-dataset exact request-hash overlap: 0. These checks verify the saved construction; they do not prove the absence of all semantic duplicates or benchmark contamination in pretrained LLMs. Near-duplicate detection was not redefined or splits regenerated.

## 4. Selected LLM pool and rationale

The same pool and tier order are used for both datasets and all preserved experiments:

| Role | Exact benchmark identifier | Frozen published input / output USD per million tokens |
| --- | --- | --- |
| Small | deepseek-v3.1-terminus | 0.27 / 1.00 |
| Medium | deepseek-r1-0528 | 0.571 / 2.286 |
| Strong | gpt-5 | 1.25 / 10.00 |

Roles denote relative routing tiers; Small does not assert a small parameter count. Pool selection searched triples in the configured 13-model performance/cost pool. It required strictly increasing published input and output prices, at least 90% common valid coverage on each dataset, at least five training examples in each resolved class, nondecreasing training mean correctness, and increasing training mean recorded cost on both datasets. Eligible pools were ranked by mean Small-to-Strong training correctness gain over the two datasets, then lower summed mean training cost, then lexicographic identifiers. Four candidates were saved; the selected pool's mean gain was 0.2226594301 and summed training mean cost 0.0982052199 USD. This audit verifies the existing selected-pool statistics and saved ordering; it does not conduct another pool search.

| Dataset | Selected LLM | Training n | Observed training success % | Mean recorded cost USD |
| --- | --- | --- | --- | --- |
| simpleqa | deepseek-v3.1-terminus | 3025 | 24.231 | 0.000185098 |
| simpleqa | deepseek-r1-0528 | 3025 | 27.074 | 0.001451980 |
| simpleqa | gpt-5 | 3025 | 47.868 | 0.013298597 |
| livecodebench | deepseek-v3.1-terminus | 737 | 66.893 | 0.001147110 |
| livecodebench | deepseek-r1-0528 | 737 | 80.054 | 0.029403392 |
| livecodebench | gpt-5 | 737 | 87.788 | 0.052719042 |

**Selection provenance qualification:** group splits were constructed first using request text only. Candidate correctness, costs, minimum class support and ranking use training requests only. However, candidate existence and the >=90% complete-coverage predicate use the full corpus, including held-out evaluation presence, nonmissing-score status, cost validity and ambiguous-duplicate status. This is availability-based conditioning on held-out metadata, not an observed use of held-out correctness values in ranking. Earlier shorthand “training-only selection” should be qualified accordingly; historical documents remain preserved. No pool is changed by this audit. The monotonicity constraints are averages on training observations, not per-request guarantees or an external capability validation.

## 5. Dataset and split distributions

Percentages in the first table use all complete requests in that row. Available equals complete in every split; no selected-pool requests are excluded for missingness or ambiguity. Resolved equals Easy+Medium+Hard. Unresolved requests remain in the dataset but are excluded from three-class classifier fitting and classification metrics.

| Dataset | Partition | Available / complete | Resolved | Easy n (%) | Medium n (%) | Hard n (%) | Unresolved n (%) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| simpleqa | all | 4326 / 4326 | 2444 | 1058 (24.46%) | 461 (10.66%) | 925 (21.38%) | 1882 (43.50%) |
| simpleqa | train | 3025 / 3025 | 1710 | 733 (24.23%) | 322 (10.64%) | 655 (21.65%) | 1315 (43.47%) |
| simpleqa | validation | 646 / 646 | 368 | 153 (23.68%) | 73 (11.30%) | 142 (21.98%) | 278 (43.03%) |
| simpleqa | test | 655 / 655 | 366 | 172 (26.26%) | 66 (10.08%) | 128 (19.54%) | 289 (44.12%) |
| livecodebench | all | 1055 / 1055 | 954 | 710 (67.30%) | 154 (14.60%) | 90 (8.53%) | 101 (9.57%) |
| livecodebench | train | 737 / 737 | 674 | 493 (66.89%) | 111 (15.06%) | 70 (9.50%) | 63 (8.55%) |
| livecodebench | validation | 158 / 158 | 141 | 113 (71.52%) | 19 (12.03%) | 9 (5.70%) | 17 (10.76%) |
| livecodebench | test | 160 / 160 | 139 | 104 (65.00%) | 24 (15.00%) | 11 (6.88%) | 21 (13.12%) |

For class-imbalance interpretation, the next table uses **resolved requests only** as denominator.

| Dataset | Partition | Resolved n | Easy % | Medium % | Hard % |
| --- | --- | --- | --- | --- | --- |
| simpleqa | all | 2444 | 43.29 | 18.86 | 37.85 |
| simpleqa | train | 1710 | 42.87 | 18.83 | 38.30 |
| simpleqa | validation | 368 | 41.58 | 19.84 | 38.59 |
| simpleqa | test | 366 | 46.99 | 18.03 | 34.97 |
| livecodebench | all | 954 | 74.42 | 16.14 | 9.43 |
| livecodebench | train | 674 | 73.15 | 16.47 | 10.39 |
| livecodebench | validation | 141 | 80.14 | 13.48 | 6.38 |
| livecodebench | test | 139 | 74.82 | 17.27 | 7.91 |

The saved seed-42 split used request-only connected near-duplicate groups, char-5gram hashed cosine >=0.95, and approximately 70/15/15 GroupShuffleSplit partitions. It was not stratified by pool-derived labels. Label-dependent filtering therefore did not drop a resolved tier; it conditioned classification on solvability. All training and evaluation classes have positive support. LiveCodeBench has few Hard requests, especially nine in validation, limiting stable per-class comparisons and any validation subdivision.

LiveCodeBench resolved Easy prevalence is 73.15% in training versus 80.14% in validation and 74.82% in the test construction audit. Validation therefore has a 6.99 percentage-point excess of Easy relative to training. Its Hard fraction is 10.39% in training and 6.38% in validation. SimpleQA resolved proportions are more similar across partitions, though Medium is consistently the smallest resolved class. These are descriptive label differences, not measured classifier effects or statistical significance claims. Test aggregate counts have not been used to change a model or policy.

Imbalance can favor Easy predictions under accuracy-oriented loss/selection, reduce minority-gradient representation and make accuracy misleading for Logistic Regression, SVM and DistilBERT. It does not by itself explain every error or establish why a particular model collapsed. Preserved EXP-001/EXP-003/EXP-004/EXP-005 evidence already shows that changing weighting or loss normalization has model-dependent consequences; this audit adds no classifier performance measurement. Macro F1 and per-class recall remain necessary alongside accuracy, and routing quality/cost must be evaluated separately.

## 6. All eight observed success patterns

Pattern bits are Small, Medium, Strong. Non-monotonic means an earlier tier succeeds while a later tier fails, equivalent to an adjacent 1→0 transition. Percentages use all complete requests. Split-specific versions are in `success_patterns.csv`.

| Pattern Small/Medium/Strong (1=Pass) | Label | Non-monotonic | SimpleQA n (%) | LiveCodeBench n (%) |
| --- | --- | --- | --- | --- |
| 000 | Unresolved | No | 1882 (43.50%) | 101 (9.57%) |
| 001 | Hard | No | 925 (21.38%) | 90 (8.53%) |
| 010 | Medium | Yes | 146 (3.37%) | 12 (1.14%) |
| 011 | Medium | No | 315 (7.28%) | 142 (13.46%) |
| 100 | Easy | Yes | 113 (2.61%) | 2 (0.19%) |
| 101 | Easy | Yes | 233 (5.39%) | 17 (1.61%) |
| 110 | Easy | Yes | 113 (2.61%) | 28 (2.65%) |
| 111 | Easy | No | 599 (13.85%) | 663 (62.84%) |

Non-monotonic totals: simpleqa: 605/4326 (13.99%); livecodebench: 59/1055 (5.59%). Patterns 100, 101 and 110 remain Easy; 010 remains Medium. In 001 the label is Hard, and 000 is Unresolved. A Hard label means only Strong succeeded in this observation; an Easy label never guarantees Medium or Strong will also succeed. These are confirmed observations rather than internally contradictory labels.

Interpreting the labels as intrinsic difficulty would additionally require a validated capability hierarchy across task families, reliable/repeated success estimates, dependable scoring, stable generation settings and a justification that request-text features generalize beyond this pool. Those assumptions have not been established. A softmax class probability estimates a class-label distribution under the learned task; it does not directly estimate each LLM's success probability, especially with non-monotonic patterns and unresolved requests.

Representative examples below are restricted to training and validation. They illustrate definition differences without exposing final-test questions or classifier errors.

| Dataset | Partition | Reason | QID | Scores S/M/H | Recorded costs USD S/M/H | Fixed → cost label | Request excerpt |
| --- | --- | --- | --- | --- | --- | --- | --- |
| simpleqa | train | nonmonotonic | 00515e16f20aac134b19fcc37913bc8cc71765de9eee760238ad9ef19a7d0a61 | [1.0, 0.0, 1.0] | [4.318e-05, 0.00115815, 0.00399375] | Easy → Easy | From which university in the District of Columbia did New York State Representative Andrew Garbarino earn a Bachelor of Arts degree in History and Classical Humanities? |
| simpleqa | train | nonmonotonic | 00bd1678f9ac30cb7ad826036b47d5362246330e9315fbf01917d0bbbabbeec6 | [1.0, 0.0, 1.0] | [0.00024867, 0.0017472, 0.00931875] | Easy → Easy | What soccer team was the first to be sponsored by the brand New Balance in England? |
| simpleqa | train | nonmonotonic | 00d84c39ed2baa3bb7d447e7a8764cd8a1750331942d54ae941b985fc453595c | [1.0, 0.0, 0.0] | [6.294e-05, 0.00129405, 0.02315875] | Easy → Easy | What surname of a mathematician is engraved on the Eiffel Tower at location NW06? |
| simpleqa | train | cost_disagreement | 0b4b8512ab34d4d5488ef393b4f1afeeae3a89154d19804ade7bef7b664a0a9c | [0.0, 1.0, 1.0] | [0.00091929, 0.026524649999999997, 0.02386625] | Medium → Hard | How many hours, minutes, and seconds in the solar day on Mars are equivalent to 24 hours on Earth? |
| simpleqa | train | cost_disagreement | 486b3a5f0b694cb1ff00c6ed4941f20e01e9a5c408b1b6e4ae8e70e70de1c2b1 | [0.0, 1.0, 1.0] | [0.00016699, 0.012159050000000001, 0.00973875] | Medium → Hard | How many balls did Ishan Kishan play in the Indian Premier League 2019 final match between CSK and MI on May 12, 2019? |
| simpleqa | train | cost_disagreement | ea3d7667078a7a31ea6aa20f351e97a0aa20f062447090d1074354fc2025d134 | [0.0, 1.0, 1.0] | [0.00024199, 0.0086481, 0.00845875] | Medium → Hard | How many balls did Hardik Pandya play in the Indian Premier League 2019 final match between CSK and MI on May 12, 2019? |
| livecodebench | train | nonmonotonic | 002952a9fdf26d372d733536dfb2691252359d4ebf9e0885357984a632a6e0e8 | [1.0, 0.0, 0.0] | [0.00028077, 0.03144675, 0.02574] | Easy → Easy | You are given a string s. Consider performing the following operation until s becomes empty:  For every alphabet character from 'a' to 'z', remove the first occurrence of that char |
| livecodebench | validation | cost_disagreement | 00c06d4db2c36d289371bd9673275d5647540d298907ee4581e62f4ec442be93 | [0.0, 1.0, 1.0] | [0.00051606, 0.061056099999999995, 0.030448] | Medium → Hard | You are given a string source of size n, a string pattern that is a subsequence of source, and a sorted integer array targetIndices that contains distinct numbers in the range [0,  |
| livecodebench | train | nonmonotonic | 024bf695660c5db0a8e608485eb926dff1f9649d69ee0576535dd65c90161b2c | [1.0, 0.0, 1.0] | [0.00197762, 0.04860439999999999, 0.048648] | Easy → Easy | For a positive integer k, the Pyramid Sequence of size k is a sequence of length (2k-1) where the terms of the sequence have the values 1,2,\ldots,k-1,k,k-1,\ldots,2,1 in this orde |
| livecodebench | train | cost_disagreement | 0743ae8849c0cb2bb44f5d68de6467e96c4ccc646a91d619e123eb0c618310bf | [0.0, 1.0, 1.0] | [0.00028257, 0.067877, 0.061422] | Medium → Hard | You are given two strings s and pattern. A string x is called almost equal to y if you can change at most one character in x to make it identical to y. Return the smallest starting |
| livecodebench | train | cost_disagreement | 0d169db0c20714df784afdd0ae5fcf2cb2455ef7d820aedb28473dfc73e2deb8 | [0.0, 1.0, 1.0] | [0.00027578, 0.062183999999999996, 0.031139] | Medium → Hard | Given an array of integers nums and an integer k, return the number of subarrays of nums where the bitwise AND of the elements of the subarray equals k.   Example 1:  Input: nums = |
| livecodebench | train | nonmonotonic | 11d6cd5202493b797fbafdb2f25f9f13e90430e55f32e8f1efedae14cad2c573 | [1.0, 0.0, 1.0] | [0.0008181, 0.06811485, 0.107935] | Easy → Easy | There is a grid with H rows and W columns. Let (i,j) denote the cell at the i-th row from the top and the j-th column from the left. There are N horizontal bars numbered from 1 to |

## 7. Fixed-tier versus cheapest realized successful response

The independent comparison considers only models with stored score=1, then minimizes `(recorded_cost, fixed_tier_index)` using original finite floating-point values, without rounding before comparison. Unresolved requests have no successful-cost target and are retained as Unresolved. Equal minimum bills prefer the earliest successful tier. Missing evaluations/invalid costs would be excluded and reported rather than treated as cheap successful responses. The nine observed zero bills are flagged and retained under the existing validity rule. All nine belong to unsuccessful GPT-5 responses, so none enters the successful-cost competition or explains the 3/51 disagreements. Missing/invalid selected-cost counts are zero; zero cost does not establish genuinely free inference.

| Dataset | Partition | Resolved | Different | % resolved | % all complete | Cost-order violations | Minimum-cost ties |
| --- | --- | --- | --- | --- | --- | --- | --- |
| simpleqa | all | 2444 | 3 | 0.123 | 0.069 | 76 | 0 |
| simpleqa | train | 1710 | 3 | 0.175 | 0.099 | 51 | 0 |
| simpleqa | validation | 368 | 0 | 0.000 | 0.000 | 10 | 0 |
| simpleqa | test | 366 | 0 | 0.000 | 0.000 | 15 | 0 |
| livecodebench | all | 954 | 51 | 5.346 | 4.834 | 384 | 0 |
| livecodebench | train | 674 | 30 | 4.451 | 4.071 | 261 | 0 |
| livecodebench | validation | 141 | 11 | 7.801 | 6.962 | 65 | 0 |
| livecodebench | test | 139 | 10 | 7.194 | 6.250 | 58 | 0 |

| Dataset | Fixed tier → cheapest successful tier | n | % resolved |
| --- | --- | --- | --- |
| simpleqa | Easy → Medium | 0 | 0.000 |
| simpleqa | Easy → Hard | 0 | 0.000 |
| simpleqa | Medium → Hard | 3 | 0.123 |
| livecodebench | Easy → Medium | 0 | 0.000 |
| livecodebench | Easy → Hard | 0 | 0.000 |
| livecodebench | Medium → Hard | 51 | 5.346 |

Disagreements can only move from Easy to Medium/Hard or Medium to Hard, since a lower successful tier would already have been chosen by Target A. They occur when a later successful model produces a lower actual bill than the first successful tier. Per-request cost-order violations are more frequent than target disagreements because a cheaper model may fail or the first successful model may still be the cheapest successful option. A realized-cost disagreement is an objective mismatch, not a label-construction error or a measured correctness-scoring error.

Recorded costs and response lengths vary substantially:

| Dataset | Model | Cost min / mean / max USD | Completion tokens min / mean / max |
| --- | --- | --- | --- |
| simpleqa | deepseek-v3.1-terminus | 0.00001602 / 0.00018574 / 0.00176421 | 5 / 178.6 / 1758 |
| simpleqa | deepseek-r1-0528 | 0.00024635 / 0.00143051 / 0.02692820 | 109 / 659.5 / 12518 |
| simpleqa | gpt-5 | 0.00000000 / 0.01323350 / 0.11969000 | -38 / 1319.7 / 11963 |
| livecodebench | deepseek-v3.1-terminus | 0.00009456 / 0.00112494 / 0.01033903 | 17 / 972.4 / 10072 |
| livecodebench | deepseek-r1-0528 | 0.00123215 / 0.02887231 / 0.06999750 | 501 / 13297.8 / 32490 |
| livecodebench | gpt-5 | 0.00146600 / 0.05205347 / 0.60184500 | 108 / 5134.2 / 60078 |

The frozen selection catalog is dated 2026-11-23; evaluation filenames indicate 2025 collection. The catalog is a selection snapshot, not proof of historical tariffs. The pinned upstream generator first uses `usage.cost` when present, otherwise a configured prompt/completion-token formula, otherwise zero (including calculation errors). The selected Medium backend configuration supplies 0.50/2.15 USD per million input/output tokens, different from the later published catalog; the Small and Strong configurations request provider usage costs. The supporting metadata table records how many Medium bills match that fallback formula. Per-record metadata do not identify whether each bill came from API usage or fallback, so provider invoices and the exact accounting provenance cannot be independently verified.

Bills share the benchmark's USD convention and can support its recorded-cost simulation, with this comparability limitation: provider contracts, tokenizers, generation/reasoning lengths, caching and historical prices are not standardized by a single later catalog. Output length is one documented mechanism for realized ordering reversals, not a measured causal attribution for every disagreement. All 4,326 SimpleQA and 1,055 LiveCodeBench Medium bills match the pinned fallback token-price formula within 1e-9 relative / 1e-12 absolute tolerance, although equality alone does not prove which generator branch executed. Prices alone cannot replace observed bills. Judge/evaluation and classifier overhead are not automatically included in the recorded generator bill; these are recorded LLM response costs, not measured full deployment expenditure. No costs were recomputed or repriced for this audit.

### Confirmed source metadata anomalies

| Dataset | Model | Partition | Fixed label | Score | Zero cost | Negative tokens | Empty output | n |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| simpleqa | gpt-5 | validation | Unresolved | 0.0 | True | False | True | 1 |
| simpleqa | gpt-5 | test | Easy | 0.0 | True | False | True | 1 |
| simpleqa | gpt-5 | train | Unresolved | 0.0 | True | True | True | 3 |
| simpleqa | gpt-5 | train | Easy | 0.0 | True | False | True | 1 |
| simpleqa | gpt-5 | train | Unresolved | 0.0 | True | False | True | 1 |
| simpleqa | gpt-5 | test | Unresolved | 0.0 | True | True | True | 2 |

Nine SimpleQA GPT-5 observations contain empty output, stored judge category C, score 0 and cost 0 (five training, one validation, three test). Five have negative completion-token counts: -36, -21 and -2 in training; two test records have negative counts, reported here only as an aggregate count. All other selected observations have nonnegative token counts, nonempty output and no stored generation/processing-failure marker. Seven of the nine questions are Unresolved and two are Easy; no Medium/Hard label is among these nine. The stored scores thus reproduce the current labels exactly, but an empty response cannot establish the model's underlying inability to solve the request. The release does not establish whether these are failed generation, provider-accounting or other collector problems. The pinned generator rejects None content but does not reject an empty string, and it copies usage token counts without nonnegativity checks; this is a plausible admission path, not proof of the exact runtime cause.

Negative token counts are a confirmed metadata defect. Zero bills with empty outputs are confirmed accounting/response anomalies whose true bill and cause are unknown. Retain these records unchanged and explicitly identify the primary analysis as an as-recorded benchmark analysis. A final protocol must declare their treatment and cost-accounting limits before evaluation; do not silently treat zero as verified free service, impute a price, relabel, remove records or infer a scoring error rate. No alternate classifier scoring or routing was conducted on these cases.

## 8. Label uncertainty and benchmark limitations

| Evidence status | Finding | Consequence |
| --- | --- | --- |
| Verified source behavior | SimpleQA is LLM-as-judge against a gold answer; only grade A is correct, B/C are failures. The grader prompt maps A/B/C to correct/incorrect/not attempted. Selected stored score/letter comparisons agree. | Factual grading differs from executable programming tests; refusal and wrong answer both become Fail. This does not independently validate judge decisions. |
| Verified source behavior, runtime identity unverified | BaseEvaluator defaults to Qwen2.5-72B-Instruct at temperature 0.2 and permits environment overrides; exact collection-time grader environment is not recorded per observation. The parser takes the first capital A/B/C match and defaults to C if absent. | Judge variation/parser sensitivity are plausible uncertainty sources; their activation and error rates are unknown. No regrading was performed. |
| Verified source behavior | LiveCodeBench extracts fenced Python, checks public/private tests with a six-second timeout, and requires every reported test result to be exactly True. Private-test decoding failure falls back to an empty private-test list; an empty total result list can satisfy the all-tests criterion. | Format, timeout and harness behavior can affect success. Stored aggregate scores lack enough test-level detail to measure how often fallback/empty tests occurred; these code paths are risks, not proven bad labels. No generated code or pickle payload was executed. |
| Verified observations | One retained evaluation per selected model/question; duplicate/contradictory retained rows: zero. Generator configurations use temperature 0.2. | A binary recorded outcome is not a repeated-trial probability. Stochasticity is plausible; neither variance nor actual label error rates are measured. |
| Confirmed source defect / anomaly | Five negative completion-token counts; nine zero-cost, empty-output SimpleQA GPT-5 failures, including seven all-fail questions. | Metadata are not universally reliable; recorded failure can include an operational/empty-response event. Underlying cause, counterfactual success and true bills are unknown. No repair or relabeling was performed. |
| Verified observations | Non-monotonic success and all-fail outcomes occur in both datasets. | Tier order is empirical/average, and unresolved requests are outside the supervised label support. Neither observation is automatically noise. |
| Verified selected-pool completeness | No missing/invalid selected evaluations or class-specific complete-case exclusions. | Missingness does not explain the observed selected-pool class imbalance. This does not establish completeness for every other release model. |
| Verified local provenance limitation | Pinned archive and code reproduce the local observations; the coding README names an upstream lite dataset without an immutable dataset revision and original contest metadata are not retained in processed requests. | Do not infer exact original benchmark revision, contamination freedom or deployment generalization from counts alone. |

The audit measures construction consistency and empirical target properties, **not true label error rates**. Without independent adjudication or repeated generation, no percentage can be interpreted as the fraction of semantically wrong labels. Successful completion of this audit does not validate the upstream judges or the capability hierarchy.

## 9. Unresolved questions and conditioning

The first distribution table reports unresolved proportions for every split. Overall, SimpleQA has 1,882/4,326 unresolved requests (43.50%); LiveCodeBench has 101/1,055 (9.57%). Training excludes 1,315/3,025 and 63/737 respectively. Classifier fitting/three-class validation are conditional on at least one selected model's recorded success. There is no supervised fourth-class or abstention target.

Existing routing code uses all complete requests, including unresolved. The chosen LLM's recorded cost is charged, and every selected model has zero correctness on an unresolved request. The privileged retrospective oracle chooses the least recorded bill for unresolved questions while still recording failure; it cannot solve them. This is verified from source code only, without running a routing simulation or reading classifier test choices. A three-class classifier must emit a tier for such inputs and cannot claim to detect unsolvable requests. Deployment will also contain out-of-pool and unsolvable requests; its distribution need not match either benchmark.

The thesis should state separately: (i) capability classification is conditional on observed solvability, and (ii) routing evaluation includes all complete requests and therefore pays for failures on unresolved cases. Do not interpret three-class accuracy/F1 as full-population solvability detection or as the achieved success rate. No fourth class has been introduced.

## 10. Implications for classifier training and routing

The supervised label conveys the earliest successful tier, but selecting a later tier does not necessarily preserve correctness because success is non-monotonic. Classification errors and routing errors are therefore related but not interchangeable. Routing correctness needs the selected LLM's observed outcome; quality, total recorded cost, cost per correct answer, overhead and savings versus a declared reference must be reported separately. Increasing minority recall or Macro F1 is not sufficient evidence of a better quality–cost trade-off. No router or seed is selected on the basis of this audit.

Existing feature generation uses request text rather than model-generated answers or evaluation costs. Saved group and index checks show no observed construction leakage. They cannot rule out pretrained-model benchmark exposure, semantic overlap below the grouping threshold, or adaptive reuse of validation evidence. EXP-006 explicitly remains exploratory because validation supported earlier fitting/checkpoint choices; its assessment subset does not undo that history.

## 11. Methodological recommendations

Retain the existing pool, labels and partitions. Define the primary endpoint as fixed-tier capability prediction on resolved requests and report all-complete routing as a distinct downstream task. Preserve negative results and every retained seed. A future Target B sensitivity analysis should use a separate immutable label artifact and an authorized protocol; this audit does not execute it. Additional independent judging, repeated generation, alternative pools or new datasets would address different uncertainties and require separately authorized work.

The **single recommended next step** is to prepare and seal a final evaluation protocol before any further performance evaluation: name the exact frozen checkpoints/seeds and routing policies, declared primary comparisons, population/denominators, unresolved treatment, as-recorded handling/disclosure of the empty-output and zero-cost anomalies, recorded-cost/overhead definitions, uncertainty reporting and no-adaptation rule, with hashes. State that historical EXP-000 test metrics already exist and that subsequent improvements were validation-driven. Any later test evaluation must be a disclosed frozen confirmation rather than an entirely untouched holdout claim. Do not use this audit's test label/cost aggregates to pick a model, loss, seed, threshold or acceptable quality-loss budget. Final evaluation requires separate authorization.

## 12. Remaining risks, provenance and reproducibility

**Observed defects:** five negative completion-token counts in original SimpleQA GPT-5 metadata. **Observed source anomalies:** nine zero-cost empty responses, all failures; their actual costs and runtime causes cannot be recovered. **No observed construction defects:** selected-pool labels, score/cost/index alignment, hashes, complete-case membership, groups and partitions agree with the defined rules. **Methodological limitations:** held-out availability entered pool eligibility; historical baseline test exposure; single stochastic outcomes; scoring/harness uncertainty; non-monotonic tier successes; conditional classification excluding unresolved; very small minority validation support; adaptive validation reuse; historical/provider cost comparability; uncertain immutable revision of the original coding source. These findings require explicit protocol/thesis disclosure and appropriately bounded claims, not silent relabeling or post hoc pool replacement.

Pinned LLMRouterBench repository: `811df08b1b37646064eeb8cb6acfd498bf99885a`. Hugging Face release revision: `b95870f9e60c589e82f7972c91ffa8de9ca89f85`. Archive SHA-256: `b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1`. All 68 extracted raw-file checksums match preserved provenance and the EXP-000 copies. Original upstream directory `split=test` names the released evaluation corpus; it is not the later PoC test partition. The PoC train/validation/test identifiers are separately frozen in `data/processed/*_splits.json`.

Selected raw evaluation evidence:

| Source | SHA-256 |
| --- | --- |
| results/experiments/EXP-000_baseline/evidence/data/raw/simpleqa/test/deepseek-v3.1-terminus/simpleqa-test-deepseek-v3.1-terminus-20251024_110816.json | a8bfc086627ae4b4dc1c07db8e6c040be2bd6167ad435b8177c2c6ce8b1c9f10 |
| results/experiments/EXP-000_baseline/evidence/data/raw/simpleqa/test/deepseek-r1-0528/simpleqa-test-deepseek-r1-0528-20251025_045315.json | caba2cc8be684f3e328ff5d0d9c4dad2f0b6c8e8b5f3fac8af1d9069e39a77f4 |
| results/experiments/EXP-000_baseline/evidence/data/raw/simpleqa/test/gpt-5/simpleqa-test-gpt-5-20251025_131712.json | dd7ce81675db4167bbfba89c65107ae3dbe2251fc1060ec4ef9b7ed70b01086f |
| results/experiments/EXP-000_baseline/evidence/data/raw/livecodebench/test/deepseek-v3.1-terminus/livecodebench-test-deepseek-v3.1-terminus-20251024_102915.json | 3534dc6067877475b751e94bf0f097c244e3449de1e795b2f267366ac3213424 |
| results/experiments/EXP-000_baseline/evidence/data/raw/livecodebench/test/deepseek-r1-0528/livecodebench-test-deepseek-r1-0528-20251018_090719.json | f567a73f190bb07f6845262c565da5959010abe921a56c55cd1b35cf4b2dcc73 |
| results/experiments/EXP-000_baseline/evidence/data/raw/livecodebench/test/gpt-5/livecodebench-test-gpt-5-20251013_115531.json | 68871a481043a8d129daaf300edc68b94f95df87ba676814c42bbc6bc2f81ad6 |

Supporting directory: `label_quality_review_artifacts/`. It contains aggregate CSV tables, JSON checks, selected source paths/checksums, metadata-only release-run inventory, training/validation-only examples, copied methodology sources/configurations, scope protocol, exact before/append report-note bytes and the SHA-256 preservation manifest. `manifest.json` protects EXP-000 through EXP-006, diagnosis reports, registry, original data, models and configurations; it records the sole append-only notes change separately. Historical artifacts are hashed without loading classifier predictions. Run `.venv/Scripts/python.exe scripts/audit_label_quality.py --verify-only` to verify preservation and audit outputs. Re-running the writing mode refuses existing destinations.

Audit stopped. No optimization, sensitivity experiment or final classifier/routing test evaluation was conducted.
