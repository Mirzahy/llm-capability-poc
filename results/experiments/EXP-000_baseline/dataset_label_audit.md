# EXP-000: dataset and label audit

Audit date: 2026-12-07. Existing evidence only; no labels or partitions modified.

## Selected LLMs and selection rationale

| tier | model_id |
| --- | --- |
| Small | deepseek-v3.1-terminus |
| Medium | deepseek-r1-0528 |
| Strong | gpt-5 |

Freeze question-group partitions before pool selection. Use training outcomes only. Require >=90% common coverage per dataset; ascending input AND output published prices; >=5 examples per resolved label in each training dataset; select maximum mean training correctness gain from small to strong, tie-break by lower summed mean training cost, then model IDs. Require nondecreasing training correctness on each dataset. No final-test outcomes used.

The recorded primary pool maximizes mean training Small-to-Strong correctness gain among four eligible pools (22.265943 percentage points). Nondecreasing correctness is an average training constraint; per-question success need not be monotonic. Existing candidates and selection metadata are preserved, not reselected. Price-snapshot availability excludes some exact catalog IDs, further limiting the search space.

## Counts and exclusions

| dataset | partition | total | Easy | Medium | Hard | Unresolved | resolved_usable_for_classification | unresolved_excluded_from_classification |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| simpleqa | all | 4326 | 1058 | 461 | 925 | 1882 | 2444 | 1882 |
| simpleqa | train | 3025 | 733 | 322 | 655 | 1315 | 1710 | 1315 |
| simpleqa | validation | 646 | 153 | 73 | 142 | 278 | 368 | 278 |
| simpleqa | test | 655 | 172 | 66 | 128 | 289 | 366 | 289 |
| livecodebench | all | 1055 | 710 | 154 | 90 | 101 | 954 | 101 |
| livecodebench | train | 737 | 493 | 111 | 70 | 63 | 674 | 63 |
| livecodebench | validation | 158 | 113 | 19 | 9 | 17 | 141 | 17 |
| livecodebench | test | 160 | 104 | 24 | 11 | 21 | 139 | 21 |

Usable for classification means resolved questions; usable for routing includes unresolved questions. No questions are missing evaluations in the selected full-test pool. Original SimpleQA subset_500 runs are audited separately in the existing file summary; they were not used as an independent train set. Do not add subset counts to full-test questions.

| dataset | model | raw_records | unique_requests | missing_score | missing_or_invalid_cost | duplicate_requests |
| --- | --- | --- | --- | --- | --- | --- |
| simpleqa | deepseek-v3.1-terminus | 4326 | 4326 | 0 | 0 | 0 |
| simpleqa | deepseek-r1-0528 | 4326 | 4326 | 0 | 0 | 0 |
| simpleqa | gpt-5 | 4326 | 4326 | 0 | 0 | 0 |
| livecodebench | deepseek-v3.1-terminus | 1055 | 1055 | 0 | 0 | 0 |
| livecodebench | deepseek-r1-0528 | 1055 | 1055 | 0 | 0 | 0 |
| livecodebench | gpt-5 | 1055 | 1055 | 0 | 0 | 0 |

The full preserved release contains a separate SimpleQA intern-s1-new file with 4,326 null scores and zero costs. It is outside the selected pool and is not counted as 4,326 failed selected-model evaluations.

## Exact label logic

```text
If any selected-model score is missing: exclude separately (missing, not incorrect).
Otherwise scan [Small, Medium, Strong] in this fixed order:
  first score==1 determines Easy=0, Medium=1, Hard=2.
If all scores==0: Unresolved=-1.
Scores must be binary 0/1; no generic threshold at 0.5 is used.
```

Requests prefer origin_query; relevant coding starter code is recovered from the formatted prompt. Ground truth, generated answers, evaluation scores, costs and model IDs are used only for labels/evaluation, not classifier features. Alignment uses SHA256 of whitespace-normalized complete request text; local numeric indices are cross-checked, not used alone to join questions.

## Are the labels truly cheapest-successful labels?

They are lowest successful fixed-tier labels. Model unit prices and mean training costs rise across tiers. Realized per-request costs vary with generated token counts, so this is not an exact per-request minimum-dollar target. The routing oracle instead minimizes actual recorded cost among successful selected models. Cost-order reversals and the narrower count of resolved questions whose assigned tier is actually more expensive than another successful choice are both shown below.

| dataset | nonmonotonic_success_questions | actual_cost_order_reversals | tier_label_not_cheapest_actual_success |
| --- | --- | --- | --- |
| simpleqa | 605 | 76 | 3 |
| livecodebench | 59 | 384 | 51 |

## Duplicates, splits and leakage

| dataset | duplicate_qids | duplicate_normalized_texts | casefold_duplicate_excess | qid_text_mismatches | split_identifier_mismatches | label_logic_mismatches | raw_score_cost_index_mismatches | cross_partition_groups | cross_partition_exact_texts | cross_partition_casefold_texts | saved_near_duplicate_pairs | independently_recomputed_near_crossings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| simpleqa | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 87 | 0 |
| livecodebench | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |

The audit independently repeats only the original fixed request-similarity calculation: lowercased normalized character 5-grams, HashingVectorizer with 2^20 unsigned features, cosine >=.95. It does not refit a classifier or create new partitions. All detected pairs and saved pairs are checked against existing partition IDs. This tests the implemented heuristic, not semantic equivalence or all possible paraphrases. Absence of detected crossings does not prove absence of every form of leakage.

Splits use request groups with seed 42, approximately 70/15/15, before selecting the pool. They are not label-stratified because labels depend on later training-only pool selection. Source review supports training-only TF-IDF and validation-only tuning/checkpoint selection; historical execution order cannot be proved from final files alone.

Detailed counts, pair-set comparison, strict hashes, raw alignment checks and partition-specific tier/bill disagreements: dataset_checks.json and selected_model_coverage.csv.

## Dataset provenance and uncertainty

Preserved data/provenance.json identifies archive/repository revisions and file digests. All 68 extracted source files are copied into evidence/data/raw. The large original compressed archive is hash-referenced at its original local path rather than duplicated. Source-version limitations and scoring semantics are retained in evidence/results/dataset_inspection.md.
