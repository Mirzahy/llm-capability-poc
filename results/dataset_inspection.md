# Dataset inspection



This audit was completed before pool selection and training.

Archive: https://huggingface.co/datasets/NPULH/LLMRouterBench/resolve/b95870f9e60c589e82f7972c91ffa8de9ca89f85/bench-release.tar.gz

SHA256: `b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1`

Repository commit: `811df08b1b37646064eeb8cb6acfd498bf99885a`



Actual release layout: `bench-release/{dataset}/{split}/{model}/{dataset}-{split}-{model}-{timestamp}.json`.

Top-level JSON includes performance, time_taken, token totals, cost, counts, model_name, dataset_name, split, demo, records.

Records contain index, origin_query, prompt, prompt_tokens, completion_tokens, cost, score, prediction, ground_truth, raw_output.



## Scoring verification



Both inspected datasets store binary 0/1 scores (null remains missing), verified against the pinned evaluator and collector source.

SimpleQA: LLM grader A -> correct; B/C -> incorrect. This judge can be noisy. No new judge is used.

LiveCodeBench: all test results must be True; this is all-tests correctness, not a fractional pass rate. The source's empty-test edge case and private-test decode fallback can affect reliability; stored outputs are not re-executed.

Source: evaluation/SimpleQA/simpleqa.py; evaluation/LiveCodeBench/livecodebench.py; data_collector/runner.py lines 255-264.



## Coverage and schema



- simpleqa: 29 model/split runs; splits ['subset_500', 'test']; observed record counts [500, 4326].

- livecodebench: 38 model/split runs; splits ['test']; observed record counts [1055].



Inspected 68 actual files; per-file missing scores, costs, zero costs, duplicate indices and texts are in dataset_summary.csv.

The paper's >400K instances, 21 datasets and 33 models describe the whole benchmark; this audit covers two datasets only. Counts below refer to actual files, not those advertised totals.

Numeric indices are local row positions, not globally valid question identifiers. Alignment uses normalized complete request hashes and validates index/text consistency separately.

Multiple runs use latest filename timestamp per dataset/split/model (fixed policy). Demo runs excluded. Missing evaluations are never converted to failure.

All-pool descriptive scores here are exploratory audit statistics; the selection algorithm uses training-partition outcomes only.

Official source: https://github.com/ynulihao/LLMRouterBench and https://aclanthology.org/2026.findings-acl.1881/.

## Missingness and versions

[
  {
    "dataset": "simpleqa",
    "split": "test",
    "model": "intern-s1-new",
    "file": "data\\raw\\simpleqa\\test\\intern-s1-new\\simpleqa-test-intern-s1-new-20251105_064937.json",
    "demo": false,
    "declared_count": 4326,
    "records": 4326,
    "missing_score": 4326,
    "missing_cost": 0,
    "zero_cost": 4326,
    "duplicate_indices": 0,
    "duplicate_text": 0,
    "scores": "[]"
  }
]

Declared-count discrepancies: 0. Duplicate local indices: 0. Duplicate complete request texts within runs: 0.

The all-null SimpleQA intern-s1-new file has 4,326 missing scores and zero costs and is not treated as 4,326 failures. It is outside the configured performance-cost pool.

LiveCodeBench's pinned data/LiveCodeBench/README.md describes code_generation_lite release v6, combining six files for 1,055 problems. The benchmark archive agrees in count, but omits original question IDs, contest dates and an immutable underlying dataset revision. That original version cannot be independently established from count alone; the reproducible data version here is the pinned benchmark archive, not a newly inferred LiveCodeBench revision.

Pinned original SimpleQA test.jsonl: 4326 rows, SHA256 7dda4c314c25895f6d765d71aaf6932acbdc4faf746730f82175fddf788e9ffe; request-hash set matches archived full-test corpus: True. No separate source-dataset revision is encoded in the release; repository commit plus file hash identifies this version.