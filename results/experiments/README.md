# Controlled experimental methodology

Initialized 2026-12-07. STEP 1 preserves and audits EXP-000; it authorizes no subsequent experiment.

## Registry semantics

experiment_registry.csv is one row per (experiment_id, dataset, model), not one row per whole run. Multiple rows under one experiment ID are intentional. The compound key must be unique. Paths are relative to this directory. Routing cost is total recorded USD on the complete test partition, correctness is a fraction in [0,1], and training time is seconds. Empty fields mean unavailable, not zero. EXP-000 date is the historical narrative date; preservation date and date uncertainty are recorded in notes and manifest.

## Future experiment rules

1. Obtain explicit authorization for the next step. Allocate the next unused ID, EXP-001, EXP-002, etc.; never reuse an ID for a changed configuration, rerun seed or alternative pool. Multi-dataset/multi-method comparisons may share one ID if all rows belong to one declared experimental plan.

2. Before running, save an immutable per-experiment configuration describing the hypothesis, single intended change, baseline parent, code commit/worktree state, dependencies, seed, data/model hashes, split IDs, validation selection rule, and output directories. Store everything under results/experiments/EXP-NNN_<name>/, with separately identified model artifacts. Never overwrite EXP-000 or another completed experiment.

3. Keep labels, selected LLMs and existing split IDs fixed for direct classifier comparisons. Any change to them must be a separately authorized experiment with a new dataset/label version and an explicit comparability limitation. Never rebalance a test set. Report unresolved and missing evaluations separately.

4. Tune using training/validation only. Treat the inspected baseline test set as an existing held-out evaluation, not a tuning objective. Plan an independent confirmatory evaluation if iterative decisions become informed by its results. No claim of preregistration should be made retroactively.

5. Save trained weights/tokenizers, complete effective settings, training/validation logs, selected checkpoint, test predictions with question IDs, true labels, per-class metrics/matrices, confidence intervals, per-question routing choices/costs/success and measured overhead. Record failures, OOM retries and unavailable artifacts honestly.

6. Append registry rows after the outputs are finalized. Verify the compound key and the unique experiment folder. State both validation and test macro F1, cost/quality trade-offs and uncertainty. Alternative seeds or methods must not silently replace less favorable runs. A checkpoint selected on validation belongs to the same run; a new training attempt/configuration requires its own identified run.

7. Hash finalized artifacts in a manifest, verify the baseline snapshot, and append factual findings and limitations to report_notes.md under that experiment ID. Preserve prior observations and identify corrections as dated addenda.

## Current execution boundary

The legacy runner still writes top-level results/ and models/. It has deliberately not been changed in STEP 1. Do not run it for new work until a later explicitly authorized implementation isolates experiment outputs. This tracking system defines the required scheme; it does not claim the legacy trainer already enforces future output paths.

Read-only baseline verification: `.venv/Scripts/python.exe scripts/audit_baseline.py --verify-only`. No training or prediction is invoked.
