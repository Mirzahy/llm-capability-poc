# LLM capability prediction: reproducible thesis PoC

Request-only Easy/Medium/Hard classification and offline cost/quality routing using official LLMRouterBench records. No paid APIs or inference services. See [results/poc_report.md](results/poc_report.md) for measured findings, uncertainty and limitations.

## Environment and installation

Executed on Windows 11, Python 3.13.1, NVIDIA RTX **3050** Laptop 4 GB, driver 610.88, PyTorch 2.9.1+cu128 (CUDA 12.8 runtime). The prompt's RTX 3060 was not the detected device. Requirements are the exact successful installed environment, including transitive dependencies; the lock targets this Windows/Python environment. Other Python/OS combinations are not validated.

From this directory in PowerShell:

```powershell
.\scripts\setup.ps1
.\scripts\run_pipeline.ps1 -PrepareData
```

After preparation, the full experiment is one command:

```powershell
.\scripts\run_pipeline.ps1
```

If PowerShell execution policy blocks local scripts, execute the commands inside them directly or use a process-scoped policy consistent with your local rules. Activation is unnecessary: scripts call .venv's Python explicitly. First setup needs internet and several GB for CUDA wheels, the 1.28 GB archive, extracted JSON and model weights. Existing files are reused. Downloads and imports are excluded from training duration.

## Independent CLI phases

```powershell
$env:PYTHONPATH = Join-Path (Get-Location) 'src'
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
.\.venv\Scripts\python.exe -m capability_poc.cli download
.\.venv\Scripts\python.exe -m capability_poc.cli inspect
.\.venv\Scripts\python.exe -m capability_poc.cli preprocess
.\.venv\Scripts\python.exe -m capability_poc.cli train-classical
.\.venv\Scripts\python.exe -m capability_poc.cli train-distilbert
.\.venv\Scripts\python.exe -m capability_poc.cli evaluate
.\.venv\Scripts\python.exe -m capability_poc.cli route
.\.venv\Scripts\python.exe -m capability_poc.cli report
.\.venv\Scripts\python.exe -m pytest -q
```

After editable installation, `capability-poc <phase>` is also available using `.venv/Scripts/capability-poc.exe`. `run` performs both training phases, evaluation, routing and reporting after preparation. `run --skip-neural` explicitly skips fine-tuning; existing neural artifacts are still evaluated if present. It does not delete previous outputs.

CPU fallback with the installed CUDA wheel:

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
.\.venv\Scripts\python.exe -m capability_poc.cli train-distilbert
Remove-Item Env:CUDA_VISIBLE_DEVICES
```

GPU OOM retries physical batches 4→2→1, effective batch 16, enabling checkpointing on retries. CPU training is supported but not used in the primary experiment. A CPU-only PyTorch wheel may be substituted on a machine without NVIDIA hardware, with a different environment lock recorded for that replication.

## Data and scientific choices

- Repository and Hugging Face archive revisions are immutable in `src/capability_poc/data.py`; the archive SHA256 must match before extraction. Only regular JSON files from the two datasets are copied; unsafe paths and links are not extracted. The complete archive and manifest are retained.
- Actual release layout differs from the README example. Full-file availability, missingness, tokens and duplicate counts are audited. The pinned original evaluators establish binary score semantics; no universal .5 threshold is used.
- Use full `test` collections as a corpus to repartition, not the nested SimpleQA `subset_500` as an independent split. Fixed request-only near-duplicate groups precede pool selection. Train/validation/test groups are disjoint, approximately 70/15/15, seed 42. Splits deliberately avoid label stratification because pool-derived labels do not yet exist. Every method uses identical saved examples.
- Frozen public prices in `configs/prices.json` prevent future catalog changes from altering selection. Training-only correctness and mean recorded cost must rise across tiers on both tasks; >=90% coverage and >=5 training samples per resolved class are required. The fixed search criterion is in `configs/experiment.json`. No test outcomes tune the pool or classifiers. Alternative pools are recorded, not experimentally rerun.
- Inputs are original requests, including recovered coding starter code. Hashes and text checks align questions. Answers, generated responses, scores, model names and bills never enter predictive features. Nonmonotonic successes remain valid. Missing evaluations are separate from failures.
- Unresolved requests are excluded from initial three-class supervised training and metrics but preserved in all routing comparisons. The actual-cost oracle pays the cheapest recorded bill on an all-fail request and receives zero success. Tier labels and actual per-request cost ordering can differ.
- Small grid tuning and neural checkpoint selection use validation only. Test tables include question-level bootstrap intervals; these are conditional on one training seed and noisy recorded outcomes. No claim of statistical superiority is made.
- Neural length selection uses training-token lengths only. Truncation rates at 128/256/512 and actual GPU/RSS memory are saved. Coding truncation remains a material limitation.

## Layout and outputs

`data/`: preserved archive, provenance, upstream repository, selected raw files, aligned examples and frozen split IDs. `src/`: modular acquisition, preprocessing, experiments, neural loop and report CLI. `configs/`: fixed experiment settings and published prices. `scripts/`: setup and full execution. `tests/`: synthetic and real-data scientific invariants. `models/`: classical pipelines, DistilBERT weights/tokenizer/config and training metadata. `results/`: audit, selection, labels, logs, metrics, intervals, error samples, predictions, routing plots, sensitivity tables and final report.

Important files:

- `dataset_inspection.md`, `dataset_summary.csv`, `model_availability.csv`
- `model_selection.md`, `model_pool_candidates.json`, `validity_checks.json`
- `label_distribution.csv/png`, `token_lengths_*.csv`
- `classification_results.csv`, `per_class_results.csv`, `confusion_*.csv/png`
- `routing_results.csv`, `quality_vs_cost.png`, `predictor_overhead.csv`, `overhead_sensitivity.csv`
- `experiment_config.json`, `environment.json`, `distilbert_status_*.json`, `tests_output.txt`
- `poc_report.md`, `artifact_hashes.json`

Model disk size and total process RSS are distinct. GPU memory and measured prediction times are reported separately from LLM bills. Hypothetical predictor charges in the sensitivity table are not measured electricity or GPU rental costs. Dataset/model licenses remain those of their original releases; the upstream repository and Hugging Face license are preserved with the data. See [references.md](references.md).

The first completed run fine-tuned both datasets for three epochs. Re-running training overwrites that method's checkpoint and outputs; archive/raw data remain preserved. Failures through the CLI write `results/failure_<phase>.json`; completed artifacts remain available. This is a scientific experiment with potentially unfavorable findings, not a claim to reproduce Hybrid LLM or RouteLLM end to end.
