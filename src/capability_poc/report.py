"""Generate a thesis-facing report exclusively from measured artifacts."""
from __future__ import annotations

import json
import platform
import subprocess

import numpy as np
import pandas as pd

from .data import ROOT, DATA, RESULTS, DATASETS, save_json, sha256


def table(frame: pd.DataFrame) -> str:
    def cell(v):
        if isinstance(v, (float, np.floating)):
            return f"{v:.5g}"
        return str(v).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(map(str, frame.columns)) + " |",
                      "| " + " | ".join("---" for _ in frame.columns) + " |"] +
                     ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False, name=None)])


def report():
    classification = pd.read_csv(RESULTS / "classification_results.csv")
    routing = pd.read_csv(RESULTS / "routing_results.csv")
    distribution = pd.read_csv(RESULTS / "label_distribution.csv")
    validity = json.loads((RESULTS / "validity_checks.json").read_text(encoding="utf-8"))
    selected = json.loads((DATA / "processed/selected_pool.json").read_text(encoding="utf-8"))
    environment_path = RESULTS / "environment.json"
    env = json.loads(environment_path.read_text(encoding="utf-8")) if environment_path.exists() else {"python": platform.python_version(), "neural_environment": "not measured"}
    experiment_path = RESULTS / "experiment_config.json"
    experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    experiment["executed_neural_settings"] = {
        ds: json.loads((ROOT / "models" / ds / "distilbert_metadata.json").read_text(encoding="utf-8"))
        for ds in DATASETS if (ROOT / "models" / ds / "distilbert_metadata.json").exists()}
    experiment["reproduction_hashes"] = {str(p.relative_to(ROOT)): sha256(p) for p in
        [ROOT / "requirements.txt", ROOT / "configs/prices.json", ROOT / "configs/experiment.json"] + sorted((ROOT / "src").rglob("*.py"))}
    save_json(experiment_path, experiment)
    lines = ["# Master's thesis proof of concept", "",
             "Prediction of LLM Capability Requirements from User Requests for Cost-Efficient Model Routing", "",
             "## Research objective", "",
             "Predict which of three fixed models is the lowest-cost tier with a recorded successful response, using only the original request before routing. Labels describe success in this selected pool and this benchmark run, rather than an intrinsic universal difficulty or guaranteed capability.", "",
             "## Execution status", "",
             "All numbers below are computed from saved benchmark outcomes and actual local experiment artifacts. No model API calls or newly generated LLM answers were used.", "",
             "Environment: " + json.dumps(env, ensure_ascii=False), "",
             "The requested hardware was an RTX 3060 Laptop; the detected GPU is recorded above. Python 3.13.1 was available. An isolated .venv and exact installed dependency lock are provided.", "",
             "## Methodology", "",
             "Official LLMRouterBench release, pinned archive hash and repository revision: see dataset_inspection.md and experiment_config.json. Release JSON was selectively extracted from the verified 1.28 GB gzip archive, which is retained locally. All 68 target files were audited before training.", "",
             f"The same Small/Medium/Strong pool is used on both datasets: {', '.join(selected['pool'])}. Selection uses only frozen training-partition outcomes, exact public catalog prices, increasing average correctness and measured cost on each training dataset, >=90% coverage, and >=5 training examples per resolved class. Alternatives and selection scores are saved. See model_selection.md for price provenance and limitations.", "",
             "Requests are aligned by SHA256 of whitespace-normalized complete request text. Local indices are checked but never used alone as join keys. origin_query is preferred; coding starter code is recovered from the formatted prompt if present. Generated responses, answers, scores, costs and model IDs are excluded from predictive features.", "",
             "Easy = Small succeeds; Medium = Small fails and Medium succeeds; Hard = only Strong succeeds. Nonmonotonic success is preserved. Missing scores are excluded separately from failure. All-fail requests remain Unresolved and are excluded from three-class training/metrics, while remaining in routing evaluation.", "",
             "Question partitions are frozen before selecting the pool: seed 42, 70/15/15 group shuffle. Connected components of >=.95 character-5gram cosine similarity stay together; the grouping uses a fixed hashing vectorizer without outcomes. No label stratification is used because labels depend on the later training-only pool selection. Realized fractions can differ due to group sizes. Official test splits contain no suitable independent training split, so the official test collection is repartitioned. SimpleQA subset_500 runs are audited but not used as independent training data.", "",
             "All methods use identical resolved training/validation/test rows within each dataset. Predictive TF-IDF fits training requests only, word unigrams/bigrams, sublinear term frequency, at most 40,000 features. Logistic regression and LinearSVC tune C in {0.1,1,10} on validation macro F1; ties prefer the earlier/lower C. Models are not refitted on validation. Majority and log prompt-length features supply reference baselines. No test rebalance is performed.", "",
             "DistilBERT uses the pinned distilbert-base-uncased checkpoint, three classes, 3 epochs, AdamW at 2e-5, effective batch 16, CUDA FP16 when available, and validation macro-F1 checkpoint selection. Sequence length uses training lengths only: shortest of 128/256/512 retaining >=95%, otherwise 512. GPU OOM retries reduce physical batches and enable gradient checkpointing; actual settings and any failures are recorded.", "",
             "## Dataset and label results", "", table(distribution), "", "Audit diagnostics:", "",
             "```json\n" + json.dumps(validity, indent=2) + "\n```", "",
             "The paper's >400K instances, 21 datasets, and 33 models concern the full benchmark. This two-dataset audit includes 29 distinct SimpleQA model/split runs (500 or 4,326 records) and 38 LiveCodeBench runs (1,055 records). The file-level summary includes duplicate/latest-run handling and a scoreless file; advertised totals must not be interpreted as complete three-model question coverage. The selected pool has complete coverage of both full test collections.", "",
             "## Classification results", "",
             "Metrics below concern only resolved test requests. Percentile 95% confidence intervals use 1,000 question-level bootstrap resamples, seed 42, fixed trained predictions. They do not capture training-seed variance, label noise, or model-pool selection uncertainty. Rare classes can be absent from individual bootstrap resamples; macro F1 always includes all three classes with zero undefined scores.", ""]
    columns = ["method", "test_n", "accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "macro_f1_ci_low", "macro_f1_ci_high"]
    for ds in DATASETS:
        part = classification[classification.dataset == ds]
        lines += [f"### {ds}", "", table(part[columns]), ""]
        majority = part[part.method == "majority"].iloc[0]
        available = part[part.method.isin(["logistic", "svm", "distilbert"])]
        if not available.empty:
            best = available.sort_values("macro_f1", ascending=False).iloc[0]
            lines += [f"Highest observed learned-model macro F1 is {best.macro_f1:.4f} ({best.method}); majority is {majority.macro_f1:.4f}. This descriptive ranking is not a supported claim of statistical superiority.", ""]
    perclass = pd.read_csv(RESULTS / "per_class_results.csv")
    for ds in DATASETS:
        hard = perclass[(perclass.dataset == ds) & (perclass["class"] == "Hard") & perclass.method.isin(["logistic", "svm", "distilbert"])]
        lines += [f"{ds} Hard recall: " + "; ".join(f"{r.method} {r.recall:.1%}" for r in hard.itertuples()) + ".", ""]
    for ds in DATASETS:
        path = RESULTS / f"predictions_{ds}_distilbert.json"
        if path.exists():
            predictions = json.loads(path.read_text(encoding="utf-8"))
            counts = np.bincount([p["prediction"] for p in predictions], minlength=3)
            lines += [f"{ds} DistilBERT route counts across all test requests, including unresolved: Easy={counts[0]}, Medium={counts[1]}, Hard={counts[2]}. Minority-class recall and these counts expose collapse toward dominant tiers that overall accuracy can conceal.", ""]
    lines += ["Per-class precision, recall, F1 and supports: per_class_results.csv. Count matrices and figures: confusion_*.csv/png. Summary: classification_comparison.png.", "",
              "### Error analysis", "",
              "Underestimation selects a lower tier than the label; overestimation selects a higher one. Tier errors do not necessarily imply an incorrect answer or higher realized bill because outcomes and request costs are nonmonotonic. The following counts are computed directly from resolved test confusion matrices.", ""]
    error_rows = []
    for row in classification.itertuples():
        cm = pd.read_csv(RESULTS / f"confusion_{row.dataset}_{row.method}.csv", index_col=0).to_numpy()
        error_rows.append({"dataset": row.dataset, "method": row.method, "Hard→Easy": int(cm[2, 0]),
                           "Hard→Medium": int(cm[2, 1]), "Medium→Easy": int(cm[1, 0]), "Easy→Hard": int(cm[0, 2])})
    lines += [table(pd.DataFrame(error_rows)), ""]
    error_examples = json.loads((RESULTS / "misclassified_requests.json").read_text(encoding="utf-8"))
    for ds in DATASETS:
        sample = next((e for e in error_examples if e["dataset"] == ds and e["method"] == "svm" and e["true"] == "Hard" and e["predicted"] == "Easy"), None)
        if sample:
            excerpt = sample["text"][:600].replace("\n", " ")
            lines += [f"Reproducible SVM Hard→Easy example ({ds}, `{sample['qid']}`), request excerpt (up to 600 characters; full request in JSON):", "", "> " + excerpt, ""]
    lines += [
              "misclassified_requests.json contains up to three requests for each listed error type, sampled with seed 42 per dataset/method, with request hash and labels but no answers. Easy/Hard failures may reflect factual topic overlap or coding problem complexity that the request representation does not capture; this is a hypothesis, not a manual validation finding. No additional judge or blinded validation was run.", "",
              "### Predictor overhead", "",
              table(classification[["dataset", "method", "training_seconds", "serialized_bytes", "training_peak_rss_mib", "single_request_median_ms", "single_request_p95_ms", "batch_amortized_ms", "inference_peak_rss_mib"]]), "",
              "Training time includes candidate fits/validation for classical models and all epochs/validation/checkpoint writes for DistilBERT; it excludes first imports and downloads. Serialized bytes are disk footprint, while sampled process RSS includes the interpreter and loaded libraries; RSS is not model-only resident memory. RSS sampled every 50 ms can miss brief peaks. Neural GPU peak allocated/reserved memory appears in model metadata and distilbert_status_*.json. Inference includes text feature extraction/tokenization, CUDA transfer and synchronized execution. Median and p95 use up to the first 100 test requests; batch time averages five full-test passes. These are machine-specific measurements, not deployment guarantees.", "",
              "## Routing simulation", "",
              "Each route uses its request's actual stored outcome and cost. All complete test requests, including Unresolved, are evaluated. Under/over-routing frequencies are conditional on resolved requests because unresolved requests have no successful tier. Majority uses resolved training labels; random routing is one seeded realization. The oracle uses final evaluation information unavailable at deployment and is only theoretical. It chooses the actual cheapest successful selected model; for all-fail requests it pays the cheapest recorded bill and still receives zero correctness. There is no artificial success or free unresolved request.", ""]
    for ds in DATASETS:
        rr = routing[routing.dataset == ds]
        lines += [f"### {ds}", "", table(rr[["strategy", "test_n", "total_cost_usd", "correct_answer_rate", "average_cost_usd", "cost_per_correct_usd", "savings_vs_strong", "quality_delta_vs_strong", "under_routing_resolved", "over_routing_resolved", "nondominated"]]), "",
                  "Nondominated strategies in the observed sample: " + ", ".join(rr[rr.nondominated].strategy) + ".", ""]
        if "nondominated_without_oracle" in rr:
            lines += ["Observed frontier excluding the privileged oracle: " + ", ".join(rr[rr.nondominated_without_oracle].strategy) + ".", ""]
        for r in rr[rr.strategy.isin(["logistic", "svm", "distilbert"])].itertuples():
            lines += [f"{r.strategy}: recorded inference savings {r.savings_vs_strong:.1%}, correctness change {100*r.quality_delta_vs_strong:+.2f} percentage points versus Always Strong (paired 95% bootstrap interval {100*r.quality_delta_ci_low:+.2f} to {100*r.quality_delta_ci_high:+.2f} points).", ""]
    learned_routing = routing[routing.strategy.isin(["logistic", "svm", "distilbert"])]
    if (learned_routing.quality_delta_vs_strong < 0).all():
        lines += ["Every learned router has lower observed correctness than Always Strong on both datasets. This run does not demonstrate quality-preserving savings.", ""]
    lines += ["routing_results.csv includes quality intervals and paired question-bootstrap intervals for quality differences and savings versus Always Strong. They condition on the saved pool, outcomes, and route choices. quality_vs_cost.png shows recorded LLM costs alone; ties can produce multiple identical frontier strategies.", "",
              "Predictor time/memory is reported separately. No precise monetary GPU cost is asserted. overhead_sensitivity.csv adds hypothetical predictor charges of $0, $0.000001, $0.00001, $0.0001, and $0.001 per request, with break-even charges against Always Strong. These are scenarios, not measured electricity or hardware costs. LLM inference latency is unavailable in comparable per-question form here, so no end-to-end latency advantage is claimed.", "",
              "## Token length and truncation", ""]
    for ds in DATASETS:
        path = RESULTS / f"token_lengths_{ds}.csv"
        if path.exists():
            lines += [table(pd.read_csv(path)), "", (RESULTS / f"sequence_length_{ds}.json").read_text(encoding="utf-8"), ""]
        else:
            lines += [f"{ds}: token analysis/neural training not completed; no result inferred.", ""]
    lines += ["Long coding requests can lose constraints and examples at 512 tokens. This limits comparability with full-input TF-IDF. A later sliding-window, long-context, or hierarchical experiment is needed; the present PoC does not silently treat truncation as harmless.", "",
              "## Scientific validity checks", "",
              "1. Exact request hashes and near-duplicate components are disjoint across partitions; real-split invariant tests enforce this. Near-duplicate grouping is heuristic and may miss paraphrases.",
              "2. File model/dataset/split metadata is checked against paths; alignment uses consistent request text, with local-index diagnostics.",
              "3. Null evaluations, ambiguous duplicate outcomes, and unavailable costs are excluded separately. Binary failure remains a valid observed result.",
              "4. Nonmonotonic success counts and realized cost-order reversals are explicitly saved; tier labels and actual-cost oracle are distinguished.",
              "5. Class supports and majority references expose imbalance; no test resampling or class reweighting is used.",
              "6. SimpleQA's LLM grader and LiveCodeBench's all-tests execution have different error modes. Scores are noisy benchmark evidence, not perfectly reliable truth. The collector turns grader parse failures into a non-correct category; the code evaluator's empty-test/decode behavior also warrants later validation.",
              "7. Token lengths and 128/256/512 truncation rates are recorded per dataset/partition, with training-only length selection.",
              "8. Pool search uses only training correctness; the audit nevertheless exposes overall descriptive results. This is transparent exploratory work, not a preregistered confirmatory study.",
              "9. All classifiers use identical saved resolved examples, and routing includes identical complete test requests. Classical and neural representations have different input limits. The oracle has privileged outcomes.",
              "10. Data/model revisions, hashes, fixed seeds, dependencies, checkpoints, prediction IDs and logs support rerunning. Single-seed training and hardware nondeterminism limit exact replication.", "",
              "Automated tests cover label assignment, strict scores/costs, text-based alignment, duplicate conflicts, starter code retention, deterministic grouped splitting, per-question costs, unresolved oracle behavior, and saved real-split invariants. See tests_output.txt for the actual test execution status.", "",
              "## Discussion and limitations", "",
              "Request-only classification is technically executable on this laptop and can be evaluated without paid inference. The empirical task is difficult: recorded success depends on the selected models, stochastic responses, factual knowledge or coding execution, and evaluation noise. A classifier may achieve high accuracy by predicting the dominant tier while failing to identify scarce Hard requests; macro F1, per-class recall and under-routing counts are therefore essential.", "",
              "Classification is conditional on at least one model succeeding. Deployment inputs do not reveal that condition, so unresolved requests create distribution mismatch. The full-test routing tables, rather than resolved-only classifier accuracy, are the relevant evidence for cost/quality behavior. Cheaper routing can save money while reducing correctness; a savings figure alone is not a favorable routing result.", "",
              "Historical recorded costs include varying generation lengths and provider behavior, not a universal pricing equation. Current public prices serve only transparent tier selection; they do not reconstruct historical bills. Selected tier order holds for mean training costs, not every request. More costly choices can fail where cheaper choices succeed. A single benchmark response per model/question does not establish the minimum model that would always succeed.", "",
              "The two tasks cover factual QA and programming, not arbitrary production traffic. Coding has few Hard test examples, potentially broad intervals and substantial truncation. No multi-seed neural study, alternative-pool rerun, original LLM re-evaluation, human validation, or out-of-distribution deployment evaluation was performed. Hybrid LLM and RouteLLM motivate cost-aware classification; their complete algorithms are not reproduced.", "",
              "## Conclusion", "",
              "This PoC provides a reproducible experiment and real feasibility evidence for continuing the thesis. It does not establish a universally reliable minimum-capability predictor or a quality-preserving cost advantage. The measured trade-offs should guide the next study: validate score reliability, repeat training seeds, test alternative frozen model pools, improve long coding representations, and define an acceptable quality-loss budget before choosing a router.", "",
              "## Reproduction", "",
              "From llm-capability-poc in PowerShell, after the documented .venv setup:", "",
              "```powershell\n.\\scripts\\run_pipeline.ps1 -PrepareData\n```", "",
              "With data already prepared: `.\\scripts\\run_pipeline.ps1`. Independent phase commands and CPU fallback are documented in README.md. All status, measured CSV tables, figures and metadata live under results/; fitted artifacts live under models/.", "",
              "## References", "",
              "- LLMRouterBench official repository: https://github.com/ynulihao/LLMRouterBench", 
              "- Official archived release: https://huggingface.co/datasets/NPULH/LLMRouterBench",
              "- Li et al. (2026), LLMRouterBench: https://aclanthology.org/2026.findings-acl.1881/",
              "- Hybrid LLM and RouteLLM are methodological inspiration only; see references.md for verified primary references."]
    (RESULTS / "poc_report.md").write_text("\n\n".join(lines), encoding="utf-8")
    artifacts = {str(p.relative_to(ROOT)): sha256(p) for p in RESULTS.iterdir() if p.is_file() and p.name != "artifact_hashes.json"}
    save_json(RESULTS / "artifact_hashes.json", artifacts)
    print("Generated results/poc_report.md", flush=True)
