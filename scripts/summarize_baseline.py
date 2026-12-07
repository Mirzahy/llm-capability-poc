"""STEP 2: document existing EXP-000 evidence; never train or run inference.

Only the two requested Markdown documents and a separate provenance record are
created. Existing snapshot files, registry, labels and model files are read only.
Repeat execution refuses to replace completed STEP 2 outputs.
"""
from __future__ import annotations

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/experiments/EXP-000_baseline"
SUMMARY = BASE / "baseline_results_summary.md"
DIAGNOSIS = BASE.parent / "STEP-2_diagnosis.md"
PROVENANCE = BASE.parent / "STEP-2_provenance.json"
DATASETS = ("simpleqa", "livecodebench")
PRIMARY = ("logistic", "svm", "distilbert")
METHODS = ("majority", "length") + PRIMARY
DISPLAY = {"majority": "Majority", "length": "Length-only", "logistic": "Logistic Regression", "svm": "Linear SVM", "distilbert": "DistilBERT"}
CLASSES = ("Easy", "Medium", "Hard")
SOURCES: set[Path] = set()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(relative):
    path = BASE / relative
    SOURCES.add(path)
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_csv(relative):
    path = BASE / relative
    SOURCES.add(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value, places=4):
    if value is None or value == "":
        return "not recorded"
    return f"{float(value):.{places}f}"


def percent(value, places=2):
    if value is None or value == "":
        return "not recorded"
    return f"{100*float(value):.{places}f}"


def table(rows):
    if not rows:
        return "No measurement record available."
    keys = list(rows[0])
    def fmt(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(keys) + " |", "| " + " | ".join("---" for _ in keys) + " |"] +
                     ["| " + " | ".join(fmt(row[key]) for key in keys) + " |" for row in rows])


def write_document(path, sections):
    with path.open("x", encoding="utf-8") as stream:
        stream.write("\n\n".join(sections) + "\n")


def main():
    for path in (SUMMARY, DIAGNOSIS, PROVENANCE):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite completed STEP 2 document: {path}")
    # Verify the sealed STEP 1 artifacts before deriving any documentation.
    manifest = load_json("manifest.json")
    sealed = load_json("audit_checksums.json")
    for item in manifest["files"]:
        path = BASE / item["snapshot_path"]
        if sha(path) != item["sha256"]:
            raise RuntimeError(f"Preserved evidence checksum mismatch: {path}")
    for name, expected in sealed.items():
        if sha(BASE / name) != expected:
            raise RuntimeError(f"STEP 1 audit checksum mismatch: {name}")
    classification = load_csv("classification_audit.csv")
    pc = load_csv("per_class_audit.csv")
    counts = load_csv("dataset_counts.csv")
    configurations = load_csv("configuration_index.csv")
    saved_results = load_csv("evidence/results/classification_results.csv")
    routing = load_csv("evidence/results/routing_results.csv")
    checks = load_json("dataset_checks.json")["summary"]
    pool = load_json("evidence/data/processed/selected_pool.json")
    prices = load_json("evidence/configs/prices.json")
    exp_config = load_json("evidence/configs/experiment.json")
    class_by_key = {(r["dataset"], r["method"]): r for r in classification}
    saved_by_key = {(r["dataset"], r["method"]): r for r in saved_results}
    pred_counts = []
    corpus = {}
    for ds in DATASETS:
        corpus[ds] = load_json(f"evidence/data/processed/{ds}.json")
        test = [r for r in corpus[ds] if r["partition"] == "test"]
        for method in PRIMARY:
            predictions = load_json(f"evidence/results/predictions_{ds}_{method}.json")
            assert [r["qid"] for r in predictions] == [r["qid"] for r in test]
            all_counts = Counter(p["prediction"] for p in predictions)
            resolved = Counter(p["prediction"] for p, r in zip(predictions, test) if r["label"] >= 0)
            pred_counts.append({"Dataset": ds, "Method": DISPLAY[method], "Scope": "all test requests",
                                **{name: all_counts[i] for i, name in enumerate(CLASSES)}})
            pred_counts.append({"Dataset": ds, "Method": DISPLAY[method], "Scope": "resolved test only",
                                **{name: resolved[i] for i, name in enumerate(CLASSES)}})
    assert next(r for r in pred_counts if r["Dataset"] == "livecodebench" and r["Method"] == "DistilBERT" and r["Scope"] == "all test requests")["Easy"] == 160

    sections = ["# EXP-000 baseline: consolidated results and diagnosis", "STEP 2 — 7 December 2026. Retrospective analysis of preserved evidence only.",
        "## Scope and provenance", "No model was trained, tuned, loaded for inference, or used to produce additional predictions. Existing model configurations, labels and dataset splits are unchanged. Numbers are retrieved from the preserved EXP-000 CSV/JSON artifacts; STEP 1 independently verified classification metrics and recorded routing sums. Percentages, differences, prediction counts and ranked errors below are arithmetic summaries of those records, not new experimental measurements.",
        "The sealed STEP 1 manifest contains 194 byte-preserved files and its audit checksums cover 36 files. These checksums are verified before creating this addendum and are not replaced. This document is an append-only STEP 2 addition, outside the old checksum list. Source and new-document hashes are recorded separately in [STEP-2_provenance.json](../STEP-2_provenance.json). Full-precision source values remain authoritative; tables round for readability.",
        "## 1. Selected LLMs and selection rationale", table([
            {"Tier": tier, "Exact LLMRouterBench model ID": model,
             "Published input USD / 1M tokens": number(prices[model]["input_usd_per_million"], 3),
             "Published output USD / 1M tokens": number(prices[model]["output_usd_per_million"], 3)}
            for tier, model in zip(("Small", "Medium", "Strong"), pool["pool"])]),
        "Both datasets use the same three models. Their selected-pool coverage is complete: 4,326 SimpleQA and 1,055 LiveCodeBench requests. Selection criteria were at least 90% common coverage; strictly increasing published input/output prices and mean recorded training costs; nondecreasing mean training correctness on each dataset; and at least five training examples per resolved class. Among four eligible pools, the selected pool had the largest mean Small-to-Strong training correctness gain: 22.2659 percentage points. Ties were to prefer lower summed mean cost, then model IDs. This is exploratory training-based pool selection, not proof that these models are universally ordered by capability.",
        table([{"Dataset": ds, "Tier": tier, "Training correctness (%)": percent(pool["statistics"][ds]["train_accuracy"][i]),
                "Mean recorded training cost (USD/request)": number(pool["statistics"][ds]["train_mean_cost"][i], 8)}
               for ds in DATASETS for i, tier in enumerate(("Small", "Medium", "Strong"))]),
        "Published prices are the frozen 23 November 2026 OpenRouter snapshot, not inferred historical collection-time prices. Routing uses actual benchmark bills rather than those unit prices or one average bill. The selection source uses training outcomes, but historical execution order is not independently proved by final artifacts. See [preserved selection report](evidence/results/model_selection.md), [candidate pools](evidence/results/model_pool_candidates.json), [fixed criteria](evidence/configs/experiment.json), and [selected pool metadata](evidence/data/processed/selected_pool.json).",
        "## 2. Dataset sizes, labels and exclusions", table([
            {"Dataset": r["dataset"], "Partition": r["partition"], "All questions": r["total"],
             "Easy": r["Easy"], "Medium": r["Medium"], "Hard": r["Hard"], "Unresolved": r["Unresolved"],
             "Resolved/classification usable": r["resolved_usable_for_classification"]} for r in counts]),
        "Unresolved questions account for 43.50% of all SimpleQA requests and 9.57% of all coding requests. They are excluded from three-class supervised training and classification metrics, but retained in routing evaluation. There are no missing selected-model evaluations or missing-cost/unaligned exclusions in the selected full-test pool. A separate intern-s1-new file has 4,326 missing scores; it is outside this pool and is not converted into model failure.",
        "Classification test denominators are 366 SimpleQA and 139 coding requests. Routing denominators are 655 and 160 respectively. Their accuracies describe different events and must not be interchanged. The original official test collections were repartitioned into approximately 70/15/15 request-group splits, seed 42. The nested SimpleQA subset_500 runs were not treated as independent training data. Partitions were frozen before pool-derived labels; label stratification was therefore not used.",
        "Labels are: Easy if Small succeeds; otherwise Medium if Medium succeeds; otherwise Hard if Strong succeeds; otherwise Unresolved. Missing evaluation is separate. Scores are binary correctness, not a universal numeric threshold. SimpleQA uses an existing LLM judge, whereas coding uses all-tests correctness. Requests align through normalized complete-text hashes; coding starter code is retained where available. Answers, model responses, scores, costs and model identity do not enter the predictive text features.",
        "STEP 1 found no duplicate IDs, exact/case-normalized duplicate requests, raw score/cost/index mismatches, label-logic mismatches or split-ID mismatches. Its independent repeat of the original similarity rule found 87 SimpleQA and one coding near-duplicate pairs; none cross partitions. This does not exclude undetected semantic paraphrases or other historical leakage. See [dataset counts](dataset_counts.csv), [label audit](dataset_label_audit.md), [detailed checks](dataset_checks.json), and [split identifiers](evidence/data/processed/).",
        "## 3. Classification results and simple references", "F1 values and precision/recall are fractions in [0,1]. Accuracy is displayed as a percentage. All classification metrics concern resolved test requests only."]
    for ds in DATASETS:
        sections += [f"### {ds}", table([
            {"Method": DISPLAY[r["method"]], "Accuracy (%)": percent(r["accuracy"]), "Macro F1": number(r["macro_f1"]),
             "Weighted F1": number(r["weighted_f1"]), "Validation Macro F1": number(r["validation_macro_f1"]),
             "Saved test Macro F1 95% CI": f"[{number(saved_by_key[ds, r['method']]['macro_f1_ci_low'])}, {number(saved_by_key[ds, r['method']]['macro_f1_ci_high'])}]"}
            for r in classification if r["dataset"] == ds]),
            "#### Per-class metrics (primary classifiers)", table([
                {"Method": DISPLAY[r["method"]], "True class": r["class_name"], "Precision": number(r["precision"]),
                 "Recall": number(r["recall"]), "F1": number(r["f1"]), "Support": r["support"]}
                for r in pc if r["dataset"] == ds and r["method"] in PRIMARY])]
    comparisons = []
    for ds in DATASETS:
        for method in PRIMARY:
            r = class_by_key[ds, method]
            comparisons.append({"Dataset": ds, "Method": DISPLAY[method],
                "Macro F1 minus majority": number(float(r["macro_f1"])-float(class_by_key[ds, "majority"]["macro_f1"])),
                "Macro F1 minus length-only": number(float(r["macro_f1"])-float(class_by_key[ds, "length"]["macro_f1"])),
                "Accuracy minus majority (pp)": number(100*(float(r["accuracy"])-float(class_by_key[ds, "majority"]["accuracy"])), 2)})
    sections += ["### Do the classifiers meaningfully exceed simple baselines?", table(comparisons),
        "SimpleQA: all three primary methods have higher observed Macro F1 than majority and length-only, but all have lower accuracy than both references. The Macro F1 gains reflect some Hard discrimination while Medium remains weak. DistilBERT (0.3255) and logistic regression (0.3249) differ by only 0.0006; this is not evidence of a practically or statistically important advantage, especially given neural overhead.",
        "Coding: logistic regression improves Macro F1 over majority by only 0.0008 and has zero Medium/Hard recall; DistilBERT exactly matches majority. SVM has the largest observed improvement (+0.0633 over majority), recovering 3/24 Medium requests, but none of the 11 Hard requests. Its test Macro F1 is lower than its validation value (0.3486 versus 0.4131). This gap does not establish overfitting by itself: both held-out sets are small and class-scarce.",
        "These are descriptive comparisons. Existing 95% intervals come from 1,000 question-level bootstrap resamples of fixed predictions; they omit training-seed, pool-selection and label-noise uncertainty. Marginal confidence-interval overlap is not a paired significance test. No new superiority test or statistical claim is introduced here. Full metrics and reference per-class results: [classification audit](classification_audit.csv), [per-class audit](per_class_audit.csv), and [original metrics with intervals](evidence/results/classification_results.csv).",
        "## 4. Confusion matrices and frequent mistakes", "Rows are true labels; columns are predicted labels. Counts include only resolved test requests."]
    errors = []
    for ds in DATASETS:
        for method in PRIMARY:
            matrix_rows = load_csv(f"confusion_matrices/{ds}_{method}.csv")
            sections += [f"### {ds} — {DISPLAY[method]}", table(matrix_rows)]
            off_diagonal = []
            for r in matrix_rows:
                for predicted in CLASSES:
                    if r["true_class"] != predicted:
                        off_diagonal.append((int(r[predicted]), r["true_class"], predicted))
            ranked = sorted(off_diagonal, key=lambda x: (-x[0], x[1], x[2]))
            sections.append("Largest off-diagonal cells: " + "; ".join(f"{truth} → {predicted}: {count}" for count, truth, predicted in ranked[:3]) + ".")
            source = class_by_key[ds, method]
            errors.append({"Dataset": ds, "Method": DISPLAY[method], "Hard → Easy": source["hard_to_easy"],
                           "Hard → Medium": source["hard_to_medium"], "Medium → Easy": source["medium_to_easy"], "Easy → Hard": source["easy_to_hard"]})
    sections += ["### Underestimation and overestimation", table(errors),
        "For SimpleQA, confusion between Easy and Hard is prominent: the primary classifiers send 65–68 Easy requests to Hard and 66–69 Hard requests to Easy. Logistic regression and SVM each recover only 5/66 Medium labels; DistilBERT recovers none. These errors show weak separation of the selected success patterns rather than merely an inappropriate accuracy threshold.",
        "Coding errors are predominantly Medium/Hard requests assigned Easy. DistilBERT sends all 24 Medium and all 11 Hard resolved requests to Easy. Logistic regression sends 24 Medium and nine Hard to Easy; its other two Hard predictions are Medium. SVM sends 20 Medium and nine Hard to Easy; its other two Hard predictions are also Medium. A tier underestimate does not necessarily identify the realized cheapest-bill error, and an overestimate need not guarantee success because model outcomes are nonmonotonic.",
        "## 5. Routing performance", "Routing uses all complete test requests, including unresolved ones. Savings (%) = 100 × (1 − total router cost / Always Strong cost). Correctness loss (pp) = Always Strong correct-answer percentage minus router correct-answer percentage. Negative loss denotes an improvement. Costs exclude any hypothetical monetary predictor charge."]
    for ds in DATASETS:
        sections += [f"### {ds}: {'655' if ds == 'simpleqa' else '160'} test requests", table([
            {"Strategy": DISPLAY.get(r["strategy"], r["strategy"]), "Total LLM cost (USD)": number(r["total_cost_usd"], 8),
             "Correct answers (%)": percent(r["correct_answer_rate"]), "Savings vs Strong (%)": percent(r["savings_vs_strong"]),
             "Correctness loss vs Strong (pp)": number(-100*float(r["quality_delta_vs_strong"]), 2)}
            for r in routing if r["dataset"] == ds])]
    sections += ["Every learned router has lower observed correctness than Always Strong. SimpleQA learned routers lose approximately 12.37–12.52 percentage points while saving 51.49–58.04% of recorded LLM cost. Coding routers lose 14.38–16.25 points while saving 91.54–98.01%. These are cost/quality trade-offs, not demonstrated quality-preserving savings.",
        "On coding, logistic regression and length-only routing obtain the same 65.00% correctness as Always Small but spend more; DistilBERT makes exactly the same choices as Always Small and adds predictor overhead. SVM gains only 1.875 percentage points over Always Small and spends approximately 4.25 times its recorded LLM cost. On SimpleQA, DistilBERT and logistic routing have equal observed correctness, but DistilBERT uses less LLM cost and more measured predictor time. A practical benefit therefore depends on the deployment quality-loss tolerance and actual overhead model, neither of which has been specified.",
        "The oracle is privileged: it uses stored outcomes unavailable at deployment and chooses the actual cheapest successful selected model. For unresolved requests it pays the cheapest recorded bill and receives zero correctness. All 289 unresolved SimpleQA and 21 unresolved coding test requests have zero oracle success. The random policy is one fixed seeded realization, not an average across random routing seeds.",
        "See [routing source with existing quality/difference/savings intervals](evidence/results/routing_results.csv), [STEP 1 verification](routing_verification.csv), and [original quality/cost figure](evidence/results/quality_vs_cost.png). No new routes or LLM calls were generated in STEP 2.",
        "## 6. Recorded training settings, time, latency and memory", "TF-IDF uses word unigrams/bigrams, sublinear TF and at most 40,000 features. LogisticRegression uses max_iter=2000; LinearSVC uses max_iter=5000. C candidates {.1,1,10} were selected on validation Macro F1, without validation refitting. Majority and four log-count length features provide the two simple references.",
        table([{"Dataset": r["dataset"], "Method": DISPLAY[r["method"]], "Selected C": r["selected_C"] or "n/a",
                "Best neural epoch": r["best_epoch"] or "n/a", "Neural max length": r["max_length"] or "n/a"}
               for r in configurations if r["method"] in PRIMARY]),
        "DistilBERT: pinned distilbert-base-uncased checkpoint, three classes, 3 epochs, learning rate 2e-5, AdamW with weight decay .01, linear decay/no warmup, clip norm 1, physical batch 4, accumulation 4 (effective batch 16), CUDA FP16, no saved OOM retries or gradient checkpointing. Highest validation Macro F1 wins; strict improvement means the earliest epoch wins ties. Exact source, dependencies and per-method configurations remain preserved under evidence/ and configurations/."]
    for ds in DATASETS:
        sections += [f"### {ds}: recorded time and CPU memory", table([
            {"Method": DISPLAY[r["method"]], "Training total (s)": number(r["training_seconds"], 3),
             "Single median (ms)": number(r["single_request_median_ms"], 3), "Single p95 (ms)": number(r["single_request_p95_ms"], 3),
             "Batch-amortized (ms/request)": number(r["batch_amortized_ms"], 3),
             "Training peak process RSS (MiB)": number(r["training_peak_rss_mib"], 2),
             "Inference peak process RSS (MiB)": number(r["inference_peak_rss_mib"], 2),
             "Serialized artifacts (MiB)": number(float(r["serialized_bytes"])/2**20, 3)}
            for r in saved_results if r["dataset"] == ds])]
    neural_memory = []
    for ds in DATASETS:
        metadata = load_json(f"evidence/models/{ds}/distilbert_metadata.json")
        measured = saved_by_key[ds, "distilbert"]
        neural_memory.append({"Dataset": ds, "Training peak allocated VRAM (MiB)": number(metadata["gpu_peak_allocated_mib"], 2),
            "Training peak reserved VRAM (MiB)": number(metadata["gpu_peak_reserved_mib"], 2),
            "Inference peak allocated VRAM (MiB)": number(measured["inference_gpu_peak_allocated_mib"], 2),
            "Inference peak reserved VRAM (MiB)": number(measured["inference_gpu_peak_reserved_mib"], 2)})
    sections += ["### Neural GPU memory", table(neural_memory),
        "The original environment was Python 3.13.1, PyTorch 2.9.1+cu128 on an RTX 3050 Laptop GPU with 4 GB, rather than the originally described RTX 3060. CPU RSS includes interpreter, libraries and prior process state; it is not isolated model memory. Later coding classical inference measurements were collected after neural-library loading, so their much larger RSS values do not show that the classical models themselves need approximately 1.2 GB. GPU allocation/reservation and disk footprint are separate quantities.",
        "Single-request latency includes feature extraction/tokenization and synchronized execution, summarized over up to the first 100 test requests. Batch-amortized latency is the median of five whole-test passes divided by test count. Classical training totals cover the small-grid fits and validation; neural totals include all epochs, validation and checkpoint writes. Downloads/imports are excluded. This is not a controlled isolated-process memory benchmark or end-to-end LLM latency evaluation. No new timing measurements or precise dollar GPU cost are asserted. Sources: [original metrics](evidence/results/classification_results.csv), [original overhead](evidence/results/predictor_overhead.csv), [neural metadata](evidence/models/), and [environment](evidence/results/environment.json).",
        "## 7. Diagnosis: verified observations versus explanations", "### 7.1 DistilBERT coding collapse", table([r for r in pred_counts if r["Dataset"] == "livecodebench"]),
        "Verified: the saved DistilBERT coding checkpoint predicts Easy for all 160 test requests. On the 139 resolved ones, this yields 104/139 = 74.82% classification accuracy, but zero Medium/Hard recall and Macro F1 0.2853. It routes every complete test request to Small, yielding 104/160 = 65.00% recorded answer correctness. These percentages are not interchangeable."]
    logs = load_json("evidence/results/training_log_livecodebench_distilbert.json")
    sections += [table([{"Epoch": r["epoch"], "Mean training loss": number(r["mean_train_loss"], 6),
                        "Validation Macro F1": number(r["validation_macro_f1"], 6), "Epoch duration (s)": number(r["epoch_seconds"], 3)} for r in logs]),
        "Verified: training loss falls, so the logs do not support a claim that no learning occurred. Validation Macro F1 stays at 0.296588, equal to the saved majority baseline, and epoch 1 is retained under the tie rule. Scalar equality does not prove every validation prediction was Easy at every epoch: validation prediction vectors, classwise losses, logits, gradients and learning curves beyond these fields were not saved. No OOM or failed epoch is recorded; GPU memory was within available capacity. Hardware failure is therefore not supported as an explanation.",
        "Possible explanations, not causal findings: the unweighted loss and limited minority data favor Easy; the short sequence representation drops information; the generic English encoder may capture programming specifications poorly; one short fine-tuning run may not establish a good boundary. Their separate effects cannot be identified from this single run. Do not attribute collapse solely to imbalance, truncation, domain mismatch or the learning rate without a controlled comparison.",
        "### 7.2 Class imbalance across all classifiers", table([
            {"Dataset": r["dataset"], "Partition": r["partition"], "Resolved N": r["resolved_usable_for_classification"],
             "Easy (%)": percent(int(r["Easy"])/int(r["resolved_usable_for_classification"])),
             "Medium (%)": percent(int(r["Medium"])/int(r["resolved_usable_for_classification"])),
             "Hard (%)": percent(int(r["Hard"])/int(r["resolved_usable_for_classification"]))}
            for r in counts if r["partition"] in ("train", "validation", "test")]),
        "Verified: coding training labels are 493 Easy, 111 Medium and 70 Hard; validation has only nine Hard requests and test has eleven. All three primary classifiers have zero Hard coding recall. Logistic regression and DistilBERT have zero Medium coding recall; SVM recovers only three. SimpleQA is less Easy-dominated, but Medium is the smallest training class (322/1,710), and it also has the lowest recall. The saved source uses no class weighting/resampling in the primary classifiers.",
        "Interpretation: all methods face imbalance and display weak minority discrimination, consistent with an imbalance effect. A causal effect on each classifier has not been measured. SimpleQA's Easy and Hard classes are both substantial, yet they are frequently confused; imbalance alone cannot explain all failures.",
        "### 7.3 Coding truncation", table([
            {"Partition": r["partition"], "Requests": r["n"], "Median tokens": r["median"], "p95 tokens": number(r["p95"], 1),
             "Above 128 (%)": percent(r["truncated_at_128"]), "Above 256 (%)": percent(r["truncated_at_256"]),
             "Above 512 (%)": percent(r["truncated_at_512"])} for r in load_csv("evidence/results/token_lengths_livecodebench.csv")]),
        "Verified: coding selected max_length=512; 31.37% of the whole corpus and 33.75% of the full test subset exceed that length. The training truncation rate is 29.99%. At 128 and 256, whole-corpus rates would have been 99.53% and 85.88%; those are measured length comparisons, not trained-model comparisons. The original rule chose the shortest limit preserving at least 95% of training requests, capped at 512; no candidate met that coding coverage target, so the cap applied. SimpleQA has no truncation at 128 in its saved length table (maximum 96 tokens).",
        "Possible consequence: prefix-only truncation can discard later constraints, examples or starter code, so coding DistilBERT and full-input TF-IDF do not use equivalent information. No saved prediction-versus-truncation cross-tab or truncation ablation establishes how much of the error is caused by this. The length summary includes unresolved questions; do not assume 33.75% is specifically the resolved-only test rate. Coding classical models also miss Hard without this neural limit, so truncation cannot explain their failures.",
        "### 7.4 Why Macro F1 is approximately 0.29–0.35", "A three-class classifier predicting only Easy has F1_Easy = 2p/(1+p), where p is Easy prevalence, and zero F1 for the other classes. Its Macro F1 is therefore 2p/[3(1+p)], not necessarily 1/3. With p=104/139, that gives the observed coding majority/DistilBERT 0.285322. This is an exact consequence of the saved counts, not evidence of useful three-way discrimination.",
        "SVM coding class F1 values are approximately 0.8584, 0.1875 and 0.0000; their average is 0.3486. SimpleQA logistic class F1 values are approximately 0.5110, 0.1087 and 0.3551, averaging 0.3249. The score range is thus explained arithmetically by reasonable Easy F1 combined with weak or absent minority-class F1. The deeper reasons those boundaries are weak remain hypotheses: sparse topic/length cues may not predict factual knowledge or algorithmic success reliably; labels reflect noisy one-response outcomes of specific models; neural inputs may lose information; and the training sample is limited. The artifacts do not establish an irreducible ceiling near 0.35.",
        "### 7.5 Limits on what this diagnosis proves", "Observed Macro F1 gains do not alone demonstrate a useful router. All primary routers lose quality relative to Always Strong, and no acceptable quality-loss budget is specified. One training seed, scarce Hard examples, noisy benchmark scores, excluded unresolved training requests and repeated inspection of the same test split constrain conclusions. Existing saved mistakes and test metrics may guide hypotheses, but may not be used to repeatedly select future hyperparameters. Future validation-only experiments need an eventual independent confirmatory evaluation.",
        "## 8. Label interpretation and thesis alignment", "### Fixed-tier success versus lowest realized cost", table([
            {"Dataset": r["dataset"], "Nonmonotonic successes": r["nonmonotonic_success_questions"],
             "Any realized bill-order reversal": r["actual_cost_order_reversals"],
             "Resolved fixed-tier label not actual cheapest success": r["tier_label_not_cheapest_actual_success"],
             "Disagreements / all requests (%)": percent(r["tier_label_not_cheapest_actual_success"]/r["aligned_usable_for_routing"]),
             "Disagreements / resolved (%)": percent(r["tier_label_not_cheapest_actual_success"]/r["resolved_usable_for_classification"])} for r in checks]),
        "The 3 SimpleQA disagreements are all in training. The 51 coding disagreements comprise 30 training, 11 validation and 10 test requests. These are not label-assignment implementation errors under the baseline rule. Fixed tier order is defined globally, whereas recorded bills depend on request-specific token usage and collection/provider pricing. A nominally higher tier can therefore deliver a successful answer with a lower realized bill. A cost-order reversal matters for this comparison only if a cheaper actual alternative also succeeds; this is why the broader 76/384 reversals exceed the narrower 3/51 target disagreements."]
    examples = []
    for ds in DATASETS:
        for r in sorted(corpus[ds], key=lambda r: r["qid"]):
            if r["label"] < 0:
                continue
            successes = [i for i, value in enumerate(r["scores"]) if value == 1]
            cheapest = min(successes, key=lambda i: (r["costs"][i], i))
            if r["costs"][r["label"]] > r["costs"][cheapest] + 1e-15:
                examples.append({"Dataset": ds, "Question SHA256": r["qid"], "Partition": r["partition"],
                    "Success [S,M,H]": str(r["scores"]), "Actual bills [S,M,H] USD": str(r["costs"]),
                    "Existing fixed-tier label": CLASSES[r["label"]], "Lowest-bill successful model": pool["pool"][cheapest]})
                break
    sections += ["One deterministic illustrative record per dataset (first disagreement by question hash; not a representative sample):", table(examples),
        "No alternative label vector or new evaluation is created here. The table explains the existing audit discrepancy using stored outcomes and bills.",
        "### Are fixed-tier labels appropriate for required capability?", "They are defensible as a proxy for the minimum successful tier within an explicitly defined, globally ordered model pool. A stable tier target separates the capability-routing question from fluctuations in output length and billing. However, these tiers are not intrinsic parameter-size or universal ability categories: their ordering is supported only by average training performance/cost, individual successes are nonmonotonic, and one recorded failure does not prove incapability. The appropriate claim is prediction of the lowest successful selected tier in this benchmark, not guaranteed minimum universal LLM capability.",
        "### Consistency with the supplied thesis specification", "The supplied task both explicitly maps Small-success → Easy, otherwise Medium-success → Medium, otherwise Strong-success → Hard, and describes the cheapest successful model as the target. The implemented labels match that explicit tier-mapping rule. They do not exactly match a literal lowest-realized-dollar interpretation for the 3/51 questions. For the thesis title 'Prediction of LLM Capability Requirements from User Requests for Cost-Efficient Model Routing,' fixed-tier classification is coherent if the target is defined explicitly and economic performance is evaluated separately. It is only partially consistent if the proposal instead promises exact per-request minimum-dollar labels. A separate formal thesis proposal is not included in the preserved evidence, so alignment with its precise approved wording cannot be certified. That definition should be agreed before any new experiment.",
        "### Later cost-based sensitivity analysis", "Yes: a separately authorized study should compare the primary fixed-tier target with the least-realized-cost successful-model target on the same pool and question IDs, while retaining Unresolved and separating missing evaluations. Give that alternative a new label-version hash and experiment ID; never replace EXP-000 labels. It predicts a different operational target, influenced by output length and historical pricing, so its Macro F1 cannot be presented as a direct improvement on the original F1. Report label-transition counts and common downstream cost/correctness measures instead. Determine any weighting, thresholds, model choices or tie rules on training/validation only, not on the ten coding test disagreements. No such sensitivity evaluation has been executed.",
        "## 9. Conclusions and next-step boundary", "The baseline supports the technical feasibility of request-only classification and offline routing, but not a reliable quality-preserving router. The clearest failure is majority-tier collapse and zero Hard coding recall across all primary classifiers. Coding prefix truncation and the fixed-tier versus realized-cost distinction also require controlled investigation. The best first model experiment, if separately authorized after the target definition is confirmed, is a training-class-weighted LinearSVC comparison on coding with every other baseline setting fixed. It offers a cheap, interpretable test of imbalance before changing the neural model or input representation. See [STEP-2_diagnosis.md](../STEP-2_diagnosis.md).",
        "STEP 2 ends with analysis and proposals only. No training, tuning, optimization, new inference, relabeling or split changes were performed.",
        "## Source index", "- [Preservation manifest](manifest.json) and [STEP 1 audit summary](audit_summary.json)\n- [Dataset counts](dataset_counts.csv), [label checks](dataset_checks.json), [selected-pool metadata](evidence/data/processed/selected_pool.json)\n- [Classification metrics](classification_audit.csv), [per-class metrics](per_class_audit.csv), [count matrices](confusion_matrices/)\n- [Recorded classification intervals/timing/memory](evidence/results/classification_results.csv)\n- [Routing costs, correctness and intervals](evidence/results/routing_results.csv)\n- [Coding training log](evidence/results/training_log_livecodebench_distilbert.json), [length distributions](evidence/results/token_lengths_livecodebench.csv)\n- [Effective configuration index](configuration_index.csv) and [configuration records](configurations/)\n- [Saved test predictions](evidence/results/) and [frozen processed requests/labels/splits](evidence/data/processed/)\n- [STEP 2 source/output digests](../STEP-2_provenance.json)"]
    write_document(SUMMARY, sections)
    diagnosis = ["# STEP 2: diagnosis and prioritized improvement proposals", "7 December 2026. Existing EXP-000 evidence only; no improvements executed.",
        "## Decision and evidentiary limits", "The consolidated [baseline results summary](EXP-000_baseline/baseline_results_summary.md) contains the measured tables and detailed provenance. All six reference F1 values remain unchanged. The three recommendations below test different hypotheses and must be isolated; do not combine weighting, input changes, relabeling and hyperparameter tuning in one run.",
        "Verified outcomes are not causal explanations. Coding DistilBERT predicts Easy on all 160 saved test requests; all three primary classifiers have zero Hard coding recall. Class imbalance, truncation, representation suitability and stochastic/noisy success labels are candidate contributors. There is no ablation identifying their causal shares, no saved validation prediction vector at each neural epoch, and no multi-seed estimate. Scalar validation F1 matching majority does not independently prove every epoch's validation choices were Easy.",
        "Before any run, confirm the primary estimand: lowest successful fixed tier in this pool, with monetary routing quality assessed separately. This agrees with the supplied explicit Easy/Medium/Hard mapping but requires qualification of 'cheapest' wording; formal proposal text was not included in preserved evidence. This clarification is a methodological prerequisite, not permission to relabel.",
        "## Priority 1 — Test class weighting with the existing coding LinearSVC", table([
            {"Item": "Evidence", "Plan": "Coding resolved training counts: 493 Easy / 111 Medium / 70 Hard. Unweighted SVM test Macro F1 0.3486; Medium recall 0.125, Hard recall 0. It is the strongest observed coding baseline but still misses every Hard request. Coding logistic/DistilBERT also have zero Hard recall."},
            {"Item": "Single proposed modification", "Plan": "Set LinearSVC class_weight='balanced', computed only from resolved training labels. Freeze C=10, the baseline selected value. Do not retune C, alter thresholds, oversample, or change features in this experiment."},
            {"Item": "Hypothesis", "Plan": "The unweighted decision objective favors the dominant class; increasing minority error weights can improve Medium/Hard decision boundaries while keeping the representation fixed. Imbalance is not assumed to be the only cause."},
            {"Item": "Expected metrics, not promised results", "Plan": "Primary: validation Macro F1. Secondary: validation Medium/Hard recall and per-class F1, balanced accuracy/macro recall, confusion counts, prediction distribution. Also report overall accuracy, precision, under/over-routing, full-test recorded cost/correctness and overhead. Accuracy or routing cost may worsen; minority recall alone is not sufficient."},
            {"Item": "Leakage-safe evaluation", "Plan": "Predeclare this one weighted configuration before fitting. Use training counts only for weights; compare to saved unweighted validation Macro F1 0.4130577. Do not search settings using baseline test errors. Execute the frozen test evaluation once after validation analysis is locked and report it even if unfavorable; no subsequent test-guided tweaks."},
            {"Item": "Fair-comparison invariants", "Plan": "Same coding question IDs and group partitions, fixed-tier label vector, three LLMs, unresolved exclusion/retention rules, tokenizer/vectorizer settings, max 40,000 features, ngrams (1,2), sublinear TF, C=10, max_iter=5000, seed 42 and metrics. Fit TF-IDF only on the same training rows. Save outputs separately from EXP-000."}
        ]),
        "This is the single best next experiment because it changes one inexpensive component and tests a weakness shared by all three coding classifiers. It is not guaranteed to improve routing: predicting higher tiers can spend more, and nonmonotonic success can reduce the expected benefit. A later neural weighting experiment should have its own ID, rather than silently extending this one.",
        "## Priority 2 — Test information retention at the same DistilBERT token budget", table([
            {"Item": "Evidence", "Plan": "At 512 tokens, 29.99% of coding training requests, 35.44% of validation and 33.75% of the full test subset exceed the limit. The whole-corpus rate is 31.37%. The saved policy retains only the prefix; test predictions collapse to Easy. Loss decreases but validation Macro F1 is flat across three epochs."},
            {"Item": "Single proposed modification", "Plan": "Replace prefix-only selection with a predetermined head-and-tail policy at the same total limit of 512. For a single DistilBERT sequence with two special tokens, retain 255 initial and 255 final content tokens when truncation is necessary; retain the original sequence when it fits. This is a future proposal, not a policy applied now."},
            {"Item": "Hypothesis", "Plan": "Retaining late constraints/examples/starter code improves request representation compared with prefix-only truncation. The policy still discards middle content; no assumption is made that the tail is always the most useful part."},
            {"Item": "Expected metrics, not promised results", "Plan": "Primary: validation Macro F1; secondary: minority recall/F1, prediction diversity, validation error rates by training-defined length bands, full-test routing correctness/cost, unchanged token budget, measured time/VRAM. Overall gain may be masked by majority collapse; a null result does not prove truncation harmless."},
            {"Item": "Leakage-safe evaluation", "Plan": "Fix the head/tail rule from this hypothesis and training/validation information before evaluation. Do not choose token positions from observed test mistakes or add a search over many truncation policies. Use validation Macro F1 to select the checkpoint under the original tie rule; evaluate the frozen test once. Record length-stratified results with bands fixed on training only."},
            {"Item": "Fair-comparison invariants", "Plan": "Same coding IDs, partitions, labels, pretrained checkpoint revision, tokenizer, seed, three-class head, unweighted loss, 3 epochs, 2e-5 learning rate, AdamW, physical/effective batch, FP16 and checkpoint selection. No class weighting or architecture change in this ablation. Use EXP-000 as its comparator, not a mixture of priority-1 changes."}
        ]),
        "This is an input-policy ablation, not a long-context model replacement. The saved classical failures show that full text alone does not guarantee minority discrimination. More epochs, a new encoder, gradient changes and larger grids would confound the intended comparison and are not part of this proposal.",
        "## Priority 3 — Evaluate target-definition sensitivity without replacing baseline labels", table([
            {"Item": "Evidence", "Plan": "Fixed-tier labels differ from cheapest realized successful bills on 3/2,444 resolved SimpleQA questions (0.12%) and 51/954 resolved coding questions (5.35%). Coding differences are 30 train / 11 validation / 10 test. These are narrower than all cost-order reversals and follow from request-specific bills, not failures of the preserved assignment rule."},
            {"Item": "Proposed modification", "Plan": "In a separately authorized label-version study, retain the fixed-tier target as primary and create a separate sensitivity target that identifies the selected successful model with the lowest recorded per-question cost. Predeclare ties by fixed tier order; leave Unresolved as Unresolved and exclude missing evaluations separately. Keep both label versions and provenance; never rewrite EXP-000."},
            {"Item": "Hypothesis", "Plan": "Target definition changes some coding decisions and cost/quality trade-offs. Lowest-realized-cost labels may better match a literal billing objective, while fixed tiers may offer a more stable capability proxy. Neither is assumed to be easier to predict or universally superior."},
            {"Item": "Metrics", "Plan": "First quantify label transitions, class balance and conditional disagreement counts. If later authorized to fit matched routers, report validation/test classification scores for each target with explicit version labels, plus common downstream actual cost, correctness, cost per correct answer, under/over-routing defined for the chosen target and predictor overhead. No numerical improvement is guaranteed; F1 across different targets is not a direct performance comparison."},
            {"Item": "Leakage-safe evaluation", "Plan": "Version labels using the predetermined benchmark rule, not test-driven model selection. Any weighting/model settings must be chosen on that target's training/validation data only. Test outcomes necessarily define evaluation reference labels, but must never choose the rule, pool, hyperparameters or preferred target. Keep the original test untouched for further design decisions and plan a separate confirmatory evaluation later."},
            {"Item": "Fair-comparison invariants", "Plan": "Same three LLMs, raw recorded outcomes/costs, original question/group partition IDs, resolved set, request-only features and matched classifier settings/seed when comparing target versions. Only the target version changes; labels, configs and output hashes must be distinct. Deployment bills and correctness must use the same test requests and records."}
        ]),
        "Capability and billing should not be conflated. An expensive reasoning model can use fewer billable tokens on a particular request than a nominally cheaper tier, and realized length is unknown at routing time. A response that failed once does not prove the model lacks the capability. A literal lowest-dollar objective therefore differs from minimum ordered capability, even when both are useful research targets. No alternative labels have been generated or evaluated in STEP 2.",
        "## Evaluation discipline and execution prerequisites", "The baseline test outcomes are already inspected, so these are exploratory hypotheses, not a pristine preregistered study. Future training/validation selection must not revisit test results for iterative tweaks. A single final test pass per frozen plan limits additional adaptivity but does not erase existing inspection. Strong confirmatory claims ultimately require independent frozen evaluation evidence; no new dataset or split is created or downloaded now.",
        "Before a later authorized run: reserve a unique unused experiment ID, save the complete plan/configuration and hashes, and isolate its result/model paths. The historical runner still writes results/ and models/ in place; output isolation is a required implementation prerequisite, not a model optimization performed in this step. Do not execute it against live baseline output paths. Registry rows should be appended only for actually executed experiments; STEP 2 is analysis, so the existing EXP-000 registry is unchanged and no EXP-001 result is claimed.",
        "No quality-loss tolerance has been supplied. Before deployment-oriented selection, define a quality budget and validation rule; judge cost savings jointly with correctness. Preserve all adverse outcomes, uncertainty, minority-class metrics and unresolved handling. Do not select a model because its test Macro F1 is the highest among repeated trials.",
        "## Single best next experiment", "Subject to explicit authorization and confirmation of the fixed-tier primary target: coding LinearSVC with class_weight='balanced', C=10 and every other EXP-000 setting unchanged, compared against the unweighted baseline using validation Macro F1 and minority recall before one frozen test evaluation. It tests a shared, measurable weakness at low computational cost. No retraining, tuning, relabeling or new inference has been performed here.",
        "STOP: STEP 2 is complete. The recommendations are proposals, not authorization to execute STEP 3 or another experiment."]
    write_document(DIAGNOSIS, diagnosis)
    # Ensure every previously sealed artifact still matches after documentation.
    for name, expected in sealed.items():
        assert sha(BASE / name) == expected, name
    record = {"step": 2, "date": "2026-12-07", "type": "analysis_only_no_new_experiment",
              "generator": {"path": "scripts/summarize_baseline.py", "sha256": sha(Path(__file__))},
              "preserved_evidence_files_verified_before_analysis": len(manifest["files"]),
              "sealed_step1_audit_files_verified_before_and_after": len(sealed),
              "sources": {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(SOURCES)},
              "outputs": {p.relative_to(ROOT).as_posix(): sha(p) for p in (SUMMARY, DIAGNOSIS)},
              "restrictions": "No model loading/inference, training, tuning, downloads, label changes, split changes or configuration changes. Registry and STEP 1 manifests unchanged."}
    with PROVENANCE.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, ensure_ascii=False)
    print(f"Created {SUMMARY.relative_to(ROOT)}")
    print(f"Created {DIAGNOSIS.relative_to(ROOT)}")
    print(f"Created {PROVENANCE.relative_to(ROOT)}")
    print("STEP 2 complete: analysis only; baseline artifacts preserved.")


if __name__ == "__main__":
    main()
