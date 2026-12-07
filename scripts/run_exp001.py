"""EXP-001: one class-weighted coding SVM fit and validation-only evaluation.

Never invokes the legacy runner. All new experiment artifacts are isolated;
only the registry and report notes receive append-only updates. Test rows are
not passed to prediction, metrics, latency measurement, or routing functions.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import threading
import time
import warnings

import joblib
import numpy as np
import psutil
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/experiments/EXP-000_baseline"
OUT = ROOT / "results/experiments/EXP-001_svm_balanced"
REGISTRY = ROOT / "results/experiments/experiment_registry.csv"
NOTES = ROOT / "results/report_notes.md"
LABEL_NAMES = ["Easy", "Medium", "Hard"]
DATE = "2026-12-07"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def json_value(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, type):
        return {"python_type": value.__module__ + "." + value.__qualname__}
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unrecorded parameter type: {type(value)}")


def full_parameters(estimator):
    return {k: json_value(v) for k, v in estimator.get_params(deep=True).items()
            if "__" in k or k not in ("steps", "tfidf", "classifier")}


def parameter_changes(original, candidate):
    a, b = full_parameters(original), full_parameters(candidate)
    return {k: {"baseline": a.get(k), "candidate": b.get(k)} for k in set(a) | set(b) if a.get(k) != b.get(k)}


def isolated_target(relative):
    target = OUT / relative
    if not target.resolve().is_relative_to(OUT.resolve()):
        raise ValueError("Output escapes isolated experiment directory")
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def write_json(relative, obj):
    with isolated_target(relative).open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)


def write_text(relative, text):
    with isolated_target(relative).open("x", encoding="utf-8") as stream:
        stream.write(text + "\n")


def write_csv(relative, rows, fields=None):
    fields = fields or list(dict.fromkeys(key for row in rows for key in row))
    with isolated_target(relative).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def validation_rows(rows, resolved=False):
    selected = [r for r in rows if r["partition"] == "validation" and (not resolved or r["label"] >= 0)]
    if not selected or any(r["partition"] != "validation" for r in selected):
        raise ValueError("Validation-only boundary violated")
    return selected


def validation_guard(rows):
    if not rows or any(r["partition"] != "validation" for r in rows):
        raise ValueError("Only validation requests may be evaluated in EXP-001")


class MemoryMonitor:
    def __enter__(self):
        self.stop = threading.Event()
        self.base = self.peak = psutil.Process().memory_info().rss
        def sample():
            while not self.stop.wait(.05):
                self.peak = max(self.peak, psutil.Process().memory_info().rss)
        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.peak = max(self.peak, psutil.Process().memory_info().rss)
        self.stop.set()
        self.thread.join()


def benchmark_validation(estimator, rows):
    validation_guard(rows)
    texts = [r["text"] for r in rows]
    estimator.predict(texts[:min(4, len(texts))])
    times = []
    with MemoryMonitor() as memory:
        for _ in range(5):
            start = time.perf_counter()
            predictions = estimator.predict(texts)
            times.append((time.perf_counter()-start)*1000/len(texts))
        singles = []
        for text in texts[:100]:
            start = time.perf_counter()
            estimator.predict([text])
            singles.append((time.perf_counter()-start)*1000)
    return np.asarray(predictions, int), {"partition": "validation", "requests": len(rows), "single_request_sample_n": len(singles),
        "single_request_median_ms": float(np.median(singles)), "single_request_p95_ms": float(np.quantile(singles, .95)),
        "batch_amortized_ms": float(np.median(times)), "batch_passes": 5,
        "process_peak_rss_mib": memory.peak/2**20, "process_rss_delta_mib": max(0, memory.peak-memory.base)/2**20,
        "measurement": "new validation measurement, includes TF-IDF transform; one CPU thread; no test requests"}


def bootstrap_classification(y, pred):
    rng = np.random.default_rng(42)
    values = []
    for _ in range(1000):
        ix = rng.integers(0, len(y), len(y))
        cm = np.bincount(3*y[ix]+pred[ix], minlength=9).reshape(3, 3)
        tp, denom = np.diag(cm), cm.sum(0)+cm.sum(1)
        f1 = np.divide(2*tp, denom, out=np.zeros(3), where=denom != 0)
        values.append([tp.sum()/len(ix), f1.mean()])
    ci = np.quantile(values, [.025, .975], axis=0)
    return {"accuracy_ci_low": float(ci[0, 0]), "accuracy_ci_high": float(ci[1, 0]),
            "macro_f1_ci_low": float(ci[0, 1]), "macro_f1_ci_high": float(ci[1, 1])}


def classify(rows, predictions, method):
    validation_guard(rows)
    if len(rows) != len(predictions):
        raise ValueError("Prediction alignment mismatch")
    mask = np.array([r["label"] >= 0 for r in rows])
    y = np.array([r["label"] for r in rows], int)[mask]
    pred = np.asarray(predictions, int)[mask]
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)
    cm = confusion_matrix(y, pred, labels=[0, 1, 2])
    report = classification_report(y, pred, labels=[0, 1, 2], target_names=LABEL_NAMES, output_dict=True, zero_division=0)
    result = {"method": method, "partition": "validation", "resolved_n": len(y), "unresolved_excluded_n": int((~mask).sum()),
        "accuracy": float(accuracy_score(y, pred)), "macro_precision": float(p), "macro_recall": float(r), "macro_f1": float(f),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "underestimation_rate": float((pred < y).mean()), "overestimation_rate": float((pred > y).mean()),
        "hard_to_easy": int(cm[2, 0]), "medium_to_easy": int(cm[1, 0]),
        **bootstrap_classification(y, pred),
        **{f"predicted_{name.lower()}_resolved": int((pred == i).sum()) for i, name in enumerate(LABEL_NAMES)},
        **{f"predicted_{name.lower()}_all": int((predictions == i).sum()) for i, name in enumerate(LABEL_NAMES)}}
    pcs = [{"method": method, "class": name, **report[name]} for name in LABEL_NAMES]
    return result, pcs, cm


def route(rows, choices, method):
    validation_guard(rows)
    scores = np.array([r["scores"] for r in rows])
    costs = np.array([r["costs"] for r in rows])
    choices = np.asarray(choices, int)
    if scores.shape != costs.shape or scores.shape != (len(rows), 3) or len(choices) != len(rows):
        raise ValueError("Incomplete routing inputs")
    if not np.isin(scores, [0, 1]).all() or not np.isfinite(costs).all() or (costs < 0).any() or not np.isin(choices, [0, 1, 2]).all():
        raise ValueError("Invalid recorded outcomes, costs or choices")
    idx = np.arange(len(rows))
    correct, bills = scores[idx, choices], costs[idx, choices]
    labels = np.array([r["label"] for r in rows])
    resolved = labels >= 0
    strong_total, strong_quality = costs[:, 2].sum(), scores[:, 2].mean()
    rng = np.random.default_rng(42)
    ix = rng.integers(0, len(rows), (1000, len(rows)))
    quality_ci = np.quantile(correct[ix].mean(1), [.025, .975])
    delta_ci = np.quantile((correct[ix]-scores[ix, 2]).mean(1), [.025, .975])
    savings_ci = np.quantile(1-bills[ix].sum(1)/costs[ix, 2].sum(1), [.025, .975])
    result = {"method": method, "partition": "validation", "requests": len(rows), "resolved_n": int(resolved.sum()),
        "total_cost_usd": float(bills.sum()), "correct_n": int(correct.sum()), "correct_answer_rate": float(correct.mean()),
        "average_cost_usd": float(bills.mean()), "cost_per_correct_usd": float(bills.sum()/correct.sum()) if correct.sum() else None,
        "savings_vs_strong": float(1-bills.sum()/strong_total), "quality_delta_vs_strong": float(correct.mean()-strong_quality),
        "correctness_loss_vs_strong_pp": float(100*(strong_quality-correct.mean())),
        "under_routing_resolved": float((choices[resolved] < labels[resolved]).mean()),
        "over_routing_resolved": float((choices[resolved] > labels[resolved]).mean()),
        "hard_to_easy": int(((labels == 2) & (choices == 0)).sum()), "medium_to_easy": int(((labels == 1) & (choices == 0)).sum()),
        "unresolved_n": int((~resolved).sum()), "unresolved_correct": int(correct[~resolved].sum()),
        "quality_ci_low": float(quality_ci[0]), "quality_ci_high": float(quality_ci[1]),
        "quality_delta_ci_low": float(delta_ci[0]), "quality_delta_ci_high": float(delta_ci[1]),
        "savings_ci_low": float(savings_ci[0]), "savings_ci_high": float(savings_ci[1])}
    records = [{"qid": row["qid"], "partition": "validation", "reference_label": row["label"], "chosen_tier": int(choice),
                "recorded_success": int(success), "recorded_cost_usd": float(bill)}
               for row, choice, success, bill in zip(rows, choices, correct, bills)]
    return result, records


def table(rows):
    fields = list(rows[0])
    return "\n".join(["| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"] +
                     ["| " + " | ".join(str(row[k]).replace("|", "\\|") for k in fields) + " |" for row in rows])


def protected_inventory():
    paths = set()
    for folder in (BASE, ROOT / "models", ROOT / "data/processed", ROOT / "configs"):
        paths.update(p for p in folder.rglob("*") if p.is_file())
    paths.update(p for p in (ROOT / "results").iterdir() if p.is_file() and p != NOTES)
    paths.update(p for p in (ROOT / "src/capability_poc").glob("*.py"))
    paths.update([BASE.parent / "README.md", BASE.parent / "STEP-2_diagnosis.md", BASE.parent / "STEP-2_provenance.json", ROOT / "requirements.txt"])
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(paths)}


def verify_protected(expected):
    for name, before in expected.items():
        if sha(ROOT / name) != before:
            raise RuntimeError(f"Protected artifact changed: {name}")


def check_versions():
    wanted = {"numpy": "2.5.5", "scipy": "1.18.1", "scikit-learn": "1.9.1", "joblib": "1.6.0", "threadpoolctl": "3.8.0"}
    actual = {name: importlib.metadata.version(name) for name in wanted}
    if actual != wanted:
        raise RuntimeError(f"Environment differs from baseline; refusing uncontrolled comparison: {actual}")
    return actual


def verification_only():
    record = read_json(OUT / "manifest.json")
    for name, expected in record["experiment_artifacts_sha256"].items():
        if sha(OUT / name) != expected:
            raise RuntimeError(f"Experiment checksum mismatch: {name}")
    verify_protected(record["protected_artifacts_sha256"])
    print("PASS: isolated EXP-001 artifacts and all protected original artifacts verified.")


def execute():
    if OUT.exists():
        raise FileExistsError("EXP-001 already exists; no rerun, overwrite or automatic retry permitted")
    registry_rows = read_csv(REGISTRY)
    if any(row["experiment_id"] == "EXP-001" for row in registry_rows):
        raise FileExistsError("EXP-001 is already registered")
    versions = check_versions()
    before = protected_inventory()
    # Existing full corpus is immutable. Immediately select only authorized
    # partitions; test rows are never passed to features, evaluation or routing.
    source = BASE / "evidence/data/processed/livecodebench.json"
    authorized = [r for r in read_json(source) if r["partition"] in ("train", "validation")]
    training = [r for r in authorized if r["partition"] == "train" and r["label"] >= 0]
    validation = validation_rows(authorized)
    del authorized
    if len(training) != 674 or len(validation) != 158:
        raise ValueError("Unexpected baseline train/validation sample counts")
    if {r["group"] for r in training} & {r["group"] for r in validation}:
        raise ValueError("Training/validation group overlap")
    splits = read_json(BASE / "evidence/data/processed/livecodebench_splits.json")
    for row in training+validation:
        if splits[row["qid"]] != {"partition": row["partition"], "group": row["group"]}:
            raise ValueError("Frozen split identifier mismatch")
    baseline_path = BASE / "evidence/models/livecodebench/svm.joblib"
    baseline = joblib.load(baseline_path)
    if baseline.named_steps["classifier"].get_params()["class_weight"] is not None:
        raise ValueError("Expected unweighted baseline")
    candidate = clone(baseline)
    candidate.set_params(classifier__class_weight="balanced")
    changes = parameter_changes(baseline, candidate)
    if changes != {"classifier__class_weight": {"baseline": None, "candidate": "balanced"}}:
        raise ValueError(f"Additional estimator changes detected: {changes}")
    params = full_parameters(candidate)
    for name, expected in {"classifier__C": 10., "classifier__max_iter": 5000, "classifier__random_state": 42,
                           "tfidf__ngram_range": [1, 2], "tfidf__max_features": 40000, "tfidf__sublinear_tf": True}.items():
        if params[name] != expected:
            raise ValueError(f"Unexpected fixed parameter {name}")
    y_train = np.array([r["label"] for r in training], int)
    counts = np.bincount(y_train, minlength=3)
    weights = compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=y_train)
    baseline_meta = read_json(BASE / "evidence/models/livecodebench/svm_metadata.json")
    pool = read_json(BASE / "evidence/data/processed/selected_pool.json")["pool"]
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    git_worktree = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    registry_before, notes_before = REGISTRY.read_bytes(), NOTES.read_bytes()
    OUT.mkdir(parents=True)
    write_json("protected_artifacts_before.json", before)
    # Exact byte backups of the only documents that will receive appended text.
    for relative, contents in (("tracking_before/experiment_registry.csv", registry_before), ("tracking_before/report_notes.md", notes_before)):
        with isolated_target(relative).open("xb") as stream:
            stream.write(contents)
    config = {"experiment_id": "EXP-001", "name": "Class-Weighted Linear SVM on LiveCodeBench", "date": DATE,
        "hypothesis": "Unweighted training contributes to poor Medium/Hard identification; training-only class balancing may improve validation minority recall and Macro F1.",
        "parent": "EXP-000_baseline", "only_estimator_change": changes, "full_baseline_parameters": full_parameters(baseline),
        "full_experiment_parameters": params, "selected_llms": pool, "labels": {"0": "Easy", "1": "Medium", "2": "Hard", "-1": "Unresolved"},
        "label_definition": "First successful fixed tier; unchanged from EXP-000, not lowest-realized-bill relabeling",
        "random_seed": 42, "training_resolved_n": len(training), "validation_all_n": len(validation),
        "validation_resolved_n": sum(r["label"] >= 0 for r in validation), "class_counts_resolved_training": dict(zip(LABEL_NAMES, map(int, counts))),
        "class_weights": dict(zip(LABEL_NAMES, map(float, weights))), "weight_formula": "n_resolved_train / (3 * class_training_count)",
        "data_source": str(source.relative_to(ROOT)), "data_source_sha256": sha(source),
        "split_source_sha256": sha(BASE / "evidence/data/processed/livecodebench_splits.json"),
        "baseline_model_sha256": sha(baseline_path), "baseline_saved_validation_macro_f1": baseline_meta["validation_macro_f1"],
        "training_text_and_labels_sha256": canonical_hash([{k: r[k] for k in ("qid", "text", "label")} for r in training]),
        "validation_text_labels_scores_costs_sha256": canonical_hash([{k: r[k] for k in ("qid", "text", "label", "scores", "costs")} for r in validation]),
        "evaluation_partition": "validation only", "test_evaluation": "prohibited; no test feature transform/prediction/metric/routing",
        "training_fits_authorized": 1, "hyperparameter_search": False, "baseline_refit": False,
        "metrics": "same EXP-000 classification/routing definitions; bootstrap 1000 question resamples seed42; undefined class metrics=0",
        "timing_protocol": "one CPU thread; warmup up to4 validation texts; median of5 full-validation passes, first100 single-request calls; includes TF-IDF transform",
        "output_directory": str(OUT.relative_to(ROOT)), "versions": versions, "python": platform.python_version(), "platform": platform.platform(),
        "runner_sha256": sha(Path(__file__)), "created_before_fit_utc": datetime.now(timezone.utc).isoformat(),
        "git_head": git_head, "git_worktree_before_run": git_worktree,
        "scope_note": "Mixed-partition source JSON is read for filtering/hash provenance. Only resolved train and validation rows are admitted to experiment operations."}
    write_json("experiment_config.json", config)
    write_json("split_ids_used.json", {"train_resolved": [r["qid"] for r in training],
                                       "validation_all": [r["qid"] for r in validation],
                                       "validation_resolved": [r["qid"] for r in validation if r["label"] >= 0]})
    print("EXP-001 plan saved before fitting. 674 training rows; 158 validation rows; test excluded.", flush=True)
    classification, pcs, timing, matrices, prediction_map = [], [], [], {}, {}
    with threadpool_limits(limits=1):
        base_predictions, base_latency = benchmark_validation(baseline, validation)
        base_result, base_pc, base_cm = classify(validation, base_predictions, "EXP-000_unweighted")
        if not np.isclose(base_result["macro_f1"], baseline_meta["validation_macro_f1"], rtol=0, atol=1e-12):
            raise RuntimeError("Loaded baseline does not reproduce its saved validation Macro F1; stop before candidate fit")
        print(f"Preserved baseline validation Macro F1 reproduced: {base_result['macro_f1']:.10f}", flush=True)
        started_utc = datetime.now(timezone.utc).isoformat()
        with warnings.catch_warnings(record=True) as captured, MemoryMonitor() as memory:
            warnings.simplefilter("always")
            start = time.perf_counter()
            candidate.fit([r["text"] for r in training], y_train)
            duration = time.perf_counter()-start
        ended_utc = datetime.now(timezone.utc).isoformat()
        # Independently confirm training-only TF-IDF was exactly reproduced.
        original_vectorizer, new_vectorizer = baseline.named_steps["tfidf"], candidate.named_steps["tfidf"]
        feature_match = original_vectorizer.vocabulary_ == new_vectorizer.vocabulary_ and np.array_equal(original_vectorizer.idf_, new_vectorizer.idf_)
        if not feature_match:
            raise RuntimeError("Refitted training TF-IDF does not match baseline vocabulary/IDF")
        if parameter_changes(baseline, candidate) != changes:
            raise RuntimeError("Unexpected fitted estimator parameter change")
        weighted_predictions, weighted_latency = benchmark_validation(candidate, validation)
        weighted_result, weighted_pc, weighted_cm = classify(validation, weighted_predictions, "EXP-001_balanced")
    with isolated_target("models/svm_balanced.joblib").open("xb") as stream:
        joblib.dump(candidate, stream)
    warning_log = [{"category": w.category.__name__, "message": str(w.message)} for w in captured]
    fit_metadata = {"fit_count": 1, "started_utc": started_utc, "ended_utc": ended_utc, "training_seconds": duration,
        "training_peak_process_rss_mib": memory.peak/2**20, "training_process_rss_delta_mib": max(0, memory.peak-memory.base)/2**20,
        "warnings": warning_log, "convergence_warning": any(issubclass(w.category, ConvergenceWarning) for w in captured),
        "classifier_n_iter": json_value(candidate.named_steps["classifier"].n_iter_),
        "tfidf_matches_baseline_vocabulary_and_idf": feature_match, "feature_count": len(new_vectorizer.vocabulary_),
        "model_bytes": (OUT / "models/svm_balanced.joblib").stat().st_size,
        "baseline_selected_fit_seconds_historical": baseline_meta["selected_fit_seconds"],
        "baseline_grid_training_seconds_historical": baseline_meta["training_seconds"],
        "training_time_comparability": "Baseline times are historical (selected single fit vs full3-C grid); candidate total is a new single pipeline fit. Baseline not retrained."}
    write_json("training_metadata.json", fit_metadata)
    for method, result, perclass, cm, pred, latency in (
        ("EXP-000_unweighted", base_result, base_pc, base_cm, base_predictions, base_latency),
        ("EXP-001_balanced", weighted_result, weighted_pc, weighted_cm, weighted_predictions, weighted_latency)):
        classification.append(result)
        pcs.extend(perclass)
        timing.append({"method": method, **latency})
        matrices[method] = cm
        prediction_map[method] = pred
        write_csv(f"confusion_{method}_validation.csv", [{"true_class": name, **dict(zip(LABEL_NAMES, map(int, cm[i])))} for i, name in enumerate(LABEL_NAMES)])
        write_json(f"predictions_{method}_validation.json", [{"qid": row["qid"], "partition": "validation", "reference_label": row["label"],
            "prediction": int(p)} for row, p in zip(validation, pred)])
    write_csv("classification_validation.csv", classification)
    write_csv("per_class_validation.csv", pcs)
    write_csv("latency_validation.csv", timing)
    routing = []
    routes = {"EXP-000_unweighted": base_predictions, "EXP-001_balanced": weighted_predictions,
              "always_strong": np.full(len(validation), 2, int)}
    for method, choices in routes.items():
        result, records = route(validation, choices, method)
        routing.append(result)
        write_csv(f"routing_choices_{method}_validation.csv", records)
    write_csv("routing_validation.csv", routing)
    # Outcome comparisons use the same fixed question-resample indices, without
    # inference. They are descriptive validation uncertainty, not seed variance.
    resolved_mask = np.array([r["label"] >= 0 for r in validation])
    y_val = np.array([r["label"] for r in validation])[resolved_mask]
    rng = np.random.default_rng(42)
    boot = rng.integers(0, len(y_val), (1000, len(y_val)))
    a, b = base_predictions[resolved_mask], weighted_predictions[resolved_mask]
    deltas = []
    for idx in boot:
        def macro(pred):
            cm = np.bincount(3*y_val[idx]+pred[idx], minlength=9).reshape(3, 3)
            denominator = cm.sum(0)+cm.sum(1)
            return np.divide(2*np.diag(cm), denominator, out=np.zeros(3), where=denominator != 0).mean()
        deltas.append(macro(b)-macro(a))
    paired_f1_ci = list(map(float, np.quantile(deltas, [.025, .975])))
    outcome = {"validation_only": True, "weighted_minus_baseline_macro_f1": weighted_result["macro_f1"]-base_result["macro_f1"],
               "paired_question_bootstrap_macro_f1_delta_95_ci": paired_f1_ci,
               "prediction_changes_all_validation": int((base_predictions != weighted_predictions).sum()),
               "prediction_changes_resolved_validation": int((a != b).sum()),
               "baseline_saved_validation_f1_reproduced": True, "one_fit_only": True,
               "tfidf_vocabulary_and_idf_unchanged": feature_match, "test_predictions_created": False,
               "test_metrics_computed": False, "test_routing_evaluated": False}
    write_json("comparison_checks.json", outcome)
    create_report(config, classification, pcs, timing, matrices, routing, fit_metadata, outcome)
    verify_protected(before)
    # Append only after completed, checked artifacts exist. Preserve exact prior
    # bytes and registry schema; explicitly mark validation scope in notes.
    if REGISTRY.read_bytes() != registry_before or NOTES.read_bytes() != notes_before:
        raise RuntimeError("Tracking documents changed concurrently; refusing append")
    entry = {key: "" for key in registry_rows[0]}
    entry.update({"experiment_id": "EXP-001", "date": DATE, "dataset": "livecodebench", "model": "svm",
        "configuration": "EXP-001_svm_balanced/experiment_config.json", "change_from_baseline": "class_weight=None -> balanced only",
        "random_seed": 42, "validation_macro_f1": weighted_result["macro_f1"], "test_macro_f1": "",
        "routing_cost": routing[1]["total_cost_usd"], "routing_correctness": routing[1]["correct_answer_rate"],
        "training_time": duration, "model_artifact_path": "EXP-001_svm_balanced/models/svm_balanced.joblib",
        "result_artifact_path": "EXP-001_svm_balanced/classification_validation.csv",
        "notes": "VALIDATION ONLY: classification141 resolved; routing158 incl17 unresolved. routing_cost/correctness use VALIDATION, unlike EXP-000 test fields. Test not evaluated. One fit; no search. Baseline validation metrics reconstructed from preserved checkpoint."})
    if any((r["experiment_id"], r["dataset"], r["model"]) == ("EXP-001", "livecodebench", "svm") for r in read_csv(REGISTRY)):
        raise RuntimeError("Duplicate registry key")
    with REGISTRY.open("a", encoding="utf-8", newline="") as stream:
        csv.DictWriter(stream, fieldnames=list(entry)).writerow(entry)
    report_note = "\n\n## EXP-001 — Class-Weighted Linear SVM on LiveCodeBench (7 December 2026)\n\n" + create_note(classification, pcs, routing, fit_metadata, outcome) + "\n"
    with NOTES.open("a", encoding="utf-8") as stream:
        stream.write(report_note)
    if not REGISTRY.read_bytes().startswith(registry_before) or not NOTES.read_bytes().startswith(notes_before):
        raise RuntimeError("Append-only tracking integrity failure")
    verify_protected(before)
    checks = {p.relative_to(OUT).as_posix(): sha(p) for p in OUT.rglob("*") if p.is_file()}
    write_json("manifest.json", {"experiment_id": "EXP-001", "date": DATE, "experiment_artifacts_sha256": checks,
        "protected_artifacts_sha256": before, "protected_artifacts_unchanged": True,
        "tracking_append": {"registry_before_sha256": hashlib.sha256(registry_before).hexdigest(), "registry_after_sha256": sha(REGISTRY),
                            "notes_before_sha256": hashlib.sha256(notes_before).hexdigest(), "notes_after_sha256": sha(NOTES), "original_bytes_preserved_as_prefix": True},
        "scope": "one weighted fit; original checkpoint evaluated validation only; no test evaluation; no other experiments"})
    print(table(comparison_table(classification, pcs, routing)), flush=True)
    print("EXP-001 complete. Test not evaluated; stop.", flush=True)


def comparison_table(classification, pcs, routing):
    output = []
    for result in classification:
        name = result["method"]
        route_result = next(r for r in routing if r["method"] == name)
        perclass = {r["class"]: r for r in pcs if r["method"] == name}
        output.append({"Method": name, "Macro F1": f"{result['macro_f1']:.4f}", "Accuracy (%)": f"{100*result['accuracy']:.2f}",
            "Medium recall (%)": f"{100*perclass['Medium']['recall']:.2f}", "Hard recall (%)": f"{100*perclass['Hard']['recall']:.2f}",
            "Validation LLM cost USD": f"{route_result['total_cost_usd']:.8f}", "Correct answers (%)": f"{100*route_result['correct_answer_rate']:.2f}"})
    return output


def create_note(classification, pcs, routing, metadata, outcome):
    a, b = classification
    ra, rb = routing[:2]
    recall = {r["method"]: {p["class"]: p["recall"] for p in pcs if p["method"] == r["method"]} for r in classification}
    return ("Exploratory validation experiment with one modification, LinearSVC class_weight='balanced'. C=10, max_iter=5000, seed42, TF-IDF (word1–2grams, max40000, sublinear TF), selected LLMs, fixed-tier labels and split IDs remained unchanged. Weights used only 674 resolved training labels. One candidate pipeline was fitted; the preserved unweighted checkpoint was not refitted. "
        f"The baseline validation Macro F1 {a['macro_f1']:.7f} reproduced its saved record. On141 resolved validation requests, weighted Macro F1 was {b['macro_f1']:.7f} (change {outcome['weighted_minus_baseline_macro_f1']:+.7f}); accuracy {100*a['accuracy']:.2f}% → {100*b['accuracy']:.2f}%. "
        f"Medium recall {100*recall[a['method']]['Medium']:.2f}% → {100*recall[b['method']]['Medium']:.2f}%; Hard recall {100*recall[a['method']]['Hard']:.2f}% → {100*recall[b['method']]['Hard']:.2f}%. "
        f"On all158 validation requests (17 unresolved), recorded LLM cost was ${ra['total_cost_usd']:.8f} → ${rb['total_cost_usd']:.8f}, and correctness {100*ra['correct_answer_rate']:.2f}% → {100*rb['correct_answer_rate']:.2f}%. "
        f"Weighted training took {metadata['training_seconds']:.4f}s; timing is one new fit, while baseline fit timing is historical. Only validation predictions/routes were generated; no final test prediction, metric or routing was computed. "
        "This is one-seed exploratory evidence, not statistical superiority or guaranteed routing benefit. Full configuration, class weights, predictions, per-class metrics/matrices, routing choices, uncertainty, timing and protected-artifact checksums are in experiments/EXP-001_svm_balanced/. Registry test_macro_f1 is blank; its EXP-001 cost/correctness fields explicitly refer to validation. Stop after EXP-001; any next run requires new authorization.")


def create_report(config, classification, pcs, timing, matrices, routing, metadata, outcome):
    a, b = classification
    ra, rb = routing[:2]
    pa = {p["class"]: p for p in pcs if p["method"] == a["method"]}
    pb = {p["class"]: p for p in pcs if p["method"] == b["method"]}
    f1_direction = "increased" if b["macro_f1"] > a["macro_f1"] else "decreased" if b["macro_f1"] < a["macro_f1"] else "was unchanged"
    medium_direction = "improved" if pb["Medium"]["recall"] > pa["Medium"]["recall"] else "worsened" if pb["Medium"]["recall"] < pa["Medium"]["recall"] else "was unchanged"
    hard_direction = "improved" if pb["Hard"]["recall"] > pa["Hard"]["recall"] else "worsened" if pb["Hard"]["recall"] < pa["Hard"]["recall"] else "was unchanged"
    cost_change = rb["total_cost_usd"]-ra["total_cost_usd"]
    quality_change = 100*(rb["correct_answer_rate"]-ra["correct_answer_rate"])
    sections = ["# EXP-001 — Class-Weighted Linear SVM on LiveCodeBench", "STEP 3; 7 December 2026. Exploratory validation experiment only. Final test not evaluated.",
        "## Research hypothesis and baseline motivation", "EXP-000 showed poor Medium/Hard coding identification, with dominant Easy training labels. This experiment tests whether altering only class penalties improves minority identification and validation Macro F1. It is not designed to maximize the reported score through a search. One candidate was fitted, with no automatic follow-up change.",
        "## Exact modification and unchanged conditions", "The preserved EXP-000 fitted pipeline was cloned, which removes fitted state while retaining every parameter. Only classifier__class_weight changed from None to 'balanced'. No baseline refit was performed. Deep parameter comparison confirms exactly this one difference. The new TF-IDF fit uses the same original training requests and its vocabulary and IDF arrays exactly match the saved baseline vectorizer.",
        table([{"Condition": "Classifier", "Value": "LinearSVC; C=10; max_iter=5000; random_state=42; all other saved/default parameters inherited exactly"},
               {"Condition": "TF-IDF", "Value": "word unigrams/bigrams; max_features=40000; sublinear_tf=True; training-only fitting; other baseline settings unchanged"},
               {"Condition": "LLMs", "Value": ", ".join(config["selected_llms"])},
               {"Condition": "Labels", "Value": "Original first-successful fixed tier; no relabeling or pool changes"},
               {"Condition": "Training", "Value": "674 resolved requests; Easy493, Medium111, Hard70; all existing split IDs retained"},
               {"Condition": "Validation", "Value": "141 resolved requests for classification;158 complete requests including17 unresolved for routing"},
               {"Condition": "Final test", "Value": "Not transformed, predicted, scored or routed. Combined source JSON read only for partition filtering/hash provenance."},
               {"Condition": "Changes not performed", "Value": "No grid search, resampling, threshold adjustment, new seed, dataset/split change or second fit"}]),
        "Class weights use n_resolved_training/(3 × class_count), with no validation/test frequencies:",
        table([{"Class": name, "Original training count": config["class_counts_resolved_training"][name], "Balanced weight": f"{config['class_weights'][name]:.9f}"} for name in LABEL_NAMES]),
        "Configuration and source hashes were saved before fitting in experiment_config.json. Full deep parameters, environment versions, code/worktree provenance, split IDs and training/validation content hashes accompany this report. All new models/predictions/metrics are isolated under EXP-001_svm_balanced; no original global results or model file is overwritten. The only shared-file updates are append-only registry and report notes.",
        "## Original versus weighted validation classification", table(comparison_table(classification, pcs, routing)),
        "Classification accuracy, precision/recall and F1 below exclude unresolved requests; all three classes are included in macro metrics with undefined values set to zero.",
        table([{"Method": r["method"], "Macro precision": f"{r['macro_precision']:.6f}", "Macro recall": f"{r['macro_recall']:.6f}",
                "Weighted F1": f"{r['weighted_f1']:.6f}", "Macro F1 95% CI": f"[{r['macro_f1_ci_low']:.6f}, {r['macro_f1_ci_high']:.6f}]"} for r in classification]),
        "The unweighted Macro F1 was reproduced from the preserved checkpoint and agrees with its saved validation value 0.4130577025313868. Other original validation metrics and routes were not saved in EXP-000, so they are reconstructed here by validation-only inference from that unchanged checkpoint. They are not historical test measurements. Candidate metrics are new validation measurements.",
        "### Per-class results", table([{"Method": r["method"], "Class": r["class"], "Precision": f"{r['precision']:.6f}",
            "Recall": f"{r['recall']:.6f}", "F1": f"{r['f1-score']:.6f}", "Support": int(r["support"])} for r in pcs]),
        "### Prediction counts", table([{"Method": r["method"], "Scope": scope,
            **{name: r[f"predicted_{name.lower()}_{key}"] for name in LABEL_NAMES}}
            for r in classification for key, scope in (("resolved", "141 resolved validation"), ("all", "158 all validation"))])]
    for method, cm in matrices.items():
        sections += [f"### Confusion matrix: {method}", "Rows=true labels; columns=predicted labels, resolved validation only.",
            table([{"True class": name, **dict(zip(LABEL_NAMES, map(int, cm[i])))} for i, name in enumerate(LABEL_NAMES)])]
    sections += ["## Validation routing: recorded cost and correctness", table([{"Method": r["method"], "LLM cost USD": f"{r['total_cost_usd']:.8f}",
        "Correct answers": f"{r['correct_n']}/{r['requests']}", "Correctness (%)": f"{100*r['correct_answer_rate']:.4f}",
        "Savings vs Always Strong (%)": f"{100*r['savings_vs_strong']:.4f}", "Correctness loss vs Strong (pp)": f"{r['correctness_loss_vs_strong_pp']:.4f}",
        "Hard→Easy": r["hard_to_easy"], "Medium→Easy": r["medium_to_easy"]} for r in routing]),
        "The denominator is the same158 original validation requests for all routes; it includes17 unresolved requests. Each selected model's recorded per-question bill and binary correctness are looked up directly. Missing evaluations are not failures; the original validation pool is complete. Unresolved requests remain unsuccessful and are not assigned artificial successful answers. Under/over-routing rates concern resolved labels only. Costs exclude monetary predictor overhead; measured latency is reported separately. No test routing is included.",
        "## Training time, prediction latency and memory", table([
            {"Model": "EXP-000 unweighted", "Training duration provenance": "Historical selected single fit", "Seconds": f"{metadata['baseline_selected_fit_seconds_historical']:.6f}"},
            {"Model": "EXP-000 unweighted", "Training duration provenance": "Historical full3-C search and validation", "Seconds": f"{metadata['baseline_grid_training_seconds_historical']:.6f}"},
            {"Model": "EXP-001 balanced", "Training duration provenance": "New single TF-IDF+LinearSVC pipeline fit, no search", "Seconds": f"{metadata['training_seconds']:.6f}"}]),
        table([{"Method": r["method"], "New validation single median (ms)": f"{r['single_request_median_ms']:.6f}",
            "Single p95 (ms)": f"{r['single_request_p95_ms']:.6f}", "Batch-amortized (ms/request)": f"{r['batch_amortized_ms']:.6f}",
            "Inference peak process RSS (MiB)": f"{r['process_peak_rss_mib']:.3f}"} for r in timing]),
        f"Candidate training peak sampled process RSS: {metadata['training_peak_process_rss_mib']:.3f} MiB; serialized model: {metadata['model_bytes']:,} bytes. CPU RSS includes both loaded pipelines and libraries and is not isolated model memory. Latency is newly measured for both models using one CPU thread, up to100 first validation requests, plus median of5 full-validation passes; TF-IDF transformation is included. Timing protocol matches the original structure but now uses validation. Historical baseline fit times and the new candidate fit time are not a controlled timing comparison.",
        f"Training warnings: {json.dumps(metadata['warnings'])}. Classifier iterations: {metadata['classifier_n_iter']}. Baseline TF-IDF vocabulary/IDF equality: {metadata['tfidf_matches_baseline_vocabulary_and_idf']} ({metadata['feature_count']} features). No configuration was changed in response to the observed result.",
        "## Interpretation", f"Validation Macro F1 {f1_direction}: {a['macro_f1']:.6f} → {b['macro_f1']:.6f} (weighted minus original {outcome['weighted_minus_baseline_macro_f1']:+.6f}). Medium recall {medium_direction}: {pa['Medium']['recall']:.6f} → {pb['Medium']['recall']:.6f}; Hard recall {hard_direction}: {pa['Hard']['recall']:.6f} → {pb['Hard']['recall']:.6f}. Easy recall changes from {pa['Easy']['recall']:.6f} to {pb['Easy']['recall']:.6f}. The per-class tables show whether improved minority recall is accompanied by more false-positive higher-tier predictions.",
        f"Across the same validation requests, weighted minus unweighted recorded LLM cost is ${cost_change:+.8f}, and correct-answer rate changes by {quality_change:+.4f} percentage points. These observed outcomes determine the economic trade-off; higher minority recall alone is not a routing success criterion.",
        f"The paired question-bootstrap interval for validation Macro F1 change is [{outcome['paired_question_bootstrap_macro_f1_delta_95_ci'][0]:+.6f}, {outcome['paired_question_bootstrap_macro_f1_delta_95_ci'][1]:+.6f}], using1000 resamples seed42. This and the original-style intervals in CSVs condition on one fitted pair and noisy benchmark outcomes. They do not measure training-seed or hyperparameter-selection uncertainty; no claim of statistical superiority or generalization to the untouched test is made.",
        "## Limitations and recommended next step", "This is one prespecified validation-only ablation on a small, imbalanced set (19 Medium and9 Hard resolved validation examples). The baseline C was already chosen using this validation set, and historical test results have been inspected in earlier steps; this experiment should be described as exploratory. Nonmonotonic LLM success, fixed-tier versus realized-cost differences and unresolved deployment requests remain unchanged. A positive validation result would not prove test improvement or quality-preserving savings; a negative result should be retained rather than repaired with an automatic search.",
        "The next decision is a review of this completed result and its quality/cost trade-off. If further work is authorized, predeclare a separately isolated experiment or decide whether a later frozen test evaluation is warranted; do not automatically tune C, add weighting to other models, change representations or inspect test predictions now. Test evaluation remains deferred.",
        "## Reproducibility and artifact index", "The run refuses an existing experiment directory/ID. Only one weighted fit is executed. Training labels determine class weights; complete train/validation IDs are saved in split_ids_used.json. Exact before-fit settings, data/split/baseline/runner hashes and versions are in experiment_config.json; actual duration/warnings/feature equality are in training_metadata.json. Protected EXP-000/global data/config/model/result hashes are checked before and after the run and stored in manifest.json. Tracking documents retain their original bytes as prefixes, with pre-append backups in tracking_before/.",
        "- [Configuration](experiment_config.json), [training metadata](training_metadata.json), [split IDs used](split_ids_used.json)\n- [Classification metrics](classification_validation.csv), [per-class metrics](per_class_validation.csv), [validation latency](latency_validation.csv)\n- `confusion_*_validation.csv`, `predictions_*_validation.json`\n- [Routing metrics](routing_validation.csv), `routing_choices_*_validation.csv`\n- [Comparison checks](comparison_checks.json), [protected/output checksums](manifest.json), [model](models/svm_balanced.joblib)",
        "Read-only verification: `.venv/Scripts/python.exe scripts/run_exp001.py --verify-only`. Do not rerun training under the same ID. STOP after EXP-001; no other experiment or test evaluation was performed."]
    write_text("experiment_report.md", "\n\n".join(sections))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        verification_only()
        return
    try:
        execute()
    except Exception:
        import traceback
        if OUT.exists() and not (OUT / "manifest.json").exists() and not (OUT / "failure.json").exists():
            write_json("failure.json", {"traceback": traceback.format_exc(), "retry_policy": "No automatic refit or overwrite; inspect partial artifacts."})
        raise


if __name__ == "__main__":
    main()
