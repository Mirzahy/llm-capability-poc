"""Common metrics, classical learners and recorded-outcome routing."""
from __future__ import annotations

import contextlib
import json
import pickle
import threading
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support, ConfusionMatrixDisplay)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from .data import ROOT, DATA, RESULTS, DATASETS, save_json

LABELS = ["Easy", "Medium", "Hard"]
METHODS = ["majority", "length", "logistic", "svm", "distilbert"]


def config():
    return json.loads((ROOT / "configs/experiment.json").read_text(encoding="utf-8"))


def examples(ds):
    rows = json.loads((DATA / "processed" / f"{ds}.json").read_text(encoding="utf-8"))
    groups = {p: {r["group"] for r in rows if r["partition"] == p} for p in ("train", "validation", "test")}
    assert not (groups["train"] & groups["test"] or groups["train"] & groups["validation"] or groups["validation"] & groups["test"])
    return rows


def subset(rows, part, resolved=True):
    return [r for r in rows if r["partition"] == part and (not resolved or r["label"] >= 0)]


def length_features(texts):
    return np.array([[np.log1p(len(t)), np.log1p(len(t.split())), np.log1p(t.count("\n")),
                      np.log1p(sum(not c.isalnum() and not c.isspace() for c in t))] for t in texts])


class MemoryMonitor:
    """Sample process RSS every 50 ms. Includes libraries; excludes GPU VRAM."""
    def __enter__(self):
        self.stop = threading.Event()
        self.base = psutil.Process().memory_info().rss
        self.peak = self.base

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


def update_rows(filename, new_rows, keys):
    path = RESULTS / filename
    if path.exists():
        old = pd.read_csv(path).to_dict("records")
        new_keys = {tuple(r[k] for k in keys) for r in new_rows}
        new_rows = [r for r in old if tuple(r[k] for k in keys) not in new_keys] + new_rows
    pd.DataFrame(new_rows).to_csv(path, index=False)


def benchmark_predict(predict, texts, synchronize=lambda: None):
    predict(texts[:min(4, len(texts))])
    synchronize()
    batch_times = []
    with MemoryMonitor() as memory:
        for _ in range(5):
            synchronize()
            start = time.perf_counter()
            predictions = np.asarray(predict(texts), dtype=int)
            synchronize()
            batch_times.append((time.perf_counter()-start)/len(texts)*1000)
        singles = []
        # Fixed order is shared across methods, including unresolved requests.
        for text in texts[:100]:
            synchronize()
            start = time.perf_counter()
            predict([text])
            synchronize()
            singles.append((time.perf_counter()-start)*1000)
    return predictions, {"batch_amortized_ms": float(np.median(batch_times)),
                          "single_request_median_ms": float(np.median(singles)),
                          "single_request_p95_ms": float(np.quantile(singles, .95)),
                          "inference_peak_rss_mib": memory.peak/2**20,
                          "inference_rss_delta_mib": max(0, memory.peak-memory.base)/2**20}


def train_classical():
    cfg = config()
    with threadpool_limits(limits=1):
        for ds in DATASETS:
            rows = examples(ds)
            tr, va = subset(rows, "train"), subset(rows, "validation")
            x, y = [r["text"] for r in tr], [r["label"] for r in tr]
            vx, vy = [r["text"] for r in va], [r["label"] for r in va]
            if set(y) != {0, 1, 2}:
                raise ValueError(f"{ds}: all three classes required in train")
            out = ROOT / "models" / ds
            out.mkdir(parents=True, exist_ok=True)
            for method in METHODS[:-1]:
                trials = []
                best_score, best = -1, None
                total_start = time.perf_counter()
                with MemoryMonitor() as memory:
                    for c in cfg["C_values"] if method != "majority" else [1]:
                        if method == "majority":
                            estimator = Pipeline([("length", FunctionTransformer(length_features)), ("classifier", DummyClassifier(strategy="most_frequent"))])
                        elif method == "length":
                            estimator = Pipeline([("length", FunctionTransformer(length_features)), ("scale", StandardScaler()),
                                                  ("classifier", LogisticRegression(C=c, max_iter=2000, random_state=42))])
                        else:
                            classifier = LogisticRegression(C=c, max_iter=2000, random_state=42) if method == "logistic" else LinearSVC(C=c, random_state=42, max_iter=5000)
                            estimator = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=cfg["tfidf_max_features"], sublinear_tf=True)),
                                                  ("classifier", classifier)])
                        start = time.perf_counter()
                        estimator.fit(x, y)
                        train_s = time.perf_counter()-start
                        val_f1 = f1_score(vy, estimator.predict(vx), labels=[0, 1, 2], average="macro", zero_division=0)
                        trials.append({"C": c, "validation_macro_f1": val_f1, "fit_seconds": train_s})
                        if val_f1 > best_score:
                            best_score, best = val_f1, estimator
                            best_c, best_train_s = c, train_s
                duration = time.perf_counter()-total_start
                path = out / f"{method}.joblib"
                joblib.dump(best, path)
                metadata = {"dataset": ds, "method": method, "selected_C": best_c,
                            "validation_macro_f1": best_score, "selected_fit_seconds": best_train_s,
                            "training_seconds": duration, "training_peak_rss_mib": memory.peak/2**20,
                            "training_rss_delta_mib": max(0, memory.peak-memory.base)/2**20,
                            "serialized_bytes": path.stat().st_size, "trials": trials,
                            "refit_policy": "Selected training-only fit, no validation refit"}
                save_json(out / f"{method}_metadata.json", metadata)
                print(f"{ds} {method}: validation macro F1 {best_score:.4f}; {duration:.2f}s", flush=True)


def classification_bootstrap(y, pred, repeats=1000):
    rng = np.random.default_rng(42)
    values = []
    for _ in range(repeats):
        ix = rng.integers(0, len(y), len(y))
        cm = np.bincount(3*y[ix]+pred[ix], minlength=9).reshape(3, 3)
        tp = np.diag(cm)
        denom = cm.sum(0)+cm.sum(1)
        f1 = np.divide(2*tp, denom, out=np.zeros(3), where=denom != 0)
        values.append([tp.sum()/len(ix), f1.mean()])
    ci = np.quantile(values, [.025, .975], axis=0)
    return {"accuracy_ci_low": float(ci[0, 0]), "accuracy_ci_high": float(ci[1, 0]),
            "macro_f1_ci_low": float(ci[0, 1]), "macro_f1_ci_high": float(ci[1, 1])}


def evaluate():
    results, per_class, errors, overhead = [], [], [], []
    with threadpool_limits(limits=1):
        for ds in DATASETS:
            test = subset(examples(ds), "test", resolved=False)
            texts = [r["text"] for r in test]
            y_all = np.array([r["label"] for r in test])
            mask = y_all >= 0
            y = y_all[mask]
            for method in METHODS:
                directory = ROOT / "models" / ds
                if method == "distilbert":
                    if not (directory / "distilbert/config.json").exists():
                        continue
                    from .neural import load_predictor
                    predict, synchronize = load_predictor(directory / "distilbert")
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.reset_peak_memory_stats()
                else:
                    if not (directory / f"{method}.joblib").exists():
                        continue
                    estimator = joblib.load(directory / f"{method}.joblib")
                    predict, synchronize = estimator.predict, lambda: None
                predictions, latency = benchmark_predict(predict, texts, synchronize)
                if method == "distilbert" and torch.cuda.is_available():
                    latency.update(inference_gpu_peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,
                                   inference_gpu_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20)
                pred = predictions[mask]
                metadata = json.loads((directory / f"{method}_metadata.json").read_text(encoding="utf-8"))
                p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)
                result = {"dataset": ds, "method": method, "test_n": len(y), "unresolved_test_n": int((~mask).sum()),
                          "accuracy": accuracy_score(y, pred), "macro_precision": p, "macro_recall": r,
                          "macro_f1": f, "weighted_f1": f1_score(y, pred, average="weighted", zero_division=0),
                          "underestimation_rate": float((pred < y).mean()), "overestimation_rate": float((pred > y).mean()),
                          **classification_bootstrap(y, pred, config()["bootstrap_replicates"]), **latency,
                          **{k: metadata[k] for k in ("training_seconds", "training_peak_rss_mib", "serialized_bytes")}}
                results.append(result)
                overhead.append({"dataset": ds, "method": method, **latency})
                cm = confusion_matrix(y, pred, labels=[0, 1, 2])
                pd.DataFrame(cm, index=LABELS, columns=LABELS).to_csv(RESULTS / f"confusion_{ds}_{method}.csv")
                fig, ax = plt.subplots(figsize=(5, 4))
                ConfusionMatrixDisplay(cm, display_labels=LABELS).plot(ax=ax, colorbar=False)
                ax.set_title(f"{ds}: {method}")
                fig.tight_layout()
                fig.savefig(RESULTS / f"confusion_{ds}_{method}.png", dpi=150)
                plt.close(fig)
                report = classification_report(y, pred, labels=[0, 1, 2], target_names=LABELS, output_dict=True, zero_division=0)
                for name in LABELS:
                    per_class.append({"dataset": ds, "method": method, "class": name, **report[name]})
                rng = np.random.default_rng(42)
                for truth, predicted in ((2, 0), (2, 1), (1, 0), (0, 2)):
                    candidates = [i for i in range(len(test)) if y_all[i] == truth and predictions[i] == predicted]
                    for i in rng.choice(candidates, min(3, len(candidates)), replace=False):
                        row = test[int(i)]
                        errors.append({"dataset": ds, "method": method, "qid": row["qid"], "true": LABELS[truth],
                                       "predicted": LABELS[predicted], "text": row["text"]})
                save_json(RESULTS / f"predictions_{ds}_{method}.json", [
                    {"qid": r["qid"], "prediction": int(p)} for r, p in zip(test, predictions)])
                print(f"{ds} {method}: test macro F1 {f:.4f}, accuracy {result['accuracy']:.4f}", flush=True)
                del predict
    pd.DataFrame(results).to_csv(RESULTS / "classification_results.csv", index=False)
    pd.DataFrame(per_class).to_csv(RESULTS / "per_class_results.csv", index=False)
    pd.DataFrame(overhead).to_csv(RESULTS / "predictor_overhead.csv", index=False)
    save_json(RESULTS / "misclassified_requests.json", errors)
    table = pd.DataFrame(results)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ds, ax in zip(DATASETS, axes):
        rr = table[table.dataset == ds]
        ax.bar(rr.method, rr.macro_f1)
        ax.errorbar(rr.method, rr.macro_f1,
                    yerr=np.maximum(0, [rr.macro_f1-rr.macro_f1_ci_low, rr.macro_f1_ci_high-rr.macro_f1]), fmt="none", color="black")
        ax.set(title=ds, ylabel="Macro F1", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(RESULTS / "classification_comparison.png", dpi=160)
    plt.close(fig)


def route_outcomes(scores, costs, choices):
    scores, costs, choices = np.asarray(scores), np.asarray(costs), np.asarray(choices, dtype=int)
    if scores.shape != costs.shape or scores.ndim != 2 or scores.shape[1] != 3 or len(choices) != len(scores):
        raise ValueError("Mismatched routing arrays")
    if not np.isin(scores, [0, 1]).all() or not np.isfinite(costs).all() or (costs < 0).any() or not np.isin(choices, [0, 1, 2]).all():
        raise ValueError("Routing requires complete binary outcomes, nonnegative costs and valid tiers")
    idx = np.arange(len(choices))
    return scores[idx, choices], costs[idx, choices]


def oracle_choices(scores, costs):
    """For unresolved requests pay the cheapest recorded model; success stays zero."""
    scores, costs = np.asarray(scores), np.asarray(costs)
    successful_costs = np.where(scores == 1, costs, np.inf)
    choices = successful_costs.argmin(axis=1)
    unresolved = (scores.sum(axis=1) == 0)
    choices[unresolved] = costs[unresolved].argmin(axis=1)
    return choices


def simulate():
    results, sensitivity = [], []
    overhead = pd.read_csv(RESULTS / "predictor_overhead.csv")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for ds, ax in zip(DATASETS, axes):
        rows = examples(ds)
        test = subset(rows, "test", resolved=False)
        y = np.array([r["label"] for r in test])
        scores = np.array([r["scores"] for r in test])
        costs = np.array([r["costs"] for r in test])
        n = len(test)
        resolved = y >= 0
        majority = np.bincount([r["label"] for r in subset(rows, "train")], minlength=3).argmax()
        routes = {"always_small": np.zeros(n, int), "always_medium": np.ones(n, int), "always_strong": np.full(n, 2),
                  "random": np.random.default_rng(42).integers(0, 3, n), "majority": np.full(n, majority),
                  "oracle": oracle_choices(scores, costs)}
        for method in METHODS:
            path = RESULTS / f"predictions_{ds}_{method}.json"
            if path.exists():
                predictions = json.loads(path.read_text(encoding="utf-8"))
                assert [r["qid"] for r in predictions] == [r["qid"] for r in test]
                routes[method] = np.array([r["prediction"] for r in predictions])
        strong_total, strong_acc = costs[:, 2].sum(), scores[:, 2].mean()
        dataset_results = []
        for name, choices in routes.items():
            correct, bills = route_outcomes(scores, costs, choices)
            total = bills.sum()
            rng = np.random.default_rng(42)
            ix = rng.integers(0, n, (config()["bootstrap_replicates"], n))
            boot_quality = correct[ix].mean(1)
            quality_delta = (correct[ix]-scores[ix, 2]).mean(1)
            savings = 1-bills[ix].sum(1)/costs[ix, 2].sum(1)
            row = {"dataset": ds, "strategy": name, "test_n": n, "resolved_n": int(resolved.sum()),
                   "total_cost_usd": float(total), "correct_answer_rate": float(correct.mean()),
                   "average_cost_usd": float(bills.mean()), "cost_per_correct_usd": float(total/correct.sum()) if correct.sum() else None,
                   "savings_vs_strong": float(1-total/strong_total), "quality_delta_vs_strong": float(correct.mean()-strong_acc),
                   "under_routing_resolved": float((choices[resolved] < y[resolved]).mean()),
                   "over_routing_resolved": float((choices[resolved] > y[resolved]).mean()),
                   "unresolved_n": int((~resolved).sum()), "unresolved_correct": int(correct[~resolved].sum()),
                   "quality_ci_low": float(np.quantile(boot_quality, .025)), "quality_ci_high": float(np.quantile(boot_quality, .975)),
                   "quality_delta_ci_low": float(np.quantile(quality_delta, .025)), "quality_delta_ci_high": float(np.quantile(quality_delta, .975)),
                   "savings_ci_low": float(np.quantile(savings, .025)), "savings_ci_high": float(np.quantile(savings, .975))}
            dataset_results.append(row)
            if name in METHODS:
                latency = overhead[(overhead.dataset == ds) & (overhead.method == name)].iloc[0].single_request_median_ms
                # Hypothetical incremental dollar charges; not a hardware price estimate.
                for per_request in (0, .000001, .00001, .0001, .001):
                    sensitivity.append({"dataset": ds, "method": name, "assumed_predictor_usd_per_request": per_request,
                                        "single_request_median_ms": latency,
                                        "cost_with_predictor_usd": total+n*per_request,
                                        "savings_with_predictor": 1-(total+n*per_request)/strong_total,
                                        "break_even_predictor_usd_per_request": (strong_total-total)/n})
        for row in dataset_results:
            row["nondominated"] = not any(other["total_cost_usd"] <= row["total_cost_usd"] and
                other["correct_answer_rate"] >= row["correct_answer_rate"] and
                (other["total_cost_usd"] < row["total_cost_usd"] or other["correct_answer_rate"] > row["correct_answer_rate"])
                for other in dataset_results)
            row["nondominated_without_oracle"] = row["strategy"] != "oracle" and not any(other["strategy"] != "oracle" and
                other["total_cost_usd"] <= row["total_cost_usd"] and other["correct_answer_rate"] >= row["correct_answer_rate"] and
                (other["total_cost_usd"] < row["total_cost_usd"] or other["correct_answer_rate"] > row["correct_answer_rate"])
                for other in dataset_results)
        codes = {"always_small": "S", "always_medium": "M", "always_strong": "H", "random": "R",
                 "majority": "Maj", "oracle": "O", "length": "Len", "logistic": "LR", "svm": "SVM", "distilbert": "DB"}
        points = {}
        for row in dataset_results:
            point = (row["average_cost_usd"], row["correct_answer_rate"])
            points.setdefault(point, []).append(row)
        for point, same in points.items():
            names = "/".join(codes[r["strategy"]] for r in same)
            ax.scatter(*point, marker="*" if any(r["nondominated"] for r in same) else "o", s=55,
                       color="tab:orange" if same[0]["strategy"] == "oracle" else "tab:blue")
            offset = (6, 5)
            if same[0]["strategy"] == "always_small":
                offset = (6, -17)
            elif same[0]["strategy"] == "svm":
                offset = (6, -15)
            elif same[0]["strategy"] == "length":
                offset = (6, 17)
            ax.annotate(names, point, fontsize=8, xytext=offset, textcoords="offset points")
        frontier = sorted([r for r in dataset_results if r["nondominated"]], key=lambda r: r["average_cost_usd"])
        ax.plot([r["average_cost_usd"] for r in frontier], [r["correct_answer_rate"] for r in frontier], linestyle="--", alpha=.5)
        feasible = sorted([r for r in dataset_results if r["nondominated_without_oracle"]], key=lambda r: r["average_cost_usd"])
        ax.plot([r["average_cost_usd"] for r in feasible], [r["correct_answer_rate"] for r in feasible], linestyle=":", color="gray", alpha=.6)
        ax.set(title=ds, xlabel="Mean recorded inference cost (USD)", ylabel="Correct-answer rate")
        ax.margins(x=.08, y=.15)
        results.extend(dataset_results)
    pd.DataFrame(results).to_csv(RESULTS / "routing_results.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(RESULTS / "overhead_sensitivity.csv", index=False)
    fig.text(.5, .02, "S/M/H: fixed model tiers; R: random; Maj: majority; Len: length; LR: logistic; SVM: linear SVM; DB: DistilBERT; O: privileged oracle\nDashed: frontier including oracle; dotted: frontier excluding oracle. Coincident routes share a label.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .09, 1, 1))
    fig.savefig(RESULTS / "quality_vs_cost.png", dpi=160)
    plt.close(fig)
    print("Routing simulation complete (all complete-evaluation test requests, including unresolved).", flush=True)
