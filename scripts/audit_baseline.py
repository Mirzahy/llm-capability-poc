"""STEP 1 only: preserve existing files and audit saved evidence without inference.

Run: .venv/Scripts/python.exe scripts/audit_baseline.py
Repeat runs verify the completed snapshot and never refresh or overwrite it.
No training, tuning, new predictions, downloads, relabeling or splitting occurs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "EXP-000_baseline"
BASE = ROOT / "results/experiments" / EXPERIMENT
AUDIT_DATE = "2026-12-07"  # user/client date, independent of host clock
DATASETS = ("simpleqa", "livecodebench")
METHODS = ("majority", "length", "logistic", "svm", "distilbert")
NAMES = {0: "Easy", 1: "Medium", 2: "Hard", -1: "Unresolved"}
REFERENCE_F1 = {"simpleqa": {"logistic": .3249, "svm": .3212, "distilbert": .3255},
                "livecodebench": {"logistic": .2861, "svm": .3486, "distilbert": .2853}}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path: Path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, indent=2, ensure_ascii=False, allow_nan=False)


def write_csv(path: Path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_md(path: Path, sections):
    with path.open("x", encoding="utf-8") as stream:
        stream.write("\n\n".join(sections) + "\n")


def table(rows, fields=None):
    if not rows:
        return "No evidence available."
    fields = fields or list(rows[0])
    def fmt(v):
        if v is None or v == "":
            return "not recorded"
        if isinstance(v, float):
            return f"{v:.6g}"
        return str(v).replace("|", "\\|").replace("\n", " ")
    return "\n".join(["| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"] +
                     ["| " + " | ".join(fmt(r.get(k)) for k in fields) + " |" for r in rows])


def norm(text):
    return re.sub(r"\s+", " ", text).strip()


def qid(text):
    return hashlib.sha256(norm(text).encode()).hexdigest()


def original_request(record, dataset):
    text = record.get("origin_query") or record.get("prompt")
    if dataset == "livecodebench" and "### Format: You will use the following starter code" in record.get("prompt", ""):
        tail = record["prompt"].split("### Format: You will use the following starter code", 1)[1]
        match = re.search(r"```python\n(.*?)```", tail, re.S)
        if not match:
            raise ValueError("Unrecoverable starter code in preserved source")
        text += "\n\nStarter code:\n```python\n" + match.group(1) + "```"
    return text.strip()


def numeric(value):
    try:
        result = float(value)
        return result if math.isfinite(result) else None
    except (ValueError, TypeError):
        return None


def same(a, b):
    a, b = numeric(a), numeric(b)
    return a is not None and b is not None and math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def metrics(truth, prediction):
    """Independent count-based verification; all three classes always included."""
    if len(truth) != len(prediction) or not truth:
        raise ValueError("Empty or mismatched prediction/label arrays")
    matrix = [[0]*3 for _ in range(3)]
    for y, p in zip(truth, prediction):
        if y not in (0, 1, 2) or p not in (0, 1, 2):
            raise ValueError("Invalid class ID")
        matrix[y][p] += 1
    perclass = []
    for y in range(3):
        tp, support, assigned = matrix[y][y], sum(matrix[y]), sum(row[y] for row in matrix)
        precision = tp/assigned if assigned else 0.
        recall = tp/support if support else 0.
        f1 = 2*tp/(support+assigned) if support+assigned else 0.
        perclass.append(dict(class_name=NAMES[y], precision=precision, recall=recall, f1=f1, support=support))
    return {"accuracy": sum(matrix[i][i] for i in range(3))/len(truth),
            "macro_f1": sum(r["f1"] for r in perclass)/3,
            "macro_precision": sum(r["precision"] for r in perclass)/3,
            "macro_recall": sum(r["recall"] for r in perclass)/3,
            "weighted_f1": sum(r["f1"]*r["support"] for r in perclass)/len(truth)}, perclass, matrix


def source_inventory():
    files = set()
    for folder in ("configs", "models", "data/processed", "data/raw", "src/capability_poc", "tests", "scripts"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc":
                files.add(path)
    files.update(p for p in (ROOT / "results").iterdir() if p.is_file())
    for name in ("README.md", "references.md", "requirements.txt", "pyproject.toml", ".gitignore",
                 "data/provenance.json", "data/archive_manifest.json", "data/distilbert_revision.json",
                 "data/openrouter_models.json", "data/HF_LICENSE",
                 "data/upstream/evaluation/SimpleQA/simpleqa.py", "data/upstream/evaluation/LiveCodeBench/livecodebench.py",
                 "data/upstream/data_collector/runner.py", "data/upstream/data/LiveCodeBench/README.md",
                 "data/upstream/data/SimpleQA/test.jsonl", "data/upstream/data/SimpleQA/subset_500.jsonl",
                 "data/upstream/config/baseline_config_performance_cost.yaml", "data/upstream/LICENSE"):
        if (ROOT / name).is_file():
            files.add(ROOT / name)
    return sorted(files)


def verify_snapshot(check_sources=False):
    manifest = read_json(BASE / "manifest.json")
    failures = []
    for item in manifest["files"]:
        path = BASE / item["snapshot_path"]
        if not path.exists() or digest(path) != item["sha256"]:
            failures.append(item["snapshot_path"])
        if check_sources:
            source = ROOT / item["source_path"]
            if not source.exists() or digest(source) != item["sha256"]:
                failures.append("source changed: " + item["source_path"])
    outputs = read_json(BASE / "audit_checksums.json")
    for name, expected in outputs.items():
        if not (BASE / name).exists() or digest(BASE / name) != expected:
            failures.append(name)
    if failures:
        raise RuntimeError("Integrity verification failed: " + repr(failures))
    print(f"PASS: {len(manifest['files'])} preserved source files and {len(outputs)} audit files verified; sources checked={check_sources}")


def preserve():
    if BASE.exists():
        raise FileExistsError("Baseline exists: verification only is permitted")
    files = source_inventory()
    BASE.mkdir(parents=True)
    items = []
    for source in files:
        relative = source.relative_to(ROOT)
        target = BASE / "evidence" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        before = digest(source)
        shutil.copy2(source, target)
        if before != digest(target) or before != digest(source):
            raise RuntimeError(f"Copy integrity failure: {source}")
        items.append({"source_path": relative.as_posix(), "source_absolute_path": str(source),
                      "snapshot_path": target.relative_to(BASE).as_posix(), "bytes": source.stat().st_size,
                      "sha256": before, "source_mtime_utc": datetime.fromtimestamp(source.stat().st_mtime, timezone.utc).isoformat(),
                      "status": "copied_byte_for_byte"})
    archive = ROOT / "data/bench-release.tar.gz"
    references = []
    if archive.exists():
        references.append({"source_path": "data/bench-release.tar.gz", "source_absolute_path": str(archive),
                           "bytes": archive.stat().st_size, "sha256": digest(archive), "status": "hashed_external_reference_not_copied",
                           "reason": "All 68 extracted target files copied; archive retained at original path to avoid a second 1.28 GB copy."})
    expected = [f"models/{ds}/{method}.joblib" for ds in DATASETS for method in METHODS if method != "distilbert"]
    expected += [f"models/{ds}/distilbert/model.safetensors" for ds in DATASETS]
    expected += [f"results/predictions_{ds}_{method}.json" for ds in DATASETS for method in METHODS]
    expected += [f"data/processed/{ds}_splits.json" for ds in DATASETS]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, text=True, capture_output=True)
    write_json(BASE / "manifest.json", {"experiment_id": EXPERIMENT, "audit_date": AUDIT_DATE,
               "snapshot_created_utc": datetime.now(timezone.utc).isoformat(), "original_experiment_date_reported": "2026-11-23",
               "date_caveat": "Original date is reported in existing experiment narrative; per-fit absolute start/stop timestamps were not saved. Source mtimes are not treated as execution timestamps.",
               "source_root": str(ROOT), "git_head": commit.stdout.strip(), "git_worktree_at_capture": status.stdout,
               "python_used_for_audit": platform.python_version(), "files": items, "external_references": references,
               "missing_expected_artifacts": [p for p in expected if not (ROOT / p).exists()],
               "scope": "No model inference, training, tuning, downloads, label changes or split changes. Audit outputs are separate from copied evidence. .venv is not copied; dependency lock and original environment record are preserved."})
    print(f"Preserved {len(items)} files ({sum(i['bytes'] for i in items):,} bytes)", flush=True)


def audit_integrity(evidence):
    checks = []
    def check(group, path, expected):
        path = str(path).replace("\\", "/")
        actual = digest(evidence / path) if (evidence / path).exists() else None
        checks.append({"historical_manifest": group, "artifact": path, "expected_sha256": expected,
                       "current_preserved_sha256": actual, "matches": actual == expected})
    for path, expected in read_json(evidence / "results/artifact_hashes.json").items():
        check("results/artifact_hashes.json", path, expected)
    exp = read_json(evidence / "results/experiment_config.json")
    for path, expected in exp.get("reproduction_hashes", {}).items():
        check("results/experiment_config.json:reproduction_hashes", path, expected)
    for ds, expected in exp.get("split_hashes", {}).items():
        check("experiment_config:split_hashes", f"data/processed/{ds}_splits.json", expected)
    for ds in DATASETS:
        for path, expected in read_json(evidence / f"models/{ds}/distilbert_metadata.json").get("artifacts", {}).items():
            check(f"models/{ds}/distilbert_metadata.json", f"models/{ds}/distilbert/{path}", expected)
    provenance = read_json(evidence / "data/provenance.json")
    for item in provenance["extracted"]:
        check("data/provenance.json:extracted", item["path"], item["sha256"])
    write_csv(BASE / "historical_integrity_checks.csv", checks)
    return checks


def audit_datasets(evidence, pool):
    summaries, counts, issues, rows_by_ds = [], [], [], {}
    raw_checks = []
    for ds in DATASETS:
        rows = read_json(evidence / f"data/processed/{ds}.json")
        splits = read_json(evidence / f"data/processed/{ds}_splits.json")
        rows_by_ds[ds] = rows
        ids = [r["qid"] for r in rows]
        idmap = {r["qid"]: r for r in rows}
        groups, normalized, lower = defaultdict(set), defaultdict(set), defaultdict(set)
        mismatch_ids, split_mismatches, bad_labels = [], [], []
        for r in rows:
            groups[r["group"]].add(r["partition"])
            normalized[norm(r["text"])].add(r["partition"])
            lower[norm(r["text"]).casefold()].add(r["partition"])
            if qid(r["text"]) != r["qid"]:
                mismatch_ids.append(r["qid"])
            if splits.get(r["qid"]) != {"partition": r["partition"], "group": r["group"]}:
                split_mismatches.append(r["qid"])
            expected = None if any(s is None for s in r["scores"]) else next((i for i, s in enumerate(r["scores"]) if s == 1), -1)
            if expected != r["label"]:
                bad_labels.append(r["qid"])
        saved_pairs = read_json(evidence / f"results/{ds}_near_duplicates.json")
        crossing_saved = [pair for pair in saved_pairs if splits[pair[0]]["partition"] != splits[pair[1]]["partition"]]
        # Read-only independent repeat of the ORIGINAL similarity definition;
        # HashingVectorizer.transform fits no features, labels or classifiers.
        from sklearn.feature_extraction.text import HashingVectorizer
        vectors = HashingVectorizer(analyzer="char", ngram_range=(5, 5), n_features=2**20,
                                    alternate_sign=False, norm="l2").transform([norm(r["text"]).lower() for r in rows])
        near_count, near_crossings, recomputed_pairs = 0, [], set()
        for start in range(0, len(rows), 128):
            similarity = (vectors[start:start+128] @ vectors.T).tocoo()
            for a, b, value in zip(similarity.row, similarity.col, similarity.data):
                i, j = start+int(a), int(b)
                if i < j and value >= .95:
                    near_count += 1
                    recomputed_pairs.add(tuple(sorted((ids[i], ids[j]))))
                    if rows[i]["partition"] != rows[j]["partition"]:
                        near_crossings.append({"qid_a": ids[i], "qid_b": ids[j], "similarity": float(value)})
        raw_maps, union = [], set()
        for model in pool:
            paths = sorted((evidence / f"data/raw/{ds}/test/{model}").glob("*.json"))
            available = [(p, read_json(p)) for p in paths]
            available = [(p, obj) for p, obj in available if not obj.get("demo", False)]
            path, obj = max(available, key=lambda pair: pair[0].name)
            mapped = {}
            for record in obj["records"]:
                key = qid(original_request(record, ds))
                mapped[key] = record
                union.add(key)
            raw_maps.append(mapped)
            raw_checks.append({"dataset": ds, "model": model, "source": path.relative_to(evidence).as_posix(),
                               "raw_records": len(obj["records"]), "unique_requests": len(mapped),
                               "missing_score": sum(r.get("score") is None for r in obj["records"]),
                               "invalid_nonbinary_score": sum(r.get("score") not in (0, 1, None) for r in obj["records"]),
                               "missing_or_invalid_cost": sum(numeric(r.get("cost")) is None or numeric(r.get("cost")) < 0 for r in obj["records"]),
                               "duplicate_requests": len(obj["records"])-len(mapped)})
        raw_mismatches = []
        tier_bill_disagreements = Counter()
        for r in rows:
            for i, mapped in enumerate(raw_maps):
                source = mapped.get(r["qid"])
                if source is None or source["score"] != r["scores"][i] or not same(source["cost"], r["costs"][i]) or source["index"] != r["original_indices"][i]:
                    raw_mismatches.append({"qid": r["qid"], "tier": i})
            if r["label"] >= 0:
                successful = [i for i, score in enumerate(r["scores"]) if score == 1]
                cheapest = min(successful, key=lambda i: (r["costs"][i], i))
                if r["costs"][r["label"]] > r["costs"][cheapest] + 1e-15:
                    tier_bill_disagreements[r["partition"]] += 1
        for part in ("all", "train", "validation", "test"):
            selected = rows if part == "all" else [r for r in rows if r["partition"] == part]
            counter = Counter(r["label"] for r in selected)
            counts.append({"dataset": ds, "partition": part, "total": len(selected),
                           "Easy": counter[0], "Medium": counter[1], "Hard": counter[2], "Unresolved": counter[-1],
                           "resolved_usable_for_classification": sum(counter[y] for y in (0, 1, 2)),
                           "unresolved_excluded_from_classification": counter[-1]})
        summary = {"dataset": ds, "questions_selected_pool_union": len(union), "aligned_usable_for_routing": len(rows),
                   "resolved_usable_for_classification": sum(r["label"] >= 0 for r in rows),
                   "excluded_missing_or_unaligned": len(union-set(ids)),
                   "unresolved_excluded_from_classification": sum(r["label"] == -1 for r in rows),
                   "duplicate_qids": len(ids)-len(set(ids)), "duplicate_normalized_texts": len(rows)-len(normalized),
                   "casefold_duplicate_excess": len(rows)-len(lower),
                   "qid_text_mismatches": len(mismatch_ids), "split_identifier_mismatches": len(split_mismatches),
                   "label_logic_mismatches": len(bad_labels), "raw_score_cost_index_mismatches": len(raw_mismatches),
                   "cross_partition_groups": sum(len(v) > 1 for v in groups.values()),
                   "cross_partition_exact_texts": sum(len(v) > 1 for v in normalized.values()),
                   "cross_partition_casefold_texts": sum(len(v) > 1 for v in lower.values()),
                   "saved_near_duplicate_pairs": len(saved_pairs), "saved_near_duplicate_crossings": len(crossing_saved),
                   "independently_recomputed_near_pairs": near_count, "independently_recomputed_near_crossings": len(near_crossings),
                   "near_pair_set_matches_saved": recomputed_pairs == {tuple(sorted(p[:2])) for p in saved_pairs},
                   "nonmonotonic_success_questions": sum(any(r["scores"][i] > r["scores"][i+1] for i in (0, 1)) for r in rows),
                   "actual_cost_order_reversals": sum(not (r["costs"][0] <= r["costs"][1] <= r["costs"][2]) for r in rows),
                   "tier_label_not_cheapest_actual_success": sum(tier_bill_disagreements.values()),
                   "tier_label_not_cheapest_actual_success_by_partition": dict(tier_bill_disagreements)}
        summaries.append(summary)
        issues.append({"dataset": ds, "qid_mismatches": mismatch_ids, "split_mismatches": split_mismatches,
                       "label_mismatches": bad_labels, "raw_mismatches": raw_mismatches, "near_crossings": near_crossings})
        print(f"Audited {ds}: {len(rows)} frozen questions; label/split checks complete", flush=True)
    write_csv(BASE / "dataset_counts.csv", counts)
    write_csv(BASE / "selected_model_coverage.csv", raw_checks)
    write_json(BASE / "dataset_checks.json", {"summary": summaries, "details": issues})
    return rows_by_ds, summaries, counts, raw_checks


def effective_configuration(evidence, ds, method, metadata):
    global_config = read_json(evidence / "configs/experiment.json")
    base = {"seed": global_config["seed"], "dataset": ds, "method": method,
            "source": "preserved source code + saved per-method metadata; no configuration changed",
            "split_identifiers": f"evidence/data/processed/{ds}_splits.json",
            "metadata": f"evidence/models/{ds}/{method}_metadata.json", "selection_metric": "validation macro F1",
            "test_partition_used_for_selection": False}
    if method == "distilbert":
        base.update({"global_neural_configuration": global_config["distilbert"], "executed_configuration": metadata,
                     "optimizer_details_from_source": {"optimizer": "AdamW", "weight_decay": .01,
                        "scheduler": "linear learning-rate decay, no warmup", "gradient_clip_norm": 1.,
                        "deterministic_algorithms": "warn_only=True", "dynamic_padding": True,
                        "training_examples": "resolved training only", "checkpoint_selection": "strictly greater validation macro F1; earliest epoch wins ties"}})
    elif method in ("logistic", "svm"):
        base.update({"tfidf": {"ngram_range": [1, 2], "max_features": global_config["tfidf_max_features"], "sublinear_tf": True,
                                "fitted_on": "training requests only", "remaining_defaults": "scikit-learn version pinned in requirements.txt"},
                     "classifier": {"type": "LogisticRegression" if method == "logistic" else "LinearSVC",
                                    "C": metadata.get("selected_C"), "random_state": 42,
                                    "max_iter": 2000 if method == "logistic" else 5000, "class_weight": None},
                     "C_candidates": global_config["C_values"], "trials": metadata.get("trials"),
                     "refit": metadata.get("refit_policy")})
    elif method == "length":
        base.update({"features": "log1p(character count, whitespace word count, newline count, nonalphanumeric nonwhitespace count)",
                     "scaler": "StandardScaler fitted on training", "classifier": "LogisticRegression, max_iter=2000, random_state=42",
                     "selected_C": metadata.get("selected_C"), "C_candidates": global_config["C_values"], "trials": metadata.get("trials")})
    else:
        base.update({"classifier": "DummyClassifier(strategy=most_frequent)", "training_labels": "resolved training rows",
                     "feature_transform": "length features (ignored by most-frequent prediction)"})
    return base


def audit_classification(evidence, rows_by_ds):
    stored = {(r["dataset"], r["method"]): r for r in read_csv(evidence / "results/classification_results.csv")}
    stored_pc = {(r["dataset"], r["method"], r["class"]): r for r in read_csv(evidence / "results/per_class_results.csv")}
    checked, perclass_rows, comparisons, configurations, predictions_by_key = [], [], [], [], {}
    metadata_by_key = {}
    (BASE / "configurations").mkdir()
    (BASE / "confusion_matrices").mkdir()
    for ds in DATASETS:
        test = [r for r in rows_by_ds[ds] if r["partition"] == "test"]
        resolved = [r for r in test if r["label"] >= 0]
        for method in METHODS:
            saved = stored.get((ds, method), {})
            path = evidence / f"results/predictions_{ds}_{method}.json"
            if not path.exists():
                comparisons.append({"dataset": ds, "method": method, "field": "predictions", "status": "missing", "saved": None, "recomputed": None})
                continue
            records = read_json(path)
            ids = [r["qid"] for r in records]
            if len(ids) != len(set(ids)) or ids != [r["qid"] for r in test]:
                raise ValueError(f"Prediction identity/order mismatch: {ds}/{method}")
            pmap = {r["qid"]: r["prediction"] for r in records}
            predictions_by_key[ds, method] = [pmap[r["qid"]] for r in test]
            result, pcs, cm = metrics([r["label"] for r in resolved], [pmap[r["qid"]] for r in resolved])
            meta_path = evidence / f"models/{ds}/{method}_metadata.json"
            meta = read_json(meta_path) if meta_path.exists() else {}
            metadata_by_key[ds, method] = meta
            configuration = effective_configuration(evidence, ds, method, meta)
            config_rel = f"configurations/{ds}_{method}.json"
            write_json(BASE / config_rel, configuration)
            configurations.append({"dataset": ds, "method": method, "selected_C": meta.get("selected_C"),
                                   "best_epoch": meta.get("best_epoch"), "max_length": meta.get("max_length"),
                                   "validation_macro_f1": meta.get("validation_macro_f1"),
                                   "training_seconds": meta.get("training_seconds"), "configuration": config_rel})
            for field, calculated in result.items():
                value = saved.get(field)
                comparisons.append({"dataset": ds, "method": method, "field": field, "saved": value, "recomputed": calculated,
                                    "status": "verified" if same(value, calculated) else "recomputed_missing" if numeric(value) is None else "MISMATCH"})
            reference = REFERENCE_F1.get(ds, {}).get(method)
            if reference is not None:
                comparisons.append({"dataset": ds, "method": method, "field": "user_reference_macro_f1_4dp",
                                    "saved": reference, "recomputed": round(result["macro_f1"], 4),
                                    "status": "verified" if round(result["macro_f1"], 4) == reference else "MISMATCH"})
            for pc in pcs:
                old = stored_pc.get((ds, method, pc["class_name"]), {})
                for key, old_key in (("precision", "precision"), ("recall", "recall"), ("f1", "f1-score"), ("support", "support")):
                    comparisons.append({"dataset": ds, "method": method, "field": f"{pc['class_name']}_{key}",
                                        "saved": old.get(old_key), "recomputed": pc[key],
                                        "status": "verified" if same(old.get(old_key), pc[key]) else "recomputed_missing" if numeric(old.get(old_key)) is None else "MISMATCH"})
                perclass_rows.append({"dataset": ds, "method": method, **pc, "provenance": "recomputed verification from preserved test predictions and labels"})
            old_cm = read_csv(evidence / f"results/confusion_{ds}_{method}.csv")
            old_values = [[int(r[NAMES[i]]) for i in range(3)] for r in old_cm] if old_cm else None
            comparisons.append({"dataset": ds, "method": method, "field": "confusion_matrix", "saved": str(old_values), "recomputed": str(cm),
                                "status": "verified" if old_values == cm else "recomputed_missing" if old_values is None else "MISMATCH"})
            write_csv(BASE / f"confusion_matrices/{ds}_{method}.csv", [{"true_class": NAMES[i], **{NAMES[j]: cm[i][j] for j in range(3)}} for i in range(3)])
            checked.append({"dataset": ds, "method": method, "test_resolved_n": len(resolved), "test_unresolved_n": len(test)-len(resolved),
                            **result, "validation_macro_f1": meta.get("validation_macro_f1"), "training_seconds": meta.get("training_seconds"),
                            "selected_fit_seconds": meta.get("selected_fit_seconds"),
                            "single_request_median_ms": numeric(saved.get("single_request_median_ms")),
                            "single_request_p95_ms": numeric(saved.get("single_request_p95_ms")),
                            "batch_amortized_ms": numeric(saved.get("batch_amortized_ms")),
                            "hard_to_easy": cm[2][0], "hard_to_medium": cm[2][1], "medium_to_easy": cm[1][0], "easy_to_hard": cm[0][2],
                            "configuration": config_rel,
                            "metric_provenance": "recomputed verification; original measurements preserved under evidence/results",
                            "timing_provenance": "existing measurement; not remeasured"})
    write_csv(BASE / "classification_audit.csv", checked)
    write_csv(BASE / "per_class_audit.csv", perclass_rows)
    write_csv(BASE / "metric_verification.csv", comparisons)
    write_csv(BASE / "configuration_index.csv", configurations)
    return checked, perclass_rows, comparisons, predictions_by_key, metadata_by_key


def audit_routing(evidence, rows_by_ds, predictions):
    originals = read_csv(evidence / "results/routing_results.csv")
    output, checks = [], []
    overhead = {(r["dataset"], r["method"]): r for r in read_csv(evidence / "results/predictor_overhead.csv")}
    for saved in originals:
        ds, strategy = saved["dataset"], saved["strategy"]
        rows = rows_by_ds[ds]
        test = [r for r in rows if r["partition"] == "test"]
        choices = predictions.get((ds, strategy))
        choice_source = "preserved predictions"
        if strategy.startswith("always_"):
            tier = {"always_small": 0, "always_medium": 1, "always_strong": 2}[strategy]
            choices = [tier]*len(test)
            choice_source = "deterministic fixed tier; audit reconstruction"
        elif strategy == "oracle":
            choices = [min([i for i, s in enumerate(r["scores"]) if s == 1] or list(range(3)), key=lambda i: (r["costs"][i], i)) for r in test]
            choice_source = "privileged original oracle rule; audit reconstruction"
        elif strategy == "random":
            # No saved random choices existed. Recover only the documented
            # original seeded sequence, not a new routing experiment.
            import numpy as np
            choices = np.random.default_rng(42).integers(0, 3, len(test)).tolist()
            choice_source = "reconstructed original numpy default_rng(42) sequence; choices not saved independently"
        if choices is None:
            raise ValueError(f"No existing route evidence for {ds}/{strategy}")
        bills = [r["costs"][p] for r, p in zip(test, choices)]
        correct = [r["scores"][p] for r, p in zip(test, choices)]
        total, quality = sum(bills), sum(correct)/len(test)
        strong_total = sum(r["costs"][2] for r in test)
        strong_quality = sum(r["scores"][2] for r in test)/len(test)
        derived = {"total_cost_usd": total, "correct_answer_rate": quality, "average_cost_usd": total/len(test),
                   "savings_vs_strong": 1-total/strong_total, "quality_delta_vs_strong": quality-strong_quality}
        for key, value in derived.items():
            checks.append({"dataset": ds, "strategy": strategy, "field": key, "saved": saved.get(key), "recomputed": value,
                           "status": "verified" if same(saved.get(key), value) else "recomputed_missing" if numeric(saved.get(key)) is None else "MISMATCH"})
        hard_to_easy = sum(r["label"] == 2 and p == 0 for r, p in zip(test, choices))
        unresolved_success = sum(s for r, s in zip(test, correct) if r["label"] == -1)
        output.append({"dataset": ds, "strategy": strategy, "test_n": len(test), **derived,
                       "correctness_loss_vs_strong_pp": 100*(strong_quality-quality), "hard_to_easy": hard_to_easy,
                       "unresolved_n": sum(r["label"] == -1 for r in test), "unresolved_success": unresolved_success,
                       "single_request_median_ms": numeric(overhead.get((ds, strategy), {}).get("single_request_median_ms")),
                       "batch_amortized_ms": numeric(overhead.get((ds, strategy), {}).get("batch_amortized_ms")),
                       "inference_peak_rss_mib": numeric(overhead.get((ds, strategy), {}).get("inference_peak_rss_mib")),
                       "route_provenance": choice_source, "timing_provenance": "existing measurement only; no new inference"})
    write_csv(BASE / "routing_audit.csv", output)
    write_csv(BASE / "routing_verification.csv", checks)
    return output, checks


def reports(evidence, dataset_summaries, counts, coverage, classification, perclass, comparisons, routing, route_checks, integrity, metadata):
    config = read_json(evidence / "configs/experiment.json")
    pool = read_json(evidence / "data/processed/selected_pool.json")
    manifest = read_json(BASE / "manifest.json")
    failed_integrity = [r for r in integrity if not r["matches"]]
    mismatches = [r for r in comparisons + route_checks if r["status"] == "MISMATCH"]
    issues = [
        "The classification target is first successful fixed tier, not necessarily the cheapest realized successful bill. Quantified disagreements are reported in dataset_checks.json. Do not silently redefine this target in later comparisons.",
        "Unresolved examples are excluded from supervised classification but occur at deployment; three-class accuracy conditions on answerability, whereas routing evaluates all complete test requests.",
        "Coding DistilBERT predicts only Easy on saved test requests; all three primary classifiers have zero Hard coding recall. The 11 Hard coding test examples make minority-class conclusions imprecise.",
        "SimpleQA DistilBERT has zero Medium recall; TF-IDF Medium recall is low. High overall accuracy does not establish useful tier discrimination.",
        "At length 512, 31.3744% of all coding requests (33.75% of the test subset) exceed the limit. The length policy used training lengths only, but classical models retain the full request.",
        "The public price snapshot dates to 2026-11-23, while benchmark collection filenames date to 2025. Published prices support tier selection, not reconstruction of historical bills; recorded costs drive routing.",
        "Pool selection uses training outcomes in source code and four alternatives are saved. This remains exploratory pool selection; no preregistered selection log or independent external confirmation exists.",
        "The test set has already been inspected. Future tuning must use validation only; repeatedly using this test set for design decisions creates adaptive test-set bias. An independently frozen confirmatory evaluation will eventually be needed.",
        "SimpleQA uses an LLM judge; coding uses all-tests correctness. Stored outcomes have not been rejudged or re-executed. The coding evaluator contains an empty-test/decode-fallback edge case, so scores are not assumed infallible.",
        "Only one training seed is recorded. Existing bootstrap intervals condition on saved predictions and do not measure training-seed variation or label noise. warn_only deterministic settings permit some GPU nondeterminism.",
        "Latency observations are machine-specific, measured on up to the first 100 test requests for single-request statistics. Batch latency is the median of five full-test passes; total process RSS is not isolated model memory. In the original evaluation process, later classical measurements retain imported neural libraries, complicating RSS comparisons.",
        "Training durations include different work: classical values cover small-grid fit/validation; neural values include epochs, validation and checkpoint writes. They exclude downloads/imports. Absolute training start/stop timestamps and classical validation predictions are not saved.",
        "No model inference was performed during this audit. Checkpoint/prediction association is supported by saved metadata, hashes and source, not newly reproduced model outputs. The original pinned source-dataset revision for LiveCodeBench is not independently encoded; benchmark archive revision is the reproducible reference.",
        "The historical runner writes results/ and models/ in place. Do not use it for future experiments until a separately authorized change isolates each experiment's output. STEP 1 adds tracking rules but does not modify the original training/evaluation pipeline.",
    ]
    dataset_sections = ["# EXP-000: dataset and label audit", f"Audit date: {AUDIT_DATE}. Existing evidence only; no labels or partitions modified.",
        "## Selected LLMs and selection rationale", table([{"tier": name, "model_id": model} for name, model in zip(("Small", "Medium", "Strong"), pool["pool"])]),
        config["selection"], "The recorded primary pool maximizes mean training Small-to-Strong correctness gain among four eligible pools (22.265943 percentage points). Nondecreasing correctness is an average training constraint; per-question success need not be monotonic. Existing candidates and selection metadata are preserved, not reselected. Price-snapshot availability excludes some exact catalog IDs, further limiting the search space.",
        "## Counts and exclusions", table(counts),
        "Usable for classification means resolved questions; usable for routing includes unresolved questions. No questions are missing evaluations in the selected full-test pool. Original SimpleQA subset_500 runs are audited separately in the existing file summary; they were not used as an independent train set. Do not add subset counts to full-test questions.",
        table(coverage, ["dataset", "model", "raw_records", "unique_requests", "missing_score", "missing_or_invalid_cost", "duplicate_requests"]),
        "The full preserved release contains a separate SimpleQA intern-s1-new file with 4,326 null scores and zero costs. It is outside the selected pool and is not counted as 4,326 failed selected-model evaluations.",
        "## Exact label logic", "```text\nIf any selected-model score is missing: exclude separately (missing, not incorrect).\nOtherwise scan [Small, Medium, Strong] in this fixed order:\n  first score==1 determines Easy=0, Medium=1, Hard=2.\nIf all scores==0: Unresolved=-1.\nScores must be binary 0/1; no generic threshold at 0.5 is used.\n```",
        "Requests prefer origin_query; relevant coding starter code is recovered from the formatted prompt. Ground truth, generated answers, evaluation scores, costs and model IDs are used only for labels/evaluation, not classifier features. Alignment uses SHA256 of whitespace-normalized complete request text; local numeric indices are cross-checked, not used alone to join questions.",
        "## Are the labels truly cheapest-successful labels?", "They are lowest successful fixed-tier labels. Model unit prices and mean training costs rise across tiers. Realized per-request costs vary with generated token counts, so this is not an exact per-request minimum-dollar target. The routing oracle instead minimizes actual recorded cost among successful selected models. Cost-order reversals and the narrower count of resolved questions whose assigned tier is actually more expensive than another successful choice are both shown below.",
        table(dataset_summaries, ["dataset", "nonmonotonic_success_questions", "actual_cost_order_reversals", "tier_label_not_cheapest_actual_success"]),
        "## Duplicates, splits and leakage", table(dataset_summaries, ["dataset", "duplicate_qids", "duplicate_normalized_texts", "casefold_duplicate_excess", "qid_text_mismatches", "split_identifier_mismatches", "label_logic_mismatches", "raw_score_cost_index_mismatches", "cross_partition_groups", "cross_partition_exact_texts", "cross_partition_casefold_texts", "saved_near_duplicate_pairs", "independently_recomputed_near_crossings"]),
        "The audit independently repeats only the original fixed request-similarity calculation: lowercased normalized character 5-grams, HashingVectorizer with 2^20 unsigned features, cosine >=.95. It does not refit a classifier or create new partitions. All detected pairs and saved pairs are checked against existing partition IDs. This tests the implemented heuristic, not semantic equivalence or all possible paraphrases. Absence of detected crossings does not prove absence of every form of leakage.",
        "Splits use request groups with seed 42, approximately 70/15/15, before selecting the pool. They are not label-stratified because labels depend on later training-only pool selection. Source review supports training-only TF-IDF and validation-only tuning/checkpoint selection; historical execution order cannot be proved from final files alone.",
        "Detailed counts, pair-set comparison, strict hashes, raw alignment checks and partition-specific tier/bill disagreements: dataset_checks.json and selected_model_coverage.csv.",
        "## Dataset provenance and uncertainty", "Preserved data/provenance.json identifies archive/repository revisions and file digests. All 68 extracted source files are copied into evidence/data/raw. The large original compressed archive is hash-referenced at its original local path rather than duplicated. Source-version limitations and scoring semantics are retained in evidence/results/dataset_inspection.md."]
    write_md(BASE / "dataset_label_audit.md", dataset_sections)
    class_sections = ["# EXP-000: baseline classification audit", f"Audit date: {AUDIT_DATE}. No training or inference performed.",
        "## Provenance", "Original CSVs, confusion matrices, predictions, checkpoints and metadata remain byte-preserved under evidence/. Accuracy, macro metrics, per-class metrics and matrices were independently recomputed from saved test predictions and frozen reference labels for verification only. These recalculations are labeled as such in classification_audit.csv, per_class_audit.csv and metric_verification.csv. Existing timing and memory measurements were retrieved, not remeasured. Missing values remain blank, never estimated from the user-supplied F1 table.",
        f"Classification comparisons: {len(comparisons)} checks; {sum(r['status'] == 'MISMATCH' for r in comparisons)} mismatches; {sum(r['status'] == 'recomputed_missing' for r in comparisons)} missing-field recomputations.",
        "## Results against reference baselines", table(classification, ["dataset", "method", "test_resolved_n", "accuracy", "macro_f1", "weighted_f1", "validation_macro_f1", "training_seconds", "single_request_median_ms", "single_request_p95_ms", "batch_amortized_ms"]),
        "Majority and prompt-length models are existing reference baselines, not newly trained models. The six user-provided reference F1 values are checked to four decimal places; full-precision records and recomputation remain authoritative. Confidence intervals from the original classification_results.csv are preserved; no new significance claim is made."]
    for ds in DATASETS:
        majority = next(r for r in classification if r["dataset"] == ds and r["method"] == "majority")
        class_sections += [f"## {ds}: comparison with majority", table([
            {"method": r["method"], "macro_f1": r["macro_f1"], "difference_from_majority": r["macro_f1"]-majority["macro_f1"],
             "accuracy": r["accuracy"], "difference_in_accuracy": r["accuracy"]-majority["accuracy"]}
            for r in classification if r["dataset"] == ds]),
            "### Per-class precision, recall and F1", table([r for r in perclass if r["dataset"] == ds], ["method", "class_name", "precision", "recall", "f1", "support"])]
        for method in METHODS:
            class_sections += [f"### {ds}/{method}: confusion matrix", "Rows = true class; columns = predicted class; unresolved requests excluded.",
                               table(read_csv(BASE / f"confusion_matrices/{ds}_{method}.csv"))]
    class_sections += ["## Training and validation configurations", table(read_csv(BASE / "configuration_index.csv")),
        "Each configurations/{dataset}_{method}.json reconstructs the effective configuration from saved metadata and preserved source without changing it. Original metadata, small-grid trials, neural logs, tokenizer, weights, model config, environment and dependency lock are retained. TF-IDF uses word unigrams/bigrams, max 40,000 features, sublinear TF; C candidates .1/1/10 are selected on validation macro F1. DistilBERT uses 3 epochs, 2e-5 learning rate, physical batch 4 and accumulation 4, FP16, lengths 128 (SimpleQA) and 512 (coding), validation-based best checkpoint. No test examples are intentionally used for fitting in the preserved source.",
        "Classical training duration includes all candidate fits/validation, while selected_fit_seconds records the selected candidate fit. Neural duration includes all epochs/validation/checkpoint writes. Historical timing-method caveats are preserved in evidence/results/poc_report.md; the audit does not create replacement timing data.",
        "## Error observations", table(classification, ["dataset", "method", "hard_to_easy", "hard_to_medium", "medium_to_easy", "easy_to_hard"]),
        "All primary coding classifiers miss the Hard class in the saved resolved test predictions. Coding DistilBERT matches the majority baseline. SimpleQA DistilBERT has zero Medium recall. These are minority-class failure patterns, not evidence that high resolved accuracy establishes a useful three-tier predictor. Reproducible request examples remain in evidence/results/misclassified_requests.json."]
    write_md(BASE / "classification_evaluation_report.md", class_sections)
    write_md(BASE / "routing_evaluation_report.md", ["# EXP-000: baseline routing audit", f"Audit date: {AUDIT_DATE}. Existing recorded model outcomes and bills only; no inference or new routing experiment.",
        "## Definitions", "All complete test requests are included: 655 SimpleQA and 160 coding requests, including 289 and 21 unresolved requests respectively. Correct-answer rate is recorded success divided by all requests. Savings = 1 - router total cost / Always Strong total cost. Correctness loss in percentage points = 100 × (Always Strong correctness - router correctness); negative values indicate an improvement. Hard-to-Easy counts refer only to resolved Hard labels; fixed/random/oracle rows show the analogous tier choice, not a learned classification error.",
        table(routing, ["dataset", "strategy", "test_n", "total_cost_usd", "correct_answer_rate", "savings_vs_strong", "correctness_loss_vs_strong_pp", "hard_to_easy", "single_request_median_ms"]),
        "## Verification and provenance", f"{len(route_checks)} routing metric checks; {sum(r['status'] == 'MISMATCH' for r in route_checks)} mismatches. routing_verification.csv compares saved numbers against independent sums of existing per-question outcomes/costs. No prediction time was remeasured.",
        "Classifier routes are taken from saved test predictions. Constant routes and the existing actual-cost oracle are independently reconstructed only for verification. The random routing choice vector was not saved, so its original documented default_rng(42) sequence is reconstructed; this is weaker provenance than an independently saved vector. No seed is tuned or changed.",
        "The oracle uses evaluation outcomes unavailable at deployment and is theoretical. It chooses the cheapest actual successful bill; if every model fails, it pays the cheapest recorded bill and receives zero success. All unresolved success totals remain zero. Fixed-tier labels differ from the actual-cost oracle on some requests.",
        "## Predictor overhead", table(routing, ["dataset", "strategy", "single_request_median_ms", "batch_amortized_ms", "inference_peak_rss_mib"]),
        "Only existing classifier overhead measurements are available. Missing overhead for fixed policies/oracle/random is not assumed to be measured zero. CPU RSS includes libraries and prior process state, not just the model. Neural VRAM measurements and all original overhead CSVs are preserved. There is no justified measured dollar predictor charge; existing overhead_sensitivity.csv provides hypothetical per-request charges, not actual GPU/electricity prices.",
        "## Interpretation", "Every learned router reduces recorded LLM cost and also has lower observed correctness than Always Strong on both datasets. This baseline does not establish quality-preserving cost savings. The original confidence intervals, nondominance flags and plots remain preserved in evidence/results/. Those intervals are conditional on the saved pool, one set of model outputs and one training seed."])
    summary = {"experiment_id": EXPERIMENT, "audit_date": AUDIT_DATE, "step": 1,
               "preserved_files": len(manifest["files"]), "preserved_bytes": sum(r["bytes"] for r in manifest["files"]),
               "missing_expected_artifacts": manifest["missing_expected_artifacts"],
               "reference_f1_verified": all(r["status"] == "verified" for r in comparisons if r["field"] == "user_reference_macro_f1_4dp"),
               "classification_and_routing_mismatches": mismatches,
               "historical_integrity_mismatches": failed_integrity, "dataset_checks": dataset_summaries,
               "restrictions": "No training, tuning, inference, downloads, replacement data, label changes, split changes or existing configuration edits.",
               "stop": "STEP 1 complete. Next experiment requires explicit user authorization."}
    write_json(BASE / "audit_summary.json", summary)
    write_md(BASE / "README.md", ["# EXP-000_baseline: preserved original experiment", f"Preservation and audit date: {AUDIT_DATE}. Original experiment date reported in existing narrative: 2026-11-23; exact per-fit wall-clock timestamps unavailable.",
        "This directory separates byte-identical copied evidence in evidence/ from new, clearly labeled audit derivations at the directory root. manifest.json records each source path, absolute path, size, source mtime and SHA256. Copy digests were checked against source before and after copying. No missing measurements were invented.",
        f"Copied {len(manifest['files'])} files ({sum(i['bytes'] for i in manifest['files']):,} bytes). Full trained artifacts and all 68 extracted raw files are included. The original compressed archive is hash-referenced at its original local path to avoid duplication. The virtual environment and pretrained HF cache are not duplicated; requirements, original environment, fine-tuned tokenizers/weights and pinned initial revision are preserved.",
        "Read dataset_label_audit.md, classification_evaluation_report.md and routing_evaluation_report.md. Machine-readable verification tables and full effective configuration records accompany them. Original result files remain in evidence/results/; existing top-level results and model directories have not been overwritten.",
        "## Integrity findings", f"Historical checksum comparisons: {len(integrity)}; mismatches: {len(failed_integrity)}. A historical mismatch is reported rather than repaired. See historical_integrity_checks.csv and audit_summary.json. Line-ending differences or post-run documentation edits can change source hashes without changing saved predictions; the mismatch alone does not establish the cause.",
        "## Read-only verification", "```powershell\n.\\.venv\\Scripts\\python.exe scripts/audit_baseline.py --verify-only\n```", "Add `--check-sources` only while the original live artifacts are expected to remain unchanged. After future authorized experiments overwrite live locations, the snapshot itself should still verify without that flag. A default repeat invocation verifies the existing snapshot and never refreshes it. To correct an audit mistake, append a separately named dated addendum; do not edit preserved evidence.",
        "The audit uses only saved labels/predictions/outcomes. No model is loaded or executed. New audit calculations are verification, not new experimental performance measurements. Do not run the legacy training pipeline for future work until experiment-specific output isolation has been separately authorized.",
        "STEP 1 stops here. No optimization or subsequent experiment is authorized by this snapshot."])
    create_tracking(classification, routing, metadata, issues, dataset_summaries)


def create_tracking(classification, routing, metadata, issues, dataset_summaries):
    experiments = BASE.parent
    registry = experiments / "experiment_registry.csv"
    tracking_rows = []
    for row in classification:
        ds, method = row["dataset"], row["method"]
        route = next((r for r in routing if r["dataset"] == ds and r["strategy"] == method), {})
        artifact = f"evidence/models/{ds}/distilbert" if method == "distilbert" else f"evidence/models/{ds}/{method}.joblib"
        tracking_rows.append({"experiment_id": "EXP-000", "date": "2026-11-23", "dataset": ds, "model": method,
                              "configuration": f"EXP-000_baseline/{row['configuration']}", "change_from_baseline": "none; original preserved baseline",
                              "random_seed": 42, "validation_macro_f1": row["validation_macro_f1"], "test_macro_f1": row["macro_f1"],
                              "routing_cost": route.get("total_cost_usd"), "routing_correctness": route.get("correct_answer_rate"),
                              "training_time": row["training_seconds"], "model_artifact_path": f"EXP-000_baseline/{artifact}",
                              "result_artifact_path": "EXP-000_baseline/evidence/results/classification_results.csv",
                              "notes": "Original date from existing narrative, not per-fit timestamps; preserved/audited 2026-12-07. Classification on resolved test only; routing includes unresolved. Costs USD; time seconds. No retraining."})
    if registry.exists():
        raise FileExistsError("Registry already exists; refusing to replace it")
    write_csv(registry, tracking_rows)
    write_md(experiments / "README.md", ["# Controlled experimental methodology", f"Initialized {AUDIT_DATE}. STEP 1 preserves and audits EXP-000; it authorizes no subsequent experiment.",
        "## Registry semantics", "experiment_registry.csv is one row per (experiment_id, dataset, model), not one row per whole run. Multiple rows under one experiment ID are intentional. The compound key must be unique. Paths are relative to this directory. Routing cost is total recorded USD on the complete test partition, correctness is a fraction in [0,1], and training time is seconds. Empty fields mean unavailable, not zero. EXP-000 date is the historical narrative date; preservation date and date uncertainty are recorded in notes and manifest.",
        "## Future experiment rules", "1. Obtain explicit authorization for the next step. Allocate the next unused ID, EXP-001, EXP-002, etc.; never reuse an ID for a changed configuration, rerun seed or alternative pool. Multi-dataset/multi-method comparisons may share one ID if all rows belong to one declared experimental plan.",
        "2. Before running, save an immutable per-experiment configuration describing the hypothesis, single intended change, baseline parent, code commit/worktree state, dependencies, seed, data/model hashes, split IDs, validation selection rule, and output directories. Store everything under results/experiments/EXP-NNN_<name>/, with separately identified model artifacts. Never overwrite EXP-000 or another completed experiment.",
        "3. Keep labels, selected LLMs and existing split IDs fixed for direct classifier comparisons. Any change to them must be a separately authorized experiment with a new dataset/label version and an explicit comparability limitation. Never rebalance a test set. Report unresolved and missing evaluations separately.",
        "4. Tune using training/validation only. Treat the inspected baseline test set as an existing held-out evaluation, not a tuning objective. Plan an independent confirmatory evaluation if iterative decisions become informed by its results. No claim of preregistration should be made retroactively.",
        "5. Save trained weights/tokenizers, complete effective settings, training/validation logs, selected checkpoint, test predictions with question IDs, true labels, per-class metrics/matrices, confidence intervals, per-question routing choices/costs/success and measured overhead. Record failures, OOM retries and unavailable artifacts honestly.",
        "6. Append registry rows after the outputs are finalized. Verify the compound key and the unique experiment folder. State both validation and test macro F1, cost/quality trade-offs and uncertainty. Alternative seeds or methods must not silently replace less favorable runs. A checkpoint selected on validation belongs to the same run; a new training attempt/configuration requires its own identified run.",
        "7. Hash finalized artifacts in a manifest, verify the baseline snapshot, and append factual findings and limitations to report_notes.md under that experiment ID. Preserve prior observations and identify corrections as dated addenda.",
        "## Current execution boundary", "The legacy runner still writes top-level results/ and models/. It has deliberately not been changed in STEP 1. Do not run it for new work until a later explicitly authorized implementation isolates experiment outputs. This tracking system defines the required scheme; it does not claim the legacy trainer already enforces future output paths.",
        "Read-only baseline verification: `.venv/Scripts/python.exe scripts/audit_baseline.py --verify-only`. No training or prediction is invoked."])
    notes = ROOT / "results/report_notes.md"
    write_md(notes, ["# Notes for the final thesis PoC report", f"STEP 1 baseline preservation and experimental audit, {AUDIT_DATE}. These are factual source notes for a future DOCX document; no DOCX is created in this step.",
        "## Initial research objective", "Investigate whether the minimum selected LLM tier required for a recorded successful response can be predicted from the request alone before inference, comparing TF-IDF logistic regression, TF-IDF LinearSVC and DistilBERT. Assess classification quality, predictor overhead and cost/quality routing behavior. Hybrid LLM and RouteLLM motivate learned routing, but their complete algorithms are not reproduced.",
        "## Evidence and baseline preservation", "EXP-000_baseline stores original results, trained artifacts, raw/processed data, split identifiers, configurations and relevant source as byte-identical evidence, with SHA256 manifest. The audit retrieves existing measurements and independently verifies prediction-based metrics; it does not train or run inference. Source: experiments/EXP-000_baseline/manifest.json and audit_summary.json. Original experiment date is reported as 2026-11-23; exact per-fit absolute timestamps were not saved.",
        "## Dataset and label methodology", "Official archived LLMRouterBench SimpleQA (4,326 questions) and LiveCodeBench (1,055 questions). Selected fixed tiers are deepseek-v3.1-terminus, deepseek-r1-0528 and gpt-5. Pool choice uses training-only average correctness/cost criteria and common coverage. Four eligible pools were recorded; no new pool is selected in STEP 1. Requests align using normalized complete-text hashes, with coding starter code retained. Scores are verified binary correctness: an LLM grader for SimpleQA and all-tests execution for coding. Model responses, answers, scores, bills and model IDs are excluded from predictive features.",
        "Labels identify the first successful tier in Small/Medium/Strong order. All-fail questions are Unresolved; missing evaluations are not failures. This fixed-tier label is not always the actual cheapest per-request successful bill. The actual-cost oracle is a separate theoretical comparison. Original splits remain unchanged, approximately 70/15/15 at near-duplicate group level, seed 42; they were deliberately not label-stratified before pool-derived labels existed.",
        table([{"dataset": r["dataset"], "routing_usable": r["aligned_usable_for_routing"], "classification_usable": r["resolved_usable_for_classification"],
                "unresolved": r["unresolved_excluded_from_classification"], "excluded_missing_or_unaligned": r["excluded_missing_or_unaligned"],
                "tier_vs_actual_cheapest_disagreements": r["tier_label_not_cheapest_actual_success"]} for r in dataset_summaries]),
        "## Baseline configurations", "TF-IDF: word unigrams/bigrams, maximum 40,000 features, sublinear TF. LogisticRegression max_iter=2000; LinearSVC max_iter=5000; C in {.1,1,10}, selected on validation macro F1, no validation refit. Length reference: four log-count features, StandardScaler and logistic regression. Majority reference: most frequent resolved training label. DistilBERT: pinned distilbert-base-uncased, 3 classes, 3 epochs, AdamW 2e-5, weight decay .01, linear decay, gradient clipping 1, batch 4 × accumulation 4, CUDA FP16, training-length-based limits 128/512, checkpoint selected on validation macro F1. Full exact settings and selected C/epochs: experiments/EXP-000_baseline/configurations/ and configuration_index.csv.",
        "## Baseline classification results", table(classification, ["dataset", "method", "accuracy", "macro_f1", "validation_macro_f1", "training_seconds", "single_request_median_ms"]),
        "The six original reference F1 values agree with full-precision saved records after rounding. Per-class results and confusion matrices are in the classification audit. Performance is conditional on resolved examples; routing uses all complete test requests.",
        "## Baseline routing results", table([r for r in routing if r["strategy"] in ("always_small", "always_medium", "always_strong", "majority", "logistic", "svm", "distilbert", "oracle")], ["dataset", "strategy", "total_cost_usd", "correct_answer_rate", "savings_vs_strong", "correctness_loss_vs_strong_pp", "hard_to_easy"]),
        "## Important observations", "No learned router preserves Always Strong correctness in the observed baseline, despite lower LLM costs. Coding DistilBERT collapses to Easy and matches majority prediction. All primary coding classifiers have zero Hard recall. SimpleQA DistilBERT has zero Medium recall. The actual RTX 3050 Laptop 4 GB differed from the originally described RTX 3060; both neural runs completed with no saved OOM retries. These observations should be reported even when unfavorable.",
        "## Problems requiring investigation and limitations"] + [f"{i+1}. {issue}" for i, issue in enumerate(issues)] + [
        "## Next work, subject to explicit authorization", "First resolve the research-target interpretation (fixed tier versus actual per-request cheapest success), class imbalance/minority-class collapse, coding truncation and validation/test discipline. Then design a single controlled experiment and isolate output directories before execution. These are investigation priorities, not implemented changes. No alternative pool, weighting, representation change, extra seed or training run was performed in STEP 1.",
        "## Future DOCX structure", "Research objective; benchmark provenance; selection/label methodology; EXP-000 baseline and audit; later authorized experiments in registry order; comparative classification and routing findings; overhead and uncertainty; limitations; conclusion. Each future numerical claim should cite a finalized experiment artifact and distinguish retrieved measurements, audit recomputations and interpretation.",
        "STEP 1 is complete and work stops pending explicit authorization for the next step."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--check-sources", action="store_true")
    args = parser.parse_args()
    if BASE.exists() or args.verify_only:
        verify_snapshot(args.check_sources)
        return
    for path in (BASE.parent / "experiment_registry.csv", BASE.parent / "README.md", ROOT / "results/report_notes.md"):
        if path.exists():
            raise FileExistsError(f"Refusing to replace existing tracking document: {path}")
    preserve()
    evidence = BASE / "evidence"
    integrity = audit_integrity(evidence)
    pool = read_json(evidence / "data/processed/selected_pool.json")["pool"]
    rows, summaries, counts, coverage = audit_datasets(evidence, pool)
    classification, perclass, comparisons, predictions, metadata = audit_classification(evidence, rows)
    routing, routing_checks = audit_routing(evidence, rows, predictions)
    reports(evidence, summaries, counts, coverage, classification, perclass, comparisons, routing, routing_checks, integrity, metadata)
    # Hash all newly derived audit files and tracking documents separately from
    # the original evidence manifest, without circular self-hashing.
    outputs = {p.relative_to(BASE).as_posix(): digest(p) for p in BASE.rglob("*")
               if p.is_file() and "evidence" not in p.relative_to(BASE).parts}
    write_json(BASE / "audit_checksums.json", outputs)
    verify_snapshot(check_sources=True)
    print("STEP 1 complete. No training, inference, relabeling, split changes or downloads occurred.", flush=True)


if __name__ == "__main__":
    main()
