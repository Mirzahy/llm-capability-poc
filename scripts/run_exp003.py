"""EXP-003: one isolated prefix-only weighted-CE run; validation only, no retries."""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import platform
import random
import subprocess
import time
import traceback
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support, accuracy_score, f1_score

import run_exp001 as common  # pure utilities only; execute()/legacy trainer not called
from weighted_loss import balanced_weights, weighted_criterion

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/experiments/EXP-000_baseline"
EXP001 = ROOT / "results/experiments/EXP-001_svm_balanced"
OUT = ROOT / "results/experiments/EXP-003_distilbert_weighted_loss"
NAMES = ["Easy", "Medium", "Hard"]
DATE = "2026-12-07"
PREFIX = "EXP-000_prefix"
WEIGHTED = "EXP-003_weighted_loss"


def target(name):
    path = OUT / name
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError("EXP-003 output path escapes experiment directory")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def js(name, obj):
    with target(name).open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)


def text(name, value):
    with target(name).open("x", encoding="utf-8") as f:
        f.write(value + "\n")


def csv_out(name, rows):
    import csv
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with target(name).open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def seed_all():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def encode(tokenizer, text_value, policy):
    if policy == "prefix":
        return tokenizer(text_value, truncation=True, max_length=512)
    raise ValueError("Unknown input policy")


class Encoded(Dataset):
    def __init__(self, rows, tokenizer, policy, labels=True):
        self.values = [encode(tokenizer, r["text"], policy) for r in rows]
        if labels:
            for value, r in zip(self.values, rows):
                value["labels"] = r["label"]

    def __len__(self):
        return len(self.values)

    def __getitem__(self, i):
        return self.values[i]


def validation_predict(model, loader, device):
    model.eval()
    predictions = []
    with torch.inference_mode():
        for batch in loader:
            batch.pop("labels", None)
            batch = {k: v.to(device) for k, v in batch.items()}
            predictions.extend(model(**batch).logits.argmax(-1).cpu().tolist())
    return np.array(predictions, int)


def overall(y, predictions):
    p, r, f, _ = precision_recall_fscore_support(y, predictions, labels=[0, 1, 2], average="macro", zero_division=0)
    return {"accuracy": float(accuracy_score(y, predictions)), "macro_precision": float(p), "macro_recall": float(r),
            "macro_f1": float(f), "weighted_f1": float(f1_score(y, predictions, average="weighted", zero_division=0)),
            "balanced_accuracy": float(balanced_accuracy_score(y, predictions))}


def benchmark(model, tokenizer, policy, rows, device):
    common.validation_guard(rows)
    def predict(texts):
        values = [{"text": t} for t in texts]
        loader = DataLoader(Encoded(values, tokenizer, policy, labels=False), batch_size=4, shuffle=False,
                            collate_fn=DataCollatorWithPadding(tokenizer), num_workers=0)
        return validation_predict(model, loader, device)
    texts = [r["text"] for r in rows]
    predict(texts[:4])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    batched, singles = [], []
    with common.MemoryMonitor() as memory:
        for _ in range(5):
            torch.cuda.synchronize()
            start = time.perf_counter()
            prediction = predict(texts)
            torch.cuda.synchronize()
            batched.append((time.perf_counter()-start)*1000/len(rows))
        for t in texts[:100]:
            torch.cuda.synchronize()
            start = time.perf_counter()
            predict([t])
            torch.cuda.synchronize()
            singles.append((time.perf_counter()-start)*1000)
    return prediction, {"policy": policy, "partition": "validation", "requests": len(rows), "single_request_n": len(singles),
        "single_request_median_ms": float(np.median(singles)), "single_request_p95_ms": float(np.quantile(singles, .95)),
        "batch_amortized_ms": float(np.median(batched)), "process_peak_rss_mib": memory.peak/2**20,
        "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
        "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20,
        "protocol": "new validation measurement; batch4; warmup4; 5 full passes and first100 singles; tokenization, transfer and CUDA synchronization included; prediction FP32 as baseline"}


def train_once(training, resolved_validation, tokenizer, revision, device):
    # This order mirrors the original train_attempt, including RNG and loader.
    seed_all()
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(Encoded(training, tokenizer, "prefix"), batch_size=4, shuffle=True,
                              generator=generator, collate_fn=collator, num_workers=0)
    val_loader = DataLoader(Encoded(resolved_validation, tokenizer, "prefix"), batch_size=4, shuffle=False,
                            collate_fn=collator, num_workers=0)
    model = AutoModelForSequenceClassification.from_pretrained(revision["model"], revision=revision["revision"], num_labels=3, local_files_only=True)
    model.config.id2label = dict(enumerate(NAMES))
    model.config.label2id = {v: k for k, v in model.config.id2label.items()}
    model.to(device)
    criterion = weighted_criterion([r["label"] for r in training], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.01)
    updates = math.ceil(len(train_loader)/4)*3
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0, 1-step/updates))
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    best, best_epoch, best_path = -1., None, None
    logs = []
    epoch_pcs = []
    y_val = np.array([r["label"] for r in resolved_validation])
    started = datetime.now(timezone.utc).isoformat()
    with common.MemoryMonitor() as memory:
        for epoch in range(3):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            epoch_start = time.perf_counter()
            for step, batch in enumerate(train_loader):
                batch = {k: v.to(device) for k, v in batch.items()}
                window_start = (step//4)*4
                window_size = min(4, len(train_loader)-window_start)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
                    outputs = model(**batch)  # preserve the original forward path/config inference
                    loss = criterion(outputs.logits, batch["labels"])  # only weighted CE is backpropagated
                losses.append(float(loss.detach().cpu()))
                scaler.scale(loss/window_size).backward()
                if (step+1) % 4 == 0 or step+1 == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if (step+1) % 100 == 0:
                    print(f"EXP-003 epoch {epoch+1}: batch {step+1}/{len(train_loader)}", flush=True)
            predictions = validation_predict(model, val_loader, device)
            values = overall(y_val, predictions)
            result, pcs, cm = common.classify(resolved_validation, predictions, f"EXP-003_epoch_{epoch+1}")
            epoch_pcs.extend({"epoch": epoch+1, **p} for p in pcs)
            improved = values["macro_f1"] > best
            if improved:
                best, best_epoch = values["macro_f1"], epoch+1
                best_path = target(f"models/epoch-{epoch+1:02d}")
                best_path.mkdir()
                model.save_pretrained(best_path, safe_serialization=True)
                tokenizer.save_pretrained(best_path)
            row = {"epoch": epoch+1, "mean_train_loss": float(np.mean(losses)),
                   **{f"validation_{k}": v for k, v in values.items()}, "selected_as_new_best": improved,
                   "epoch_seconds": time.perf_counter()-epoch_start,
                   "gpu_peak_allocated_mib_cumulative": torch.cuda.max_memory_allocated()/2**20,
                   "gpu_peak_reserved_mib_cumulative": torch.cuda.max_memory_reserved()/2**20,
                   "medium_precision": pcs[1]["precision"], "medium_recall": pcs[1]["recall"],
                   "hard_precision": pcs[2]["precision"], "hard_recall": pcs[2]["recall"],
                   "validation_prediction_counts": {name: int((predictions == i).sum()) for i, name in enumerate(NAMES)}}
            logs.append(row)
            js(f"epochs/epoch-{epoch+1:02d}_metrics.json", row)
            js(f"epochs/epoch-{epoch+1:02d}_predictions.json", [{"qid": r["qid"], "partition": "validation", "reference_label": r["label"], "prediction": int(p)} for r, p in zip(resolved_validation, predictions)])
            print(f"EXP-003 epoch {epoch+1}: precision={values['macro_precision']:.4f}, recall={values['macro_recall']:.4f}, F1={values['macro_f1']:.4f}", flush=True)
    torch.cuda.synchronize()
    duration = time.perf_counter()-start
    metadata = {"training_runs": 1, "epochs_completed": 3, "started_utc": started, "ended_utc": datetime.now(timezone.utc).isoformat(),
        "training_seconds": duration, "best_epoch": best_epoch, "best_validation_macro_f1": best, "selected_checkpoint": best_path.relative_to(OUT).as_posix(),
        "physical_batch_size": 4, "gradient_accumulation": 4, "effective_batch_size": 16, "fp16": True,
        "gradient_checkpointing": False, "oom_retries": 0, "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20,
        "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20, "training_peak_process_rss_mib": memory.peak/2**20,
        "training_rss_delta_mib": max(0, memory.peak-memory.base)/2**20,
        "duration_caveat": "Includes three epochs, validation, diagnostic metrics and checkpoint writes; excludes downloads/imports/model initialization. Added diagnostics cause some instrumentation overhead versus historical duration."}
    js("training_log.json", logs)
    csv_out("epoch_per_class_validation.csv", epoch_pcs)
    js("training_metadata.json", metadata)
    del optimizer, scheduler, model, train_loader, val_loader
    gc.collect()
    torch.cuda.empty_cache()
    return logs, metadata


def protected():
    inventory = common.protected_inventory()
    for p in EXP001.rglob("*"):
        if p.is_file():
            inventory[p.relative_to(ROOT).as_posix()] = common.sha(p)
    for name in ("scripts/run_exp001.py", "tests/test_head_tail.py"):
        inventory[name] = common.sha(ROOT/name)
    previous = ROOT/"results/experiments/EXP-002_distilbert_head_tail"
    for p in previous.rglob("*"):
        if p.is_file():
            inventory[p.relative_to(ROOT).as_posix()] = common.sha(p)
    for name in ("scripts/run_exp002.py", "scripts/run_exp003.py", "scripts/weighted_loss.py", "scripts/exp003_reporting.py", "tests/test_exp003_loss.py"):
        inventory[name] = common.sha(ROOT/name)
    return inventory


def execute():
    if OUT.exists() or any(r["experiment_id"] == "EXP-003" for r in common.read_csv(common.REGISTRY)):
        raise FileExistsError("EXP-003 already exists; no overwrite or automatic rerun")
    common.check_versions()
    for name, expected in {"torch": "2.9.1+cu128", "transformers": "5.24.0", "tokenizers": "0.23.3", "safetensors": "0.8.0"}.items():
        if importlib.metadata.version(name) != expected:
            raise RuntimeError(f"Baseline dependency version mismatch: {name}")
    if not torch.cuda.is_available():
        raise RuntimeError("Original CUDA/FP16 conditions unavailable; stop, no silent CPU/configuration change")
    torch.set_num_threads(4)
    before = protected()
    # Verify original preservation manifests, not just current-file equality.
    for item in common.read_json(BASE/"manifest.json")["files"]:
        if common.sha(BASE/item["snapshot_path"]) != item["sha256"]:
            raise RuntimeError("EXP-000 source snapshot integrity failure")
    for name, expected in common.read_json(BASE/"audit_checksums.json").items():
        if common.sha(BASE/name) != expected:
            raise RuntimeError("EXP-000 audit integrity failure")
    exp1 = common.read_json(EXP001/"manifest.json")
    for name, expected in exp1["experiment_artifacts_sha256"].items():
        if common.sha(EXP001/name) != expected:
            raise RuntimeError("EXP-001 integrity failure")
    previous = ROOT/"results/experiments/EXP-002_distilbert_head_tail"
    for name, expected in common.read_json(previous/"manifest.json")["artifacts_sha256"].items():
        if common.sha(previous/name) != expected:
            raise RuntimeError("EXP-002 integrity failure")
    source = BASE/"evidence/data/processed/livecodebench.json"
    permitted = [r for r in common.read_json(source) if r["partition"] in ("train", "validation")]
    train_all = [r for r in permitted if r["partition"] == "train"]
    training = [r for r in train_all if r["label"] >= 0]
    validation = [r for r in permitted if r["partition"] == "validation"]
    resolved_validation = [r for r in validation if r["label"] >= 0]
    if (len(training), len(validation), len(resolved_validation)) != (674, 158, 141):
        raise ValueError("Frozen train/validation counts differ from EXP-000")
    splits = common.read_json(BASE/"evidence/data/processed/livecodebench_splits.json")
    for r in permitted:
        if splits[r["qid"]] != {"partition": r["partition"], "group": r["group"]}:
            raise ValueError("Frozen split metadata mismatch")
    if {r["group"] for r in training} & {r["group"] for r in validation}:
        raise ValueError("Train/validation group overlap")
    revision = common.read_json(BASE/"evidence/data/distilbert_revision.json")
    original_meta = common.read_json(BASE/"evidence/models/livecodebench/distilbert_metadata.json")
    if revision != original_meta["initial_model"]:
        raise RuntimeError("Baseline model revision mismatch")
    tokenizer = AutoTokenizer.from_pretrained(revision["model"], revision=revision["revision"], local_files_only=True)
    baseline_tokenizer = AutoTokenizer.from_pretrained(BASE/"evidence/models/livecodebench/distilbert", local_files_only=True)
    if tokenizer.get_vocab() != baseline_tokenizer.get_vocab():
        raise RuntimeError("Tokenizer vocabulary differs")
    for r in permitted:
        if tokenizer(r["text"], truncation=True, max_length=512) != baseline_tokenizer(r["text"], truncation=True, max_length=512):
            raise RuntimeError("Original and cached tokenizers disagree on permitted inputs")
    counts = Counter(r["label"] for r in training)
    if counts != {0:493, 1:111, 2:70}:
        raise ValueError("Unexpected original resolved training labels")
    weights = balanced_weights(r["label"] for r in training)
    registry_before, notes_before = common.REGISTRY.read_bytes(), common.NOTES.read_bytes()
    OUT.mkdir(parents=True)
    for name, value in (("tracking_before/experiment_registry.csv", registry_before), ("tracking_before/report_notes.md", notes_before)):
        with target(name).open("xb") as f:
            f.write(value)
    env = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
        "gpu_memory_mib": torch.cuda.get_device_properties(0).total_memory/2**20,
        "nvidia_smi": subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free", "--format=csv"], text=True),
        "dependencies": {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "scikit-learn", "torch", "transformers", "tokenizers", "safetensors")},
        "cuda_determinism": "Same seed42 and deterministic algorithms warn_only; some GPU kernels may remain nondeterministic"}
    config = {"experiment_id": "EXP-003", "date": DATE, "parent": "EXP-000 DistilBERT (independent of EXP-001/EXP-002)",
        "hypothesis": "Balanced cross-entropy may reduce Easy-only collapse and improve minority discrimination and routing.",
        "only_change": {"baseline_loss": "unweighted cross entropy", "new_loss": "torch.nn.CrossEntropyLoss(weight=balanced_weights, reduction=mean)"},
        "class_weight_order": NAMES, "training_class_counts": dict(zip(NAMES, [counts[i] for i in range(3)])),
        "balanced_weights_float64": weights, "balanced_weights_float32_used": torch.tensor(weights, dtype=torch.float32).tolist(),
        "weight_formula": "N/(3*count_i), training labels only", "truncation": "original prefix-only; first510 content + CLS/SEP",
        "loss_normalization": "PyTorch weighted mean per physical microbatch: sum(weight[target]*NLL)/sum(weight[target]); original accumulation-window scaling unchanged",
        "initial_model": revision, "original_executed_metadata": original_meta, "seed": 42, "epochs": 3, "learning_rate": 2e-5,
        "optimizer": "torch.optim.AdamW (unchanged defaults except lr=2e-5,weight_decay=.01)", "weight_decay": .01,
        "batch_size": 4, "gradient_accumulation": 4, "fp16": True, "max_sequence_length": 512,
        "scheduler": "LambdaLR max(0,1-step/total_updates); no warmup", "gradient_clip_norm": 1., "loss": "weighted cross entropy; no resampling",
        "dynamic_padding": "training/epoch-validation to multiple8; final inference dynamic batch padding as original load_predictor",
        "checkpoint_selection": "strictly greater resolved-validation Macro F1, earliest epoch on tie; no test usage",
        "num_workers": 0, "cpu_threads": 4, "data_loader_shuffle": "train True with torch.Generator seed42; validation False",
        "llm_pool": common.read_json(BASE/"evidence/data/processed/selected_pool.json")["pool"],
        "label_rule": "existing first-successful fixed tier; unresolved excluded for fitting/classification, included for validation routing",
        "allowed_partitions": ["train", "validation"], "prohibited": "test prediction, test metrics, test routing; any new hyperparameter or retry change",
        "resolved_training_n": 674, "validation_all_n": 158, "validation_resolved_n": 141,
        "data_sha256": common.sha(source), "split_ids_sha256": common.sha(BASE/"evidence/data/processed/livecodebench_splits.json"),
        "training_text_label_hash": common.canonical_hash([{k: r[k] for k in ("qid", "text", "label")} for r in training]),
        "validation_text_label_hash": common.canonical_hash([{k: r[k] for k in ("qid", "text", "label")} for r in validation]),
        "source_hashes": {name: common.sha(ROOT/name) for name in ("scripts/run_exp003.py", "scripts/run_exp002.py", "scripts/run_exp001.py", "scripts/weighted_loss.py", "scripts/exp003_reporting.py", "tests/test_exp003_loss.py", "src/capability_poc/neural.py")},
        "baseline_tokenizer_and_initial_tokenizer_same_permitted_encodings": True,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_worktree": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True),
        "created_before_training_utc": datetime.now(timezone.utc).isoformat(),
        "oom_policy": "stop and preserve partial evidence; no batch/accumulation/checkpointing/CPU fallback or automatic rerun"}
    js("experiment_config.json", config)
    js("environment.json", env)
    js("protected_artifacts_before.json", before)
    js("split_ids_used.json", {"training_resolved": [r["qid"] for r in training], "validation_all": [r["qid"] for r in validation]})
    saved = common.read_json(previous/"predictions_EXP-000_prefix_validation.json")
    if len(saved) != len(validation):
        raise ValueError("Baseline validation prediction count mismatch")
    for row, old in zip(validation, saved):
        if (row["qid"], row["partition"], row["label"]) != (old["qid"], old["partition"], old["reference_label"]):
            raise ValueError("Baseline prediction alignment mismatch")
    baseline_pred = np.array([r["prediction"] for r in saved], int)
    baseline_class, baseline_pc, baseline_cm = common.classify(validation, baseline_pred, PREFIX)
    if not np.isclose(baseline_class["macro_f1"], original_meta["validation_macro_f1"], atol=1e-12, rtol=0):
        raise RuntimeError("Baseline saved validation F1 mismatch")
    old_latency = next(r for r in common.read_csv(previous/"latency_validation.csv") if r["method"] == PREFIX)
    baseline_latency = {k: (float(v) if k not in ("method", "policy", "partition", "protocol") else v) for k,v in old_latency.items()}
    baseline_latency["protocol"] = "Retrieved EXP-000 prefix timing measured during EXP-002; " + old_latency["protocol"]
    js("baseline_comparison_provenance.json", {"prediction_source": str((previous/"predictions_EXP-000_prefix_validation.json").relative_to(ROOT)),
        "prediction_source_sha256": common.sha(previous/"predictions_EXP-000_prefix_validation.json"),
        "latency_source_sha256": common.sha(previous/"latency_validation.csv"), "baseline_refitted": False, "baseline_inference_repeated": False})
    print(f"EXP-003 configuration sealed before fit; training counts {dict(counts)}, weights {weights}. Baseline F1={baseline_class['macro_f1']}. Starting ONE three-epoch prefix weighted-loss run.", flush=True)
    device = torch.device("cuda")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        logs, training_metadata = train_once(training, resolved_validation, tokenizer, revision, device)
    js("warnings.json", [{"category": w.category.__name__, "message": str(w.message)} for w in caught])
    selected = OUT/training_metadata["selected_checkpoint"]
    model = AutoModelForSequenceClassification.from_pretrained(selected, local_files_only=True).to(device).eval()
    selected_tokenizer = AutoTokenizer.from_pretrained(selected, local_files_only=True)
    new_pred, new_latency = benchmark(model, selected_tokenizer, "prefix", validation, device)
    new_class, new_pc, new_cm = common.classify(validation, new_pred, WEIGHTED)
    if not np.isclose(new_class["macro_f1"], training_metadata["best_validation_macro_f1"], atol=1e-12, rtol=0):
        raise RuntimeError("Saved checkpoint validation F1 differs from selected epoch")
    classifications, pcs, timings = [], [], []
    for method, pred, result, pc, cm, latency in ((PREFIX, baseline_pred, baseline_class, baseline_pc, baseline_cm, baseline_latency),
                                                (WEIGHTED, new_pred, new_class, new_pc, new_cm, new_latency)):
        result["balanced_accuracy"] = result["macro_recall"]  # all3 true classes present; exact equality
        result.update(hard_to_medium=int(cm[2, 1]), easy_to_hard=int(cm[0, 2]), easy_to_medium=int(cm[0, 1]))
        classifications.append(result)
        for item in pc:
            item["predicted_count_resolved"] = result[f"predicted_{item['class'].lower()}_resolved"]
        pcs.extend(pc)
        timings.append({"method": method, **latency})
        js(f"predictions_{method}_validation.json", [{"qid": r["qid"], "partition": "validation", "reference_label": r["label"], "prediction": int(p)} for r, p in zip(validation, pred)])
        csv_out(f"confusion_{method}_validation.csv", [{"true_class": name, **dict(zip(NAMES, map(int, cm[i])))} for i, name in enumerate(NAMES)])
    csv_out("classification_validation.csv", classifications)
    csv_out("per_class_validation.csv", pcs)
    csv_out("latency_validation.csv", timings)
    routing = []
    for method, pred in ((PREFIX, baseline_pred), (WEIGHTED, new_pred), ("always_strong", np.full(len(validation), 2, int))):
        r, choices = common.route(validation, pred, method)
        routing.append(r)
        csv_out(f"routing_choices_{method}_validation.csv", choices)
    csv_out("routing_validation.csv", routing)
    changes = [{"qid": r["qid"], "reference_label": r["label"], "baseline_prediction": int(a), "weighted_prediction": int(b)}
               for r,a,b in zip(validation, baseline_pred, new_pred) if a != b]
    js("validation_prediction_changes.json", changes)
    curves_and_matrices(logs, baseline_cm, new_cm)
    create_report(config, env, classifications, pcs, routing, timings, logs, training_metadata, changes)
    append_tracking(registry_before, notes_before, classifications, routing, training_metadata)
    common.verify_protected(before)
    js("manifest.json", {"experiment_id": "EXP-003", "date": DATE, "artifacts_sha256": {p.relative_to(OUT).as_posix(): common.sha(p) for p in OUT.rglob("*") if p.is_file()},
        "protected_artifacts_sha256": before, "protected_unchanged": True, "training_runs": 1, "test_evaluation": False,
        "registry_before_sha256": hashlib.sha256(registry_before).hexdigest(), "registry_after_sha256": common.sha(common.REGISTRY),
        "notes_before_sha256": hashlib.sha256(notes_before).hexdigest(), "notes_after_sha256": common.sha(common.NOTES)})
    print(common.table(completion_table(classifications, pcs, routing, timings)), flush=True)
    print("EXP-003 complete. One weighted-loss run; no test evaluation; stop.", flush=True)


def completion_table(classifications, pcs, routing, timings):
    result = []
    for label, field in (("Accuracy (%)", "accuracy"), ("Macro Precision", "macro_precision"), ("Macro Recall", "macro_recall"),
                         ("Macro F1", "macro_f1")):
        values = [100*c[field] if field == "accuracy" else c[field] for c in classifications]
        result.append({"Metric": label, "Original DistilBERT": f"{values[0]:.4f}", "EXP-003 DistilBERT": f"{values[1]:.4f}"})
    for name in ("Medium", "Hard"):
        for field in ("precision", "recall"):
            values = [next(p[field] for p in pcs if p["method"] == method and p["class"] == name) for method in (PREFIX, WEIGHTED)]
            result.append({"Metric": f"{name} {field.title()}", "Original DistilBERT": f"{values[0]:.4f}", "EXP-003 DistilBERT": f"{values[1]:.4f}"})
    result += [
        {"Metric": "Routing correctness (%)", "Original DistilBERT": f"{100*routing[0]['correct_answer_rate']:.4f}", "EXP-003 DistilBERT": f"{100*routing[1]['correct_answer_rate']:.4f}"},
        {"Metric": "Total routing cost (USD)", "Original DistilBERT": f"{routing[0]['total_cost_usd']:.8f}", "EXP-003 DistilBERT": f"{routing[1]['total_cost_usd']:.8f}"},
        {"Metric": "Prediction latency: median single (ms)", "Original DistilBERT": f"{timings[0]['single_request_median_ms']:.4f}", "EXP-003 DistilBERT": f"{timings[1]['single_request_median_ms']:.4f}"}]
    return result


def curves_and_matrices(logs, original_cm, new_cm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    original = common.read_json(BASE/"evidence/results/training_log_livecodebench_distilbert.json")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for values, label in ((original, "Original prefix: unweighted (historical)"), (logs, "EXP-003 weighted loss")):
        axes[0].plot([r["epoch"] for r in values], [r["mean_train_loss"] for r in values], marker="o", label=label)
        axes[1].plot([r["epoch"] for r in values], [r["validation_macro_f1"] for r in values], marker="o", label=label)
    for field, label in (("validation_macro_precision", "Macro precision"), ("validation_macro_recall", "Macro recall")):
        axes[2].plot([r["epoch"] for r in logs], [r[field] for r in logs], marker="o", label=label)
    for ax, title in zip(axes, ("Training loss (different objectives)", "Validation macro F1", "EXP-003 validation precision/recall")):
        ax.set(title=title, xlabel="Epoch", xticks=[1, 2, 3])
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(target("learning_curves.png"), dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for cm, ax, title in ((original_cm, axes[0], "Original prefix: validation"), (new_cm, axes[1], "EXP-003 weighted loss: validation")):
        ConfusionMatrixDisplay(cm, display_labels=NAMES).plot(ax=ax, colorbar=False)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(target("confusion_validation.png"), dpi=160)
    plt.close(fig)


def create_report(config, env, classifications, pcs, routing, timings, logs, metadata, changes):
    from exp003_reporting import report
    contents, notes = report(OUT, config, env, classifications, pcs, routing, timings, logs, metadata, changes)
    text("experiment_report.md", contents)
    text("report_notes_append.md", notes)


def append_tracking(registry_before, notes_before, classifications, routing, metadata):
    if common.REGISTRY.read_bytes() != registry_before or common.NOTES.read_bytes() != notes_before:
        raise RuntimeError("Tracking documents changed concurrently; refusing append")
    records = common.read_csv(common.REGISTRY)
    if any(r["experiment_id"] == "EXP-003" for r in records):
        raise RuntimeError("Duplicate EXP-003 ID")
    row = {key: "" for key in records[0]}
    row.update({"experiment_id": "EXP-003", "date": DATE, "dataset": "livecodebench", "model": "distilbert",
        "configuration": "EXP-003_distilbert_weighted_loss/experiment_config.json",
        "change_from_baseline": "unweighted -> balanced weighted cross entropy only; original prefix retained",
        "random_seed": 42, "validation_macro_f1": classifications[1]["macro_f1"], "test_macro_f1": "",
        "routing_cost": routing[1]["total_cost_usd"], "routing_correctness": routing[1]["correct_answer_rate"],
        "training_time": metadata["training_seconds"],
        "model_artifact_path": "EXP-003_distilbert_weighted_loss/"+metadata["selected_checkpoint"],
        "result_artifact_path": "EXP-003_distilbert_weighted_loss/classification_validation.csv",
        "notes": "VALIDATION ONLY:141 resolved classification/158 routing incl17 unresolved. One3-epoch weighted-CE run; original prefix512; no test evaluation or tuning. Independent of EXP-001/EXP-002 modifications."})
    import csv
    with common.REGISTRY.open("a", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=list(row)).writerow(row)
    with common.NOTES.open("a", encoding="utf-8") as f:
        f.write((OUT/"report_notes_append.md").read_text(encoding="utf-8"))
    if not common.REGISTRY.read_bytes().startswith(registry_before) or not common.NOTES.read_bytes().startswith(notes_before):
        raise RuntimeError("Append-only tracking guarantee failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        manifest = common.read_json(OUT/"manifest.json")
        for name, expected in manifest["artifacts_sha256"].items():
            if common.sha(OUT/name) != expected:
                raise RuntimeError(f"EXP-003 checksum mismatch: {name}")
        common.verify_protected(manifest["protected_artifacts_sha256"])
        print("PASS: EXP-003 and every protected EXP-000/EXP-001 artifact verified")
        return
    try:
        execute()
    except Exception:
        if OUT.exists() and not (OUT/"manifest.json").exists() and not (OUT/"failure.json").exists():
            js("failure.json", {"traceback": traceback.format_exc(), "policy": "Stopped; no automatic retry or configuration change"})
            text("failure_report.md", "# EXP-003 stopped\n\nAn operation failed. See failure.json. Partial checkpoints/logs remain preserved. No automatic retry, batch change or further experiment is authorized. Test was not evaluated.")
        raise


if __name__ == "__main__":
    main()
