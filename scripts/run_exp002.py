"""One isolated, validation-only DistilBERT head/tail experiment; no retries."""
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
from capability_poc.truncation import encode_head_tail

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/experiments/EXP-000_baseline"
EXP001 = ROOT / "results/experiments/EXP-001_svm_balanced"
OUT = ROOT / "results/experiments/EXP-002_distilbert_head_tail"
NAMES = ["Easy", "Medium", "Hard"]
DATE = "2026-12-07"
PREFIX = "EXP-000_prefix"
HEAD_TAIL = "EXP-002_head_tail"


def target(name):
    path = OUT / name
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError("EXP-002 output path escapes experiment directory")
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
    if policy == "head_tail":
        return encode_head_tail(tokenizer, text_value, max_length=512)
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


def length_audit(train_all, validation, tokenizer):
    records = []
    for row in train_all+validation:
        ids = tokenizer(row["text"], add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        n = len(ids)
        affected = n > 510
        retained = min(n, 510)
        record = {"qid": row["qid"], "partition": row["partition"], "reference_label": row["label"],
            "content_tokens": n, "total_tokens_with_specials": n+2, "affected": affected,
            "retained_content_both_policies": retained, "discarded_content_both_policies": n-retained,
            "fraction_original_content_retained": retained/n if n else 1.,
            "head_tail_original_positions_half_open": [[0, 255], [n-255, n]] if affected else [[0, n]],
            "prefix_original_positions_half_open": [[0, retained]],
            "head_tail_discarded_positions_half_open": [[255, n-255]] if affected else [],
            "head_tail_end_content_tokens": 255 if affected else 0}
        # Real tokenizer and baseline policy agree exactly for every fitting
        # sequence; only affected requests may differ in selected content.
        prefix, changed = encode(tokenizer, row["text"], "prefix"), encode(tokenizer, row["text"], "head_tail")
        if not affected and prefix != changed:
            raise ValueError("Head/tail changed a request that fits")
        if len(changed["input_ids"]) != min(n+2, 512) or changed["input_ids"][0] != tokenizer.cls_token_id or changed["input_ids"][-1] != tokenizer.sep_token_id:
            raise ValueError("Incorrect head/tail token construction")
        records.append(record)
    summaries = []
    for partition, resolved in (("train", False), ("train", True), ("validation", False), ("validation", True)):
        selected = [r for r in records if r["partition"] == partition and (not resolved or r["reference_label"] >= 0)]
        summaries.append({"partition": partition, "scope": "resolved_actual_classifier_rows" if resolved else "all_complete_requests",
            "requests": len(selected), "over_512_total_tokens": sum(r["affected"] for r in selected),
            "affected_fraction": sum(r["affected"] for r in selected)/len(selected),
            "original_content_tokens_total": sum(r["content_tokens"] for r in selected),
            "retained_content_tokens_total_both_policies": sum(r["retained_content_both_policies"] for r in selected),
            "discarded_content_tokens_total_both_policies": sum(r["discarded_content_both_policies"] for r in selected),
            "mean_per_request_content_coverage": float(np.mean([r["fraction_original_content_retained"] for r in selected])),
            "affected_requests_tail_tokens_retained": 255*sum(r["affected"] for r in selected)})
    js("token_selection_by_question.json", records)
    csv_out("truncation_summary.csv", summaries)
    return records, summaries


def train_once(training, resolved_validation, tokenizer, revision, device):
    # This order mirrors the original train_attempt, including RNG and loader.
    seed_all()
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(Encoded(training, tokenizer, "head_tail"), batch_size=4, shuffle=True,
                              generator=generator, collate_fn=collator, num_workers=0)
    val_loader = DataLoader(Encoded(resolved_validation, tokenizer, "head_tail"), batch_size=4, shuffle=False,
                            collate_fn=collator, num_workers=0)
    model = AutoModelForSequenceClassification.from_pretrained(revision["model"], revision=revision["revision"], num_labels=3, local_files_only=True)
    model.config.id2label = dict(enumerate(NAMES))
    model.config.label2id = {v: k for k, v in model.config.id2label.items()}
    model.to(device)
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
                    loss = model(**batch).loss  # unchanged unweighted CE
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
                    print(f"EXP-002 epoch {epoch+1}: batch {step+1}/{len(train_loader)}", flush=True)
            predictions = validation_predict(model, val_loader, device)
            values = overall(y_val, predictions)
            result, pcs, cm = common.classify(resolved_validation, predictions, f"EXP-002_epoch_{epoch+1}")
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
                   "validation_prediction_counts": {name: int((predictions == i).sum()) for i, name in enumerate(NAMES)}}
            logs.append(row)
            js(f"epochs/epoch-{epoch+1:02d}_metrics.json", row)
            js(f"epochs/epoch-{epoch+1:02d}_predictions.json", [{"qid": r["qid"], "partition": "validation", "reference_label": r["label"], "prediction": int(p)} for r, p in zip(resolved_validation, predictions)])
            print(f"EXP-002 epoch {epoch+1}: precision={values['macro_precision']:.4f}, recall={values['macro_recall']:.4f}, F1={values['macro_f1']:.4f}", flush=True)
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
    return inventory


def execute():
    if OUT.exists() or any(r["experiment_id"] == "EXP-002" for r in common.read_csv(common.REGISTRY)):
        raise FileExistsError("EXP-002 already exists; no overwrite or automatic rerun")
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
    config = {"experiment_id": "EXP-002", "date": DATE, "parent": "EXP-000 DistilBERT (independent of EXP-001)",
        "hypothesis": "Replacing prefix-only content with head255+tail255 may preserve programming constraints/examples and improve minority discrimination.",
        "only_change": {"baseline_truncation": "first510 content + CLS/SEP", "new_truncation": "first255+last255 content + CLS/SEP for content>510; unchanged otherwise"},
        "initial_model": revision, "original_executed_metadata": original_meta, "seed": 42, "epochs": 3, "learning_rate": 2e-5,
        "optimizer": "torch.optim.AdamW (unchanged defaults except lr=2e-5,weight_decay=.01)", "weight_decay": .01,
        "batch_size": 4, "gradient_accumulation": 4, "fp16": True, "max_sequence_length": 512,
        "scheduler": "LambdaLR max(0,1-step/total_updates); no warmup", "gradient_clip_norm": 1., "loss": "original unweighted cross entropy; no class weights or sampling changes",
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
        "source_hashes": {name: common.sha(ROOT/name) for name in ("scripts/run_exp002.py", "scripts/run_exp001.py", "src/capability_poc/truncation.py", "tests/test_head_tail.py")},
        "baseline_tokenizer_and_initial_tokenizer_same_permitted_encodings": True,
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "git_worktree": subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True),
        "created_before_training_utc": datetime.now(timezone.utc).isoformat(),
        "oom_policy": "stop and preserve partial evidence; no batch/accumulation/checkpointing/CPU fallback or automatic rerun"}
    js("experiment_config.json", config)
    js("environment.json", env)
    js("protected_artifacts_before.json", before)
    js("split_ids_used.json", {"training_resolved": [r["qid"] for r in training], "validation_all": [r["qid"] for r in validation]})
    lengths, truncation = length_audit(train_all, validation, tokenizer)
    print("EXP-002 plan saved. Baseline and EXP-001 intact; head/tail policy checked on train/validation; no test evaluation.", flush=True)
    device = torch.device("cuda")
    baseline_model = AutoModelForSequenceClassification.from_pretrained(BASE/"evidence/models/livecodebench/distilbert", local_files_only=True).to(device).eval()
    baseline_pred, baseline_latency = benchmark(baseline_model, baseline_tokenizer, "prefix", validation, device)
    baseline_class, baseline_pc, baseline_cm = common.classify(validation, baseline_pred, PREFIX)
    if not np.isclose(baseline_class["macro_f1"], original_meta["validation_macro_f1"], atol=1e-12, rtol=0):
        raise RuntimeError("Preserved baseline validation Macro F1 not reproduced; stop before training")
    del baseline_model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Baseline validation F1 reproduced: {baseline_class['macro_f1']:.7f}. Starting one3-epoch head/tail run.", flush=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        logs, training_metadata = train_once(training, resolved_validation, tokenizer, revision, device)
    js("warnings.json", [{"category": w.category.__name__, "message": str(w.message)} for w in caught])
    selected = OUT/training_metadata["selected_checkpoint"]
    model = AutoModelForSequenceClassification.from_pretrained(selected, local_files_only=True).to(device).eval()
    selected_tokenizer = AutoTokenizer.from_pretrained(selected, local_files_only=True)
    new_pred, new_latency = benchmark(model, selected_tokenizer, "head_tail", validation, device)
    new_class, new_pc, new_cm = common.classify(validation, new_pred, HEAD_TAIL)
    if not np.isclose(new_class["macro_f1"], training_metadata["best_validation_macro_f1"], atol=1e-12, rtol=0):
        raise RuntimeError("Saved checkpoint validation F1 differs from selected epoch")
    classifications, pcs, timings = [], [], []
    for method, pred, result, pc, cm, latency in ((PREFIX, baseline_pred, baseline_class, baseline_pc, baseline_cm, baseline_latency),
                                                (HEAD_TAIL, new_pred, new_class, new_pc, new_cm, new_latency)):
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
    for method, pred in ((PREFIX, baseline_pred), (HEAD_TAIL, new_pred), ("always_strong", np.full(len(validation), 2, int))):
        r, choices = common.route(validation, pred, method)
        routing.append(r)
        csv_out(f"routing_choices_{method}_validation.csv", choices)
    csv_out("routing_validation.csv", routing)
    # Length bands are prespecified by the512-token budget, not fitted to outcomes.
    by_qid = {r["qid"]: r for r in lengths}
    groups = []
    for affected in (False, True):
        mask = np.array([by_qid[r["qid"]]["affected"] and r["label"] >= 0 if affected else not by_qid[r["qid"]]["affected"] and r["label"] >= 0 for r in validation])
        y = np.array([r["label"] for r in validation])[mask]
        for method, pred in ((PREFIX, baseline_pred), (HEAD_TAIL, new_pred)):
            p, r, f, _ = precision_recall_fscore_support(y, pred[mask], labels=[0, 1, 2], average=None, zero_division=0)
            for i, name in enumerate(NAMES):
                groups.append({"method": method, "length_band": ">512_total_tokens" if affected else "<=512_total_tokens", "class": name,
                    "resolved_n_in_band": len(y), "class_support": int((y == i).sum()), "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                    "predicted_count": int((pred[mask] == i).sum())})
    csv_out("length_stratified_validation.csv", groups)
    changes = [{"qid": r["qid"], "reference_label": r["label"], "affected_by_truncation": by_qid[r["qid"]]["affected"],
                "baseline_prediction": int(a), "head_tail_prediction": int(b)} for r, a, b in zip(validation, baseline_pred, new_pred) if a != b]
    js("validation_prediction_changes.json", changes)
    curves_and_matrices(logs, baseline_cm, new_cm)
    create_report(config, env, classifications, pcs, routing, timings, truncation, logs, training_metadata, groups, changes)
    append_tracking(registry_before, notes_before, classifications, routing, training_metadata)
    common.verify_protected(before)
    js("manifest.json", {"experiment_id": "EXP-002", "date": DATE, "artifacts_sha256": {p.relative_to(OUT).as_posix(): common.sha(p) for p in OUT.rglob("*") if p.is_file()},
        "protected_artifacts_sha256": before, "protected_unchanged": True, "training_runs": 1, "test_evaluation": False,
        "registry_before_sha256": hashlib.sha256(registry_before).hexdigest(), "registry_after_sha256": common.sha(common.REGISTRY),
        "notes_before_sha256": hashlib.sha256(notes_before).hexdigest(), "notes_after_sha256": common.sha(common.NOTES)})
    print(common.table(completion_table(classifications, pcs, routing, timings)), flush=True)
    print("EXP-002 complete. One head/tail run; no test evaluation; stop.", flush=True)


def completion_table(classifications, pcs, routing, timings):
    result = []
    for label, field in (("Accuracy (%)", "accuracy"), ("Macro Precision", "macro_precision"), ("Macro Recall", "macro_recall"),
                         ("Macro F1", "macro_f1")):
        values = [100*c[field] if field == "accuracy" else c[field] for c in classifications]
        result.append({"Metric": label, "Original DistilBERT": f"{values[0]:.4f}", "EXP-002 DistilBERT": f"{values[1]:.4f}"})
    for name in ("Medium", "Hard"):
        for field in ("precision", "recall"):
            values = [next(p[field] for p in pcs if p["method"] == method and p["class"] == name) for method in (PREFIX, HEAD_TAIL)]
            result.append({"Metric": f"{name} {field.title()}", "Original DistilBERT": f"{values[0]:.4f}", "EXP-002 DistilBERT": f"{values[1]:.4f}"})
    result += [
        {"Metric": "Routing correctness (%)", "Original DistilBERT": f"{100*routing[0]['correct_answer_rate']:.4f}", "EXP-002 DistilBERT": f"{100*routing[1]['correct_answer_rate']:.4f}"},
        {"Metric": "Total routing cost (USD)", "Original DistilBERT": f"{routing[0]['total_cost_usd']:.8f}", "EXP-002 DistilBERT": f"{routing[1]['total_cost_usd']:.8f}"},
        {"Metric": "Prediction latency: median single (ms)", "Original DistilBERT": f"{timings[0]['single_request_median_ms']:.4f}", "EXP-002 DistilBERT": f"{timings[1]['single_request_median_ms']:.4f}"}]
    return result


def curves_and_matrices(logs, original_cm, new_cm):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    original = common.read_json(BASE/"evidence/results/training_log_livecodebench_distilbert.json")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for values, label in ((original, "Original prefix (historical)"), (logs, "EXP-002 head/tail")):
        axes[0].plot([r["epoch"] for r in values], [r["mean_train_loss"] for r in values], marker="o", label=label)
        axes[1].plot([r["epoch"] for r in values], [r["validation_macro_f1"] for r in values], marker="o", label=label)
    for field, label in (("validation_macro_precision", "Macro precision"), ("validation_macro_recall", "Macro recall")):
        axes[2].plot([r["epoch"] for r in logs], [r[field] for r in logs], marker="o", label=label)
    for ax, title in zip(axes, ("Mean training loss", "Validation macro F1", "EXP-002 validation precision/recall")):
        ax.set(title=title, xlabel="Epoch", xticks=[1, 2, 3])
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(target("learning_curves.png"), dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for cm, ax, title in ((original_cm, axes[0], "Original prefix: validation"), (new_cm, axes[1], "EXP-002 head/tail: validation")):
        ConfusionMatrixDisplay(cm, display_labels=NAMES).plot(ax=ax, colorbar=False)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(target("confusion_validation.png"), dpi=160)
    plt.close(fig)


def create_report(config, env, classifications, pcs, routing, timings, truncation, logs, metadata, groups, changes):
    a, b = classifications
    pa = {r["class"]: r for r in pcs if r["method"] == PREFIX}
    pb = {r["class"]: r for r in pcs if r["method"] == HEAD_TAIL}
    f1_gain = b["macro_f1"]-a["macro_f1"]
    quality_gain = 100*(routing[1]["correct_answer_rate"]-routing[0]["correct_answer_rate"])
    cost_gain = routing[1]["total_cost_usd"]-routing[0]["total_cost_usd"]
    no_minority = pb["Medium"]["recall"] == 0 and pb["Hard"]["recall"] == 0
    decision = "The observed validation results do not justify retaining head/tail as an improvement over the prefix reference." if f1_gain <= 0 and quality_gain <= 0 else "The observed validation changes warrant further controlled replication; they do not establish a final selected configuration or test improvement."
    next_question = ("A separately authorized class-weighted DistilBERT experiment against the original prefix baseline, keeping all other settings fixed, is the most useful next experiment to investigate neural minority collapse. This must not silently combine head/tail and weighting. EXP-001's SVM weighting result does not establish the effect of weighting a neural loss."
        if no_minority else "The most useful next experiment is an independently authorized paired seed replication of prefix versus head/tail before combining modifications. One-seed validation gains may depend on stochastic training/checkpoint selection; paired replication should keep settings and partitions fixed except the separately declared seed.")
    sections = ["# EXP-002 — DistilBERT head-and-tail truncation", "STEP 4; 7 December 2026. One controlled LiveCodeBench experiment; validation results only.",
        "## Research objective, motivation and thesis relationship", "The thesis investigates request-only prediction of the lowest successful selected LLM tier for cost-aware routing. EXP-000 is the primary reference; its programming DistilBERT had severe minority-class failure. About30% of training requests exceed512 tokens. These facts motivate testing representation loss but do not prove it caused the original failure. EXP-001 is preserved as an independent negative SVM weighting result; its balanced SVM is not adopted or combined here.",
        "Hypothesis: retaining both ends of long programming requests preserves some constraints, examples or starter code that prefix truncation may discard, improving precision/recall/F1 and potentially routing outcomes. This experiment changes only the token-selection policy. No loss reweighting, sampling, architecture change, tuning or final test evaluation is performed.",
        "## Exact modification and unchanged conditions", "Requests are tokenized without specials or truncation. If content length exceeds510 (512 including CLS/SEP), keep the first255 and last255 content tokens, then construct CLS/content/SEP. Shorter requests retain every content position, with no overlap or duplicated positions. Content count510 produces exactly512 total tokens unchanged. Both510-content boundary and512-content overflow are tested. Attention masks are1 for retained tokens; dynamic padding supplies0 mask and PAD IDs. Zero token-type IDs are retained where the original tokenizer emits them. The same policy is applied to actual training and validation inputs.",
        common.table([
            {"Condition": "Dataset/pool/labels", "Setting": "Original LiveCodeBench IDs, partitions and fixed-tier labels; Small deepseek-v3.1-terminus, Medium deepseek-r1-0528, Strong gpt-5"},
            {"Condition": "Initial checkpoint", "Setting": config["initial_model"]["model"] + " @ " + config["initial_model"]["revision"]},
            {"Condition": "Tokenizer", "Setting": "Same cached pinned vocabulary/processing; exact prefix encodings match preserved tokenizer on all permitted train/validation requests; local/offline loading"},
            {"Condition": "Training rows", "Setting": "674 resolved original training requests; no resampling;141 resolved validation requests for epoch selection"},
            {"Condition": "Optimization", "Setting": "3 epochs; seed42; AdamW lr2e-5, weight_decay=.01; original defaults; linear decay/no warmup; gradient norm clip1"},
            {"Condition": "Batch/loss", "Setting": "Physical4, accumulation4, effective16; FP16; original unweighted cross entropy; no class weights; no gradient checkpointing"},
            {"Condition": "Length/padding", "Setting": "Maximum512; original dynamic padding to multiple8 for training/epoch validation; batch4 inference as baseline"},
            {"Condition": "Selection", "Setting": "Highest validation Macro F1, strictly greater; earliest epoch on ties"},
            {"Condition": "Failure policy", "Setting": "Stop on OOM/failure; no automatic fallback or setting change"},
            {"Condition": "Test", "Setting": "Not transformed, predicted, scored, routed, or used for model selection; combined source file read only for filtering/hash provenance"}]),
        "Full before-training settings, original executed metadata, source/configuration/dataset/checkpoint hashes and versions are in [experiment_config.json](experiment_config.json). Only one3-epoch model training run was executed. A checkpoint save for a new validation maximum is part of that one run, not another experiment. Seven token-policy unit tests cover short/empty, exact length, overflow, positions, specials, masks/padding and determinism, including the actual preserved tokenizer.",
        "## Input lengths, affected requests and content coverage", common.table([
            {"Partition": r["partition"], "Scope": r["scope"], "Requests": r["requests"], "Over512": r["over_512_total_tokens"],
             "Affected (%)": f"{100*r['affected_fraction']:.2f}", "Original content tokens": r["original_content_tokens_total"],
             "Retained content (both)": r["retained_content_tokens_total_both_policies"], "Discarded content (both)": r["discarded_content_tokens_total_both_policies"],
             "Mean request coverage (%)": f"{100*r['mean_per_request_content_coverage']:.2f}"} for r in truncation]),
        "Both policies retain the same number of tokens, but different original positions on affected requests. Prefix covers [0,510); head/tail covers [0,255) plus [L−255,L), discarding the middle [255,L−255), where L is original content length. Coverage fraction is min(L,510)/L, excluding specials; the table averages this fraction per request. Head/tail contributes255 tail tokens per affected request. Auditing737 complete training requests includes63 unresolved rows that are not used for model fitting. Actual fitting uses only674 resolved rows. Routing uses all158 validation requests, while classification uses141 resolved ones.",
        "[token_selection_by_question.json](token_selection_by_question.json) saves original content lengths, retained/discarded counts and exact half-open position ranges by question. Input IDs were checked on every permitted train/validation request: all fitting requests match the original prefix sequence exactly; output sequence length never exceeds512. No token-length optimization on test data occurred.",
        "## Training and validation learning curves", common.table([
            {"Epoch": r["epoch"], "Mean train loss": f"{r['mean_train_loss']:.6f}", "Validation precision": f"{r['validation_macro_precision']:.6f}",
             "Validation recall": f"{r['validation_macro_recall']:.6f}", "Validation F1": f"{r['validation_macro_f1']:.6f}",
             "New best": r["selected_as_new_best"], "Epoch seconds": f"{r['epoch_seconds']:.3f}"} for r in logs]),
        f"Selected epoch: {metadata['best_epoch']}, validation Macro F1 {metadata['best_validation_macro_f1']:.7f}. The original historical baseline selected epoch1. Its historical epoch-level train loss/F1 is plotted alongside EXP-002; original epoch-level precision/recall were not saved and are not invented. EXP-002 saves overall and per-class epoch metrics and validation prediction vectors. ![Training and validation curves](learning_curves.png)",
        "## Overall classification: precision and recall prominently reported", common.table(completion_table(classifications, pcs, routing, timings)),
        common.table([{"Method": r["method"], "Weighted F1": f"{r['weighted_f1']:.6f}", "Balanced accuracy": f"{r['balanced_accuracy']:.6f}",
            "Macro F1 95% CI": f"[{r['macro_f1_ci_low']:.6f}, {r['macro_f1_ci_high']:.6f}]"} for r in classifications]),
        "These are resolved-validation classification metrics, not final test metrics. Baseline validation predictions and metrics were reconstructed from the preserved unchanged best checkpoint and reproduce its saved Macro F1. The baseline was not refitted. EXP-002 is evaluated from the selected saved head/tail checkpoint, reproducing its selected epoch F1. Macro recall equals balanced accuracy here because all three reference classes are present. Existing-style percentile intervals use1000 question-bootstrap resamples seed42; they condition on one fitted pair and do not measure seed or checkpoint-selection uncertainty.",
        "## Per-class precision, recall, F1, support and assigned predictions", common.table([
            {"Method": r["method"], "Class": r["class"], "Precision": f"{r['precision']:.6f}", "Recall": f"{r['recall']:.6f}",
             "F1": f"{r['f1-score']:.6f}", "True support": int(r["support"]), "Predicted count (resolved)": r["predicted_count_resolved"]} for r in pcs]),
        "Precision asks what fraction of predictions assigned a tier actually belong to that tier; recall asks what fraction of true requests in a tier were recovered. Hard recall measures recovery of true Strong-required requests; Hard precision measures correctness of Strong assignments. The same distinction applies to Medium. More recall can coincide with lower precision, false-positive higher-tier requests and higher routing cost. Undefined precision/recall/F1 is recorded as0 under the unchanged baseline convention.",
        common.table([{"Method": r["method"], "Scope": scope, **{name: r[f"predicted_{name.lower()}_{suffix}"] for name in NAMES}}
            for r in classifications for suffix, scope in (("resolved", "141 resolved validation"), ("all", "158 complete validation"))]),
        "## Confusion matrices and capability errors", "Rows=true class; columns=prediction; resolved validation only. ![Validation count matrices](confusion_validation.png)"]
    for method in (PREFIX, HEAD_TAIL):
        sections += ["### " + method, common.table(common.read_csv(OUT/f"confusion_{method}_validation.csv"))]
    sections += [common.table([{"Method": r["method"], "Hard→Easy": r["hard_to_easy"], "Hard→Medium": r["hard_to_medium"],
        "Medium→Easy": r["medium_to_easy"], "Easy→Hard": r["easy_to_hard"], "Easy→Medium": r["easy_to_medium"]} for r in classifications]),
        "Underestimation risks choosing a tier whose recorded response fails when a higher one succeeds; overestimation may spend more on requests a lower tier could answer. These are tier-error interpretations, not guaranteed bill/success outcomes, because model success and realized costs can be nonmonotonic. The actual recorded routing evaluation is therefore essential.",
        "## Length-stratified validation behavior", common.table([
            {"Method": r["method"], "Band": r["length_band"], "Class": r["class"], "Band resolved N": r["resolved_n_in_band"],
             "Class support": r["class_support"], "Precision": f"{r['precision']:.4f}", "Recall": f"{r['recall']:.4f}", "F1": f"{r['f1']:.4f}"} for r in groups]),
        f"There are {len(changes)} changed validation predictions between the saved classifiers; see validation_prediction_changes.json for question IDs, labels and whether the original request exceeds512. Bands were specified from the512-token budget, not chosen from outcomes. Class supports are shown because minority strata can be too small for reliable comparisons. These descriptive subgroup results are not statistically established treatment effects. The input policy changes model training as well as inference, so even a short unchanged input could receive a different prediction from a differently trained model; a change on long inputs does not by itself prove missing constraints caused it.",
        "## Validation routing correctness and cost", common.table([
            {"Method": r["method"], "Total USD": f"{r['total_cost_usd']:.8f}", "Correct answers (%)": f"{100*r['correct_answer_rate']:.4f}",
             "Mean USD/request": f"{r['average_cost_usd']:.8f}", "USD/correct answer": f"{r['cost_per_correct_usd']:.8f}",
             "Savings vs Strong (%)": f"{100*r['savings_vs_strong']:.4f}", "Correctness loss vs Strong (pp)": f"{r['correctness_loss_vs_strong_pp']:.4f}",
             "Hard→Easy": r["hard_to_easy"], "Medium→Easy": r["medium_to_easy"]} for r in routing]),
        "All routes use the same158 complete validation requests, including17 unresolved requests. Recorded success/bills are looked up per question/model; no paid API is called. Unresolved requests receive zero success, not artificial answers. Classifier overhead is excluded from recorded LLM bills and measured separately. There is no monetary GPU charge asserted. routing_validation.csv includes existing-style bootstrap quality/difference/savings intervals; no test route or metric is produced.",
        "## Computational overhead and warnings", common.table([
            {"Method": r["method"], "Median single ms": f"{r['single_request_median_ms']:.4f}", "Single p95 ms": f"{r['single_request_p95_ms']:.4f}",
             "Batch-amortized ms/request": f"{r['batch_amortized_ms']:.4f}", "Inference allocated VRAM MiB": f"{r['gpu_peak_allocated_mib']:.2f}",
             "Inference reserved VRAM MiB": f"{r['gpu_peak_reserved_mib']:.2f}", "Peak process RSS MiB": f"{r['process_peak_rss_mib']:.2f}"} for r in timings]),
        f"EXP-002 training: {metadata['training_seconds']:.3f}s; peak allocated VRAM {metadata['gpu_peak_allocated_mib']:.2f} MiB, reserved {metadata['gpu_peak_reserved_mib']:.2f} MiB, sampled process RSS {metadata['training_peak_process_rss_mib']:.2f} MiB. Historical original coding training was64.994s, with1635.79 MiB allocated VRAM; timing is not a controlled old-versus-new speed comparison because new diagnostics/checkpoint writes and machine state differ. New inference timings for both saved models use batch4, five full-validation passes and first100 singles with CUDA synchronization, including tokenization. CPU RSS includes libraries and process state, not just model memory.",
        f"Environment: {json.dumps(env, ensure_ascii=False)}. No OOM retry or batch/accumulation change occurred. Captured Python warnings: {json.dumps(common.read_json(OUT/'warnings.json'), ensure_ascii=False)}. Pretrained loading may report expected newly initialized classification-head parameters; the original baseline used the same masked-LM-to-classifier initialization. warn_only deterministic kernels permit residual GPU nondeterminism; exact bitwise equality across runs is not guaranteed.",
        "## Observations, interpretation and decision", f"Observed head/tail minus original validation changes: Macro precision {b['macro_precision']-a['macro_precision']:+.6f}; Macro recall {b['macro_recall']-a['macro_recall']:+.6f}; Macro F1 {f1_gain:+.6f}; Medium precision {pb['Medium']['precision']-pa['Medium']['precision']:+.6f}; Medium recall {pb['Medium']['recall']-pa['Medium']['recall']:+.6f}; Hard precision {pb['Hard']['precision']-pa['Hard']['precision']:+.6f}; Hard recall {pb['Hard']['recall']-pa['Hard']['recall']:+.6f}; routing correctness {quality_gain:+.4f} percentage points; total LLM cost ${cost_gain:+.8f}.",
        decision,
        "Possible explanations, not demonstrated causes: the imbalance and limited training sample may dominate the input-policy effect; a generic English encoder may not capture algorithmic difficulty; both policies still discard content; tail information may not help predict the selected models' success; one noisy/stochastic response per LLM/question may give weakly predictable labels. If behavior is similar, this does not prove prefix truncation harmless or establish a universal performance ceiling. If a gain is present, one seed and validation checkpoint selection are insufficient to attribute it conclusively to retained constraints.",
        "## Limitations and next research question", "The resolved validation set has only19 Medium and9 Hard examples. Single-seed training and GPU nondeterminism remain; previous baseline test outcomes motivated this exploratory hypothesis, so it is not a pristine confirmatory study. Validation was used for checkpoint selection and cannot support an unbiased final-generalization claim. Fixed-tier versus actual-cheapest-bill labels and unresolved deployment mismatch are unchanged. Existing SimpleQA/coding original test F1 values are historical evidence, not newly evaluated metrics in this experiment.",
        next_question,
        "## Artifact history and reproduction", "Original EXP-000 and EXP-001 files, global models/results, labels, splits and prior reports are protected with before/after hashes. All new artifacts are isolated here; original SVM remains the reference and the balanced SVM remains a preserved negative result. Registry EXP-002 fields explicitly refer to validation; test_macro_f1 is blank. Report notes receive an append-only factual entry. No DOCX or final selected-model claim is created yet.",
        "Read-only verification: `.venv/Scripts/python.exe scripts/run_exp002.py --verify-only`. The runner refuses an existing experiment ID/directory and has no automatic retry. Configuration/environment/source hashes, checkpoints/tokenizer, epoch logs/predictions, full-validation predictions, per-class metrics, matrices, token-position coverage, routing choices/bills, timings, warnings and protected checksums accompany this report.",
        "STOP after EXP-002. No hyperparameter search, class-weighted DistilBERT, new encoder, relabeling, new SVM experiment, combined modification or final test evaluation was performed."]
    text("experiment_report.md", "\n\n".join(sections))


def append_tracking(registry_before, notes_before, classifications, routing, metadata):
    if common.REGISTRY.read_bytes() != registry_before or common.NOTES.read_bytes() != notes_before:
        raise RuntimeError("Tracking documents changed concurrently; refusing append")
    records = common.read_csv(common.REGISTRY)
    if any(r["experiment_id"] == "EXP-002" for r in records):
        raise RuntimeError("Duplicate EXP-002 registry ID")
    row = {key: "" for key in records[0]}
    row.update({"experiment_id": "EXP-002", "date": DATE, "dataset": "livecodebench", "model": "distilbert",
        "configuration": "EXP-002_distilbert_head_tail/experiment_config.json", "change_from_baseline": "prefix510 -> head255+tail255 only for overlong inputs",
        "random_seed": 42, "validation_macro_f1": classifications[1]["macro_f1"], "test_macro_f1": "",
        "routing_cost": routing[1]["total_cost_usd"], "routing_correctness": routing[1]["correct_answer_rate"], "training_time": metadata["training_seconds"],
        "model_artifact_path": "EXP-002_distilbert_head_tail/" + metadata["selected_checkpoint"],
        "result_artifact_path": "EXP-002_distilbert_head_tail/classification_validation.csv",
        "notes": "VALIDATION ONLY:141 resolved classification/158 routing incl17 unresolved. One3-epoch unweighted-loss run; no test evaluation. Macro Precision/Recall and per-class Precision/Recall/F1 are saved prominently in classification/per_class CSVs. Independent of EXP-001."})
    import csv
    with common.REGISTRY.open("a", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=list(row)).writerow(row)
    pcs = common.read_csv(OUT/"per_class_validation.csv")
    pc = {(r["method"], r["class"]): r for r in pcs}
    paragraphs = ["\n\n## EXP-002 — DistilBERT head-and-tail truncation (7 December 2026)",
        "One independently authorized, controlled validation experiment changed only prefix-only truncation to head255+tail255 for overlong coding requests. Original LLMs, fixed-tier labels, partitions, pretrained revision/tokenizer, seed42, unweighted loss, 3 epochs, lr2e-5, AdamW weight_decay.01, batch4/accumulation4, FP16, 512-token budget, linear decay/clip1 and validation tie rule remained unchanged. EXP-001 SVM weighting was not combined.",
        common.table(completion_table(classifications, [{**r, "precision": float(r["precision"]), "recall": float(r["recall"])} for r in pcs], routing,
            [{**r, "single_request_median_ms": float(r["single_request_median_ms"])} for r in common.read_csv(OUT/"latency_validation.csv")])),
        f"Training completed three epochs in {metadata['training_seconds']:.3f} seconds; selected epoch {metadata['best_epoch']}. Peak allocated GPU memory was {metadata['gpu_peak_allocated_mib']:.2f} MiB, reserved {metadata['gpu_peak_reserved_mib']:.2f} MiB. No OOM retry or configuration change occurred. Macro Precision, Macro Recall, per-class Precision/Recall/F1, support/prediction counts, all required confusion errors, length-stratified behavior and computational overhead are preserved in the experiment report and CSVs. Classification uses 141 resolved validation requests; routing uses 158 including 17 unresolved. Test metrics remain blank and no final test inference/routing occurred.",
        "The observed numbers, limitations, retention decision and single next proposed experiment are in experiments/EXP-002_distilbert_head_tail/experiment_report.md. These are exploratory one-seed validation findings, not final-test results or proof that truncation is the causal reason for prior failures. EXP-000 and EXP-001 evidence is retained unchanged. Stop after EXP-002; no additional experiment is authorized."]
    with common.NOTES.open("a", encoding="utf-8") as f:
        f.write("\n\n".join(paragraphs) + "\n")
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
                raise RuntimeError(f"EXP-002 checksum mismatch: {name}")
        common.verify_protected(manifest["protected_artifacts_sha256"])
        print("PASS: EXP-002 and every protected EXP-000/EXP-001 artifact verified")
        return
    try:
        execute()
    except Exception:
        if OUT.exists() and not (OUT/"manifest.json").exists() and not (OUT/"failure.json").exists():
            js("failure.json", {"traceback": traceback.format_exc(), "policy": "Stopped; no automatic retry or configuration change"})
            text("failure_report.md", "# EXP-002 stopped\n\nAn operation failed. See failure.json. Partial checkpoints/logs remain preserved. No automatic retry, batch change or further experiment is authorized. Test was not evaluated.")
        raise


if __name__ == "__main__":
    main()
