"""Small-memory DistilBERT training with explicit validation-only selection."""
from __future__ import annotations

import gc
import json
import math
import os
import platform
import random
import subprocess
import time
import urllib.request

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
from sklearn.metrics import f1_score

from .data import ROOT, DATA, RESULTS, DATASETS, save_json, sha256
from .experiments import MemoryMonitor, config, examples, subset


def seed_all(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def environment():
    info = {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
            "torch_cuda_build": torch.version.cuda, "cuda_available": torch.cuda.is_available(),
            "logical_cpus": os.cpu_count(), "determinism": "Seed 42, deterministic algorithms warn_only; hardware/version changes can alter results."}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info.update(gpu=p.name, gpu_total_mib=p.total_memory/2**20, compute_capability=list(torch.cuda.get_device_capability(0)))
    try:
        info["nvidia_smi"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"], text=True)
    except (OSError, subprocess.CalledProcessError) as e:
        info["nvidia_smi"] = str(e)
    save_json(RESULTS / "environment.json", info)
    return info


def model_revision():
    path = DATA / "distilbert_revision.json"
    if not path.exists():
        url = "https://huggingface.co/api/models/distilbert/distilbert-base-uncased"
        save_json(path, {"model": "distilbert/distilbert-base-uncased", "revision": "12040accade4e8a0f71eabdb258fecc2e7e948be", "source": url})
    return json.loads(path.read_text(encoding="utf-8"))


class EncodedRequests(Dataset):
    def __init__(self, rows, tokenizer, max_length):
        self.encodings = tokenizer([r["text"] for r in rows], truncation=True, max_length=max_length)
        self.labels = [r["label"] for r in rows]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        return {**{k: v[i] for k, v in self.encodings.items()}, "labels": self.labels[i]}


def length_analysis(ds, rows, tokenizer):
    lengths = np.array([len(ids) for ids in tokenizer([r["text"] for r in rows], truncation=False, verbose=False)["input_ids"]])
    records = []
    for part in ("all", "train", "validation", "test"):
        mask = np.ones(len(rows), bool) if part == "all" else np.array([r["partition"] == part for r in rows])
        values = lengths[mask]
        records.append({"dataset": ds, "partition": part, "n": len(values), "median": float(np.median(values)),
                        "p90": float(np.quantile(values, .9)), "p95": float(np.quantile(values, .95)), "max": int(values.max()),
                        **{f"truncated_at_{n}": float((values > n).mean()) for n in (128, 256, 512)}})
    # Fixed policy: shortest supported length retaining >=95% of TRAIN requests;
    # cap at 512. Test length distributions are descriptive, never used to select.
    training = lengths[[r["partition"] == "train" for r in rows]]
    selected = next((n for n in (128, 256, 512) if (training > n).mean() <= .05), 512)
    path = RESULTS / f"token_lengths_{ds}.csv"
    pd.DataFrame(records).to_csv(path, index=False)
    save_json(RESULTS / f"sequence_length_{ds}.json", {"selected_max_length": selected,
              "selection": "Shortest of 128/256/512 with <=5% training truncation, otherwise 512. Fixed before training.",
              "coding_limitation": "At 512, longer requests retain only the beginning. Full statements remain in the classical input. Any remaining truncation is a material neural-model limitation, not silently discarded."})
    print(f"{ds}: sequence length {selected}; train truncation {float((training > selected).mean()):.1%}", flush=True)
    return selected


def validation_predict(model, loader, device):
    model.eval()
    preds, truth = [], []
    with torch.inference_mode():
        for batch in loader:
            truth.extend(batch.pop("labels").tolist())
            inputs = {k: v.to(device) for k, v in batch.items()}
            preds.extend(model(**inputs).logits.argmax(-1).cpu().tolist())
    return f1_score(truth, preds, labels=[0, 1, 2], average="macro", zero_division=0)


def train_attempt(ds, rows, tokenizer, revision, max_length, device, physical_batch, checkpointing):
    seed_all()
    cfg = config()["distilbert"]
    accumulation = max(1, 16 // physical_batch)
    tr, va = subset(rows, "train"), subset(rows, "validation")
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if device.type == "cuda" else None)
    generator = torch.Generator().manual_seed(42)
    train_loader = DataLoader(EncodedRequests(tr, tokenizer, max_length), batch_size=physical_batch,
                              shuffle=True, generator=generator, collate_fn=collator, num_workers=0)
    val_loader = DataLoader(EncodedRequests(va, tokenizer, max_length), batch_size=physical_batch,
                            shuffle=False, collate_fn=collator, num_workers=0)
    model = AutoModelForSequenceClassification.from_pretrained(revision["model"], revision=revision["revision"], num_labels=3)
    model.config.id2label = {0: "Easy", 1: "Medium", 2: "Hard"}
    model.config.label2id = {v: k for k, v in model.config.id2label.items()}
    if checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=.01)
    updates = math.ceil(len(train_loader)/accumulation)*cfg["epochs"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0, 1-step/updates))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    destination = ROOT / "models" / ds / "distilbert"
    destination.mkdir(parents=True, exist_ok=True)
    logs, best = [], -1
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    with MemoryMonitor() as memory:
        for epoch in range(cfg["epochs"]):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            epoch_start = time.perf_counter()
            for step, batch in enumerate(train_loader):
                batch = {k: v.to(device) for k, v in batch.items()}
                # Scale the final short accumulation window by its true size.
                window_start = (step // accumulation)*accumulation
                window_size = min(accumulation, len(train_loader)-window_start)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                    loss = model(**batch).loss
                losses.append(float(loss.detach().cpu()))
                scaler.scale(loss/window_size).backward()
                if (step+1) % accumulation == 0 or step+1 == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if (step+1) % 100 == 0:
                    print(f"{ds} epoch {epoch+1}: batch {step+1}/{len(train_loader)}", flush=True)
            score = validation_predict(model, val_loader, device)
            row = {"epoch": epoch+1, "mean_train_loss": float(np.mean(losses)), "validation_macro_f1": float(score),
                   "epoch_seconds": time.perf_counter()-epoch_start}
            logs.append(row)
            if score > best:
                best, best_epoch = score, epoch+1
                model.save_pretrained(destination, safe_serialization=True)
                tokenizer.save_pretrained(destination)
            save_json(RESULTS / f"training_log_{ds}_distilbert.json", logs)
            print(f"{ds} epoch {epoch+1}: validation macro F1 {score:.4f}; {row['epoch_seconds']:.1f}s", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
    duration = time.perf_counter()-start
    metadata = {"dataset": ds, "method": "distilbert", "training_seconds": duration,
                "training_peak_rss_mib": memory.peak/2**20, "training_rss_delta_mib": max(0, memory.peak-memory.base)/2**20,
                "serialized_bytes": sum(p.stat().st_size for p in destination.iterdir() if p.is_file()),
                "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated()/2**20 if device.type == "cuda" else None,
                "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved()/2**20 if device.type == "cuda" else None,
                "device": str(device), "physical_batch": physical_batch, "gradient_accumulation": accumulation,
                "effective_batch": physical_batch*accumulation, "fp16": device.type == "cuda", "gradient_checkpointing": checkpointing,
                "max_length": max_length, "best_epoch": best_epoch, "validation_macro_f1": best,
                "initial_model": revision, "epochs": cfg["epochs"], "learning_rate": cfg["learning_rate"],
                "optimizer": "AdamW, weight_decay=.01; linear decay, no warmup; grad clip=1",
                "artifacts": {p.name: sha256(p) for p in destination.iterdir() if p.is_file()}}
    save_json(destination.parent / "distilbert_metadata.json", metadata)
    del optimizer, scheduler, model, train_loader, val_loader
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return metadata


def train_neural():
    environment()
    torch.set_num_threads(4)
    revision = model_revision()
    tokenizer = AutoTokenizer.from_pretrained(revision["model"], revision=revision["revision"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for ds in DATASETS:
        rows = examples(ds)
        max_length = length_analysis(ds, rows, tokenizer)
        failures = []
        for batch, checkpointing in ((4, False), (2, True), (1, True)):
            try:
                result = train_attempt(ds, rows, tokenizer, revision, max_length, device, batch, checkpointing)
                save_json(RESULTS / f"distilbert_status_{ds}.json", {"status": "complete", "metadata": result, "oom_retries": failures})
                break
            except torch.cuda.OutOfMemoryError as e:
                failures.append({"physical_batch": batch, "checkpointing": checkpointing, "error": str(e)})
                gc.collect()
                torch.cuda.empty_cache()
                save_json(RESULTS / f"distilbert_status_{ds}.json", {"status": "retrying", "oom_retries": failures})
        else:
            raise RuntimeError(f"{ds}: GPU OOM at batch size 1; retry with CUDA_VISIBLE_DEVICES=-1 for CPU fallback")


def load_predictor(path):
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    tokenizer = AutoTokenizer.from_pretrained(path)
    metadata = json.loads((path.parent / "distilbert_metadata.json").read_text(encoding="utf-8"))
    max_length, batch_size = metadata["max_length"], min(4, metadata["physical_batch"])

    def predict(texts):
        preds = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = tokenizer(texts[start:start+batch_size], padding=True, truncation=True, max_length=max_length, return_tensors="pt")
                batch = {k: v.to(device) for k, v in batch.items()}
                preds.extend(model(**batch).logits.argmax(-1).cpu().tolist())
        return np.array(preds)
    synchronize = torch.cuda.synchronize if device.type == "cuda" else lambda: None
    return predict, synchronize
