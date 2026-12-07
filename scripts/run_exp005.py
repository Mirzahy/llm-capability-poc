"""EXP-005: exactly six paired-seed fits; seed42 reused; validation only."""
from __future__ import annotations
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import argparse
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
from datetime import datetime, timezone
import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding
import run_exp001 as common
import run_exp004 as prior
from weighted_loss import balanced_weights, weighted_criterion
from fixed_denominator_loss import fixed_criterion, fixed_loss
from exp004_analysis import score_evidence, read_numeric
from exp005_reporting import finalize

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/"results/experiments/EXP-000_baseline"
OUT=BASE.parent/"EXP-005_paired_seed_replication"
NAMES=["Easy","Medium","Hard"]
SEEDS=[7,21,123]
DATE="2026-12-07"
Encoded=prior.Encoded
validation_logits=prior.validation_logits
overall=prior.overall


def isolated(folder,name):
    path=folder/name
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError("Output escapes EXP-005")
    path.parent.mkdir(parents=True,exist_ok=True)
    return path


def write_json(path,obj):
    with path.open("x",encoding="utf-8") as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def write_csv(path,rows):
    import csv
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)


def head_hash(model):
    digest=hashlib.sha256()
    for name,p in sorted(model.state_dict().items()):
        if name.startswith(("classifier.","pre_classifier.")):
            digest.update(name.encode());digest.update(p.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def encoder_hash(model):
    digest=hashlib.sha256()
    for name,p in sorted(model.state_dict().items()):
        if name.startswith('distilbert.'):
            digest.update(name.encode());digest.update(p.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def train_once(training, resolved_validation, tokenizer, revision, device, seed, approach, destination):
    target = lambda name: isolated(destination, name)
    js = lambda name, obj: write_json(target(name), obj)
    csv_out = lambda name, rows: write_csv(target(name), rows)
    # This order mirrors the original train_attempt, including RNG and loader.
    seed_all(seed)
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(Encoded(training, tokenizer, "prefix"), batch_size=4, shuffle=True,
                              generator=generator, collate_fn=collator, num_workers=0)
    val_loader = DataLoader(Encoded(resolved_validation, tokenizer, "prefix"), batch_size=4, shuffle=False,
                            collate_fn=collator, num_workers=0)
    model = AutoModelForSequenceClassification.from_pretrained(revision["model"], revision=revision["revision"], num_labels=3, local_files_only=True)
    model.config.id2label = dict(enumerate(NAMES))
    model.config.label2id = {v: k for k, v in model.config.id2label.items()}
    write_json(destination/"initialization.json", {"seed": seed, "classification_head_sha256": head_hash(model), "encoder_parameters_sha256": encoder_hash(model), "initial_model": revision})
    model.to(device)
    criterion = (weighted_criterion if approach == "A" else fixed_criterion)([r["label"] for r in training], device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=.01)
    write_json(destination/'optimizer_configuration.json',optimizer.defaults)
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
                    loss = criterion(outputs.logits, batch["labels"]) if approach == "A" else fixed_loss(criterion, outputs.logits, batch["labels"])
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
                    print(f"seed {seed} {approach} epoch {epoch+1}: batch {step+1}/{len(train_loader)}", flush=True)
            logits = validation_logits(model, val_loader, device)
            predictions = logits.argmax(axis=1)
            probabilities, groups = score_evidence(destination, f"epochs/epoch-{epoch+1:02d}", f"seed_{seed}_{approach}_epoch_{epoch+1}", resolved_validation, logits)
            values = overall(y_val, predictions)
            result, pcs, cm = common.classify(resolved_validation, predictions, f"seed_{seed}_{approach}_epoch_{epoch+1}")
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
                   "probability_diagnostics": probabilities,
                   "validation_prediction_counts": {name: int((predictions == i).sum()) for i, name in enumerate(NAMES)}}
            logs.append(row)
            js(f"epochs/epoch-{epoch+1:02d}_metrics.json", row)
            js(f"epochs/epoch-{epoch+1:02d}_predictions.json", [{"qid": r["qid"], "partition": "validation", "reference_label": r["label"], "prediction": int(p)} for r, p in zip(resolved_validation, predictions)])
            print(f"seed {seed} {approach} epoch {epoch+1}: precision={values['macro_precision']:.4f}, recall={values['macro_recall']:.4f}, F1={values['macro_f1']:.4f}", flush=True)
    torch.cuda.synchronize()
    duration = time.perf_counter()-start
    metadata = {"training_runs": 1, "epochs_completed": 3, "started_utc": started, "ended_utc": datetime.now(timezone.utc).isoformat(),
        "training_seconds": duration, "best_epoch": best_epoch, "best_validation_macro_f1": best, "selected_checkpoint": best_path.relative_to(destination).as_posix(),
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


def historical_inventory():
    inventory=prior.protected()
    for p in (BASE.parent/'EXP-004_distilbert_fixed_denominator').rglob('*'):
        if p.is_file():
            inventory[p.relative_to(ROOT).as_posix()]=common.sha(p)
    for name in ('scripts/run_exp005.py','scripts/exp005_reporting.py','tests/test_exp005_pairing.py'):
        inventory[name]=common.sha(ROOT/name)
    return inventory


def check_history():
    for item in common.read_json(BASE/'manifest.json')['files']:
        assert common.sha(BASE/item['snapshot_path'])==item['sha256']
    for name,h in common.read_json(BASE/'audit_checksums.json').items():
        assert common.sha(BASE/name)==h
    for folder,field in [('EXP-001_svm_balanced','experiment_artifacts_sha256'),
                         ('EXP-002_distilbert_head_tail','artifacts_sha256'),
                         ('EXP-003_distilbert_weighted_loss','artifacts_sha256'),
                         ('EXP-004_distilbert_fixed_denominator','artifacts_sha256')]:
        directory=BASE.parent/folder
        for name,h in common.read_json(directory/'manifest.json')[field].items():
            assert common.sha(directory/name)==h,(folder,name)
    directory=BASE.parent/'distilbert_training_diagnosis_artifacts'
    seal=common.read_json(directory/'diagnosis_manifest.json')
    assert common.sha(BASE.parent/'distilbert_training_diagnosis.md')==seal['report_sha256']
    for name,h in seal['artifacts_sha256'].items():
        assert common.sha(directory/name)==h,name


def flatten(seed,approach,classification,pcs,routing,latency,metadata,source):
    row={'seed':seed,'approach':approach,'source':source,'best_epoch':metadata['best_epoch']}
    for key in ['accuracy','macro_precision','macro_recall','macro_f1','weighted_f1','hard_to_easy','medium_to_easy',
                'predicted_easy_resolved','predicted_medium_resolved','predicted_hard_resolved',
                'predicted_easy_all','predicted_medium_all','predicted_hard_all']:
        row[key]=classification[key]
    for item in pcs:
        for key in ['precision','recall','f1-score']:
            row[item['class'].lower()+'_'+key.replace('-score','')]=item[key]
    for key in ['correct_n','correct_answer_rate','total_cost_usd','cost_per_correct_usd','savings_vs_strong',
                'correctness_loss_vs_strong_pp','average_cost_usd']:
        row[key]=routing[key]
    row.update(training_seconds=metadata['training_seconds'],
               training_gpu_peak_allocated_mib=metadata['gpu_peak_allocated_mib'],
               training_gpu_peak_reserved_mib=metadata['gpu_peak_reserved_mib'])
    for key in ['single_request_median_ms','single_request_p95_ms','batch_amortized_ms','gpu_peak_allocated_mib','gpu_peak_reserved_mib','process_peak_rss_mib']:
        row['inference_'+key]=latency[key]
    return row


def evaluate_run(folder,seed,approach,training,validation,resolved,tokenizer,revision):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        logs,meta=train_once(training,resolved,tokenizer,revision,torch.device('cuda'),seed,approach,folder)
    write_json(folder/'warnings.json',[{'category':w.category.__name__,'message':str(w.message)} for w in caught])
    checkpoint=folder/meta['selected_checkpoint']
    model=AutoModelForSequenceClassification.from_pretrained(checkpoint,local_files_only=True).to('cuda').eval()
    saved_tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True)
    predictions,latency=prior.benchmark(model,saved_tokenizer,'prefix',validation,torch.device('cuda'))
    loader=DataLoader(Encoded(validation,saved_tokenizer,'prefix',labels=False),batch_size=4,shuffle=False,
                      collate_fn=DataCollatorWithPadding(saved_tokenizer),num_workers=0)
    logits=validation_logits(model,loader,torch.device('cuda'))
    assert np.array_equal(predictions,logits.argmax(axis=1))
    method=f'EXP-005_seed-{seed:03d}_{approach}'
    score_evidence(folder,'selected_all158',method,validation,logits)
    classification,pcs,cm=common.classify(validation,predictions,method)
    assert abs(classification['macro_f1']-meta['best_validation_macro_f1'])<1e-12
    classification.update(hard_to_medium=int(cm[2,1]),easy_to_medium=int(cm[0,1]),easy_to_hard=int(cm[0,2]))
    for p in pcs:
        p['predicted_count_resolved']=classification['predicted_'+p['class'].lower()+'_resolved']
    routing,choices=common.route(validation,predictions,method)
    write_json(folder/'predictions_validation.json',[{'qid':r['qid'],'partition':'validation','reference_label':r['label'],'prediction':int(p)} for r,p in zip(validation,predictions)])
    write_csv(folder/'classification_validation.csv',[classification]);write_csv(folder/'per_class_validation.csv',pcs)
    write_csv(folder/'confusion_validation.csv',[{'true_class':n,**dict(zip(NAMES,map(int,cm[i])))} for i,n in enumerate(NAMES)])
    write_csv(folder/'routing_validation.csv',[routing]);write_csv(folder/'routing_choices_validation.csv',choices)
    write_json(folder/'latency_validation.json',latency)
    row=flatten(seed,approach,classification,pcs,routing,latency,meta,'new EXP-005 fit')
    write_json(folder/'result_summary.json',row)
    del model,loader
    gc.collect();torch.cuda.empty_cache()
    write_json(folder/'manifest.json',{'run_id':method,'training_runs':1,'test_evaluation':False,
        'artifacts_sha256':{p.relative_to(folder).as_posix():common.sha(p) for p in folder.rglob('*') if p.is_file()}})
    print('RUN COMPLETE '+json.dumps(row),flush=True)
    return row,pcs


def reuse_seed42(validation):
    results=[]; all_pcs=[]
    for approach,name,method in [('A','EXP-003_distilbert_weighted_loss','EXP-003_weighted_loss'),
                                 ('B','EXP-004_distilbert_fixed_denominator','EXP-004_fixed_denominator')]:
        historical=BASE.parent/name;folder=OUT/'reused_seed42'/approach;folder.mkdir(parents=True)
        classification=next(r for r in read_numeric(historical/'classification_validation.csv') if r['method']==method)
        pcs=[r for r in read_numeric(historical/'per_class_validation.csv') if r['method']==method]
        routing=next(r for r in read_numeric(historical/'routing_validation.csv') if r['method']==method)
        latency=next(r for r in read_numeric(historical/'latency_validation.csv') if r['method']==method)
        meta=common.read_json(historical/'training_metadata.json')
        predictions=common.read_json(historical/f'predictions_{method}_validation.json')
        assert len(predictions)==len(validation)
        for r,p in zip(validation,predictions):
            assert (r['qid'],r['partition'],r['label'])==(p['qid'],p['partition'],p['reference_label'])
        rebuilt,_,_=common.classify(validation,np.array([p['prediction'] for p in predictions]),method)
        assert rebuilt['macro_f1']==classification['macro_f1']
        rebuilt_route,_=common.route(validation,np.array([p['prediction'] for p in predictions]),method)
        assert rebuilt_route['total_cost_usd']==routing['total_cost_usd']
        row=flatten(42,approach,classification,pcs,routing,latency,meta,'reused '+name)
        references={}
        for file in ['experiment_config.json','training_metadata.json','classification_validation.csv','per_class_validation.csv',
                     'routing_validation.csv','latency_validation.csv',f'predictions_{method}_validation.json',f'confusion_{method}_validation.csv']:
            references[file]={'source':(historical/file).relative_to(ROOT).as_posix(),'sha256':common.sha(historical/file)}
        write_json(folder/'references.json',{'historical_experiment':name,'baseline_refitted':False,
            'checkpoint_path':(historical/meta['selected_checkpoint']).relative_to(ROOT).as_posix(),
            'files':references,'comparability':'same data/labels, pool, model revision, optimizer, selection and seed; timing is historical and instrumentation/machine state differ'})
        write_json(folder/'result_summary.json',row);write_csv(folder/'per_class_validation.csv',pcs)
        write_json(folder/'predictions_validation.json',predictions)
        write_csv(folder/'confusion_validation.csv',common.read_csv(historical/f'confusion_{method}_validation.csv'))
        results.append(row);all_pcs.extend([{'seed':42,'approach':approach,**p} for p in pcs])
    return results,all_pcs


def execute():
    if OUT.exists() or any(r['experiment_id'].startswith('EXP-005') for r in common.read_csv(common.REGISTRY)):
        raise FileExistsError('EXP-005 already exists; refusing overwrite or automatic training retry')
    common.check_versions()
    for name,expected in {'torch':'2.9.1+cu128','transformers':'5.24.0','tokenizers':'0.23.3','safetensors':'0.8.0'}.items():
        assert importlib.metadata.version(name)==expected,(name,expected)
    assert torch.cuda.is_available() and '3050' in torch.cuda.get_device_name(0)
    torch.set_num_threads(4)
    check_history();before=historical_inventory()
    parent=common.read_json(BASE.parent/'EXP-004_distilbert_fixed_denominator/experiment_config.json')
    other=common.read_json(BASE.parent/'EXP-003_distilbert_weighted_loss/experiment_config.json')
    data=BASE/'evidence/data/processed/livecodebench.json'
    rows=[r for r in common.read_json(data) if r['partition'] in ('train','validation')]
    training=[r for r in rows if r['partition']=='train' and r['label']>=0]
    validation=[r for r in rows if r['partition']=='validation'];resolved=[r for r in validation if r['label']>=0]
    assert (len(training),len(validation),len(resolved))==(674,158,141)
    assert np.bincount([r['label'] for r in training]).tolist()==[493,111,70]
    assert not {r['group'] for r in training}&{r['group'] for r in validation}
    splits=common.read_json(BASE/'evidence/data/processed/livecodebench_splits.json')
    for r in rows:
        assert splits[r['qid']]=={'partition':r['partition'],'group':r['group']}
    for key,value in [('data_sha256',common.sha(data)),('split_ids_sha256',common.sha(BASE/'evidence/data/processed/livecodebench_splits.json')),
                      ('training_text_label_hash',common.canonical_hash([{k:r[k] for k in ('qid','text','label')} for r in training])),
                      ('validation_text_label_hash',common.canonical_hash([{k:r[k] for k in ('qid','text','label')} for r in validation]))]:
        assert parent[key]==other[key]==value,key
    weights=balanced_weights(r['label'] for r in training)
    assert weights==parent['balanced_weights_float64']==other['balanced_weights_float64']
    revision=parent['initial_model']
    tokenizer=AutoTokenizer.from_pretrained(revision['model'],revision=revision['revision'],local_files_only=True)
    original=AutoTokenizer.from_pretrained(BASE/'evidence/models/livecodebench/distilbert',local_files_only=True)
    for r in rows:
        assert tokenizer(r['text'],truncation=True,max_length=512)==original(r['text'],truncation=True,max_length=512)
    registry_before=common.REGISTRY.read_bytes();notes_before=common.NOTES.read_bytes()
    OUT.mkdir(parents=True);(OUT/'tracking_before').mkdir()
    (OUT/'tracking_before/experiment_registry.csv').write_bytes(registry_before)
    (OUT/'tracking_before/report_notes.md').write_bytes(notes_before)
    write_json(OUT/'protected_before.json',before)
    env={'date':DATE,'python':platform.python_version(),'platform':platform.platform(),'gpu':torch.cuda.get_device_name(0),
         'torch_cuda':torch.version.cuda,'total_gpu_memory_mib':torch.cuda.get_device_properties(0).total_memory/2**20,
         'dependencies':{n:importlib.metadata.version(n) for n in ['numpy','scikit-learn','torch','transformers','tokenizers','safetensors']},
         'nvidia_smi':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total,memory.free','--format=csv'],text=True),
         'determinism':'matched seed for Python/NumPy/Torch/CUDA/train DataLoader; cudnn benchmark=False; deterministic algorithms warn_only; residual GPU nondeterminism permitted'}
    write_json(OUT/'environment.json',env)
    keys=parent['unchanged_parent_fields_verified']
    shared={k:parent[k] for k in keys if k not in ['seed','data_loader_shuffle']}
    for k in shared:
        assert parent[k]==other[k],k
    shared.update(training_class_counts={n:int(sum(r['label']==i for r in training)) for i,n in enumerate(NAMES)},
                  class_weight_order=NAMES,gradient_checkpointing=False,effective_batch_size=16,
                  num_labels=3,weight_formula='N/(3*count_i), resolved training labels only')
    sources={n:common.sha(ROOT/n) for n in ['scripts/run_exp005.py','scripts/exp005_reporting.py','scripts/run_exp003.py','scripts/run_exp004.py',
        'scripts/run_exp001.py','scripts/weighted_loss.py','scripts/fixed_denominator_loss.py','scripts/exp004_analysis.py','tests/test_exp005_pairing.py']}
    plan={'experiment_id':'EXP-005','date':DATE,'new_training_seeds':SEEDS,'reused_seed':42,'new_fit_count':6,'epochs_each':3,
          'approach_A':'EXP-003: weighted CE reduction=mean; sum weighted NLL / sum target weights',
          'approach_B':'EXP-004: weighted CE reduction=none then mean; sum weighted NLL / actual microbatch count',
          'unchanged_settings':shared,'source_hashes':sources,'fit_order':[[s,a] for s in SEEDS for a in ['A','B']],
          'evaluation':'141 resolved validation classification,158 complete validation routing; test prohibited',
          'aggregation':'mean/sample SD(ddof=1)/min/max/range by approach; B-A matched differences; all4 seeds and new3 seeds separately',
          'initialization':'fresh original pinned pretrained checkpoint for each run, all RNG reset to paired seed; never load fine-tuned weights as initial model',
          'failure_policy':'stop without retry, substitution or altered configuration; retain partial evidence',
          'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
          'git_worktree':subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True),
          'created_before_training_utc':datetime.now(timezone.utc).isoformat()}
    write_json(OUT/'experiment_config.json',plan)
    write_json(OUT/'split_ids_used.json',{'training_resolved':[r['qid'] for r in training],'validation_all':[r['qid'] for r in validation]})
    initial_encoders=[]
    for seed in SEEDS:
        for approach in ['A','B']:
            folder=OUT/'runs'/f'seed-{seed:03d}'/('A_weighted_mean' if approach=='A' else 'B_fixed_denominator')
            folder.mkdir(parents=True)
            write_json(folder/'experiment_config.json',{'experiment_id':'EXP-005','run_id':f'EXP-005_seed-{seed:03d}_{approach}',
                'date':DATE,'seed':seed,'approach':approach,'parent':'EXP-003' if approach=='A' else 'EXP-004',
                **shared,'data_loader_shuffle':f'train True with independent torch.Generator seed{seed}; validation False',
                'loss':plan['approach_'+approach],'source_hashes':sources,'output_directory':folder.relative_to(ROOT).as_posix(),
                'fresh_pretrained_initialization':True,'test_evaluation':False})
            write_json(folder/'environment.json',env)
    results,pcs=reuse_seed42(validation)
    print('Preflight passed: prior artifacts sealed; six isolated configs saved; seed42 reused. Starting six fits in fixed paired order.',flush=True)
    for seed in SEEDS:
        pair=[]
        for approach in ['A','B']:
            folder=OUT/'runs'/f'seed-{seed:03d}'/('A_weighted_mean' if approach=='A' else 'B_fixed_denominator')
            print(f'START seed {seed}, approach {approach}; original pretrained initialization',flush=True)
            row,perclass=evaluate_run(folder,seed,approach,training,validation,resolved,tokenizer,revision)
            results.append(row);pcs.extend([{'seed':seed,'approach':approach,**p} for p in perclass])
            pair.append(common.read_json(folder/'initialization.json')['classification_head_sha256'])
            initial_encoders.append(common.read_json(folder/'initialization.json')['encoder_parameters_sha256'])
        assert pair[0]==pair[1],f'Mismatched initial classification heads for seed {seed}'
        write_json(OUT/f'pair_seed-{seed:03d}_verification.json',{'seed':seed,'initial_head_A_sha256':pair[0],
            'initial_head_B_sha256':pair[1],'matched':True,'same_training_data_order_seed':True,'fresh_initialization_both':True})
    assert len(set(initial_encoders))==1,'Original pretrained encoder differs across runs'
    write_json(OUT/'all_initial_encoders_verification.json',{'matched_across_six_runs':True,'encoder_parameters_sha256':initial_encoders[0]})
    results.sort(key=lambda r:(r['seed'],r['approach']))
    write_csv(OUT/'individual_results.csv',results);write_csv(OUT/'per_class_all_seeds.csv',pcs)
    strong,choices=common.route(validation,np.full(len(validation),2,int),'always_strong')
    write_json(OUT/'always_strong_validation.json',strong);write_csv(OUT/'routing_choices_always_strong_validation.csv',choices)
    finalize(ROOT,OUT,results,pcs,plan,env)
    common.verify_protected(before)
    assert common.REGISTRY.read_bytes()==registry_before and common.NOTES.read_bytes()==notes_before
    import csv
    existing=common.read_csv(common.REGISTRY)
    with common.REGISTRY.open('a',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(existing[0]))
        for r in results:
            if r['seed']==42:
                continue
            folder=OUT/'runs'/f"seed-{r['seed']:03d}"/('A_weighted_mean' if r['approach']=='A' else 'B_fixed_denominator')
            meta=common.read_json(folder/'training_metadata.json')
            row={k:'' for k in existing[0]};prefix=folder.relative_to(BASE.parent).as_posix()
            row.update(experiment_id=f"EXP-005_seed-{r['seed']:03d}_{r['approach']}",date=DATE,dataset='livecodebench',model='distilbert',
                configuration=prefix+'/experiment_config.json',change_from_baseline='EXP-005 paired replication; '+plan['approach_'+r['approach']],
                random_seed=r['seed'],validation_macro_f1=r['macro_f1'],test_macro_f1='',routing_cost=r['total_cost_usd'],
                routing_correctness=r['correct_answer_rate'],training_time=r['training_seconds'],
                model_artifact_path=prefix+'/'+meta['selected_checkpoint'],result_artifact_path=prefix+'/classification_validation.csv',
                notes='Parent EXP-005; VALIDATION ONLY 141 classification/158 routing incl17 unresolved. One three-epoch fit. Seed42 references reused, not retrained. No tuning/test evaluation.')
            writer.writerow(row)
    with common.NOTES.open('a',encoding='utf-8') as f:
        f.write((OUT/'report_notes_append.md').read_text(encoding='utf-8'))
    assert common.REGISTRY.read_bytes().startswith(registry_before) and common.NOTES.read_bytes().startswith(notes_before)
    common.verify_protected(before)
    write_json(OUT/'manifest.json',{'experiment_id':'EXP-005','new_training_runs':6,'reused_seed42_runs':2,'test_evaluation':False,
        'protected_artifacts_sha256':before,'protected_unchanged':True,
        'artifacts_sha256':{p.relative_to(OUT).as_posix():common.sha(p) for p in OUT.rglob('*') if p.is_file()},
        'registry_before_sha256':hashlib.sha256(registry_before).hexdigest(),'registry_after_sha256':common.sha(common.REGISTRY),
        'notes_before_sha256':hashlib.sha256(notes_before).hexdigest(),'notes_after_sha256':common.sha(common.NOTES)})
    print('EXP-005 COMPLETE: six fits, two reused seed42 records, all prior evidence intact, validation only. STOP.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
    if args.verify_only:
        manifest=common.read_json(OUT/'manifest.json')
        for name,h in manifest['artifacts_sha256'].items():
            assert common.sha(OUT/name)==h,name
        common.verify_protected(manifest['protected_artifacts_sha256'])
        print('PASS: EXP-005 and all protected historical artifacts verified; no training or inference.')
        return
    try:
        execute()
    except Exception:
        if OUT.exists() and not (OUT/'manifest.json').exists() and not (OUT/'failure.json').exists():
            write_json(OUT/'failure.json',{'traceback':traceback.format_exc(),'policy':'Stopped; no automatic retry or configuration change; partial results retained'})
        raise


if __name__=='__main__':
    main()

