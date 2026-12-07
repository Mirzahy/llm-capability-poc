"""Read-only checkpoint diagnosis: resolved validation only; no fitting or thresholds."""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import csv
import gc
import itertools
import json
import math
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

import run_exp001 as common
from capability_poc.truncation import encode_head_tail

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'results/experiments/EXP-000_baseline'
OUT = ROOT/'results/experiments/distilbert_training_diagnosis_artifacts'
NAMES = ['Easy', 'Medium', 'Hard']


def js(name, obj):
    with (OUT/name).open('x', encoding='utf-8') as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def csv_out(name, rows):
    with (OUT/name).open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def batch_weight_audit(counts, weights):
    """Exact expectation over a uniformly drawn batch of four, without replacement."""
    expected = np.zeros(3)
    all_easy_probability = None
    for a in range(5):
        for b in range(5-a):
            c = 4-a-b
            n = np.array([a,b,c])
            probability = math.prod(math.comb(int(count), int(k)) for count,k in zip(counts,n))/math.comb(sum(counts),4)
            mass = n*weights
            expected += probability*mass/mass.sum()
            if a == 4:
                all_easy_probability = probability
    return {'counts':counts, 'weights':weights.tolist(), 'physical_batch_size':4,
            'expected_normalized_target_weight_mass':expected.tolist(),
            'all_Easy_batch_probability':all_easy_probability,
            'interpretation':'Analytical coefficient mass, not measured gradient influence; constant-logit cross-entropy optimum under random microbatches has these probabilities. Accumulating four separately normalized losses does not normalize jointly over 16 requests.'}


def execute():
    if OUT.exists():
        raise FileExistsError('Diagnosis outputs already exist; refusing overwrite')
    if not torch.cuda.is_available():
        raise RuntimeError('Expected baseline CUDA device unavailable')
    torch.set_num_threads(4)
    protected = common.protected_inventory()
    for directory in ['EXP-001_svm_balanced','EXP-002_distilbert_head_tail','EXP-003_distilbert_weighted_loss']:
        for p in (BASE.parent/directory).rglob('*'):
            if p.is_file():
                protected[p.relative_to(ROOT).as_posix()] = common.sha(p)
    protected['results/experiments/experiment_registry.csv'] = common.sha(common.REGISTRY)
    # Verify prior seals as well as recording current before/after checksums.
    for record in common.read_json(BASE/'manifest.json')['files']:
        assert common.sha(BASE/record['snapshot_path']) == record['sha256']
    for directory, field in [('EXP-001_svm_balanced','experiment_artifacts_sha256'),
                             ('EXP-002_distilbert_head_tail','artifacts_sha256'),
                             ('EXP-003_distilbert_weighted_loss','artifacts_sha256')]:
        folder=BASE.parent/directory
        for name, expected in common.read_json(folder/'manifest.json')[field].items():
            assert common.sha(folder/name) == expected, name
    rows = [r for r in common.read_json(BASE/'evidence/data/processed/livecodebench.json')
            if r['partition']=='validation' and r['label']>=0]
    common.validation_guard(rows)
    y=np.array([r['label'] for r in rows])
    assert len(rows)==141 and np.bincount(y).tolist()==[113,19,9]
    OUT.mkdir()
    js('protected_before.json',protected)
    (OUT/'report_notes_before.md').write_bytes(common.NOTES.read_bytes())
    config=common.read_json(BASE.parent/'EXP-003_distilbert_weighted_loss/experiment_config.json')
    counts=[config['training_class_counts'][n] for n in NAMES]
    weights=np.array(config['balanced_weights_float64'])
    js('microbatch_weight_normalization.json',batch_weight_audit(counts,weights))
    js('protocol.json',{'scope':'141 resolved validation requests only; no train/test inference, fitting, threshold changes, or model writes',
       'date':'2026-12-07','source_hash':common.sha(Path(__file__)),
       'validation_ids':[r['qid'] for r in rows], 'class_order':NAMES,
       'inference':'eval(), inference_mode(), FP32, CUDA, batch4, original dynamic padding; original input policy for each checkpoint',
       'metrics':'Descriptive probability/logit summaries, AUC ranks, NLL/Brier, representation/head diagnostics; no calibration or trained probe',
       'versions':{'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0)}})
    specifications=[('EXP-000',BASE/'evidence/models/livecodebench/distilbert','prefix',
                     BASE.parent/'EXP-002_distilbert_head_tail/predictions_EXP-000_prefix_validation.json'),
                    ('EXP-002',BASE.parent/'EXP-002_distilbert_head_tail/models/epoch-01','head_tail',
                     BASE.parent/'EXP-002_distilbert_head_tail/predictions_EXP-002_head_tail_validation.json'),
                    ('EXP-003',BASE.parent/'EXP-003_distilbert_weighted_loss/models/epoch-01','prefix',
                     BASE.parent/'EXP-003_distilbert_weighted_loss/predictions_EXP-003_weighted_loss_validation.json')]
    summary=[]; grouped=[]; ranking=[]; head=[]; per_question=[]; bundles={}
    prior=np.array(counts)/sum(counts)
    ref_nll=float(-np.log(prior[y]).mean())
    ref_brier=float(np.mean(np.sum((prior-np.eye(3)[y])**2,axis=1)))
    for name,path,policy,saved_path in specifications:
        tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        model=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True).to('cuda').eval()
        assert model.config.id2label==dict(enumerate(NAMES))
        values=[encode_head_tail(tokenizer,r['text']) if policy=='head_tail' else tokenizer(r['text'],truncation=True,max_length=512) for r in rows]
        loader=DataLoader(values,batch_size=4,shuffle=False,collate_fn=DataCollatorWithPadding(tokenizer),num_workers=0)
        hidden=[]; cls=[]; logits=[]
        hooks=[model.classifier.register_forward_pre_hook(lambda module,args:hidden.append(args[0].detach().cpu().numpy())),
               model.pre_classifier.register_forward_pre_hook(lambda module,args:cls.append(args[0].detach().cpu().numpy()))]
        with torch.inference_mode():
            for batch in loader:
                logits.append(model(**{k:v.to('cuda') for k,v in batch.items()}).logits.cpu().numpy())
        for hook in hooks:
            hook.remove()
        z=np.concatenate(logits).astype(np.float64); h=np.concatenate(hidden).astype(np.float64); raw=np.concatenate(cls).astype(np.float64)
        probability=np.exp(z-z.max(axis=1,keepdims=True)); probability/=probability.sum(axis=1,keepdims=True)
        pred=z.argmax(axis=1)
        saved={r['qid']:r for r in common.read_json(saved_path)}
        assert all(saved[r['qid']]['reference_label']==r['label'] and saved[r['qid']]['prediction']==int(p) for r,p in zip(rows,pred))
        w=model.classifier.weight.detach().cpu().numpy().astype(np.float64)
        b=model.classifier.bias.detach().cpu().numpy().astype(np.float64)
        reconstructed=h@w.T+b
        residual=float(abs(reconstructed-z).max())
        assert residual<1e-5
        entropy=-np.sum(probability*np.log(probability),axis=1)
        p_std=probability.std(axis=0)
        row={'checkpoint':name,'n':len(rows),'predicted_Easy':int((pred==0).sum()),'predicted_Medium':int((pred==1).sum()),'predicted_Hard':int((pred==2).sum()),
             **{f'mean_p_{n}':float(probability[:,i].mean()) for i,n in enumerate(NAMES)},
             **{f'std_p_{n}':float(p_std[i]) for i,n in enumerate(NAMES)},
             'min_p_Easy':float(probability[:,0].min()),'max_p_Easy':float(probability[:,0].max()),
             'minority_mass_mean':float((probability[:,1]+probability[:,2]).mean()),
             'entropy_mean_nats':float(entropy.mean()),'mean_top_two_margin':float(np.sort(probability,axis=1)[:,-1].mean()-np.sort(probability,axis=1)[:,-2].mean()),
             'NLL':float(-np.log(probability[np.arange(len(y)),y]).mean()),
             'Brier_multiclass_sum':float(((probability-np.eye(3)[y])**2).sum(axis=1).mean()),
             'training_prior_NLL':ref_nll,'training_prior_Brier':ref_brier,
             'mean_probability_constant_NLL_descriptive':float(-np.log(probability.mean(axis=0)[y]).mean())}
        summary.append(row)
        for i,n in enumerate(NAMES):
            mask=y==i
            grouped.append({'checkpoint':name,'actual_class':n,'n':int(mask.sum()),
                **{f'mean_p_{nn}':float(probability[mask,j].mean()) for j,nn in enumerate(NAMES)},
                **{f'mean_logit_{nn}':float(z[mask,j].mean()) for j,nn in enumerate(NAMES)},
                'mean_Easy_minus_Medium_logit':float((z[mask,0]-z[mask,1]).mean()),
                'mean_Easy_minus_Hard_logit':float((z[mask,0]-z[mask,2]).mean())})
            target=(y==i).astype(int)
            auc=float(roc_auc_score(target,probability[:,i]))
            rng=np.random.default_rng(42)
            null=np.array([roc_auc_score(rng.permutation(target),probability[:,i]) for _ in range(1000)])
            ranking.append({'checkpoint':name,'class':n,'positive_n':int(mask.sum()),'OVR_probability_AUC':auc,
                'permutation_p_two_sided_unadjusted':float((1+(abs(null-.5)>=abs(auc-.5)).sum())/1001),
                'minority_vs_Easy_logit_difference_AUC':float(roc_auc_score((y[(y==i)|(y==0)]==i).astype(int),(z[:,i]-z[:,0])[(y==i)|(y==0)])) if i else None})
        h_mean=h.mean(axis=0); centered=h-h_mean
        head.append({'checkpoint':name,'classifier_bias':b.tolist(),'classifier_weight_row_L2':np.linalg.norm(w,axis=1).tolist(),
          'mean_feature_logits':(h_mean@w.T+b).tolist(), 'per_logit_std':z.std(axis=0).tolist(),
          'centered_logit_difference_std_vs_Easy':[float((z[:,i]-z[:,0]).std()) for i in range(3)],
          'bias_only_winner':NAMES[b.argmax()], 'logits_reconstruction_max_abs_error':residual,
          'classifier_input_rms_centered_L2':float(np.sqrt(np.mean(np.sum(centered**2,axis=1)))),
          'classifier_input_mean_L2':float(np.linalg.norm(h_mean)),
          'classifier_input_centered_energy_fraction':float((centered**2).sum()/(h**2).sum()),
          'encoder_CLS_centered_energy_fraction':float(((raw-raw.mean(axis=0))**2).sum()/(raw**2).sum()),
          'head_representation_class_centroid_distances':{NAMES[i]+'-'+NAMES[j]:float(np.linalg.norm(h[y==i].mean(axis=0)-h[y==j].mean(axis=0))) for i,j in itertools.combinations(range(3),2)}})
        for index,r in enumerate(rows):
            per_question.append({'checkpoint':name,'qid':r['qid'],'partition':'validation','reference_label':r['label'],'prediction':int(pred[index]),
                **{f'logit_{n}':float(z[index,i]) for i,n in enumerate(NAMES)},
                **{f'p_{n}':float(probability[index,i]) for i,n in enumerate(NAMES)},
                'entropy_nats':float(entropy[index]),'Easy_minus_Medium_logit':float(z[index,0]-z[index,1]),'Easy_minus_Hard_logit':float(z[index,0]-z[index,2])})
        bundles[name]=(probability.copy(),z.copy())
        print(json.dumps(row),flush=True)
        del model,hidden,cls,logits,h,raw
        gc.collect(); torch.cuda.empty_cache()
    csv_out('probability_summary.csv',summary)
    csv_out('probabilities_by_actual_class.csv',grouped)
    csv_out('rank_discrimination.csv',ranking)
    csv_out('validation_logits_probabilities.csv',per_question)
    js('classification_head_diagnostics.json',head)
    js('summary.json',{'summary':summary,'grouped':grouped,'ranking':ranking,'head':head})
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,3,figsize=(12,10))
    for row,(name,(p,z)) in enumerate(bundles.items()):
        for i,n in enumerate(NAMES):
            ax=axes[row,i]
            ax.boxplot([p[y==j,i] for j in range(3)],tick_labels=NAMES,showfliers=True)
            ax.set(title=name+': P('+n+')',xlabel='Actual class',ylabel='Probability')
    fig.tight_layout(); fig.savefig(OUT/'probability_distributions.png',dpi=160); plt.close(fig)
    common.verify_protected(protected)
    js('inference_manifest.json',{'scope':'validation-only checkpoint diagnosis, not EXP-004','test_evaluation':False,'training_runs':0,
       'protected_sha256':protected,'protected_unchanged':True,
       'artifacts_sha256':{p.name:common.sha(p) for p in OUT.iterdir() if p.is_file()}})
    print('PASS: validation predictions reproduce all saved checkpoints; prior experiments unchanged; no training/test inference.',flush=True)


if __name__=='__main__':
    execute()
