"""EXP-006: calibration-only binned decision rules; frozen classifiers; no training."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('HF_HUB_OFFLINE','1')
import argparse
from collections import Counter
from datetime import datetime,timezone
import gc
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import time
import traceback
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification,AutoTokenizer
import run_exp001 as common
import run_exp004 as frozen
import run_exp005 as history
from exp004_analysis import read_numeric
from exp006_policies import fixed_split,fit_success_table,success_estimates,decide,nondominated,POLICIES,LAMBDAS,SALT
from exp006_reporting import finalize

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'results/experiments/EXP-000_baseline'
OUT=BASE.parent/'EXP-006_routing_decision_rules'
SEEDS=[7,21,42,123]
NAMES=['Easy','Medium','Hard']
REFERENCES={'always_small':0,'always_medium':1,'always_strong':2}
DATE='2026-12-07'


def now():return datetime.now(timezone.utc).isoformat()


def target(name):
    p=OUT/name
    if not p.resolve().is_relative_to(OUT.resolve()):raise ValueError('Output escapes EXP-006')
    p.parent.mkdir(parents=True,exist_ok=True)
    return p


def js(name,value):
    with target(name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)


def csv_out(name,rows):
    import csv
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with target(name).open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def protected():
    before=history.historical_inventory()
    for p in (BASE.parent/'EXP-005_paired_seed_replication').rglob('*'):
        if p.is_file():before[p.relative_to(ROOT).as_posix()]=common.sha(p)
    for n in ['scripts/run_exp006.py','scripts/exp006_policies.py','scripts/exp006_reporting.py','tests/test_exp006_policies.py']:
        before[n]=common.sha(ROOT/n)
    return before


def softmax(z):
    z=np.asarray(z,float);e=np.exp(z-z.max(axis=1,keepdims=True));return e/e.sum(axis=1,keepdims=True)


def decision_benchmark(z,policy,params):
    def predict(values):return decide(softmax(values),policy,params)
    predict(z[:4]);batches=[];singles=[]
    for _ in range(1000):
        start=time.perf_counter_ns();predict(z);batches.append((time.perf_counter_ns()-start)/1000/len(z))
    for values in z:
        for _ in range(3):
            start=time.perf_counter_ns();predict(values[None,:]);singles.append((time.perf_counter_ns()-start)/1000)
    return {'policy':policy,'requests':len(z),'batch_repetitions':1000,'single_repetitions_per_question':3,
        'softmax_and_rule_single_median_us':float(np.median(singles)),
        'softmax_and_rule_single_p95_us':float(np.quantile(singles,.95)),
        'softmax_and_rule_batch_amortized_us':float(np.median(batches)),
        'protocol':'CPU float64 softmax from stored logits plus decision, parameter lookup and input checks; no model/API inference; 1000 batch passes and3 single passes/question'}


def evaluate(rows,choices,seed,policy,subset_ids):
    if set(r['qid'] for r in rows)!=set(subset_ids) or any(r['analysis_subset']!='assessment' for r in rows):
        raise ValueError('Assessment boundary violated')
    method=f'seed-{seed}_{policy}';c,pcs,cm=common.classify(rows,choices,method);r,records=common.route(rows,choices,method)
    c.update(seed=seed,policy=policy,analysis_subset='assessment')
    r.update(seed=seed,policy=policy,analysis_subset='assessment')
    pcs=[{'seed':seed,'policy':policy,'analysis_subset':'assessment',**p} for p in pcs]
    return c,pcs,cm,r,records


def paired_differences(rows,base,choices,seed,policy):
    scores=np.array([r['scores'] for r in rows]);costs=np.array([r['costs'] for r in rows]);ix=np.arange(len(rows))
    quality=scores[ix,choices]-scores[ix,base];bills=costs[ix,choices]-costs[ix,base]
    rng=np.random.default_rng(2026);samples=rng.integers(0,len(rows),(2000,len(rows)))
    qci=np.quantile(quality[samples].mean(axis=1),[.025,.975]);cci=np.quantile(bills[samples].sum(axis=1),[.025,.975])
    return {'seed':seed,'policy':policy,'reference':'same-seed argmax','correct_answers_delta':int(quality.sum()),
        'correctness_delta_pp':float(100*quality.mean()),'cost_delta_usd':float(bills.sum()),
        'correctness_delta_pp_ci_low':float(100*qci[0]),'correctness_delta_pp_ci_high':float(100*qci[1]),
        'cost_delta_usd_ci_low':float(cci[0]),'cost_delta_usd_ci_high':float(cci[1]),
        'protocol':'2000 paired question-bootstrap resamples seed2026; frozen fitted parameters; descriptive conditional intervals only'}


def execute():
    if OUT.exists() or any(r['experiment_id'].startswith('EXP-006') for r in common.read_csv(common.REGISTRY)):
        raise FileExistsError('EXP-006 exists; no overwrite or automatic repeat')
    common.check_versions();assert torch.cuda.is_available();torch.set_num_threads(4)
    history.check_history()
    previous=BASE.parent/'EXP-005_paired_seed_replication'
    for n,h in common.read_json(previous/'manifest.json')['artifacts_sha256'].items():
        assert common.sha(previous/n)==h,n
    before=protected()
    data=BASE/'evidence/data/processed/livecodebench.json'
    rows=[r for r in common.read_json(data) if r['partition']=='validation']
    assert len(rows)==158 and Counter(r['label'] for r in rows)=={0:113,1:19,2:9,-1:17}
    assignments=fixed_split(rows)
    rows=[{**r,'analysis_subset':assignments[r['qid']]} for r in rows]
    calibration=[r for r in rows if r['analysis_subset']=='calibration'];assessment=[r for r in rows if r['analysis_subset']=='assessment']
    cal_ids={r['qid'] for r in calibration};assess_ids={r['qid'] for r in assessment}
    assert not cal_ids&assess_ids and len(calibration)==77 and len(assessment)==81
    registry_before=common.REGISTRY.read_bytes();notes_before=common.NOTES.read_bytes()
    OUT.mkdir(parents=True);target('tracking_before/experiment_registry.csv').write_bytes(registry_before)
    target('tracking_before/report_notes.md').write_bytes(notes_before)
    js('protected_before.json',before)
    env={'date':DATE,'python':platform.python_version(),'platform':platform.platform(),'gpu':torch.cuda.get_device_name(0),
        'torch_cuda':torch.version.cuda,'dependencies':{n:importlib.metadata.version(n) for n in ['numpy','scikit-learn','torch','transformers','tokenizers']}}
    js('environment.json',env)
    counts=[{'subset':part,'total':len(selected),'resolved':sum(r['label']>=0 for r in selected),
             'Easy':sum(r['label']==0 for r in selected),'Medium':sum(r['label']==1 for r in selected),
             'Hard':sum(r['label']==2 for r in selected),'Unresolved':sum(r['label']==-1 for r in selected)}
            for part,selected in [('calibration',calibration),('assessment',assessment)]]
    csv_out('subset_counts.csv',counts)
    csv_out('fixed_question_partitions.csv',[{'qid':r['qid'],'group':r['group'],'original_partition':'validation',
        'analysis_subset':r['analysis_subset'],'reference_label':r['label']} for r in rows])
    js('split_ids.json',{'calibration':sorted(cal_ids),'assessment':sorted(assess_ids),'salt':SALT,
        'algorithm':'within each of labels[-1,0,1,2], sort SHA256(salt|qid); first floor(n/2) calibration, remainder assessment; no new corpus split or labels changed'})
    plan={'experiment_id':'EXP-006','date':DATE,'created_before_calibration_utc':now(),'training_runs':0,
        'seeds':SEEDS,'policies':POLICIES,'margin':.05,'cost_penalties_probability_per_usd':LAMBDAS,
        'references':REFERENCES,'parameter_selection':'none: margin, penalties and shrinkage fixed a priori; report all candidates, no assessment-driven choice',
        'success_calibration':'separate observed binary success for each LLM; 3 bins defined by frozen argmax; global Laplace(1,1) rate; shrink each bin toward global at strength10; empty bin -> global',
        'expected_cost':'per-LLM mean recorded cost on calibration only, common across predicted-tier bins; no assessment realized cost available to decide()',
        'cost_utility':'maximize (q_LLM-q_Small) - lambda*(estimated_cost_LLM-estimated_cost_Small); ties lower estimated cost then lower tier',
        'margin_rule':'choose lowest fixed tier among those with class probability>=max(class probability)-0.05; tier order is not a guarantee of lowest realized cost',
        'calibration_ids_sha256':common.canonical_hash(sorted(cal_ids)),'assessment_ids_sha256':common.canonical_hash(sorted(assess_ids)),
        'data_sha256':common.sha(data),'original_split_ids_sha256':common.sha(BASE/'evidence/data/processed/livecodebench_splits.json'),
        'split_protocol_sha256':common.sha(OUT/'split_ids.json'),'subset_counts':counts,
        'source_hashes':{n:common.sha(ROOT/n) for n in ['scripts/run_exp006.py','scripts/exp006_policies.py','scripts/exp006_reporting.py','tests/test_exp006_policies.py','scripts/run_exp001.py','scripts/run_exp004.py']},
        'assessment_protocol':'141 resolved validation classification scope is subdivided; assessment72 resolved/81 routing incl9 unresolved; common fixed IDs for every seed/rule',
        'inference_overhead':'reuse stored scores for decisions/metrics; new frozen-checkpoint timing on assessment only, batch4 warmup4/5 passes/first81 singles; separate CPU softmax+rule timings',
        'pareto':'per-seed nondominance in actual total assessment cost and correct-answer count; include all 5 policies plus 3 constant controls; report equivalents and all operating points',
        'uncertainty':'2000 paired question-bootstrap resamples seed2026 vs same-seed argmax, descriptive only; seed summaries use sample SD ddof1',
        'limitations':'assessment already influenced original checkpoint selection and earlier hypotheses; only5 Hard assessment/4 calibration; no genuinely untouched confirmatory evaluation',
        'prohibited':'classifier fitting, weight/configuration/label/dataset changes, test evaluation, assessment-based parameter/seed selection, paid APIs',
        'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}
    js('experiment_config.json',plan)
    print('PROTOCOL LOCKED: calibration77/assessment81, assessment5 Hard; 5 fixed policies,4 frozen seeds; no test use or model training.',flush=True)
    all_p={};all_z={};params={};decisions={};checkpoints={};locks={}
    for seed in SEEDS:
        folder=(BASE.parent/'EXP-004_distilbert_fixed_denominator') if seed==42 else previous/'runs'/f'seed-{seed:03d}'/'B_fixed_denominator'
        source=folder/'selected_all158_logits_probabilities_validation.csv';stored=read_numeric(source)
        by_id={r['qid']:r for r in stored};assert len(by_id)==158 and set(by_id)=={r['qid'] for r in rows}
        for r in rows:
            assert by_id[r['qid']]['reference_label']==r['label'] and by_id[r['qid']]['partition']=='validation'
        p=np.array([[by_id[r['qid']]['p_'+n] for n in NAMES] for r in rows]);z=np.array([[by_id[r['qid']]['logit_'+n] for n in NAMES] for r in rows])
        assert np.allclose(softmax(z),p,rtol=1e-12,atol=1e-12)
        assert np.array_equal(p.argmax(axis=1),np.array([by_id[r['qid']]['prediction'] for r in rows]))
        calibration_ix=[i for i,r in enumerate(rows) if r['analysis_subset']=='calibration'];assessment_ix=[i for i,r in enumerate(rows) if r['analysis_subset']=='assessment']
        pc=p[calibration_ix];pa=p[assessment_ix];all_p[seed]=pa;all_z[seed]=z[assessment_ix]
        fitted=fit_success_table(calibration,pc,cal_ids);params[seed]=fitted
        js(f'seeds/seed-{seed:03d}/calibration_parameters.json',fitted)
        q_cal=success_estimates(pc,fitted);actual_cal=np.array([r['scores'] for r in calibration])
        js(f'seeds/seed-{seed:03d}/calibration_fit_diagnostics.json',{'scope':'in-sample calibration diagnostics, optimistic and not proof of calibration',
            'per_llm_brier':np.mean((q_cal-actual_cal)**2,axis=0).tolist(),'bin_counts':fitted['bin_counts']})
        q=success_estimates(pa,fitted);decisions[seed]={policy:decide(pa,policy,fitted) for policy in POLICIES}
        js(f'seeds/seed-{seed:03d}/locked_assessment_decisions.json',[{'qid':r['qid'],
            'class_probabilities':pa[i].tolist(),'estimated_llm_success':q[i].tolist(),
            'estimated_llm_costs':fitted['estimated_cost_usd_by_llm'],
            'chosen_tiers':{policy:int(values[i]) for policy,values in decisions[seed].items()}} for i,r in enumerate(assessment)])
        meta=common.read_json(folder/'training_metadata.json');checkpoint=folder/meta['selected_checkpoint'];checkpoints[seed]=checkpoint
        js(f'seeds/seed-{seed:03d}/frozen_sources.json',{'stored_probability_source':source.relative_to(ROOT).as_posix(),'stored_probability_sha256':common.sha(source),
            'frozen_checkpoint':checkpoint.relative_to(ROOT).as_posix(),'weights_sha256':common.sha(checkpoint/'model.safetensors'),
            'original_selection':'checkpoint selected using all141 resolved validation requests before this study; assessment is not independent of this earlier selection'})
        locks[str(seed)]={name:common.sha(OUT/f'seeds/seed-{seed:03d}/{name}') for name in ['calibration_parameters.json','locked_assessment_decisions.json']}
    js('all_calibration_parameters_locked.json',{'locked_before_assessment_metrics_utc':now(),'policy_parameters_and_decisions':locks,
        'protocol_sha256':common.sha(OUT/'experiment_config.json'),'no_assessment_outcomes_passed_to_fit':True})
    print('CALIBRATION LOCKED: every seed parameter table and assessment decision saved before outcome evaluation. Starting assessment.',flush=True)
    classes=[];pcs=[];routes=[];pairs=[];overhead=[];classifiers=[];calibration_validation=[]
    for policy,tier in REFERENCES.items():
        choices=np.full(len(assessment),tier,int);c,pc,cm,r,records=evaluate(assessment,choices,'shared',policy,assess_ids)
        classes.append(c);pcs.extend(pc);routes.append(r)
        csv_out(f'references/{policy}/confusion_assessment.csv',[{'true_class':n,**dict(zip(NAMES,map(int,cm[i])))} for i,n in enumerate(NAMES)])
        csv_out(f'references/{policy}/routing_records_assessment.csv',records)
    for seed in SEEDS:
        pa=all_p[seed];q=success_estimates(pa,params[seed]);actual=np.array([r['scores'] for r in assessment])
        for j,n in enumerate(NAMES):
            calibration_validation.append({'seed':seed,'LLM_tier':n,'assessment_n':len(assessment),
                'estimated_mean_success':float(q[:,j].mean()),'observed_mean_success':float(actual[:,j].mean()),
                'assessment_brier':float(np.mean((q[:,j]-actual[:,j])**2))})
        model=AutoModelForSequenceClassification.from_pretrained(checkpoints[seed],local_files_only=True).to('cuda').eval()
        tokenizer=AutoTokenizer.from_pretrained(checkpoints[seed],local_files_only=True)
        observed,latency=frozen.benchmark(model,tokenizer,'prefix',assessment,torch.device('cuda'))
        mismatch=int((observed!=decisions[seed]['argmax']).sum())
        latency.update(seed=seed,analysis_subset='assessment',timing_only_replay_argmax_mismatches=mismatch,
            policy_evaluation_source='stored probabilities remain authoritative; timing replay never changes decisions')
        js(f'seeds/seed-{seed:03d}/classifier_overhead_assessment.json',latency);classifiers.append(latency)
        del model;gc.collect();torch.cuda.empty_cache()
        for policy in POLICIES:
            choices=decisions[seed][policy];c,pc,cm,r,records=evaluate(assessment,choices,seed,policy,assess_ids)
            classes.append(c);pcs.extend(pc);routes.append(r)
            row=paired_differences(assessment,decisions[seed]['argmax'],choices,seed,policy);pairs.append(row)
            csv_out(f'seeds/seed-{seed:03d}/{policy}/confusion_assessment.csv',[{'true_class':n,**dict(zip(NAMES,map(int,cm[i])))} for i,n in enumerate(NAMES)])
            csv_out(f'seeds/seed-{seed:03d}/{policy}/routing_records_assessment.csv',records)
            js(f'seeds/seed-{seed:03d}/{policy}/predictions_assessment.json',[{'qid':rr['qid'],'original_partition':'validation','analysis_subset':'assessment',
                'reference_label':rr['label'],'prediction':int(v)} for rr,v in zip(assessment,choices)])
            js(f'seeds/seed-{seed:03d}/{policy}/configuration.json',{'experiment_id':'EXP-006','seed':seed,'policy':policy,
                'protocol_sha256':common.sha(OUT/'experiment_config.json'),'parameters_sha256':locks[str(seed)]['calibration_parameters.json'],
                'frozen_checkpoint':checkpoints[seed].relative_to(ROOT).as_posix(),'new_training_runs':0})
            timing=decision_benchmark(all_z[seed],policy,params[seed]);timing.update(seed=seed,analysis_subset='assessment');overhead.append(timing)
            print(f"ASSESSMENT seed{seed} {policy}: F1={c['macro_f1']:.4f}, correct={r['correct_n']}/{len(assessment)}, cost=${r['total_cost_usd']:.8f}",flush=True)
    csv_out('classification_assessment.csv',classes);csv_out('per_class_assessment.csv',pcs);csv_out('routing_assessment.csv',routes)
    csv_out('paired_vs_argmax_assessment.csv',pairs);csv_out('decision_overhead_assessment.csv',overhead);csv_out('classifier_overhead_assessment.csv',classifiers)
    csv_out('success_probability_assessment_diagnostics.csv',calibration_validation)
    pareto=[]
    for seed in SEEDS:
        selected=[r for r in routes if r['seed'] in [seed,'shared']]
        frontier=nondominated(selected)
        for r in selected:pareto.append({'seed':seed,'policy':r['policy'],'nondominated':r['policy'] in frontier,'correct_n':r['correct_n'],'total_cost_usd':r['total_cost_usd']})
    csv_out('pareto_assessment.csv',pareto)
    finalize(ROOT,OUT,plan,classes,pcs,routes,pairs,overhead,classifiers,pareto,calibration_validation)
    for seed,entries in locks.items():
        for name,h in entries.items():assert common.sha(OUT/f'seeds/seed-{int(seed):03d}/{name}')==h
    common.verify_protected(before)
    assert common.REGISTRY.read_bytes()==registry_before and common.NOTES.read_bytes()==notes_before
    import csv
    existing=common.read_csv(common.REGISTRY)
    with common.REGISTRY.open('a',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(existing[0]))
        for c in classes:
            if c['seed']=='shared':continue
            seed=c['seed'];policy=c['policy'];r=next(v for v in routes if v['seed']==seed and v['policy']==policy)
            directory=f'EXP-006_routing_decision_rules/seeds/seed-{seed:03d}/{policy}';entry={k:'' for k in existing[0]}
            entry.update(experiment_id=f'EXP-006_seed-{seed:03d}_{policy}',date=DATE,dataset='livecodebench',model='frozen_distilbert_routing_rule',
                configuration=directory+'/configuration.json',change_from_baseline='Frozen EXP-005 B; policy='+policy+'; calibration-only success/cost table',
                random_seed=seed,validation_macro_f1=c['macro_f1'],test_macro_f1='',routing_cost=r['total_cost_usd'],routing_correctness=r['correct_answer_rate'],
                training_time=0,model_artifact_path=checkpoints[seed].relative_to(BASE.parent).as_posix(),
                result_artifact_path='EXP-006_routing_decision_rules/classification_assessment.csv',
                notes='Parent EXP-006; ASSESSMENT ONLY72 resolved classification/81 routing incl9 unresolved. Cal77 disjoint IDs; earlier validation checkpoint selection remains a limitation. No model training/test evaluation. All fixed operating points retained.')
            writer.writerow(entry)
    with common.NOTES.open('a',encoding='utf-8') as f:f.write((OUT/'report_notes_append.md').read_text(encoding='utf-8'))
    assert common.REGISTRY.read_bytes().startswith(registry_before) and common.NOTES.read_bytes().startswith(notes_before)
    common.verify_protected(before)
    js('manifest.json',{'experiment_id':'EXP-006','training_runs':0,'frozen_classifier_timing_replays':4,'test_evaluation':False,
        'protocol_saved_before_calibration':True,'parameters_and_choices_locked_before_assessment':True,
        'protected_artifacts_sha256':before,'protected_unchanged':True,
        'artifacts_sha256':{p.relative_to(OUT).as_posix():common.sha(p) for p in OUT.rglob('*') if p.is_file()},
        'registry_before_sha256':hashlib.sha256(registry_before).hexdigest(),'registry_after_sha256':common.sha(common.REGISTRY),
        'notes_before_sha256':hashlib.sha256(notes_before).hexdigest(),'notes_after_sha256':common.sha(common.NOTES)})
    print('EXP-006 COMPLETE. Zero model fits; all 4 frozen seeds and5 rules retained; final test untouched. STOP.',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
    if args.verify_only:
        m=common.read_json(OUT/'manifest.json')
        for name,h in m['artifacts_sha256'].items():assert common.sha(OUT/name)==h,name
        common.verify_protected(m['protected_artifacts_sha256']);print('PASS: EXP-006 and all historical artifacts verified; no fitting/inference.');return
    try:execute()
    except Exception:
        if OUT.exists() and not (OUT/'manifest.json').exists() and not (OUT/'failure.json').exists():
            js('failure.json',{'traceback':traceback.format_exc(),'policy':'Stopped with partial evidence; no automatic retries or policy/configuration changes'})
        raise


if __name__=='__main__':main()
