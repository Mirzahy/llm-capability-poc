"""Exactly one authorized FROZEN-001 execution; no training or adaptive choices."""
import os
import sys
sys.dont_write_bytecode = True
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import subprocess
import time
import traceback
import numpy as np
from common import ROOT, OUT, PROTOCOL, EXPECTED, read, js, csv_file, text_file, sha, now, all_entries, rows_for
from evaluation import M, SEED_IDS, MEAN_ID, CI_KEYS, calculate, average_fixed_seeds, comparisons, score_population, bootstrap
from reporting import figures, historical_references, report


def source_verification(label):
    assert sha(PROTOCOL / 'manifest.json') == EXPECTED
    assert (PROTOCOL / 'SEALED.sha256').read_text(encoding='ascii').split()[0] == EXPECTED
    manifest = read(PROTOCOL / 'manifest.json')
    hashes = {**manifest['protected_history_sha256'], **manifest['referenced_artifacts_sha256'], **manifest['sealed_files_sha256']}
    for i, (name,h) in enumerate(sorted(hashes.items())):
        if sha(ROOT/name) != h:
            raise RuntimeError(f'{label}: source hash changed: {name}')
        if i and i % 500 == 0:
            print(f'{label}: {i} protected references verified', flush=True)
    return {'verified_utc': now(), 'unique_references_verified':len(hashes), 'manifest_sha256':EXPECTED,
            'registry_sha256':sha(ROOT/'results/experiments/experiment_registry.csv')}


def synthetic_conformance():
    sealed = M.synthetic_checks()
    y = np.array([0, 1, 2, -1])
    scores = np.array([[1,0,1],[0,1,1],[0,0,1],[0,0,0]])
    costs = np.ones((4,3)) * np.array([.1,.2,.3])
    c, r, f = calculate(y, np.array([0,1,2,0]), scores, costs)
    assert c['macro_f1']==1 and r['correct_n']==3 and f['medium_recall']==1 and f['hard_recall']==1
    values={id:{key:float(i) for key in CI_KEYS} for i,id in enumerate(SEED_IDS)}
    assert average_fixed_seeds(values)['macro_f1']==1.5
    ids=[r['id'] for r in all_entries() if r['dataset']=='livecodebench']
    pairs=comparisons('livecodebench',ids)
    assert (MEAN_ID,'livecodebench__EXP000_distilbert') in pairs
    assert len(all_entries())==18 and len(read(PROTOCOL/'candidate_matrix.json'))==10
    assert read(PROTOCOL/'anomaly_sensitivity.json')['expected_complete_after_exclusion']==652
    return {'sealed_fixture_checks':sealed, 'mechanical_wrapper_checks':'passed',
            'source':'synthetic arrays only; no dataset/prediction/model loaded',
            'constant_classification_reporting':'all constants included as descriptive sanity controls; fixed before inference',
            'all_seed_mean_arithmetic':'matches explicit fixture mean', 'candidate_and_control_count':18}


def environment():
    sealed=read(PROTOCOL/'preparation_environment.json')
    assert platform.python_version()==sealed['python']
    assert platform.platform()==sealed['platform']
    versions={name:importlib.metadata.version(name) for name in sealed['packages']}
    assert versions==sealed['packages']
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip()
    assert gpu==sealed['gpu_nvidia_smi']
    return {'utc':now(),'python':platform.python_version(),'platform':platform.platform(),
            'dependencies':versions,'gpu_nvidia_smi':gpu,'no_fallback':True,
            'effective_config':'sealed evaluation_config.json unchanged; execution authorized separately by STEP10 user attachment'}


def validate_rows(ds, rows):
    frozen=read(PROTOCOL/'frozen_partitions.json')[ds]
    assert [{'qid':r['qid'],'group':r['group']} for r in rows]==frozen['test_question_groups']
    expected=frozen['already_audited_test_label_counts']
    assert len(rows)==expected['complete']
    assert len(set(r['qid'] for r in rows))==len(rows)
    splits=read(ROOT / frozen['source'])
    groups_by_partition={part:{v['group'] for v in splits.values() if v['partition']==part} for part in ('train','validation','test')}
    assert not (groups_by_partition['test'] & groups_by_partition['train'] or groups_by_partition['test'] & groups_by_partition['validation'])
    for row in rows:
        assert row['partition']=='test' and splits[row['qid']]=={'partition':'test','group':row['group']}
        expected_label=next((i for i,s in enumerate(row['scores']) if s==1),-1)
        assert row['label']==expected_label
    for i,label in [(0,'easy'),(1,'medium'),(2,'hard'),(-1,'unresolved')]:
        assert sum(r['label']==i for r in rows)==expected[label+'_n']
    y,s,c=__import__('evaluation').arrays(rows)
    assert np.isin(s,[0,1]).all() and np.isfinite(c).all() and (c>=0).all()
    return {'dataset':ds,'complete':len(rows),'resolved':sum(r['label']>=0 for r in rows),'checks':'IDs, original groups/splits, complete binary outcomes, recorded costs and labels match sealed snapshot'}


def execute_once():
    if (OUT/'execution_started.json').exists():
        raise FileExistsError('One-shot execution has already started. No automatic replay/resume.')
    assert not list((OUT/'predictions').iterdir())
    js('execution_started.json',{'started_utc':now(),'execution_id':'FROZEN-001','one_shot':True,'automatic_retry':False})
    log=(OUT/'execution_log.jsonl').open('x',encoding='utf-8',newline='\n')
    def event(stage,**fields):
        log.write(json.dumps({'utc':now(),'stage':stage,**fields},allow_nan=False)+'\n')
        log.flush()
        print(stage + (': '+fields['id'] if 'id' in fields else ''),flush=True)
    try:
        before=source_verification('Pre-inference integrity')
        js('provenance/integrity_before.json',before)
        js('provenance/environment.json',environment())
        conformance=synthetic_conformance()
        js('provenance/synthetic_conformance.json',conformance)
        code_hashes={str(p.relative_to(OUT)).replace('\\','/'):sha(p) for p in sorted((OUT/'code').glob('*.py'))}
        js('provenance/runner_locked_before_inference.json',{'locked_utc':now(),'code_sha256':code_hashes,
            'synthetic_conformance_sha256':sha(OUT/'provenance/synthetic_conformance.json'),
            'protocol_manifest_sha256':EXPECTED,'new_methodological_choices':False})
        js('execution_authorization.json',{'authorization':'User STEP10 expressly authorizes exactly one execution of the sealed protocol',
             'authorization_attachment':'provenance/user_authorization.txt','attachment_sha256':sha(OUT/'provenance/user_authorization.txt'),
             'protocol_manifest_sha256':EXPECTED,'authorized_utc_recorded':now(),
             'sealed_execution_authorized_false_preserved':'STEP9 preparation metadata is not rewritten; separate STEP10 authorization governs this run',
             'notes_append_exception':'STEP10 explicitly authorizes append-only results/report_notes.md update, overriding only the plan prohibition on automatic notes updates'})
        shutil.copyfile(PROTOCOL/'evaluation_config.json',OUT/'provenance/sealed_evaluation_config.json')
        shutil.copyfile(PROTOCOL/'candidate_matrix.json',OUT/'provenance/sealed_candidate_matrix.json')
        shutil.copyfile(PROTOCOL/'artifact_references.json',OUT/'provenance/sealed_artifact_references.json')
        notes_before=(ROOT/'results/report_notes.md').read_bytes()
        (OUT/'provenance/report_notes_before.md').write_bytes(notes_before)
        data={ds:rows_for(ds) for ds in ('simpleqa','livecodebench')}
        js('provenance/population_integrity.json',[validate_rows(ds,rows) for ds,rows in data.items()])
        entries=all_entries()
        js('provenance/executed_matrix_and_controls.json',entries)
        # No score is computed, displayed or used while model predictions are made.
        for entry in entries:
            id=entry['id']
            event('Starting frozen prediction worker',id=id)
            command=[sys.executable,'-B',str(OUT/'code/worker.py'),'--id',id]
            with (OUT/f'provenance/worker_{id}.log').open('x',encoding='utf-8') as f:
                result=subprocess.run(command,cwd=ROOT,env=dict(os.environ),stdout=f,stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'Frozen worker failed: {id}. Preserve partial outputs; no retry. See worker/failure logs.')
            event('Committed frozen prediction vector',id=id)
        locked={str(p.relative_to(OUT)).replace('\\','/'):sha(p) for p in sorted((OUT/'predictions').rglob('*')) if p.is_file()}
        js('provenance/all_prediction_vectors_locked_before_scoring.json',{'locked_utc':now(),'expected_workers':18,'artifacts_sha256':locked,'scoring_has_started':False})
        event('All eighteen prediction vectors locked; beginning sealed scoring')
        predictions={}
        overhead=[]
        for ds,rows in data.items():
            predictions[ds]={}
            for entry in entries:
                if entry['dataset']!=ds:
                    continue
                id=entry['id']
                records=read(OUT/f'predictions/{id}/prediction_records.json')
                assert [r['qid'] for r in records]==[r['qid'] for r in rows]
                predictions[ds][id]=np.array([r['prediction'] for r in records],dtype=np.int64)
                overhead.append(read(OUT/f'overhead/{id}.json'))
        csv_file('overhead/all_methods.csv',overhead)
        populations={}
        for ds in ('simpleqa','livecodebench'):
            prefix=f'primary/{ds}'
            result,dominance=score_population(ds,data[ds],predictions[ds],prefix)
            intervals,diffs=bootstrap(ds,data[ds],predictions[ds],result,ds+':primary',prefix)
            populations[ds]={'rows':data[ds],'results':result,'dominance':dominance,'intervals':intervals,'differences':diffs}
            event('Primary metrics and uncertainty committed',id=ds)
        anomaly=read(PROTOCOL/'anomaly_sensitivity.json')
        exclusion=set(anomaly['test_exclusion_ids'])
        keep=np.array([r['qid'] not in exclusion for r in data['simpleqa']])
        assert (~keep).sum()==3
        filtered=[r for r in data['simpleqa'] if r['qid'] not in exclusion]
        assert len(filtered)==652 and sum(r['label']>=0 for r in filtered)==365
        filtered_predictions={id:p[keep] for id,p in predictions['simpleqa'].items()}
        prefix='sensitivity/S1_simpleqa_exclude_anomalies'
        result,dominance=score_population('simpleqa',filtered,filtered_predictions,prefix)
        intervals,diffs=bootstrap('simpleqa',filtered,filtered_predictions,result,'simpleqa:exclude_anomalies',prefix)
        populations['S1_simpleqa']={'rows':filtered,'results':result,'dominance':dominance,'intervals':intervals,'differences':diffs}
        js(prefix+'/frozen_exclusion_application.json',{'excluded_ids':sorted(exclusion),'remaining_complete':652,'remaining_resolved':365,
            'all_methods_filtered_identically':True,'new_inference_runs':0,'overhead':'reference primary timings; no filtered remeasurement'})
        csv_file('descriptive_comparisons.csv',[{'analysis':label,**r} for label,pop in populations.items() for r in pop['differences']])
        event('Primary and S1 outputs/uncertainty committed; reading historical reference index')
        historical=historical_references(populations)
        figures(populations)
        after=source_verification('Post-evaluation integrity')
        js('provenance/integrity_after.json',after)
        assert before['registry_sha256']==after['registry_sha256']
        for name,h in code_hashes.items():
            assert sha(OUT/name)==h
        for name,h in locked.items():
            assert sha(OUT/name)==h
        p1=read(OUT/'primary_P1_difference.json')
        findings,effects=report(populations,p1,overhead,historical)
        # Only this expressly authorized historical mutation; preserve prefix bytes.
        assert (ROOT/'results/report_notes.md').read_bytes()==notes_before
        lcb=populations['livecodebench']['results']
        f1=[lcb[id]['classification']['macro_f1'] for id in SEED_IDS]
        cost=[lcb[id]['routing']['total_recorded_llm_cost_usd'] for id in SEED_IDS]
        quality=[lcb[id]['routing']['correct_answer_rate'] for id in SEED_IDS]
        addition=(f"\n\n## STEP 10 — FROZEN-001 final confirmation\n\nOne expressly authorized execution followed FINAL-PROTOCOL-v1 (manifest {EXPECTED}) with unchanged checkpoints, labels, splits, argmax policies and recorded costs. All ten main checkpoints, saved majority and constant controls were retained. Classification used366 SimpleQA and139 LiveCodeBench resolved requests; routing used655 and160 complete requests including unresolved. No fitting, seed selection, new LLM generation or paid APIs occurred.\n\n"
                  f"Highest measured fitted-candidate Macro F1: SimpleQA {findings['simpleqa']['highest_methods']} = {findings['simpleqa']['highest_measured_macro_f1']:.6f}; LiveCodeBench {findings['livecodebench']['highest_methods']} = {findings['livecodebench']['highest_measured_macro_f1']:.6f}. This is descriptive ranking, not selection or universal superiority. LiveCodeBench fixed-denominator seeds7/21/42/123 Macro F1 values: {f1}; mean {np.mean(f1):.6f}, sample SD {np.std(f1,ddof=1):.6f}. P1 mean-seed F1 minus original DistilBERT = {p1['difference']:.6f}, conditional95% paired original-group bootstrap interval [{p1['ci_low']:.6f},{p1['ci_high']:.6f}].\n\n"
                  f"Weighted seed routing correctness fractions: {quality}; total recorded USD costs: {cost}. Cost/quality tables, constant-baseline dominance, severe tier errors and latency/CPU/GPU memory are reported separately; classifier overhead was not monetized. Exactly10000 paired group bootstrap replicates per prespecified population retained all four fixed seeds without seed resampling. S1 excluded only the three frozen anomalous SimpleQA test IDs for every method/control, reusing predictions (652 complete,365 resolved); maximum absolute Macro F1 effect {max(abs(r['delta_macro_f1']) for r in effects):.6f}. Original as-recorded analysis remained primary.\n\n"
                  "All original baseline point metrics reconciled with historical EXP-000 within1e-12, but the test partition was previously exposed and later development partly reflected its weaknesses. This remains disclosed frozen confirmation rather than pristine independent validation. Small minority support, source scoring/accounting anomalies, non-monotonic successes, conditional classification and historical/provider costs limit deployment/generalization claims. All protected artifacts, registry and sealed protocol verified unchanged; this explicit STEP10 append preserves historical notes. Full report and evidence: results/final_evaluation/FROZEN-001_confirmation/final_evaluation_report.md. No final DOCX, retraining, new policy or additional experiment was created; stop after FROZEN-001.\n")
        text_file('provenance/report_notes_append.md',addition)
        with (ROOT/'results/report_notes.md').open('ab') as f:
            f.write(addition.encode('utf-8'))
        assert (ROOT/'results/report_notes.md').read_bytes()==notes_before+addition.encode('utf-8')
        event('FROZEN-001 completed; no subsequent experiment authorized')
        log.close()
        artifacts={str(p.relative_to(OUT)).replace('\\','/'):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()}
        js('manifest.json',{'execution_id':'FROZEN-001','completed_utc':now(),'protocol_manifest_sha256':EXPECTED,
             'original_protocol_unchanged':True,'historical_artifacts_unchanged':True,'registry_unchanged_sha256':after['registry_sha256'],
             'one_authorized_execution':True,'fresh_model_prediction_workers':12,'constant_control_workers':6,
             'timed_full_passes_each':5,'training_runs':0,'paid_llm_calls':0,'sensitivity_analyses':['S1_simpleqa_exclude_anomalies'],
             'code_sha256':code_hashes,'output_artifacts_sha256':artifacts,
             'notes_before_sha256':hashlib.sha256(notes_before).hexdigest(),
             'notes_after_sha256':sha(ROOT/'results/report_notes.md'),'prior_test_exposure':True})
        text_file('OUTPUT_MANIFEST.sha256',sha(OUT/'manifest.json')+'  manifest.json\n')
        print('COMPLETED FROZEN-001. Output manifest SHA256: '+sha(OUT/'manifest.json'),flush=True)
    except BaseException as error:
        if not log.closed:
            event('STOP: failure; no automatic retry',error=str(error))
            log.close()
        js('failure.json',{'utc':now(),'type':type(error).__name__,'message':str(error),'traceback':traceback.format_exc(),
                           'automatic_retry':False,'preserve_partial_outputs':True,'next_action':'STOP and report; explicit authorization required before any further execution'})
        raise


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--synthetic-check',action='store_true')
    ap.add_argument('--execute-once',action='store_true')
    args=ap.parse_args()
    if args.synthetic_check and not args.execute_once:
        print(json.dumps(synthetic_conformance(),indent=2))
    elif args.execute_once and not args.synthetic_check:
        execute_once()
    else:
        ap.error('Choose exactly one mode; default performs no evaluation.')
