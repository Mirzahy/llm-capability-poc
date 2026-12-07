"""Aggregate all paired seeds and render EXP-005; never selects or fits a model."""
import csv
import itertools
import json
from pathlib import Path
import numpy as np
import run_exp001 as common


def stats(values):
    x=np.array(values,float)
    return {'n':len(x),'mean':float(x.mean()),'sample_sd':float(x.std(ddof=1)),
            'minimum':float(x.min()),'maximum':float(x.max()),'range':float(x.max()-x.min())}


def aggregate(results):
    exclude={'seed','approach','source','best_epoch'}
    metrics=[k for k in results[0] if k not in exclude]
    aggregates=[];differences=[];paired_stats=[]
    for scope,seeds in [('all_four_seeds',[7,21,42,123]),('new_three_seeds',[7,21,123])]:
        for approach in ['A','B']:
            rows=[r for r in results if r['approach']==approach and r['seed'] in seeds]
            assert len(rows)==len(seeds)
            for metric in metrics:
                aggregates.append({'scope':scope,'approach':approach,'metric':metric,**stats([r[metric] for r in rows])})
        for metric in metrics:
            deltas=[]
            for seed in seeds:
                a=next(r for r in results if r['seed']==seed and r['approach']=='A')
                b=next(r for r in results if r['seed']==seed and r['approach']=='B')
                deltas.append(b[metric]-a[metric])
            paired_stats.append({'scope':scope,'metric':metric,**stats(deltas),
                'positive_B_minus_A':sum(d>0 for d in deltas),'zero_B_minus_A':sum(d==0 for d in deltas),
                'negative_B_minus_A':sum(d<0 for d in deltas)})
    for seed in [7,21,42,123]:
        a=next(r for r in results if r['seed']==seed and r['approach']=='A')
        b=next(r for r in results if r['seed']==seed and r['approach']=='B')
        differences.append({'seed':seed,**{k:b[k]-a[k] for k in metrics}})
    return aggregates,differences,paired_stats


def write_csv(path,rows):
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def finalize(root,out,results,pcs,plan,env):
    aggregates,differences,paired=aggregate(results)
    write_csv(out/'aggregate_statistics.csv',aggregates)
    write_csv(out/'paired_differences.csv',differences)
    write_csv(out/'paired_difference_statistics.csv',paired)
    with (out/'aggregate_statistics.json').open('x',encoding='utf-8') as f:
        json.dump({'by_approach':aggregates,'paired_differences':differences,'paired_statistics':paired},f,indent=2)
    rows=[];tradeoffs=[]
    for r in results:
        rows.append({'Seed':r['seed'],'Configuration':r['approach'],'Source':'historical' if r['seed']==42 else 'new',
            'Selected epoch':r['best_epoch'],'Accuracy':r['accuracy'],'Macro Precision':r['macro_precision'],
            'Macro Recall':r['macro_recall'],'Macro F1':r['macro_f1'],'Weighted F1':r['weighted_f1'],
            'Medium recall':r['medium_recall'],'Hard recall':r['hard_recall'],
            'Predicted E/M/H':f"{r['predicted_easy_resolved']}/{r['predicted_medium_resolved']}/{r['predicted_hard_resolved']}"})
    for d in differences:
        a=next(r for r in results if r['seed']==d['seed'] and r['approach']=='A')
        b=next(r for r in results if r['seed']==d['seed'] and r['approach']=='B')
        classification='cost-quality tradeoff'
        if d['total_cost_usd']>=0 and d['correct_n']<=0:
            classification='B offers no quality gain at equal/higher cost'
        elif d['total_cost_usd']<=0 and d['correct_n']>=0:
            classification='B weakly dominates A on observed cost/quality'
        tradeoffs.append({'Seed':d['seed'],'Macro F1 B-A':d['macro_f1'],'Medium recall B-A':d['medium_recall'],
            'Hard recall B-A':d['hard_recall'],'Correct answers B-A':d['correct_n'],
            'Routing correctness B-A (pp)':100*d['correct_answer_rate'],'Total USD B-A':d['total_cost_usd'],
            'Cost ratio B/A':b['total_cost_usd']/a['total_cost_usd'],
            'Incremental USD/additional correct':d['total_cost_usd']/d['correct_n'] if d['correct_n']>0 else 'not defined for nonpositive quality gain',
            'Observed comparison':classification})
    selected_metrics=['accuracy','macro_precision','macro_recall','macro_f1','weighted_f1',
        'easy_precision','easy_recall','easy_f1','medium_precision','medium_recall','medium_f1','hard_precision','hard_recall','hard_f1',
        'hard_to_easy','medium_to_easy','predicted_easy_resolved','predicted_medium_resolved','predicted_hard_resolved',
        'correct_answer_rate','total_cost_usd','cost_per_correct_usd','savings_vs_strong','correctness_loss_vs_strong_pp',
        'training_seconds','inference_single_request_median_ms','training_gpu_peak_allocated_mib','inference_gpu_peak_allocated_mib']
    compact=[r for r in aggregates if r['metric'] in selected_metrics]
    paired_compact=[r for r in paired if r['metric'] in selected_metrics]
    new=[d for d in differences if d['seed']!=42]
    summary={'all_four_seeds':{k:sum(d[k]>0 for d in differences) for k in ['macro_f1','medium_recall','hard_recall','correct_answer_rate']},
             'new_three_seeds':{k:sum(d[k]>0 for d in new) for k in ['macro_f1','medium_recall','hard_recall','correct_answer_rate']}}
    with (out/'consistency_summary.json').open('x',encoding='utf-8') as f:
        json.dump(summary,f,indent=2)
    all_f1=summary['all_four_seeds']['macro_f1'];new_f1=summary['new_three_seeds']['macro_f1']
    interpretation=(f"B improves selected validation Macro F1 in {all_f1}/4 total paired seeds and {new_f1}/3 newly trained pairs. "
        f"Medium recall improves in {summary['all_four_seeds']['medium_recall']}/4 pairs and Hard recall in {summary['all_four_seeds']['hard_recall']}/4. "
        f"Recorded routing correctness improves in {summary['all_four_seeds']['correct_answer_rate']}/4 pairs. "
        "These comparisons retain zero and negative differences. Consistency of class recovery must be distinguished from stability in its magnitude and from favorable routing cost.")
    stable=new_f1==3
    decision=('The direction of the seed-42 classification improvement is replicated across all three additional seeds. Fixed-denominator loss is supported as a candidate rather than a chance result confined to seed42; variability and cost still preclude a final deployment/generalization claim.' if stable else
        'The seed-42 improvement is not uniformly replicated across the three additional seeds. The original favorable result should not be presented as a stable guaranteed gain. Retain all seeds and quantify the mixed outcomes rather than selecting the best model.')
    nextstep=('The single best next step is a separately authorized, predeclared routing decision-rule study on frozen checkpoints, using a stratified calibration/assessment division within the existing validation set and an explicit quality target or cost budget fixed before fitting. Assess class offsets only on calibration data and report costs, correctness and minority errors on the held-out assessment portion; keep original corpus partitions and the final test untouched. Aggregate across the same seed-defined checkpoints rather than selecting the most favorable seed. The earlier repeated inspection of validation means this remains exploratory. Do not execute it as part of EXP-005.' if stable else
        'The single best next step is a read-only failure analysis of seed-specific validation probability margins and changed routes, comparing the failing and improving pairs without fitting thresholds or changing models. This should identify whether variability reflects checkpoint selection, probability offsets or ranking before any further training intervention. It is a recommendation only, not executed in EXP-005.')
    sections=['# EXP-005: Paired-seed replication of DistilBERT',
        '7 December 2026. Six new three-epoch fits at seeds7,21,123; original seed42 evidence reused. Validation results only.',
        '## Hypothesis and controlled comparison',
        'The hypothesis is that fixed-denominator weighted cross-entropy improves minority-class classification more reliably than PyTorch weighted-mean normalization, rather than the seed42 outcome reflecting one stochastic initialization/training order. A is the EXP-003 objective; B is the EXP-004 objective. Models in every pair independently start from the identical original pinned pretrained checkpoint with the paired seed, never from a fine-tuned model.',
        '```text\nA: sum_i w[y_i] * NLL_i / sum_i w[y_i]\nB: sum_i w[y_i] * NLL_i / actual_microbatch_n\n```',
        'Training-only balanced weights remain N/(3*count_i) for counts493/111/70 (674 resolved training requests): Easy0.4557133198106829, Medium2.024024024024024, Hard3.2095238095238097. Fixed prefix-only truncation512, 3 epochs, AdamW lr2e-5/weight_decay.01, physicalbatch4/accumulation4, FP16, linear decay/no warmup, clip1, final short-window handling, label order and LLM pool are unchanged. Only the predeclared training seed varies across pairs; only the loss denominator varies within pairs. All defaults are inherited from the pinned dependency versions and original executed code.',
        common.table([{'Setting':k,'Value':json.dumps(v,ensure_ascii=False)} for k,v in plan['unchanged_settings'].items()]),
        'Seeds control Python, NumPy, Torch CPU/CUDA and the independent training DataLoader generator. The initial randomly initialized classification/pre-classification head tensors are hashed before training; the paired hashes match for each new seed. The same source data order and shuffle generator seed ensure matched training permutations. GPU deterministic algorithms retain the original warn_only setting; bitwise reproducibility is not guaranteed. Runs execute A then B for each seed, so resource timing has an order/machine-state confound.',
        '## Evaluation scope, selection and reused evidence',
        'Classification and epoch selection use the same141 resolved validation requests (113 Easy,19 Medium,9 Hard). Routing and final predictions use all158 validation requests including17 unresolved. The original strict maximum validation Macro F1 selection rule is retained, with earliest epoch on ties. Per-epoch logits/probabilities are saved for all six new fits but never influence selection. No thresholds, hyperparameters or extra epochs were searched. No test feature transform, inference, metric or routing was performed; the mixed-partition source JSON is read only for filtering/hash provenance.',
        'Seed42 results are retrieved from EXP-003 (A) and EXP-004 (B), with validation predictions aligned by question ID/label and reconstructed checks against saved classification/routing values. Checkpoints remain at their original protected paths; references and checksums are saved under reused_seed42/. No seed42 refit or new seed42 model inference is performed. Statistical comparisons use the same frozen data, settings and evaluation definitions; historical resource measurements differ in instrumentation/time and are descriptive, not controlled speed effects.',
        '## Every individual classification result',common.table(rows),
        '## Per-class precision, recall and F1 for every run',common.table(pcs),
        'Undefined class metrics use the original zero convention. Minority recovery can improve while accuracy falls; more minority predictions are not sufficient without considering precision and true-positive counts. The Easy class is retained in all per-class results.',
        '## Confusion matrices and prediction distributions',
        'Rows=true class; columns=predicted class. Counts below refer to resolved validation requests. Full158 predicted distributions and capability errors are also saved in individual_results.csv. ![All paired confusion matrices](confusion_all_seeds.png)']
    for r in results:
        folder=out/'reused_seed42'/r['approach'] if r['seed']==42 else out/'runs'/f"seed-{r['seed']:03d}"/('A_weighted_mean' if r['approach']=='A' else 'B_fixed_denominator')
        sections += [f"### Seed {r['seed']}, configuration {r['approach']}",common.table(common.read_csv(folder/'confusion_validation.csv'))]
    sections += ['## Routing correctness and recorded cost for every run',
        common.table([{'Seed':r['seed'],'Configuration':r['approach'],**{k:r[k] for k in ['correct_n','correct_answer_rate','total_cost_usd','average_cost_usd','cost_per_correct_usd','savings_vs_strong','correctness_loss_vs_strong_pp','hard_to_easy','medium_to_easy']}} for r in results]),
        'Always Strong answers135/158 correctly (0.8544303797468354), at recorded total cost7.170312000000001 USD. All routes use existing benchmark scores/bills; no paid LLM calls occur. Cost savings is1-cost/AlwaysStrongCost and correctness loss is100*(AlwaysStrongRate-routeRate), in percentage points. Unresolved records remain failures. Classifier overhead is excluded from recorded LLM bills.',
        '## Matched B-minus-A differences',common.table(tradeoffs),
        'Cost ratios and incremental USD per additional correct answer describe observed tradeoffs; they do not establish an acceptable budget. When quality gain is nonpositive, incremental cost per additional correct answer is undefined. Improvements in classification, routing correctness and cost efficiency are distinct outcomes. No additional router/policy or randomized mixture was evaluated.',
        '![Paired F1 and routing quality-cost outcomes](paired_outcomes.png)',
        '## Mean, sample standard deviation and range',
        'The following statistics retain every selected run. Sample standard deviation uses ddof=1. “all_four_seeds” contains7,21,42,123; “new_three_seeds” contains only7,21,123. The latter excludes the hypothesis-generating original pair. Minimum/maximum and numeric range are reported explicitly. Means over routing cost/correctness are per alternative trained router on the same validation set, not pooled costs of one combined deployment.',
        common.table(compact),
        '## Aggregate paired differences',common.table(paired_compact),
        'All changes are B-A. Positive cost/time/error differences mean increases, not improvements. Paired standard deviation describes variability of within-seed changes, not the difference between marginal standard deviations. Full aggregate_statistics.csv, paired_differences.csv and paired_difference_statistics.csv include every collected numeric outcome, including all prediction counts, latency/resource measures and per-class metrics. No significance claim is based on four seeds; they share the same validation questions and do not constitute four independent datasets. No favorable-only subset or best-seed summary is substituted.',
        '## Training time, prediction latency and memory',
        common.table([{'Seed':r['seed'],'Configuration':r['approach'],**{k:r[k] for k in ['training_seconds','inference_single_request_median_ms','inference_single_request_p95_ms','inference_batch_amortized_ms','training_gpu_peak_allocated_mib','training_gpu_peak_reserved_mib','inference_gpu_peak_allocated_mib','inference_gpu_peak_reserved_mib','inference_process_peak_rss_mib']}} for r in results]),
        'Training timing includes validation, diagnostic metrics and checkpoint writes but excludes initialization/imports. Inference is FP32, batch4, warmup4, five full158 passes and first100 single requests, with tokenization/transfers/CUDA synchronization included. Training uses FP16 autocast/GradScaler. GPU allocated/reserved peaks differ; epoch peaks are cumulative. Process RSS includes libraries/runtime. Seed42 values are historical and instrumentation/machine state differ; timing differences are not causal speed claims.',
        'Environment: '+json.dumps(env,ensure_ascii=False),
        '## Reproducibility assessment and retention decision',interpretation,decision,
        'Whether routing tradeoffs are favorable depends on a predeclared quality target and cost budget. The measured cost/quality tables and per-pair marginal costs must accompany any claim of improved classification. A positive average is not equivalent to improvement in every seed, and a consistent sign does not establish a stable effect size or generalization.',
        '## Limitations and recommended next step',
        'Only three new random seeds and one historical seed are studied, all selected in advance; no seed was dropped. Training initialization, dropout and shuffle vary jointly with seed, so their effects are not separated. Only19 Medium and9 Hard validation examples make recall/precision coarse. Validation repeatedly motivated interventions and selects checkpoints; this is exploratory replication, not an unbiased final-test result. Seed42 motivated the hypothesis and is reported separately from new-only statistics. Original warn_only GPU determinism permits residual numerical variation. The fixed-tier labels, selected LLM pool, recorded-response noise, unresolved deployment mismatch and prefix truncation limitations remain.',nextstep,
        '## Preservation, artifacts and registry',
        'Historical EXP-000 through EXP-004, diagnostic artifacts, source/configuration/model/data files and prior reports passed before/after SHA-256 checks. Each new run has a unique directory, exact configuration, initial-head hash, environment, epoch metrics/logits/predictions, selected checkpoints, full-validation predictions, per-class metrics, confusion matrix, routing choices, timing/memory and its own manifest. The parent manifest seals all outputs. Six unique child run IDs are appended to the registry under parent EXP-005; seed42 is referenced rather than registered again. Registry test_macro_f1 remains blank. Previous registry/report-note bytes are preserved as backups and receive append-only additions.',
        'Read-only verification: `.venv/Scripts/python.exe scripts/run_exp005.py --verify-only`. The runner refuses an existing EXP-005 path/ID and has no automatic training retry or fallback. Exactly six new fits were executed. STOP after EXP-005; no additional inference experiments, optimization, labels/splits changes, test evaluation or publication was performed.']
    with (out/'experiment_report.md').open('x',encoding='utf-8') as f:
        f.write('\n\n'.join(sections)+'\n')
    notes='\n\n## EXP-005: Paired-seed DistilBERT replication (7 December 2026)\n\n'+\
        'Six new independent pretrained-start three-epoch fits compare A (EXP-003 weighted mean) and B (EXP-004 fixed denominator) at predeclared seeds7,21,123. Original seed42 A/B outcomes are reused, not refitted. All other conditions, data/labels/pool, original validation selection and original test protection remain unchanged.\n\n'+common.table(rows)+'\n\n'+\
        common.table(tradeoffs)+'\n\n'+interpretation+'\n\n'+decision+'\n\n'+\
        'Mean/sample SD(ddof=1)/minimum/maximum/range and B-A paired summaries are saved for both all four seeds and the three new seeds. All per-class P/R/F1, confusion matrices, predictions, routing records, logits, exact configurations/checkpoints, resource measurements and integrity manifests are retained. Costs are recorded LLM bills and exclude classifier overhead. No test evaluation, tuning, extra seed selection or paid call occurred. Small validation minority counts, shared repeated validation and one historical hypothesis-generating pair limit generalization.\n\n'+nextstep+'\n\n'+\
        'Full report and artifacts: experiments/EXP-005_paired_seed_replication/experiment_report.md. All historical evidence remains unchanged. Stop after EXP-005; recommended work has not been executed.\n'
    with (out/'report_notes_append.md').open('x',encoding='utf-8') as f:
        f.write(notes)
    figures(out,results)
    print(common.table(rows),flush=True)
    print(common.table(tradeoffs),flush=True)
    print(interpretation,flush=True)


def figures(out,results):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    seeds=[7,21,42,123]
    fig,axes=plt.subplots(4,2,figsize=(9,15))
    for r in results:
        folder=out/'reused_seed42'/r['approach'] if r['seed']==42 else out/'runs'/f"seed-{r['seed']:03d}"/('A_weighted_mean' if r['approach']=='A' else 'B_fixed_denominator')
        rows=common.read_csv(folder/'confusion_validation.csv')
        cm=np.array([[int(row[n]) for n in ['Easy','Medium','Hard']] for row in rows])
        ax=axes[seeds.index(r['seed']),0 if r['approach']=='A' else 1]
        ConfusionMatrixDisplay(cm,display_labels=['Easy','Medium','Hard']).plot(ax=ax,colorbar=False)
        ax.set_title(f"Seed{r['seed']} {r['approach']}"+(' (historical)' if r['seed']==42 else ''))
    fig.tight_layout();fig.savefig(out/'confusion_all_seeds.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    for seed in seeds:
        r=[next(v for v in results if v['seed']==seed and v['approach']==a) for a in ['A','B']]
        axes[0].plot([0,1],[v['macro_f1'] for v in r],marker='o',label=f'Seed{seed}')
        axes[1].plot([v['total_cost_usd'] for v in r],[100*v['correct_answer_rate'] for v in r],marker='o',label=f'Seed{seed}')
        for v in r:
            axes[1].annotate(v['approach'],(v['total_cost_usd'],100*v['correct_answer_rate']))
    axes[0].set(xticks=[0,1],xticklabels=['A: weighted mean','B: fixed denominator'],ylabel='Validation Macro F1')
    axes[1].set(xlabel='Recorded validation LLM cost (USD)',ylabel='Correct answers (%)')
    for ax in axes:ax.legend()
    fig.tight_layout();fig.savefig(out/'paired_outcomes.png',dpi=160);plt.close(fig)
