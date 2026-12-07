"""EXP-004 probability evidence and report rendering; no fitting."""
import csv
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
import run_exp001 as common

NAMES=['Easy','Medium','Hard']
METHODS=['EXP-000_prefix','EXP-003_weighted_loss','EXP-004_fixed_denominator']


def score_evidence(out, stem, method, rows, logits):
    common.validation_guard(rows)
    z=np.asarray(logits,dtype=np.float64)
    assert z.shape==(len(rows),3) and np.isfinite(z).all()
    p=np.exp(z-z.max(axis=1,keepdims=True)); p/=p.sum(axis=1,keepdims=True)
    records=[{'method':method,'qid':r['qid'],'partition':'validation','reference_label':r['label'],
        'prediction':int(z[k].argmax()),**{f'logit_{n}':float(z[k,i]) for i,n in enumerate(NAMES)},
        **{f'p_{n}':float(p[k,i]) for i,n in enumerate(NAMES)}} for k,r in enumerate(rows)]
    path=out/(stem+'_logits_probabilities_validation.csv'); path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0])); writer.writeheader(); writer.writerows(records)
    y=np.array([r['label'] for r in rows]); mask=y>=0; y=y[mask]; zp=z[mask]; pp=p[mask]
    summary={'method':method,'resolved_n':len(y),**{f'mean_p_{n}':float(pp[:,i].mean()) for i,n in enumerate(NAMES)},
        **{f'OVR_AUC_{n}':float(roc_auc_score(y==i,pp[:,i])) for i,n in enumerate(NAMES)},
        'mean_Easy_minus_Medium_logit':float((zp[:,0]-zp[:,1]).mean()),
        'mean_Easy_minus_Hard_logit':float((zp[:,0]-zp[:,2]).mean()),
        'min_Easy_minus_Medium_logit':float((zp[:,0]-zp[:,1]).min()),
        'min_Easy_minus_Hard_logit':float((zp[:,0]-zp[:,2]).min()),
        'NLL':float(-np.log(pp[np.arange(len(y)),y]).mean())}
    grouped=[{'method':method,'actual_class':n,'n':int((y==i).sum()),
        **{f'mean_p_{nn}':float(pp[y==i,j].mean()) for j,nn in enumerate(NAMES)},
        **{f'std_p_{nn}':float(pp[y==i,j].std()) for j,nn in enumerate(NAMES)},
        **{f'mean_logit_{nn}':float(zp[y==i,j].mean()) for j,nn in enumerate(NAMES)}} for i,n in enumerate(NAMES)]
    with (out/(stem+'_probability_summary.json')).open('x',encoding='utf-8') as f:
        json.dump({'summary':summary,'by_actual_class':grouped},f,indent=2,allow_nan=False)
    return summary,grouped


def read_numeric(path):
    records=common.read_csv(path)
    for r in records:
        for k,v in r.items():
            try:
                r[k]=int(v)
            except (ValueError,TypeError):
                try:
                    r[k]=float(v)
                except (ValueError,TypeError):
                    pass
    return records


def completion_table(classes,pcs,routing,timings):
    result=[]
    for label,key in [('Accuracy','accuracy'),('Macro Precision','macro_precision'),('Macro Recall','macro_recall'),('Macro F1','macro_f1'),('Weighted F1','weighted_f1')]:
        result.append({'Metric':label,**{m.split('_')[0]:next(c[key] for c in classes if c['method']==m) for m in METHODS}})
    for n in ['Medium','Hard']:
        for key in ['precision','recall','f1-score']:
            result.append({'Metric':n+' '+key,**{m.split('_')[0]:next(p[key] for p in pcs if p['method']==m and p['class']==n) for m in METHODS}})
    for label,key in [('Routing correctness','correct_answer_rate'),('Total routing cost USD','total_cost_usd')]:
        result.append({'Metric':label,**{m.split('_')[0]:next(r[key] for r in routing if r['method']==m) for m in METHODS}})
    return result


def plots(out,logs,classes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for m,ax in zip(METHODS,axes):
        records=common.read_csv(out/f'confusion_{m}_validation.csv')
        cm=np.array([[int(r[n]) for n in NAMES] for r in records])
        ConfusionMatrixDisplay(cm,display_labels=NAMES).plot(ax=ax,colorbar=False)
        ax.set_title(m.split('_')[0]+' validation')
    fig.tight_layout(); fig.savefig(out/'confusion_validation.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    epochs=[r['epoch'] for r in logs]
    axes[0].plot(epochs,[r['mean_train_loss'] for r in logs],marker='o',label='Fixed-denominator train loss')
    for k in ['macro_precision','macro_recall','macro_f1']:
        axes[1].plot(epochs,[r['validation_'+k] for r in logs],marker='o',label=k)
    for n in NAMES:
        axes[2].plot(epochs,[r['probability_diagnostics']['mean_p_'+n] for r in logs],marker='o',label='P('+n+')')
    for ax in axes:
        ax.set(xlabel='Epoch',xticks=epochs); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out/'learning_curves.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(3,3,figsize=(12,10))
    for row,epoch in enumerate(epochs):
        records=read_numeric(out/f'epochs/epoch-{epoch:02d}_logits_probabilities_validation.csv')
        y=np.array([r['reference_label'] for r in records])
        for i,n in enumerate(NAMES):
            score=np.array([r['p_'+n] for r in records]); ax=axes[row,i]
            ax.boxplot([score[y==j] for j in range(3)],tick_labels=NAMES)
            ax.set(title=f'Epoch {epoch}: P({n})',xlabel='Actual class',ylabel='Probability')
    fig.tight_layout(); fig.savefig(out/'probability_distributions_by_epoch.png',dpi=160); plt.close(fig)


def report(out,base,config,env,classes,pcs,routing,timings,logs,meta):
    direct=next(c for c in classes if c['method']==METHODS[1]); new=classes[-1]
    oldroute=next(r for r in routing if r['method']==METHODS[1]); nr=next(r for r in routing if r['method']==METHODS[2])
    selected=common.read_json(out/f"epochs/epoch-{meta['best_epoch']:02d}_probability_summary.json")
    diag=common.read_json(base.parent/'distilbert_training_diagnosis_artifacts/summary.json')
    scores=[{'Method':r['checkpoint'],**{k:r[k] for k in ['mean_p_Easy','mean_p_Medium','mean_p_Hard']},
             **{'OVR_AUC_'+n:next(a['OVR_probability_AUC'] for a in diag['ranking'] if a['checkpoint']==r['checkpoint'] and a['class']==n) for n in NAMES}}
             for r in diag['summary'] if r['checkpoint'] in ['EXP-000','EXP-003']]
    scores.append({'Method':'EXP-004',**{k:v for k,v in selected['summary'].items() if k.startswith('mean_p_') or k.startswith('OVR_AUC_')}})
    f1diff=new['macro_f1']-direct['macro_f1']; quality=nr['correct_answer_rate']-oldroute['correct_answer_rate']; cost=nr['total_cost_usd']-oldroute['total_cost_usd']
    behavior={n:new['predicted_'+n.lower()+'_resolved'] for n in NAMES}
    retain=('Retain fixed-denominator loss as a candidate for controlled replication; this is not a final model selection.' if f1diff>0 and quality>0 else
            'Do not adopt fixed-denominator loss as an established improvement over EXP-003. Preserve the measured outcome; no further change or tuning was attempted.')
    nextstep=('The single best next step is a separately authorized paired-seed replication of EXP-003 versus EXP-004 under the same settings, to assess whether the observed classification/routing tradeoff is reproducible.' if f1diff>0 and quality>0 else
              'The single best next experiment is validation-only decision-rule calibration on the frozen EXP-003 checkpoint, with a predeclared stratified calibration/assessment division of the existing validation set. Fit a restricted class-offset rule using only the calibration portion, then report minority precision/recall, Macro F1 and recorded routing cost/quality on the untouched assessment portion. Keep model weights, labels, original corpus partitions and LLM pool unchanged; do not use the final test set. The small and repeatedly examined validation set makes this exploratory rather than confirmatory. This targets the demonstrated score-versus-argmax gap rather than assuming another learning-rate change will fix it. It is a recommendation only, not performed here.')
    sections=['# EXP-004: Fixed-denominator weighted cross-entropy',
      'STEP 6; 7 December 2026. One three-epoch LiveCodeBench training run, validation evaluation only.',
      '## Hypothesis and motivation',
      'The previous diagnosis found minority ranking information despite Easy-only argmax predictions. EXP-003 weighted mean normalized each microbatch by its sum of target weights. Exact analytical expected target coefficients for a uniformly sampled full microbatch of four were approximately 0.4781744400 Easy, 0.2927611921 Medium and 0.2290643679 Hard. The hypothesis is that a fixed example-count denominator reduces this residual majority preference and permits useful minority predictions. This is not a guarantee of improvement or a claim that the old implementation was incorrect.',
      '## Exact mathematical modification',
      '```text\nEXP-003: L_B = sum_i w[y_i] * NLL_i / sum_i w[y_i]\nEXP-004: L_B = sum_i w[y_i] * NLL_i / |B|\n```',
      'EXP-004 uses CrossEntropyLoss(weight=training_weights, reduction="none") followed by mean(). In a single-class batch, EXP-003 weights cancel; EXP-004 retains their multiplier. With uniform sampling, p_i*w_i=1/3 in expectation, although actual gradients also depend on logits, features, optimizer state and clipping. This changes the loss objective and its scale; the isolated intervention is the denominator, not simply a post-hoc decision offset.',
      common.table([{'Class ID':i,'Class':n,'Training N':config['training_class_counts'][n],'Float64 weight':config['balanced_weights_float64'][i],'Float32 weight used':config['balanced_weights_float32_used'][i]} for i,n in enumerate(NAMES)]),
      'The weights are computed solely from 674 resolved training labels (493/111/70) and match EXP-003 exactly. Gradient accumulation retains loss/window_size, with the same final short window. There are 169 microbatches per epoch: 168 full batches of four plus one final batch of two. The final window contains that single partial batch and divides by one; its per-example denominator is two. Mathematical tests cover all three single-class cases, mixed classes, a two-example batch, gradients, accumulation equivalence and unchanged weight order.',
      '## Unchanged conditions and initialization',
      common.table([{'Condition':k,'Setting':json.dumps(config[k],ensure_ascii=False)} for k in ['initial_model','initialization_policy','seed','epochs','learning_rate','optimizer','weight_decay','batch_size','gradient_accumulation','fp16','max_sequence_length','truncation','scheduler','gradient_clip_norm','checkpoint_selection','dynamic_padding','llm_pool','label_rule']]),
      'This run starts afresh from the original pinned pretrained model, not the fine-tuned EXP-003 checkpoint. Training order, random seed, prefix-only preprocessing, label IDs, group/split identifiers and all optimizer/scheduler settings are preserved. Epoch validation and selection use the original 141 resolved requests (113 Easy,19 Medium,9 Hard); final routing uses the same 158 validation requests including 17 unresolved. No test request is transformed, predicted, scored or routed. The combined JSON is read only for filtering/provenance. Complete before-training configuration, dependency versions, source hashes and before/after artifact hashes accompany this report.',
      '## Training history and unchanged checkpoint selection',common.table(logs),
      f"Selected epoch {meta['best_epoch']}, validation Macro F1 {meta['best_validation_macro_f1']!r}. Selection remains strictly greater Macro F1, with the earliest epoch retained on ties. Probabilities and AUC do not affect selection. Every epoch's 141 resolved-validation logits, probabilities, labels and predictions are saved, including epochs without a new checkpoint. Training losses across different normalization objectives are not directly comparable.",
      '![Learning curves](learning_curves.png)',
      '## EXP-000 versus EXP-003 versus EXP-004 classification', common.table(completion_table(classes,pcs,routing,timings)),
      'Full precision values are retained in tables and CSV/JSON. Macro metrics give equal class weight; weighted F1 uses reference support. Undefined metrics use the original zero convention. Historical comparison predictions/metrics are retrieved from sealed validation artifacts, not refitted. Previous checkpoint probability scores come from the preserved diagnostic inference; EXP-004 comparison scores use its selected epoch resolved-validation pass. Epoch padding is to a multiple of eight, while prior diagnostic inference used original final-inference dynamic padding; small floating-point differences are possible.',
      '## Per-class metrics, distributions and confusion errors',common.table(pcs),
      common.table([{'Method':c['method'],'Scope':scope,**{n:c['predicted_'+n.lower()+'_'+suffix] for n in NAMES}} for c in classes for suffix,scope in [('resolved','141 resolved'),('all','158 complete')]]),
      'Rows=true class; columns=prediction. Resolved validation only. ![Confusion matrices](confusion_validation.png)']
    for method in METHODS:
        sections += ['### '+method,common.table(common.read_csv(out/f'confusion_{method}_validation.csv'))]
    sections += [common.table([{'Method':c['method'],**{k:c[k] for k in ['hard_to_easy','hard_to_medium','medium_to_easy','easy_to_medium','easy_to_hard','underestimation_rate','overestimation_rate']}} for c in classes]),
      'Minority recall must be assessed alongside precision, false-positive higher-tier assignments and changes in Easy recall. More Medium/Hard assignments do not establish better classification or routing.',
      '## Probability ranking and true-class-conditioned scores',common.table(scores),
      common.table([{'Epoch':r['epoch'],**r['probability_diagnostics']} for r in logs]),
      common.table(selected['by_actual_class']),
      '![True-class-conditioned probability distributions by epoch](probability_distributions_by_epoch.png)',
      'One-versus-rest AUC measures ranking, not argmax recovery or calibration. Mean score shifts across epochs are saved even if label metrics tie. The selected epoch table includes means and standard deviations by actual class; the distributions and raw logits show overlap. Actual minority requests receiving higher relevant scores can coexist with predominantly Easy decisions. Raw logits and Easy-minus-minority margins are saved for all epoch validation requests; selected full-158 validation scores are additionally saved for routing provenance. No offsets, thresholds or calibrators were fitted.',
      '## Validation routing cost and quality',common.table(routing),
      'All methods use recorded benchmark responses and bills for the same 158 questions, including 17 unresolved questions. Always Strong supplies the savings/correctness-loss reference. Hard-to-Easy and Medium-to-Easy errors concern resolved labels; routing outcomes use actual recorded model success, which need not be monotonic across tiers. No paid LLM call occurs. Classifier overhead is excluded from the LLM dollar bills. Existing-style bootstrap intervals condition on these fitted models and do not represent training-seed uncertainty.',
      '## Computation and overhead',common.table(timings),common.table([meta]),
      'EXP-000/EXP-003 latency and inference memory are retrieved historical measurements; EXP-004 is measured now with the same FP32 prediction protocol, batch4, warmup4, five full validation passes and the first100 single requests. Timings include tokenization, transfer and CUDA synchronization. They are descriptive, not a controlled speed comparison across machine states. Training duration includes validation, score diagnostics and checkpoint writes. GPU peak memory is reported as allocated and reserved; epoch peaks are cumulative. Process RSS includes the runtime and libraries.',
      'Environment: '+json.dumps(env,ensure_ascii=False),
      'Captured warnings: '+json.dumps(common.read_json(out/'warnings.json'),ensure_ascii=False),
      '## Findings, interpretation and retention decision',
      f"EXP-004 minus direct reference EXP-003: Macro F1 {f1diff:+.17g}; routing correctness {100*quality:+.17g} percentage points; total recorded cost ${cost:+.17g} ({100*cost/oldroute['total_cost_usd']:+.17g}%). Selected resolved prediction counts are {behavior}. These are observed validation outcomes, not test results.",retain,
      'The hypothesis concerns normalization, not guaranteed class balance in every gradient or guaranteed capability separability. Changes in probability ranking must be reported separately from changed decisions and routing. If classification improves but routing does not, the experiment does not demonstrate deployment benefit. Any extra routing cost must be assessed against actual answer-quality gain. A negative result does not invalidate the analytical denominator effect, and does not prove class imbalance, truncation or encoder choice irrelevant.',
      '## Limitations and single next step',
      'One seed, three epochs, only 19 Medium and 9 Hard validation examples, and repeated exploratory validation reuse limit inference. Validation also selects the checkpoint, so these are not unbiased final-generalization estimates. The original warn_only deterministic setting permits residual GPU nondeterminism. Prior score comparisons use independently collected inference passes; later-epoch prior checkpoints are unavailable. Fixed-tier labels, one observed response per selected LLM/question and unresolved deployment mismatch remain unchanged. No additional hyperparameter, threshold, learning-rate or input-policy experiment was run.',nextstep,
      '## Preservation and audit',
      'All EXP-000 through EXP-003 artifacts, prior diagnostics, global models/data/configurations, original source files and historical reports are protected by SHA-256. Only new EXP-004 paths receive outputs; registry and report notes receive append-only entries backed up under tracking_before/. Test Macro F1 remains blank. The runner refuses an existing experiment ID/directory and stops on failure without automatic retraining or configuration fallback. Verify with `.venv/Scripts/python.exe scripts/run_exp004.py --verify-only`. STOP after EXP-004.']
    notes='\n\n## EXP-004: Fixed-denominator weighted cross-entropy (7 December 2026)\n\n'+\
      'One authorized three-epoch original-prefix DistilBERT run from the original pinned pretrained checkpoint changed only EXP-003 loss normalization from sum-of-target-weights to actual example count. Training-only class weights, seed42, learning rate2e-5, optimizer, scheduler, FP16, batch4/accumulation4, final partial-batch handling, labels/splits/pool and original validation selection rule were unchanged.\n\n'+\
      common.table(completion_table(classes,pcs,routing,timings))+'\n\n'+\
      common.table(scores)+'\n\n'+\
      f"Selected epoch {meta['best_epoch']}; training {meta['training_seconds']!r}s; allocated GPU peak {meta['gpu_peak_allocated_mib']!r} MiB, reserved {meta['gpu_peak_reserved_mib']!r} MiB. Macro F1 change versus EXP-003 {f1diff:+.17g}; routing correctness change {100*quality:+.17g} pp; routing cost change ${cost:+.17g}. Resolved predicted class counts: {behavior}. "+retain+'\n\n'+\
      'All per-epoch logits/probabilities, classification metrics, per-class distributions, confusion matrices, selected scores, routing choices and computational measurements are preserved in experiments/EXP-004_distilbert_fixed_denominator/. Classification uses141 resolved validation rows; routing uses158 including17 unresolved. Previous experiments/diagnostics are unchanged, test metrics remain blank, and no paid calls or further changes occurred. Small minority counts, one seed, repeated exploratory validation and selection limit conclusions.\n\n'+nextstep+'\n\n'+\
      'Complete report: experiments/EXP-004_distilbert_fixed_denominator/experiment_report.md. This recommendation has not been executed. Stop after EXP-004.\n'
    return '\n\n'.join(sections)+'\n',notes
