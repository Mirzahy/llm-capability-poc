"""Document saved validation-only diagnostics; no model loading or training."""
from pathlib import Path
import csv
import json

import numpy as np

import run_exp001 as common

ROOT=Path(__file__).resolve().parents[1]
EXPERIMENTS=ROOT/'results/experiments'
OUT=EXPERIMENTS/'distilbert_training_diagnosis_artifacts'
REPORT=EXPERIMENTS/'distilbert_training_diagnosis.md'
NAMES=['Easy','Medium','Hard']


def execute():
    if REPORT.exists() or (OUT/'diagnosis_manifest.json').exists():
        raise FileExistsError('Diagnosis report already exists; refusing duplicate append or overwrite')
    state=common.read_json(OUT/'summary.json')
    weight=common.read_json(OUT/'microbatch_weight_normalization.json')
    seal=common.read_json(OUT/'inference_manifest.json')
    common.verify_protected(seal['protected_sha256'])
    for name,h in seal['artifacts_sha256'].items():
        assert common.sha(OUT/name)==h,name
    records=common.read_csv(OUT/'validation_logits_probabilities.csv')
    ranges=[]; intervals=[]
    for name in ['EXP-000','EXP-002','EXP-003']:
        rows=[r for r in records if r['checkpoint']==name]
        assert len(rows)==141 and all(r['partition']=='validation' for r in rows)
        y=np.array([int(r['reference_label']) for r in rows])
        for cls in NAMES:
            scores=np.array([float(r['p_'+cls]) for r in rows])
            positive=scores[y==NAMES.index(cls)]; negative=scores[y!=NAMES.index(cls)]
            rng=np.random.default_rng(42)
            auc=[]
            for _ in range(2000):
                p=rng.choice(positive,len(positive),replace=True)
                n=rng.choice(negative,len(negative),replace=True)
                auc.append(float(((p[:,None]>n).sum()+.5*(p[:,None]==n).sum())/(len(p)*len(n))))
            intervals.append({'checkpoint':name,'class':cls,'lower_95':float(np.quantile(auc,.025)),
                              'upper_95':float(np.quantile(auc,.975)),'protocol':'2000 stratified validation bootstrap resamples, seed42; fixed saved checkpoint; no refit'})
            ranges.append({'Checkpoint':name,'Class score':cls,'Minimum P':float(scores.min()),'Maximum P':float(scores.max()),
                           'Standard deviation P':float(scores.std())})
    with (OUT/'auc_bootstrap_intervals.json').open('x',encoding='utf-8') as f:
        json.dump(intervals,f,indent=2)
    lookup={(r['checkpoint'],r['class']):r for r in intervals}
    probability_rows=[{'Checkpoint':r['checkpoint'],'Mean P(Easy)':r['mean_p_Easy'],'Mean P(Medium)':r['mean_p_Medium'],
                      'Mean P(Hard)':r['mean_p_Hard'],'Combined minority P':r['minority_mass_mean'],'Mean entropy (nats)':r['entropy_mean_nats']} for r in state['summary']]
    auc_rows=[{'Checkpoint':r['checkpoint'],'Class':r['class'],'Positive N':r['positive_n'],'OVR probability AUC':r['OVR_probability_AUC'],
              '95% bootstrap interval':f"[{lookup[(r['checkpoint'],r['class'])]['lower_95']:.6f}, {lookup[(r['checkpoint'],r['class'])]['upper_95']:.6f}]",
              'Minority vs Easy margin AUC':r['minority_vs_Easy_logit_difference_AUC'],
              'Exploratory permutation p (unadjusted)':r['permutation_p_two_sided_unadjusted']} for r in state['ranking']]
    margin_rows=[]
    for r in state['head']:
        rows=[v for v in records if v['checkpoint']==r['checkpoint']]
        margin_rows.append({'Checkpoint':r['checkpoint'],
            'Mean Easy-Medium logit':r['mean_feature_logits'][0]-r['mean_feature_logits'][1],
            'SD Easy-Medium logit':r['centered_logit_difference_std_vs_Easy'][1],
            'Minimum Easy-Medium logit':min(float(v['Easy_minus_Medium_logit']) for v in rows),
            'Mean Easy-Hard logit':r['mean_feature_logits'][0]-r['mean_feature_logits'][2],
            'SD Easy-Hard logit':r['centered_logit_difference_std_vs_Easy'][2],
            'Minimum Easy-Hard logit':min(float(v['Easy_minus_Hard_logit']) for v in rows)})
    head_rows=[{'Checkpoint':r['checkpoint'],'Output bias [E,M,H]':r['classifier_bias'],
               'Output weight row norms [E,M,H]':r['classifier_weight_row_L2'],
               'Head-input centered energy fraction':r['classifier_input_centered_energy_fraction'],
               'Encoder CLS centered energy fraction':r['encoder_CLS_centered_energy_fraction'],
               'Logit reconstruction max error':r['logits_reconstruction_max_abs_error']} for r in state['head']]
    losses=[]
    for name,path in [('EXP-000',EXPERIMENTS/'EXP-000_baseline/evidence/results/training_log_livecodebench_distilbert.json'),
                      ('EXP-002',EXPERIMENTS/'EXP-002_distilbert_head_tail/training_log.json'),
                      ('EXP-003',EXPERIMENTS/'EXP-003_distilbert_weighted_loss/training_log.json')]:
        for r in common.read_json(path):
            losses.append({'Experiment':name,'Epoch':r['epoch'],'Mean training loss':r['mean_train_loss'],'Validation Macro F1':r['validation_macro_f1']})
    text='\n\n'.join([
        '# DistilBERT training diagnosis: LiveCodeBench',
        '7 December 2026. Read-only analysis after EXP-003 and before any EXP-004. This is a diagnosis, not an additional trained experiment.',
        '## Principal findings',
        'The three selected checkpoints exhibit decision collapse under argmax, but not constant outputs or a complete absence of minority signal. EXP-003 materially changes probabilities despite leaving all predicted labels unchanged. Probability rankings distinguish some minority requests, especially Hard; large positive Easy-versus-minority logit offsets prevent those distinctions from changing the chosen class. These findings qualify the earlier statements of “no improvement”: the saved classification and routing metrics remain unchanged, but the internal score behavior changed.',
        'A concrete experimental-design issue should take priority over an unsupported learning-rate reduction: the balanced weighted loss is normalized separately in physical batches of four, which does not produce equal expected class coefficients. One controlled experiment changing only that normalization is recommended below. It is not executed here, and the analysis does not prove this is the sole cause of Easy-only predictions.',
        '## Scope, data and preservation',
        'Only the existing 141 resolved validation requests were passed through models: 113 Easy, 19 Medium, 9 Hard. No training or test request was inferred, scored, routed, or used to fit a probe, calibrator or threshold. No model, tokenizer, label, split, classifier configuration or previous experiment file was modified. Training counts and loss definitions were read from existing configuration records for analytical inspection. The mixed-partition source JSON was read solely to filter validation rows and verify provenance.',
        'The original saved best checkpoint is used for EXP-000; saved epoch-01 checkpoints are used for EXP-002 and EXP-003. All three selected epoch 1 because validation Macro F1 tied across the three epochs and the selection rule retained the earliest maximum. EXP-000/EXP-003 retain original prefix truncation; EXP-002 uses its original head-and-tail policy. Each model is evaluated in eval/inference mode, FP32 on CUDA, batch size 4 with original dynamic padding. Argmax predictions exactly reproduce the saved validation predictions. Probability tables are newly measured diagnostic inference, not historical probability artifacts.',
        'Full question-level logits/probabilities, statistical summaries, head diagnostics, the inference protocol and checksums are preserved in [distilbert_training_diagnosis_artifacts/](distilbert_training_diagnosis_artifacts/). The experiment registry remains unchanged because no new training experiment was run. Original report notes are preserved byte-for-byte before the append-only entry.',
        '## 1. Predicted probabilities and logits',
        common.table(probability_rows), common.table(ranges),
        'Probabilities use the standard softmax of saved-checkpoint FP32 logits, evaluated in float64 for numerical summaries. “Combined minority P” is P(Medium)+P(Hard). These softmax scores are not established calibrated success probabilities. Maximum possible three-class entropy is ln(3)=1.0986122886681098 nats. EXP-003 is much less confident than the unweighted checkpoints, despite identical argmax labels.',
        common.table(margin_rows),
        'Every Easy-minus-Medium and Easy-minus-Hard margin remains positive. Thus Easy is larger than either competing class individually, even where the combined minority probability exceeds 0.5. Argmax compares individual classes, not Easy against the union of both minorities. Absolute logit values can shift by a shared constant without changing softmax; class differences are the meaningful comparison.',
        '## 2. Scores conditional on actual capability class',
        common.table(state['grouped']),
        'On average, true Hard requests receive less Easy probability and more Hard probability than true Easy requests. True Medium requests receive more Medium probability than Easy requests. The group shifts are modest and distributions overlap; a shift in the mean does not establish a usable decision boundary. The raw CSV records exact values for every question.',
        '![Probability distributions by actual class](distilbert_training_diagnosis_artifacts/probability_distributions.png)',
        '## 3. Is there useful ranking information?', common.table(auc_rows),
        'One-versus-rest AUC measures whether the named class tends to receive a larger probability score on positive than negative validation examples; chance is 0.5. It can exceed chance even when no score is large enough to win argmax. The separate minority-versus-Easy AUC uses logit(minority)-logit(Easy) on only those two true classes. No thresholds, offsets or routing policies were selected or tested.',
        'EXP-000 Medium/Hard OVR AUC is approximately 0.631/0.787; EXP-002 is 0.650/0.825; EXP-003 is 0.686/0.804. This is evidence of limited-to-moderate validation ranking information, particularly for Hard, rather than an entirely dead head. It is not proof of improved generalization or an isolated contribution of the output layer: encoder and head were trained jointly, and input length or other correlated properties may explain some ranking.',
        'Bootstrap intervals condition on the selected checkpoint and stratify by class (2000 resamples, seed 42). Permutation values use 1000 shuffled-label resamples, seed 42, two-sided deviation from AUC 0.5, with add-one correction. Nine checkpoint/class comparisons are shown without multiplicity adjustment; p values are exploratory. Only nine Hard validation positives, repeated validation use and checkpoint selection substantially limit causal and confirmatory conclusions. Apparent AUC differences between checkpoints are descriptive, not a paired significance test of improvement.',
        '## 4. Classification-head inspection', common.table(head_rows),
        'Hooks captured the encoder CLS vector entering pre_classifier and the feature vector entering the final classifier. Logits were independently reconstructed as h W^T + b with maximum absolute error below 2.1e-7. Class ordering was checked against Easy=0, Medium=1, Hard=2; inputs produced finite scores and reproduced the saved predictions. There is no detected class-index mismatch or constant-output implementation failure.',
        'Output-layer biases are only a few 1e-4, while mean Easy-minus-minority logit gaps are roughly 0.4–2.1. The Easy preference therefore does not arise mainly from the final bias parameter; the projection of the common head-input representation supplies most of the offset. The centered feature energy is nonzero but small relative to the common feature component. Such anisotropy is not by itself proof of representation failure. Label-conditioned centroid distances and logit variation are saved in classification_head_diagnostics.json.',
        'Together, nonconstant outputs, label-associated rankings and finite feature variation support the interpretation that the encoder/head combination carries some useful distinctions but does not separate classes sufficiently under its current offsets and argmax rule. Head weight norms alone cannot prove learning. Initial randomly initialized head weights were not saved, so no head-before-versus-after update claim is made; no trained probe or encoder/head ablation was fitted.',
        '## 5. Training history and proper-score checks', common.table(losses),
        common.table([{'Checkpoint':r['checkpoint'],'Validation NLL':r['NLL'],'Multiclass Brier (sum)':r['Brier_multiclass_sum'],
                       'Training-prior constant NLL':r['training_prior_NLL'],'Training-prior constant Brier':r['training_prior_Brier'],
                       'Mean-score constant NLL (descriptive)':r['mean_probability_constant_NLL_descriptive']} for r in state['summary']]),
        'The training-prior constant uses 493/674, 111/674 and 70/674 from saved training counts. The mean-score constant uses each checkpoint’s average validation probability and is an in-sample descriptive comparison, not a deployable fitted baseline. The unweighted checkpoints modestly improve NLL/Brier over the training-prior constant, consistent with nonzero input-dependent information. EXP-003 improves NLL over its own mean-score constant, but has worse ordinary validation NLL/Brier than the original checkpoint because it shifts probability toward minorities in an Easy-dominated validation set. Reweighted training is not designed to optimize ordinary probability calibration under the original class prior.',
        'Training loss decreases in all three runs, but weighted and unweighted loss values are different objectives and must not be compared directly. The logs do not show numerical divergence at epoch resolution. They also do not contain gradient norms, per-step losses or later-epoch logits, so they cannot establish stable per-step optimization, convergence, or the absence of saturation. Only the selected epoch-1 weights remain available; later epochs may have changed rankings or confidence despite tied argmax Macro F1, but that cannot be recovered from labels alone.',
        '## 6. Why balanced weights do not imply balanced microbatch training',
        'EXP-003 correctly uses class weights N/(3 count_i) in the intended class order. The implemented default PyTorch weighted mean for a microbatch B is:',
        '```text\nL_B = sum_i_in_B w[y_i] * (-log p_i[y_i]) / sum_i_in_B w[y_i]\n```',
        'When a batch contains only Easy requests, their common weight cancels exactly: the weighted mean equals the unweighted mean. The exact probability of an all-Easy batch of four, drawn uniformly without replacement from the saved training counts, is '+repr(weight['all_Easy_batch_probability'])+'. Summing four independently normalized losses through gradient accumulation does not recover one loss normalized jointly over sixteen requests.',
        common.table([{'Class':n,'Training prior':c/674,'Configured weight':w,'Expected normalized target weight in batch4':m,'Equal-class reference':1/3}
                      for n,c,w,m in zip(NAMES,weight['counts'],weight['weights'],weight['expected_normalized_target_weight_mass'])]),
        'These expected coefficients were calculated exactly by enumerating all batch compositions (n_E+n_M+n_H=4), using multivariate hypergeometric probabilities C(493,n_E) C(111,n_M) C(70,n_H) / C(674,4). They concern scalar target coefficients under uniformly sampled batches, not measured parameter-gradient influence, which also depends on features, predictions, optimizer state and clipping. The final short batch has two requests; the table describes full batches of four and is not an exact replay of the particular training order.',
        'For a hypothetical constant-logit classifier minimizing this expected microbatch objective, the optimal probabilities equal approximately [0.4782, 0.2928, 0.2291], so Easy still wins. Actual EXP-003 mean scores [0.4496, 0.2935, 0.2569] are qualitatively compatible with such residual prior preference, but this numerical proximity is not causal proof. The correct implementation of PyTorch weighted mean is not a software error; its small-batch normalization changes what “balanced” means. Thus the negative argmax result of EXP-003 does not establish that globally balanced per-example training is ineffective.',
        '## 7. Is learning rate 1e-5 the best next experiment?',
        'A smaller learning rate is a plausible future sensitivity analysis, but it is not the most directly supported next intervention. There is no learning-rate comparison, no saved per-step instability evidence and no indication that 2e-5 numerically diverged. Loss decreased, output scores changed substantially under weighting and probability rankings contain information. Neither the saved checkpoints nor three epoch-average losses establish that excessive step size caused collapse. Reducing the rate could also leave the strong Easy offset intact or slow learning further within the same three epochs.',
        'The observed failure is specifically an argmax decision failure in the presence of some minority ranking signal. Residual class preference from the loss normalization and validation selection that cannot distinguish tied argmax checkpoints are more concrete issues than a demonstrated learning-rate problem. Neither is established as the sole cause; representation suitability, truncation, limited data and label noise remain possible contributors. Head-and-tail failing to alter predicted labels does not prove retained information has no value, since its scores are not identical.',
        '## 8. One recommended next experiment — proposed only',
        '**EXP-004: fixed-denominator balanced cross-entropy, compared directly with EXP-003.** Keep original-prefix inputs, the same training/validation IDs, labels, pool, pinned pretrained revision, seed 42, learning rate 2e-5, three epochs, AdamW settings, batch 4, accumulation 4, scheduler, clipping, FP16 and original checkpoint-selection rule. Change only the weighted-loss normalization:',
        '```python\n# Proposed future experiment; not applied to any existing model.\ncriterion = torch.nn.CrossEntropyLoss(weight=training_weights, reduction="none")\nloss = criterion(outputs.logits, labels).mean()\n# Keep the existing loss/window_size gradient-accumulation scaling.\n```',
        'The denominator becomes the actual number of examples in each microbatch, rather than the sum of its target weights. With training-only weights N/(3 count_i), the expected coefficient contributed by each class under uniform sampling is p_i w_i = 1/3. Full accumulation windows contain equal-sized microbatches, so their averaged gradients match the weighted per-example mean across that window; the original final short-window handling remains unchanged. This is an intentional objective change, not a correction to preserved EXP-003 artifacts.',
        'Hypothesis: removing the random target-weight denominator reduces the residual Easy preference and allows existing minority ranking information to affect predicted labels. This could improve minority recall/Macro F1, but can reduce precision or increase routing costs; no improvement is guaranteed. Compare full validation probability distributions and logit margins, per-class precision/recall/F1, argmax counts and Macro F1 against EXP-003 and EXP-000. Also compare correctness and recorded cost on the original 158 validation requests, including unresolved rows, with classifier overhead separate. No threshold tuning or combination with a learning-rate change should be introduced.',
        'Predeclare this single change and all metrics before fitting. Preserve the original best-validation-Macro-F1 rule and save every epoch’s validation logits/probabilities as diagnostics so tied labels no longer hide score changes; these diagnostics must not silently alter selection. Do not use the final test set. Treat any outcome as exploratory because validation has already been reused. The registered negative result of EXP-003 remains valid for its specified objective, and this diagnosis does not authorize execution of EXP-004.',
        '## Audit trail and stop condition',
        'The existing experiment files, dataset/split/model artifacts and registry passed SHA-256 integrity checks before and after inference. The diagnosis artifacts and this report are sealed separately in diagnosis_manifest.json. Future DOCX notes receive a factual append-only entry that qualifies earlier conclusions without rewriting their measurements. No model training, model saving, configuration change, threshold fitting, paid API call, routing-policy evaluation or final test evaluation occurred. Stop after this diagnosis and recommendation.'
    ])+'\n'
    with REPORT.open('x',encoding='utf-8') as f:
        f.write(text)
    notes='\n\n## Post-EXP-003 DistilBERT probability and loss-normalization diagnosis (7 December 2026)\n\n'+\
        'Read-only saved-checkpoint inference used only the 141 resolved LiveCodeBench validation requests. No training, calibration, threshold fitting, model modification, test evaluation or new experiment registration occurred. Predictions reproduced the saved Easy-only outputs for EXP-000, EXP-002 and EXP-003.\n\n'+\
        common.table(probability_rows)+'\n\n'+\
        'Unchanged classification/routing outcomes conceal changed probability behavior: EXP-003 assigns about 55.04% combined probability to Medium and Hard, although neither individually beats Easy. Medium/Hard one-versus-rest validation AUC is 0.6307161345987919/0.7870370370370371 for EXP-000, 0.6496980155306299/0.8249158249158248 for EXP-002 and 0.6863675582398618/0.8038720538720538 for EXP-003. This supports some ranking information, especially for Hard, but is exploratory evidence from only 19 Medium and 9 Hard examples. Large positive Easy logit margins prevent minority argmax decisions; the final bias parameters alone do not explain those margins. The joint encoder/head cannot be causally separated without further controlled work.\n\n'+\
        'An analytical audit of EXP-003 weighted mean normalization in physical batches of four gives expected normalized target coefficients '+repr(weight['expected_normalized_target_weight_mass'])+' for Easy/Medium/Hard, rather than equal thirds. Weights cancel on an all-Easy microbatch, whose exact sampling probability is '+repr(weight['all_Easy_batch_probability'])+'. Gradient accumulation of separately normalized microbatch losses does not remove this effect. This is a property of the valid specified objective, not an invalidation or rewrite of EXP-003. It does not prove the cause of collapse.\n\n'+\
        'The previous suggestion of a learning rate 1e-5 is revised as a research priority, not executed: the current evidence does not identify excessive learning rate. The single recommended next experiment is fixed-denominator balanced cross-entropy against EXP-003: reduction="none" followed by mean over examples, keeping all other settings including learning rate 2e-5, prefix-only policy and original selection rule unchanged. Save per-epoch scores, examine precision/recall/Macro F1 and routing quality/cost separately, and retain validation-only status. No experiment is authorized by this recommendation.\n\n'+\
        'Full report: experiments/distilbert_training_diagnosis.md. Supporting probabilities/logits, group summaries, head diagnostics, ranking uncertainty, normalization derivation and preservation checksums: experiments/distilbert_training_diagnosis_artifacts/. Later-epoch checkpoints are unavailable, so their probability evolution cannot be reconstructed. All prior findings and artifacts remain preserved; stop after diagnosis.\n'
    with (OUT/'report_notes_append.md').open('x',encoding='utf-8') as f:
        f.write(notes)
    before=(OUT/'report_notes_before.md').read_bytes()
    assert common.NOTES.read_bytes()==before,'Report notes changed concurrently'
    with common.NOTES.open('a',encoding='utf-8') as f:
        f.write(notes)
    assert common.NOTES.read_bytes().startswith(before),'Notes were not append-only'
    common.verify_protected(seal['protected_sha256'])
    manifest={'report_sha256':common.sha(REPORT),'training_runs':0,'test_evaluation':False,
        'inference_script_sha256':common.sha(ROOT/'scripts/diagnose_distilbert.py'),
        'report_script_sha256':common.sha(Path(__file__)), 'notes_after_sha256':common.sha(common.NOTES),
        'previous_experiments_and_registry_unchanged':True,
        'artifacts_sha256':{p.name:common.sha(p) for p in OUT.iterdir() if p.is_file()}}
    with (OUT/'diagnosis_manifest.json').open('x',encoding='utf-8') as f:
        json.dump(manifest,f,indent=2)
    print(common.table(probability_rows))
    print('PASS: diagnosis written, report notes appended, all prior experiments and registry unchanged; no training/test evaluation.')


if __name__=='__main__':
    execute()
