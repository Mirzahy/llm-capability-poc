"""Report all predeclared EXP-006 policies; never optimize or choose a seed."""
import csv
import json
import numpy as np
import run_exp001 as common
from exp006_policies import POLICIES,nondominated


def finalize(root,out,plan,classes,pcs,routes,pairs,overhead,classifiers,pareto,calibration_diagnostics):
    def write(name,value):
        with (out/name).open('x',encoding='utf-8') as f:f.write(value+'\n')
    merged=[]
    for c in classes:
        r=next(r for r in routes if r['seed']==c['seed'] and r['policy']==c['policy'])
        merged.append({'seed':c['seed'],'policy':c['policy'],**{k:c[k] for k in ['accuracy','macro_precision','macro_recall','macro_f1','weighted_f1','hard_to_easy','medium_to_easy',
            'predicted_easy_resolved','predicted_medium_resolved','predicted_hard_resolved','predicted_easy_all','predicted_medium_all','predicted_hard_all']},
            **{k:r[k] for k in ['correct_n','correct_answer_rate','total_cost_usd','cost_per_correct_usd','savings_vs_strong','correctness_loss_vs_strong_pp']}})
    with (out/'combined_assessment_results.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(merged[0]));w.writeheader();w.writerows(merged)
    statistics=[]
    for policy in POLICIES:
        selected=[r for r in merged if r['policy']==policy]
        for key in merged[0]:
            if key in ['seed','policy']:continue
            values=np.array([r[key] for r in selected],float)
            statistics.append({'policy':policy,'metric':key,'seeds':4,'mean':float(values.mean()),'sample_sd':float(values.std(ddof=1)),
                'minimum':float(values.min()),'maximum':float(values.max())})
    with (out/'policy_seed_summary.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(statistics[0]));w.writeheader();w.writerows(statistics)
    tradeoffs=[]
    for row in pairs:
        if row['policy']=='argmax':continue
        q=row['correct_answers_delta'];cost=row['cost_delta_usd']
        description=('same observed cost/quality' if q==0 and abs(cost)<1e-12 else
                     'higher quality at lower/equal cost' if q>0 and cost<=0 else
                     'lower cost at equal/higher quality' if cost<0 and q>=0 else
                     'lower/equal quality at higher/equal cost' if q<=0 and cost>=0 else
                     'quality-cost tradeoff')
        tradeoffs.append({'seed':row['seed'],'policy':row['policy'],'comparison_vs_argmax':description,
            'correct_answers_delta':q,'correctness_delta_pp':row['correctness_delta_pp'],'cost_delta_usd':cost})
    with (out/'tradeoffs_vs_argmax.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(tradeoffs[0]));w.writeheader();w.writerows(tradeoffs)
    wins=[r for r in tradeoffs if r['comparison_vs_argmax'] in ['higher quality at lower/equal cost','lower cost at equal/higher quality']]
    frontiers=[{'seed':s,'nondominated_policies':', '.join(r['policy'] for r in pareto if r['seed']==s and r['nondominated'])} for s in [7,21,42,123]]
    mean_points=[]
    for policy in POLICIES:
        selected=[r for r in merged if r['policy']==policy]
        mean_points.append({'policy':policy,'correct_n':float(np.mean([r['correct_n'] for r in selected])),
                            'total_cost_usd':float(np.mean([r['total_cost_usd'] for r in selected]))})
    mean_points.extend({'policy':r['policy'],'correct_n':r['correct_n'],'total_cost_usd':r['total_cost_usd']} for r in routes if r['seed']=='shared')
    mean_frontier=nondominated(mean_points)
    summary={'pareto_per_seed':frontiers,'descriptive_mean_frontier':mean_frontier,
        'nonbaseline_policy_seed_cases_with_observed_pareto_improvement_vs_argmax':len(wins),'assessment_cases_compared':16,
        'policy_choice_made_from_assessment':False,'reliable_independent_improvement_established':False,
        'reason':'only5 Hard/10 Medium assessment examples; calibration4 Hard; assessment already used in original checkpoint selection and prior analyses; four seeds share the same questions'}
    with (out/'interpretation_summary.json').open('x',encoding='utf-8') as f:json.dump(summary,f,indent=2)
    strong=next(r for r in routes if r['policy']=='always_strong')
    sections=['# EXP-006: Cost-aware routing decision rules',
        '7 December 2026. Exploratory frozen-classifier study. Zero classifier training runs; no final-test evaluation.',
        '## Research objective and principal methodological limitation',
        'This experiment evaluates whether lightweight decisions applied to existing fixed-denominator DistilBERT scores improve the observed quality-cost tradeoff over each frozen model’s original argmax router. Four retained seeds7,21,42,123 are all reported, without seed selection. Seed42 is the EXP-004 checkpoint referenced by EXP-005; the other three are EXP-005 B checkpoints.',
        '**The assessment subset is disjoint from new policy calibration, but is not a genuinely untouched independent holdout.** The full validation set previously selected these classifier checkpoints and informed EXP-004/EXP-005/diagnosis. Splitting it now cannot undo that reuse. There are only5 resolved Hard assessment examples and4 Hard calibration examples. Consequently, this study cannot establish a reliable independent improvement or confirmatory deployment superiority, even when observed cost/quality points are favorable.',
        '## Protocol fixed before parameter fitting',
        common.table(plan['subset_counts']),
        'Within each original label(-1 unresolved,0 Easy,1 Medium,2 Hard), question IDs are ordered by SHA256("EXP-006-fixed-question-split-v1|"+qid). The first floor(n/2) are calibration, the remainder assessment. There are158 distinct question groups, and calibration/assessment question and group sets are disjoint. The same fixed IDs are used for every seed, policy and control. The original corpus partitions and labels are unchanged; fixed_question_partitions.csv and split_ids.json save the exact allocation. Stratification uses labels only to ensure coverage; it does not use costs, successes or classifier outcomes to select favorable subsets.',
        'Calibration contains77 requests, including69 resolved and8 unresolved. Assessment contains81, including72 resolved and9 unresolved. Classification excludes unresolved labels; routing retains all81. One assessment Hard request changes Hard recall by20 percentage points, and one Medium request changes Medium recall by10 points. These denominators preclude precise minority assessment.',
        'experiment_config.json was saved before any policy fit. Every seed’s fitted table and outcome-free assessment choices were then saved and hashed before any assessment metrics were computed; see all_calibration_parameters_locked.json. No candidates were added, penalties changed or seeds dropped after assessment. Five policies per seed and three shared constant controls were predeclared.',
        '## Decision rules and fixed operating points',
        common.table([{'Policy':'argmax','Definition':'Highest original frozen class probability; primary same-seed reference'},
          {'Policy':'margin_005','Definition':'Lowest fixed tier whose class score is within0.05 of the largest score; fixed threshold, no tuning'},
          {'Policy':'cost_lambda_0','Definition':'Maximize estimated correctness; lambda=0 probability per USD'},
          {'Policy':'cost_lambda_1','Definition':'Maximize estimated correctness minus1 times estimated USD cost'},
          {'Policy':'cost_lambda_5','Definition':'Maximize estimated correctness minus5 times estimated USD cost'},
          {'Policy':'always_small / always_medium / always_strong','Definition':'Shared constant controls on exactly the same81 assessment requests'}]),
        'For cost-aware rules, maximizing q_j-lambda*c_j is equivalent to maximizing the estimated gain over Small, (q_j-q_Small)-lambda*(c_j-c_Small). Ties choose lower estimated cost, then lower tier index. Lambda values0,1,5 are predetermined sensitivity points, not inferred acceptable quality-loss budgets. All are reported. The margin rule prefers a lower capability tier, which need not be the lowest realized-cost model. No assessment outcome, cost, label, threshold or best-policy criterion enters the decision function.',
        '## Calibration-only success and cost estimation',
        'DistilBERT outputs probabilities of the fixed capability labels, not calibrated probabilities that each LLM will answer correctly. They are not substituted directly for LLM success. For each frozen seed, calibration requests are grouped into three bins using the original classifier argmax. For each of the three LLMs j, calibration recorded binary successes define the global rate g_j=(S_j+1)/(77+2). The success estimate in bin b is q_bj=(S_bj+10*g_j)/(n_b+10). Shrinkage strength10 and the global Beta(1,1) smoothing are fixed, not tuned; an empty bin falls back to the global rate.',
        'This is a small empirical bin-calibration table (three outcomes in three bins), not a trained neural classifier, temperature fit or assumption of calibrated raw class scores. It does not impose monotonic LLM success. Per-LLM expected costs are the mean recorded bills across calibration only; these pooled costs ignore request-specific output-length variation. Assessment realized costs are used solely after choices are locked to compute routing bills, never as decision inputs. The replay has all three recorded outcomes per calibration question, enabling this counterfactual lookup; such evidence would require appropriate collection in a deployment.',
        'Assumptions: calibration binary successes generalize within predicted-tier bins; records are representative; past realized cost averages predict future cost. These assumptions are weakly supported with77 calibration records and tiny minority classes. The parameter tables save bin counts, successes, global rates and all expected costs. In-sample calibration Brier scores are optimistic and do not demonstrate calibration. The following separately measured assessment diagnostics evaluate the locked estimates without refitting:',
        common.table(calibration_diagnostics),
        '## Per-seed classification on the disjoint policy-assessment subset',
        common.table([{'seed':r['seed'],'policy':r['policy'],**{k:r[k] for k in ['accuracy','macro_precision','macro_recall','macro_f1','weighted_f1','hard_to_easy','medium_to_easy','predicted_easy_resolved','predicted_medium_resolved','predicted_hard_resolved']}} for r in merged]),
        'All metrics use the original definitions and class ordering, with undefined class metrics set to0. Each row uses the identical72 resolved assessment requests. A route decision is also treated as a predicted capability tier for classification diagnostics, although the cost-aware policies optimize estimated utility rather than label accuracy. Full158 validation numbers from previous experiments are not directly compared with these subset values.',
        '## Per-class precision, recall and F1',common.table(pcs),
        '## Confusion matrices',
        'Rows=true class, columns=chosen tier;72 resolved assessment records. ![Per-seed policy confusion matrices](confusion_assessment.png)']
    for seed in [7,21,42,123]:
        for policy in POLICIES:
            sections += [f'### Seed {seed}: {policy}',common.table(common.read_csv(out/f'seeds/seed-{seed:03d}/{policy}/confusion_assessment.csv'))]
    sections += ['## Actual recorded routing quality and cost',
        common.table([{'seed':r['seed'],'policy':r['policy'],**{k:r[k] for k in ['correct_n','correct_answer_rate','total_cost_usd','cost_per_correct_usd','savings_vs_strong','correctness_loss_vs_strong_pp']}} for r in merged]),
        f"Always Strong answers {strong['correct_n']}/81 correctly ({strong['correct_answer_rate']!r}) at ${strong['total_cost_usd']!r}. Savings and correctness loss use this same-assessment Strong reference, not the earlier full158 totals. All bills are benchmark-recorded LLM costs, excluding classifier/decision overhead. No paid API call is made. Success can be nonmonotonic across LLM tiers, so capability classification error and actual routing failure need not coincide.",
        '## Paired comparison against each seed’s argmax',common.table(tradeoffs),
        f"There are {len(wins)}/16 nonbaseline seed-policy cases that improve at least one of observed cost/quality without worsening the other, relative to same-seed argmax. This counts fixed operating-point cases, not independent confirmations or an estimate of generalization. The full paired_vs_argmax_assessment.csv includes2000 paired question-bootstrap intervals (seed2026), conditioning on the already fitted parameters. These intervals omit classifier/checkpoint-selection history, calibration-table estimation and policy multiplicity; they cannot repair the lack of a pristine holdout.",
        '## Nondominated observed strategies',common.table(frontiers),
        'Descriptive frontier of mean cost/correctness across the four seeds: '+', '.join(mean_frontier)+'.',
        'A strategy is dominated when another has no greater total recorded cost and no fewer correct answers, with at least one strict improvement. Equivalent points are retained and labelled nondominated together. The frontier includes the three constant controls, which can dominate more elaborate policies. Per-seed details are saved in pareto_assessment.csv. The mean frontier is descriptive: the four seeds share the same81 questions, constant controls are a single shared observation, and no seed or policy is selected from assessment for deployment.',
        '![Observed cost-quality tradeoffs](routing_frontiers.png)',
        '## Across-seed summaries',common.table([s for s in statistics if s['metric'] in ['accuracy','macro_f1','hard_to_easy','medium_to_easy','correct_answer_rate','total_cost_usd','cost_per_correct_usd','savings_vs_strong']]),
        'Sample standard deviation uses ddof=1. These summaries describe four frozen classifiers on the same assessment questions; they do not provide four independent data replications. Per-seed results remain primary and no best-seed result is substituted.',
        '## Classifier and decision-rule overhead',common.table(classifiers),common.table(overhead),
        'Classifier timing is a new assessment-only replay of each unchanged checkpoint, using FP32 inference, batch4, warmup4, five full81-request passes and the first81 single requests. It includes tokenization, transfers, standard argmax and CUDA synchronization. Stored original probabilities remain authoritative for policy decisions; replay mismatches, if any, are recorded and do not replace them. No weight or tokenizer is saved/modified. The CPU decision timings separately include float64 softmax from stored logits, table lookup, rule selection and input checks, over1000 batch calls and3 single calls per question. These timings are not paid LLM inference. They should not be presented as a measured end-to-end pipeline sum: classifier timing already includes its standard argmax path, and the components were timed separately. No GPU work is added by the lightweight CPU rule.',
        '## Interpretation: distinct outcomes',
        'Classification metrics describe recovery of fixed-tier labels; routing correctness describes actual selected-model success; total cost describes spending; cost per correct answer describes a ratio. None alone establishes superiority. A low cost-per-correct ratio can coexist with a large loss in absolute correctness. Higher F1 or higher-tier use can incur additional cost without useful quality gain. Observed nondominance expresses tradeoffs without inventing an acceptable quality-loss budget. Shared-calibration bin estimates and mean costs can fail on assessment; their failures are retained rather than triggering more search.',
        '## Limitations and recommendation',
        'The policy-assessment split prevents direct new parameter fitting on assessment IDs, but all81 assessment questions previously contributed to validation analyses and classifier checkpoint selection. Five Hard and ten Medium labels offer inadequate support for a reliable independent minority-performance claim. Classifier seeds are not independent question samples. The empirical success table has potentially sparse predicted bins, uses a fixed empirical prior, ignores within-bin score variation and cannot guarantee calibrated probabilities. Mean calibration costs omit request-specific bill variation. Multiple predeclared operating points and repeated exploratory validation create selection risk even without a search. No final test result or deployed quality guarantee follows.',
        '**Recommendation: finalize the current PoC as an exploratory, reproducible demonstration, while preserving the observed tradeoffs and unsuccessful policies. Further methodological investigation is required before claiming a reliable cost-aware improvement or choosing a deployment policy.** The single next methodological step is to freeze one externally specified utility/quality objective and design a prospectively untouched assessment protocol for it. Any new data collection or final-test use requires separate explicit authorization; neither is performed here. Do not choose a favorable seed or a frontier point as “best” from this assessment.',
        '## Preservation and reproducibility',
        'EXP-000 through EXP-005 and all prior diagnoses, sources, labels/splits, model weights and reports are protected by SHA-256 before/after checks. New outputs are isolated here. The protocol, exact fixed IDs, calibration-only parameters, pre-assessment decision locks, per-seed predictions/confusions, success diagnostics, actual routing bills, Pareto tables and overhead measurements are retained. The registry receives20 unique seed-policy rows with training_time=0, blank test_macro_f1 and explicit assessment scope; report notes receive an append-only entry with prior byte backups. No classifier is retrained, no threshold is tuned, and no final test data is used for optimization or evaluation.',
        'Read-only verification: `.venv/Scripts/python.exe scripts/run_exp006.py --verify-only`. The runner refuses an existing experiment directory/ID and has no automatic retry or expanded search. STOP after EXP-006.']
    write('experiment_report.md','\n\n'.join(sections))
    notes='\n\n## EXP-006: Cost-aware frozen routing decision rules (7 December 2026)\n\n'+\
        'Zero classifier fits. A protocol saved before fitting used deterministic question-ID-hash stratification of the original validation data:77 calibration (56 Easy,9 Medium,4 Hard,8 unresolved),81 assessment (57 Easy,10 Medium,5 Hard,9 unresolved). These are disjoint policy-fitting subsets, not a genuinely pristine assessment: all validation questions had already informed checkpoint selection and earlier analyses.\n\n'+\
        'Four frozen B checkpoints at seeds7,21,42,123 were retained. Five rules were fixed in advance: original argmax, lowest-tier margin0.05, and cost-aware penalties0/1/5 probability per USD. Success estimates are separate calibration-only empirical rates per LLM/predicted-tier bin with fixed shrinkage10; costs are pooled calibration-only means. No raw class probability was assumed to be LLM success, and no assessment realized cost entered decisions. Parameters and assessment decisions were saved/hashed before assessment metrics. All fixed operating points are retained without selecting a favorable seed/policy.\n\n'+\
        common.table([{'seed':r['seed'],'policy':r['policy'],**{k:r[k] for k in ['macro_f1','correct_n','correct_answer_rate','total_cost_usd','cost_per_correct_usd','savings_vs_strong']}} for r in merged])+'\n\n'+\
        common.table(frontiers)+'\n\n'+\
        f"Observed cost/quality Pareto improvement versus same-seed argmax appears in {len(wins)}/16 fixed nonbaseline seed-policy cases. This is descriptive, not reliable independent confirmation. One assessment Hard request changes recall by20 points. Full per-class precision/recall/F1, confusion matrices, paired intervals, success calibration diagnostics, all actual bills, seed summaries and classifier/decision timing measurements are preserved in experiments/EXP-006_routing_decision_rules/experiment_report.md and associated files.\n\n"+\
        'The PoC can be finalized as an exploratory reproducible demonstration. Further methodological investigation is needed before claiming a reliable cost-aware gain or selecting a deployment policy: predeclare an external utility/quality objective and a prospectively untouched assessment protocol. This recommendation does not authorize new data or final-test use. Historical evidence remains unchanged; registry entries explicitly describe72-resolved/81-total assessment and zero training. No model, label, corpus split or preprocessing change, threshold search, paid API call or final-test evaluation occurred. Stop after EXP-006.\n'
    write('report_notes_append.md',notes)
    plots(out,routes,pareto)
    print(common.table(frontiers),flush=True)
    print('Reliable independent improvement cannot be established: assessment5 Hard and prior full-validation checkpoint selection.',flush=True)


def plots(out,routes,pareto):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay
    seeds=[7,21,42,123];fig,axes=plt.subplots(4,5,figsize=(19,15))
    for i,seed in enumerate(seeds):
        for j,policy in enumerate(POLICIES):
            records=common.read_csv(out/f'seeds/seed-{seed:03d}/{policy}/confusion_assessment.csv')
            matrix=np.array([[int(r[n]) for n in ['Easy','Medium','Hard']] for r in records])
            ConfusionMatrixDisplay(matrix,display_labels=['Easy','Medium','Hard']).plot(ax=axes[i,j],colorbar=False)
            axes[i,j].set_title(f'{seed}: {policy}',fontsize=9)
    fig.tight_layout();fig.savefig(out/'confusion_assessment.png',dpi=140);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,9))
    colors={p:f'C{i}' for i,p in enumerate(POLICIES+['always_small','always_medium','always_strong'])}
    for ax,seed in zip(axes.flat,seeds):
        selected=[r for r in routes if r['seed'] in [seed,'shared']]
        frontier=[r for r in pareto if r['seed']==seed and r['nondominated']]
        points=sorted(set((r['total_cost_usd'],100*r['correct_n']/81) for r in frontier))
        ax.plot([p[0] for p in points],[p[1] for p in points],color='gray',linestyle='--',alpha=.6)
        for r in selected:
            ax.scatter(r['total_cost_usd'],100*r['correct_answer_rate'],color=colors[r['policy']],label=r['policy'])
        ax.set(title=f'Seed {seed}',xlabel='Assessment LLM cost (USD)',ylabel='Correct answers (%)')
    handles,labels=axes.flat[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=4,fontsize=8)
    fig.tight_layout(rect=[0,.09,1,1]);fig.savefig(out/'routing_frontiers.png',dpi=160);plt.close(fig)
