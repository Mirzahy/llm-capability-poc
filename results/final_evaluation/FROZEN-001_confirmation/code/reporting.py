"""Predeclared tables, scientific figures and factual report; no model selection."""
import os
from pathlib import Path
import csv
import math
import numpy as np
from common import ROOT, OUT, PROTOCOL, read, js, csv_file, text_file, md_table
from evaluation import SEED_IDS, MEAN_ID, M


def short(id):
    tail = id.split('__')[-1]
    return tail.replace('EXP000_logistic', 'Logistic Regression').replace('EXP000_svm', 'Linear SVM').replace('EXP000_distilbert', 'Original DistilBERT').replace('fixed_denominator_seed_', 'Weighted DistilBERT seed ').replace('always_', 'Always ').replace('majority', 'Saved majority')


def interval_for(intervals, id, metric):
    return next(r for r in intervals if r['id'] == id and r['metric'] == metric)


def figures(populations):
    os.environ['MPLCONFIGDIR'] = str(OUT / 'provenance/matplotlib_cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'svg.fonttype': 'none'})
    for label, population in populations.items():
        results, intervals = population['results'], population['intervals']
        ids = list(results)
        fig, ax = plt.subplots(figsize=(10, max(4, len(ids)*.42)))
        for i, id in enumerate(ids):
            ci = interval_for(intervals, id, 'macro_f1')
            ax.hlines(i, ci['ci_low'], ci['ci_high'], color='tab:blue')
            ax.plot(results[id]['classification']['macro_f1'], i, 'o', color='tab:blue')
        ax.set(yticks=range(len(ids)), yticklabels=[short(id) for id in ids], xlabel='Resolved-request Macro F1 (95% conditional group-bootstrap interval)', title=label)
        ax.invert_yaxis()
        ax.grid(axis='x', alpha=.2)
        fig.tight_layout()
        for suffix in ('png', 'svg'):
            fig.savefig(OUT / f'figures/{label}_macro_f1.{suffix}', dpi=300)
        plt.close(fig)
        columns = 3
        rows = math.ceil(len(ids)/columns)
        fig, axes = plt.subplots(rows, columns, figsize=(12, rows*3.25), squeeze=False)
        for ax, id in zip(axes.ravel(), ids):
            cm = np.asarray(results[id]['classification']['confusion_matrix_true_rows_predicted_columns'])
            ax.imshow(cm, cmap='Blues')
            for y in range(3):
                for x in range(3):
                    ax.text(x, y, str(cm[y,x]), ha='center', va='center', color='white' if cm[y,x] > cm.max()/2 else 'black')
            ax.set(xticks=range(3), yticks=range(3), xticklabels=['Easy','Medium','Hard'], yticklabels=['Easy','Medium','Hard'],
                   xlabel='Predicted', ylabel='True', title=short(id))
        for ax in axes.ravel()[len(ids):]:
            ax.axis('off')
        fig.suptitle(label + ': resolved-request confusion matrices')
        fig.tight_layout()
        for suffix in ('png','svg'):
            fig.savefig(OUT / f'figures/{label}_confusion_matrices.{suffix}', dpi=300)
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(11, 7))
        points = {}
        for id in ids:
            r = results[id]['routing']
            key = (r['total_recorded_llm_cost_usd'], 100*r['correct_answer_rate'])
            points.setdefault(key, []).append(id)
        for (cost, quality), same in points.items():
            iscontrol = all('__always_' in id or '__majority' in id for id in same)
            ax.scatter(cost, quality, marker='s' if iscontrol else 'o', s=45)
            ax.annotate('/'.join(short(id) for id in same), (cost,quality), xytext=(5,5), textcoords='offset points', fontsize=8)
        frontier = sorted(set((results[id]['routing']['total_recorded_llm_cost_usd'], 100*results[id]['routing']['correct_answer_rate'])
                              for id in ids if results[id]['routing']['empirical_nondominated']))
        if frontier:
            ax.plot([p[0] for p in frontier], [p[1] for p in frontier], linestyle='--', alpha=.5, label='Empirical feasible frontier')
        if all(id in results for id in SEED_IDS):
            cost = np.mean([results[id]['routing']['total_recorded_llm_cost_usd'] for id in SEED_IDS])
            quality = 100*np.mean([results[id]['routing']['correct_answer_rate'] for id in SEED_IDS])
            ax.scatter(cost, quality, marker='D', facecolors='none', edgecolors='black', s=70)
            ax.annotate('Four-seed mean (not an ensemble)', (cost,quality), xytext=(5,-15), textcoords='offset points')
        ax.set(xlabel='Total as-recorded LLM response cost (USD)', ylabel='Correctly answered complete requests (%)', title=label+': routing quality and cost')
        ax.grid(alpha=.2)
        ax.margins(x=.25,y=.12)
        if frontier:
            ax.legend(loc='lower right')
        fig.tight_layout()
        for suffix in ('png','svg'):
            fig.savefig(OUT / f'figures/{label}_routing_quality_cost.{suffix}', dpi=300)
        plt.close(fig)


def historical_references(primary):
    # Called only after all new primary/S1 outputs and uncertainty are committed.
    base = ROOT / 'results/experiments/EXP-000_baseline/evidence/results'
    from common import sha
    references = []
    for name in ('classification_results.csv', 'routing_results.csv', 'per_class_results.csv', 'predictor_overhead.csv'):
        p = base / name
        if p.exists():
            references.append({'path': str(p.relative_to(ROOT)).replace('\\','/'), 'sha256': sha(p),
                               'status': 'HISTORICAL EXP-000; not fresh evaluation inputs'})
    historical = []
    with (base / 'classification_results.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            ds, method = row['dataset'], row['method']
            if method not in ('logistic', 'svm', 'distilbert'):
                continue
            id = f'{ds}__EXP000_{method}'
            new = primary[ds]['results'][id]['classification']
            oldf, oldacc = float(row['macro_f1']), float(row['accuracy'])
            deltaf, deltaacc = new['macro_f1']-oldf, new['accuracy']-oldacc
            historical.append({'id': id, 'historical_EXP000_macro_f1': oldf, 'new_FROZEN001_macro_f1': new['macro_f1'],
                               'difference_macro_f1': deltaf, 'historical_EXP000_accuracy': oldacc,
                               'new_FROZEN001_accuracy': new['accuracy'], 'difference_accuracy': deltaacc,
                               'within_1e_12': abs(deltaf) < 1e-12 and abs(deltaacc) < 1e-12})
    js('historical_EXP000_reference/index.json', {'references': references,
        'classification_reconciliation': historical,
        'scope': 'Original historical numbers read only after all frozen primary/S1 predictions, metrics and intervals were committed. No historical predictions loaded/reused.',
        'uncertainty_difference': 'Historical question bootstrap and current paired original-group bootstrap are different; no pristine holdout claim.'})
    csv_file('historical_EXP000_reference/classification_reconciliation.csv', historical)
    if not all(r['within_1e_12'] for r in historical):
        raise RuntimeError('Historical/new original baseline point discrepancy: preserve outputs and stop; no model switching/retry')
    return historical


def report(populations, p1, overhead, historical):
    text = ['# FROZEN-001 — Frozen final confirmation', '',
            'Protocol FINAL-PROTOCOL-v1, sealed manifest `b2d8d31d78383c8be40312d3be124ea39ea298b5ab304c6d5536f399937212a0`. One separately authorized execution. All ten main checkpoints, two saved majority references and six constant controls were retained; no fitting, new LLM generation, paid API call, policy adaptation or seed selection occurred.', '',
            '**The test partition was previously exposed in EXP-000.** Subsequent development was informed partly by its weaknesses. This is a disclosed frozen confirmation on the existing partition, not pristine independent validation. Sealing does not repair earlier exposure, validation reuse or held-out-availability conditioning in model-pool eligibility.', '',
            'The fixed routing pool is deepseek-v3.1-terminus / deepseek-r1-0528 / gpt-5. The target remains minimum observed successful fixed tier. Classifier input is request text only; routing decisions use original class argmax and the sealed mapping. Unresolved requests are excluded only from classification and remain failures with selected costs in routing.', '']
    primary = {ds: populations[ds] for ds in ('simpleqa','livecodebench')}
    findings = {}
    for ds, pop in primary.items():
        fitted = {id: r for id, r in pop['results'].items() if '__EXP000_' in id or id in SEED_IDS}
        top = max(r['classification']['macro_f1'] for r in fitted.values())
        best = [short(id) for id,r in fitted.items() if r['classification']['macro_f1'] == top]
        findings[ds] = {'highest_measured_macro_f1': top, 'highest_methods': best}
        constant_dominated = [f"{short(d['id'])} by {d['constant_dominators']}" for d in pop['dominance']
                              if d['id'] in fitted and d['constant_dominators']]
        text += [f'## {ds}: primary as-recorded confirmation', '',
                 f"Classification n={len([r for r in pop['rows'] if r['label']>=0])}; routing n={len(pop['rows'])}. Highest measured fitted-candidate Macro F1: {', '.join(best)} ({top:.6f}). This descriptive ranking does not select a seed or establish superiority.", '',
                 md_table(['Method','Accuracy','Macro precision','Macro recall','Macro F1','95% conditional F1 interval','Weighted F1'],
                          [[short(id),c['accuracy'],c['macro_precision'],c['macro_recall'],c['macro_f1'],
                            f"[{interval_for(pop['intervals'],id,'macro_f1')['ci_low']:.6f}, {interval_for(pop['intervals'],id,'macro_f1')['ci_high']:.6f}]", c['weighted_f1']]
                           for id,r in pop['results'].items() for c in [r['classification']]]), '',
                 'Saved majority and constant-vector classification rows are descriptive sanity controls, not additional trained candidate selection.', '',
                 md_table(['Method','Class','Support','Precision','Recall','F1'],
                          [[short(id),['Easy','Medium','Hard'][pc['label']],pc['support'],pc['precision'],pc['recall'],pc['f1']]
                           for id,r in pop['results'].items() for pc in r['classification']['per_class']]), '',
                 md_table(['Method','Resolved predicted E/M/H','All-complete chosen E/M/H','Hard→Easy','Medium→Easy','Under / over resolved n'],
                          [[short(id),str(r['classification']['predicted_counts_resolved']),str(r['routing']['predicted_counts_all_complete']),
                            r['routing']['hard_to_easy_n'],r['routing']['medium_to_easy_n'],f"{r['routing']['under_routing_n']} / {r['routing']['over_routing_n']}"] for id,r in pop['results'].items()]), '',
                 md_table(['Method','Correct / N','Correct %','Total USD','Average USD','USD / correct','Savings vs Strong %','Correctness loss pp'],
                          [[short(id),f"{r['routing']['correct_n']} / {len(pop['rows'])}",100*r['routing']['correct_answer_rate'],
                            r['routing']['total_recorded_llm_cost_usd'],r['routing']['average_cost_usd_per_request'],r['routing']['cost_per_correct_usd'],
                            100*r['routing']['savings_vs_always_strong'] if r['routing']['savings_vs_always_strong'] is not None else None,
                            r['routing']['correctness_loss_vs_always_strong_pp']] for id,r in pop['results'].items()]), '',
                 'Negative correctness loss denotes higher recorded correctness than Always Strong. Savings use the same complete-request population. Bills exclude unmonetized classifier, judging and execution overhead.', '',
                 md_table(['Method','Empirical nondominated','Constant dominators'], [[short(d['id']),d['nondominated'],d['constant_dominators'] or 'None'] for d in pop['dominance']]), '',
                 'Dominance is descriptive for observed cost and correctness; pointwise intervals do not establish frontier membership in new populations. More powerful selections, higher F1 and lower cost per correct answer are distinct conclusions.', '',
                 'Fitted candidates dominated by at least one constant router: ' + ('; '.join(constant_dominated) if constant_dominated else 'none on these observed requests') + '.', '',
                 '### Confusion matrices (true rows; predicted columns)', '']
        for id,r in pop['results'].items():
            text += [f'**{short(id)}**', '', md_table(['True / Predicted','Easy','Medium','Hard'],
                    [[name]+row for name,row in zip(['Easy','Medium','Hard'],r['classification']['confusion_matrix_true_rows_predicted_columns'])]), '']
    lcb = primary['livecodebench']['results']
    base = lcb['livecodebench__EXP000_distilbert']
    deltaf = [lcb[id]['classification']['macro_f1']-base['classification']['macro_f1'] for id in SEED_IDS]
    deltaq = [100*(lcb[id]['routing']['correct_answer_rate']-base['routing']['correct_answer_rate']) for id in SEED_IDS]
    summarykeys = ['accuracy','macro_precision','macro_recall','macro_f1','weighted_f1','easy_recall','medium_recall','hard_recall',
                   'correct_answer_rate','correct_n','total_recorded_llm_cost_usd','average_cost_usd_per_request','cost_per_correct_usd',
                   'savings_vs_always_strong','correctness_loss_vs_always_strong_pp','hard_to_easy_n','medium_to_easy_n']
    text += ['## Four-seed results and primary P1', '',
             md_table(['Metric','Mean','Sample SD','Min','Max','Range'], [[k]+[M.seed_summary([lcb[id]['flat'][k] for id in SEED_IDS])[v] for v in ['mean','sample_sd','minimum','maximum','range']] for k in summarykeys]), '',
             md_table(['P1 contrast','Difference Macro F1','95% paired cluster interval','Finite replicates'],
                      [['Four-seed mean − original DistilBERT',p1['difference'],f"[{p1['ci_low']:.6f}, {p1['ci_high']:.6f}]",p1['valid_replicates']]]), '',
             f"All four checkpoints are reported. Macro F1 improved over original DistilBERT in {sum(v>0 for v in deltaf)}/4 seeds; routing correctness improved in {sum(v>0 for v in deltaq)}/4. Seed-specific F1 differences are {deltaf}; correctness differences in percentage points are {deltaq}.", '',
             'The four-seed mean is the arithmetic mean of seed-specific metrics, not ensemble predictions or four independent test datasets. Cost-per-correct summary is a mean of ratios. Seed variability is descriptive with four fixed seeds. P1 compares a developed weighted method with one original unweighted checkpoint and does not isolate normalization causally; EXP-005 provided the matched A/B validation evidence.', '']
    s1 = populations['S1_simpleqa']
    sq = primary['simpleqa']
    effects = []
    for id in sq['results']:
        a,b = sq['results'][id],s1['results'][id]
        effects.append({'id': id, 'primary_macro_f1':a['classification']['macro_f1'],'S1_macro_f1':b['classification']['macro_f1'],
                        'delta_macro_f1':b['classification']['macro_f1']-a['classification']['macro_f1'],
                        'primary_correct_percent':100*a['routing']['correct_answer_rate'],'S1_correct_percent':100*b['routing']['correct_answer_rate'],
                        'delta_correctness_pp':100*(b['routing']['correct_answer_rate']-a['routing']['correct_answer_rate']),
                        'primary_cost_usd':a['routing']['total_recorded_llm_cost_usd'],'S1_cost_usd':b['routing']['total_recorded_llm_cost_usd'],
                        'delta_cost_usd':b['routing']['total_recorded_llm_cost_usd']-a['routing']['total_recorded_llm_cost_usd']})
    csv_file('sensitivity/S1_simpleqa_exclude_anomalies/primary_vs_S1.csv',effects)
    text += ['## S1 — predefined SimpleQA anomaly exclusion', '',
             'Primary analysis retained all original records and bills. S1 excludes the three preidentified affected test requests for every method/control: 652 complete and 365 resolved. It reuses locked primary predictions, with no new inference. All remaining labels, scores and costs are unchanged; Always Strong uses the same filtered denominator. No training/validation rows were changed. The nine source anomalies across all splits include five negative completion-token metadata defects; zero bills/empty outputs do not establish free inference or intrinsic inability.', '',
             md_table(['Method','Primary F1','S1 F1','Δ F1','Primary correct %','S1 correct %','Δ pp','Primary USD','S1 USD','Δ USD'],
                      [[short(r['id'])]+[r[k] for k in ['primary_macro_f1','S1_macro_f1','delta_macro_f1','primary_correct_percent','S1_correct_percent','delta_correctness_pp','primary_cost_usd','S1_cost_usd','delta_cost_usd']] for r in effects]), '',
             f"Maximum absolute F1 change across listed methods/controls is {max(abs(r['delta_macro_f1']) for r in effects):.6f}; maximum absolute routing-correctness change is {max(abs(r['delta_correctness_pp']) for r in effects):.6f} percentage points. S1 is a case-mix sensitivity, not corrected costs or a replacement target. Full filtered metrics, per-class tables, confusion matrices and intervals are saved separately. Primary overhead measurements are referenced, not remeasured on the filtered requests.", '',
             '## Prediction overhead and historical training duration', '',
             md_table(['Method','Cold load s','Batch median ms/request','Single median ms','Single p95 ms','CPU RSS peak MiB','RSS delta MiB','GPU allocated / reserved MiB','Historical training s'],
                      [[r['id'],r['cold_load_seconds'],r['batch_amortized_median_ms'],r['single_request_median_ms'],r['single_request_p95_ms'],r['rss_peak_mib'],r['rss_peak_delta_mib'],
                        f"{r['gpu_peak_allocated_mib']} / {r['gpu_peak_reserved_mib']}" if r['gpu_peak_allocated_mib'] is not None else 'Not applicable',r['historical_training_seconds']] for r in overhead]), '',
             'Measurements follow the sealed fresh-subprocess procedure on the pinned RTX3050 Laptop GPU and software environment. Five full passes and first100 sorted single-request calls follow one first-four warmup. RSS is sampled every50ms with an end sample; absolute process memory includes libraries and is not an exact instantaneous peak. GPU allocation/reservation are PyTorch values after warmup, not total-board usage. Classical/control GPU values are null. Constant-vector timings measure decision allocation/return, not a classifier. Historical training durations have different instrumentation and are not new training measurements. No computational overhead is monetized or added to recorded LLM bills.', '',
             '## Paired uncertainty, historical reconciliation and limitations', '',
             'Exactly10000 original-request-group bootstrap draws per primary dataset and S1 were shared across candidates, controls and the four fixed seeds; all group member questions and multiplicities were retained. Classification masks were applied after each draw. Seeds were not resampled. Total-cost intervals scale bootstrap mean cost to original population size. Fixed three-class zero-division rules and undefined-ratio/null handling were preserved; missing-class/undefined replicate counts and full draw/replicate evidence accompany the intervals. Only P1 is the predefined primary inferential contrast; other comparisons/intervals are descriptive pointwise, without p-values or simultaneous familywise claims.', '',
             md_table(['Original baseline','Historical EXP-000 F1','New FROZEN-001 F1','Difference'], [[r['id'],r['historical_EXP000_macro_f1'],r['new_FROZEN001_macro_f1'],r['difference_macro_f1']] for r in historical]), '',
             'Historical baseline test artifacts are indexed separately under historical_EXP000_reference/. Old predictions were not reused. Historical/new original-baseline point metrics reconcile within1e-12; their uncertainty procedures differ. This agreement does not restore holdout independence.', '',
             'LiveCodeBench has only24 Medium and11 Hard test requests; SimpleQA Medium support is66. Small-support recall/F1 and intervals can be unstable. Four seeds do not multiply that support. Other limits include conditional resolved-only classification, unresolved requests in deployment, non-monotonic LLM successes, one recorded stochastic answer, scoring/harness uncertainty, source empty-output/accounting anomalies, provider/historical cost comparability and possible benchmark exposure in pretraining. Full-corpus evaluation availability influenced original pool eligibility even though training outcomes drove ranking. Conditional bootstrap intervals do not quantify all these uncertainties.', '',
             '## Research conclusions supported by the complete history', '',
             'The PoC implements reproducible request-only prediction of an empirical, fixed-pool capability target and separates classification from routing quality/cost. Original baselines, unsuccessful weighting/truncation experiments, probability diagnosis, controlled loss-normalization experiment and paired-seed validation replication are preserved alongside this frozen confirmation. The measured seed-level tables establish the direction and variability of the retained improvement on this previously exposed partition; they do not establish universal capability prediction or a deployable optimal policy. Any gain in minority identification must be read with its actual routing correctness and expenditure. Empirical constant-baseline dominance and feasible frontiers identify trade-offs without selecting a favorable seed or inventing an acceptable quality-loss budget.', '',
             'No final DOCX, retraining, policy adjustment, new sensitivity, repricing, changed labels or further experiment was performed. All original models/data, experiments, registry, diagnosis/audit evidence and the sealed protocol remain protected by pre/post hashes. STEP10 expressly authorizes an append-only factual report-notes entry, separately recorded from the plan prohibition on automatic notes updates. The final output manifest records the protocol and runner identities, execution evidence and preserved-source checks.', '',
             'Machine-readable classification/per-class/routing/confusion/predicted-count tables, all four seed summaries/differences, primary_P1_difference.csv, descriptive comparisons, paired draws/replicate metrics, S1 effects, latency/memory records, scientific PNG/SVG figures and provenance are retained in this confirmation directory. STOP after FROZEN-001.']
    js('research_findings.json', {'highest_measured_fitted_macro_f1': findings,
        'all_four_seed_f1_differences':deltaf,'all_four_seed_correctness_differences_pp':deltaq,
        'primary_P1':p1,'S1_effects':effects,'four_seed_mean_is_not_ensemble':True,'prior_test_exposure':True})
    value = '\n'.join(text) + '\n'
    text_file('final_evaluation_report.md', value)
    text_file('confirmation_report.md', '# FROZEN-001 confirmation report\n\nThe complete final report is [final_evaluation_report.md](final_evaluation_report.md). See manifest.json for output integrity and provenance.\n')
    return findings, effects
