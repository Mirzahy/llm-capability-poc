import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from exp006_policies import fixed_split,fit_success_table,decide,nondominated


def synthetic():
    return [{'qid':str(i),'group':str(i),'partition':'validation','label':i%3,'analysis_subset':'calibration',
             'scores':[1,i%2,1],'costs':[.001,.03,.06]} for i in range(12)]


def test_split_is_deterministic_disjoint_and_order_independent():
    rows=synthetic();a=fixed_split(rows);assert a==fixed_split(rows[::-1])
    assert sum(v=='calibration' for v in a.values())==6
    for cls in range(3):
        assert sum(a[r['qid']]=='assessment' for r in rows if r['label']==cls)==2


def test_reject_assessment_during_fit():
    rows=synthetic();p=np.tile([.5,.3,.2],(12,1));ids={r['qid'] for r in rows}
    rows[0]['analysis_subset']='assessment'
    with pytest.raises(ValueError):fit_success_table(rows,p,ids)


def test_shrinkage_and_empty_bin_fallback():
    rows=synthetic();p=np.tile([.5,.3,.2],(12,1));params=fit_success_table(rows,p,{r['qid'] for r in rows})
    np.testing.assert_allclose(params['global_laplace_success_probability'],[13/14,7/14,13/14])
    np.testing.assert_allclose(params['success_probability_by_bin_and_llm'][1],[13/14,7/14,13/14])
    assert params['bin_counts']==[12,0,0]


def test_margin_and_argmax_are_fixed_score_rules():
    p=np.array([[.34,.36,.30],[.20,.32,.48]])
    assert decide(p,'argmax').tolist()==[1,2]
    assert decide(p,'margin_005').tolist()==[0,2]


def test_cost_rule_uses_expected_not_raw_class_probabilities():
    params={'success_probability_by_bin_and_llm':[[.6,.8,.9]]*3,'estimated_cost_usd_by_llm':[.001,.03,.06]}
    p=np.array([[.9,.05,.05]])
    assert decide(p,'cost_lambda_0',params).tolist()==[2]
    assert decide(p,'cost_lambda_5',params).tolist()==[1]


def test_pareto_dominance_and_equivalent_points():
    rows=[{'policy':n,'total_cost_usd':c,'correct_n':q} for n,c,q in [('a',1,5),('b',2,4),('c',3,7),('d',1,5)]]
    assert nondominated(rows)==['a','c','d']
