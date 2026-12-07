"""Synthetic pairing/aggregation checks; no classifier fits or model inference."""
import sys
from pathlib import Path
import pytest
import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from exp005_reporting import aggregate,stats
from weighted_loss import weighted_criterion
from fixed_denominator_loss import fixed_criterion,fixed_loss


def test_sample_sd_and_range():
    r=stats([1,2,3,4]);assert r['mean']==2.5 and r['sample_sd']==pytest.approx(np.std([1,2,3,4],ddof=1))
    assert (r['minimum'],r['maximum'],r['range'])==(1.,4.,3.)


def test_pair_differences_retain_negative_runs_and_separate_original_seed():
    results=[{'seed':s,'approach':a,'source':'synthetic','best_epoch':1,'macro_f1':.4+(delta if a=='B' else 0)}
             for s,delta in [(7,.1),(21,-.2),(42,.3),(123,0)] for a in ['A','B']]
    agg,diffs,paired=aggregate(results)
    assert len(diffs)==4
    all4=next(r for r in paired if r['scope']=='all_four_seeds')
    new3=next(r for r in paired if r['scope']=='new_three_seeds')
    assert all4['mean']==pytest.approx(.05)
    assert new3['mean']==pytest.approx(-.1/3)
    assert all4['positive_B_minus_A']==2 and all4['negative_B_minus_A']==1 and all4['zero_B_minus_A']==1


def test_approaches_differ_only_in_denominator():
    training=[0]*493+[1]*111+[2]*70
    a=weighted_criterion(training,'cpu');b=fixed_criterion(training,'cpu')
    torch.testing.assert_close(a.weight,b.weight)
    logits=torch.tensor([[1.,2.,3.]]*4);labels=torch.tensor([0,0,1,2])
    torch.testing.assert_close(fixed_loss(b,logits,labels),a(logits,labels)*a.weight[labels].sum()/4)


def test_seed_reset_matches_random_head_and_independent_shuffle_generator():
    for seed in [7,21,123]:
        def draw():
            torch.manual_seed(seed)
            head=torch.nn.Linear(768,3)
            generator=torch.Generator().manual_seed(seed)
            return head.weight.detach().clone(),torch.randperm(674,generator=generator)
        ha,sa=draw();hb,sb=draw()
        torch.testing.assert_close(ha,hb);torch.testing.assert_close(sa,sb)
