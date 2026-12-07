"""Synthetic mathematical checks; no model fits or benchmark inference."""
import sys
from pathlib import Path
import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from fixed_denominator_loss import fixed_criterion, fixed_loss

TRAINING = [0]*493+[1]*111+[2]*70


@pytest.mark.parametrize("targets", [[0,0,0,0],[1,1,1,1],[2,2,2,2],[0,1,2,0],[1,2]])
def test_weighted_sum_divided_by_actual_example_count(targets):
    criterion=fixed_criterion(TRAINING,"cpu")
    logits=torch.tensor([[.1,.5,-.2]]*len(targets),requires_grad=True)
    labels=torch.tensor(targets)
    expected=-(logits.log_softmax(-1)[torch.arange(len(labels)),labels]*criterion.weight[labels]).sum()/len(labels)
    actual=fixed_loss(criterion,logits,labels)
    torch.testing.assert_close(actual,expected)
    expected_gradient=torch.autograd.grad(expected,logits,retain_graph=True)[0]
    torch.testing.assert_close(torch.autograd.grad(actual,logits)[0],expected_gradient)


def test_single_class_weights_do_not_cancel():
    criterion=fixed_criterion(TRAINING,"cpu")
    logits=torch.tensor([[1.,2.,3.]]*4)
    labels=torch.zeros(4,dtype=torch.long)
    plain=F.cross_entropy(logits,labels)
    torch.testing.assert_close(fixed_loss(criterion,logits,labels),plain*criterion.weight[0])
    torch.testing.assert_close(F.cross_entropy(logits,labels,weight=criterion.weight),plain)


def test_accumulation_and_final_partial_batch():
    criterion=fixed_criterion(TRAINING,"cpu")
    logits=torch.tensor([[1.,0.,-1.],[0.,1.,-1.],[-1.,0.,1.],[1.,1.,0.]]*4)
    labels=torch.tensor([0,1,2,0]*4)
    microbatch_mean=sum(fixed_loss(criterion,logits[i:i+4],labels[i:i+4])/4 for i in range(0,16,4))
    torch.testing.assert_close(microbatch_mean,fixed_loss(criterion,logits,labels))
    # 674 examples => 169 batches: 168 full batches plus a last window of one batch with two examples.
    assert min(4,169-(168//4)*4)==1
    torch.testing.assert_close(fixed_loss(criterion,logits[:2],labels[:2])/1,
                               F.cross_entropy(logits[:2],labels[:2],weight=criterion.weight,reduction="sum")/2)


def test_weight_order_matches_exp003():
    criterion=fixed_criterion(TRAINING,"cpu")
    torch.testing.assert_close(criterion.weight,torch.tensor([674/1479,674/333,674/210]))
    assert criterion.reduction=="none"
