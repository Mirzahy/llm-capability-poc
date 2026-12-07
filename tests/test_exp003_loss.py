"""Synthetic checks only: these tests do not fit or evaluate a classifier."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from weighted_loss import balanced_weights, weighted_criterion


def test_frozen_counts_and_label_order():
    labels = [2] * 70 + [0] * 493 + [1] * 111
    assert balanced_weights(labels) == [674 / 1479, 674 / 333, 674 / 210]


def test_weighted_mean_uses_target_weight_denominator():
    labels = [0, 0, 0, 1, 2]
    criterion = weighted_criterion(labels, "cpu")
    logits = torch.tensor([[1., 2., 3.], [3., 1., 2.]])
    truth = torch.tensor([0, 2])
    losses = -logits.log_softmax(-1)[torch.arange(2), truth]
    expected = (losses * criterion.weight[truth]).sum() / criterion.weight[truth].sum()
    torch.testing.assert_close(criterion(logits, truth), expected)
    assert criterion.weight.dtype == torch.float32


@pytest.mark.parametrize("labels", [[0, 1], [0, 1, 2, -1], []])
def test_reject_missing_or_unresolved_labels(labels):
    with pytest.raises(ValueError):
        balanced_weights(labels)
