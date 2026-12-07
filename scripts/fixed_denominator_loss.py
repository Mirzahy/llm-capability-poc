"""EXP-004 loss: preserve EXP-003 training weights, average weighted examples."""
import torch
from weighted_loss import balanced_weights


def fixed_criterion(labels, device):
    return torch.nn.CrossEntropyLoss(
        weight=torch.tensor(balanced_weights(labels), dtype=torch.float32, device=device),
        reduction="none",
    )


def fixed_loss(criterion, logits, labels):
    return criterion(logits, labels).mean()
