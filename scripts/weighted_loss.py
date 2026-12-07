"""EXP-003: balanced class weights in the immutable Easy/Medium/Hard order."""
from collections import Counter

import torch


def balanced_weights(labels):
    labels = list(labels)
    counts = Counter(labels)
    if set(counts) != {0, 1, 2}:
        raise ValueError("Require resolved training labels containing all three classes")
    return [len(labels) / (3 * counts[i]) for i in range(3)]


def weighted_criterion(labels, device):
    return torch.nn.CrossEntropyLoss(
        weight=torch.tensor(balanced_weights(labels), dtype=torch.float32, device=device)
    )
