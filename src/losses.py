import torch
import torch.nn as nn
import torch.nn.functional as F


# class-balanced weights from Cui et al. 2019
def class_balanced_weights(class_counts, beta=0.9999):
    counts = torch.as_tensor(class_counts, dtype=torch.float64)
    effective_number = (1.0 - beta ** counts) / (1.0 - beta)
    weights = 1.0 / effective_number
    weights = weights / weights.sum() * len(counts)
    return weights.float()


class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0):
        super().__init__()
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, reduction="none")
        p_true = torch.exp(-ce)
        return ((1.0 - p_true) ** self.gamma * ce).mean()


def build_loss(method, class_counts, beta=0.9999, gamma=2.0):
    if method in ("ce", "oversample"):
        return nn.CrossEntropyLoss()
    if method == "cb":
        return nn.CrossEntropyLoss(weight=class_balanced_weights(class_counts, beta))
    if method == "focal":
        return FocalLoss(gamma)
    raise ValueError(f"Unknown method: {method}")
