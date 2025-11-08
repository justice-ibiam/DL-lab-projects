import torch
import torch.nn.functional as F


def coral_loss(logits, y_true, num_classes, class_counts=None, device='cpu'):
    # logits: (B, K-1)
    # y_true: (B,)
    batch_size = y_true.size(0)
    levels = torch.zeros(batch_size, num_classes - 1, device=device)

    # Convert class labels to cumulative binary format
    for i in range(num_classes - 1):
        levels[:, i] = (y_true > i).float()

    # Optional class weighting (helps with imbalance)
    if class_counts is not None:
        weights = torch.tensor([1.0 / class_counts[int(y)] for y in y_true], device=device)
        weights = weights / weights.mean()  # normalize
    else:
        weights = None

    return F.binary_cross_entropy_with_logits(logits, levels, weight=weights)
