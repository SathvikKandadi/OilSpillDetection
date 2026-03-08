from __future__ import annotations

import torch


def dice_coefficient(
    preds: torch.Tensor,
    targets: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """
    Compute Dice coefficient for binary segmentation.
    Expects preds and targets shaped (N, 1, H, W) with values in [0, 1].
    """
    preds_flat = preds.view(preds.size(0), -1)
    targets_flat = targets.view(targets.size(0), -1)

    intersection = (preds_flat * targets_flat).sum(dim=1)
    denom = preds_flat.sum(dim=1) + targets_flat.sum(dim=1)
    dice = (2.0 * intersection + epsilon) / (denom + epsilon)
    return dice.mean()


def iou_score(
    preds: torch.Tensor,
    targets: torch.Tensor,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """
    Compute Intersection-over-Union for binary segmentation.
    Expects preds and targets shaped (N, 1, H, W) with values in [0, 1].
    """
    preds_flat = preds.view(preds.size(0), -1)
    targets_flat = targets.view(targets.size(0), -1)

    intersection = (preds_flat * targets_flat).sum(dim=1)
    union = preds_flat.sum(dim=1) + targets_flat.sum(dim=1) - intersection

    iou = (intersection + epsilon) / (union + epsilon)
    return iou.mean()

