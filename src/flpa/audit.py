from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset


def loss_scores(model: nn.Module, dataset: Dataset, indices: list[int]) -> np.ndarray:
    """Return negative per-example loss; larger values predict membership."""
    loader = DataLoader(Subset(dataset, indices), batch_size=256, shuffle=False)
    scores: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for x, y in loader:
            losses = nn.functional.cross_entropy(model(x), y, reduction="none")
            scores.append((-losses).cpu().numpy())
    return np.concatenate(scores)


def roc_metrics(member: np.ndarray, nonmember: np.ndarray, fprs: list[float]) -> dict[str, float]:
    """Exact rank AUC and empirical ROC summaries, with ties handled by trapezoids."""
    y = np.concatenate([np.ones(len(member)), np.zeros(len(nonmember))])
    scores = np.concatenate([member, nonmember])
    order = np.argsort(-scores, kind="stable")
    y = y[order]
    scores = scores[order]
    thresholds = np.r_[0, np.flatnonzero(np.diff(scores)) + 1, len(scores)]
    tp = np.r_[0, np.cumsum(y)][thresholds]
    fp = thresholds - tp
    tpr = tp / len(member)
    fpr = fp / len(nonmember)
    result = {"roc_auc": float(np.trapz(tpr, fpr)), "attack_advantage": float(np.max(tpr - fpr))}
    for target in fprs:
        eligible = tpr[fpr <= target]
        result[f"tpr_at_fpr_{target:g}"] = float(np.max(eligible)) if len(eligible) else 0.0
    return result


def calibrated_accuracy(cal_member: np.ndarray, cal_nonmember: np.ndarray, member: np.ndarray, nonmember: np.ndarray) -> tuple[float, float]:
    candidates = np.unique(np.concatenate([cal_member, cal_nonmember]))
    accuracies = [((cal_member >= t).sum() + (cal_nonmember < t).sum()) / (len(cal_member) + len(cal_nonmember)) for t in candidates]
    threshold = float(candidates[int(np.argmax(accuracies))])
    accuracy = ((member >= threshold).sum() + (nonmember < threshold).sum()) / (len(member) + len(nonmember))
    return threshold, float(accuracy)

