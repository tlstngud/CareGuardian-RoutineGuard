"""Calibrate the screening / final thresholds (Spec §11.9)."""
from __future__ import annotations

import numpy as np


def find_best_threshold(scores: np.ndarray, labels: np.ndarray, beta: float = 1.0) -> dict:
    """Sweep thresholds, optimise F_beta."""
    thresholds = np.linspace(0.1, 0.95, 35)
    best = {"threshold": 0.5, "fbeta": -1.0, "precision": 0.0, "recall": 0.0}
    for t in thresholds:
        preds = (scores >= t).astype(int)
        tp = float(((preds == 1) & (labels == 1)).sum())
        fp = float(((preds == 1) & (labels == 0)).sum())
        fn = float(((preds == 0) & (labels == 1)).sum())
        precision = tp / max(tp + fp, 1.0)
        recall = tp / max(tp + fn, 1.0)
        denom = (beta**2 * precision) + recall
        if denom <= 0:
            continue
        fbeta = (1 + beta**2) * precision * recall / denom
        if fbeta > best["fbeta"]:
            best = {"threshold": float(t), "fbeta": float(fbeta), "precision": precision, "recall": recall}
    return best
