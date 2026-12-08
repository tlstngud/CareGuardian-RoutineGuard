"""Sanity-check metrics (Plan §7.3)."""
from __future__ import annotations

import numpy as np


def reason_tag_accuracy(preds: list[list[str]], targets: list[list[str]]) -> float:
    if not preds:
        return 0.0
    n = 0
    correct = 0
    for p, t in zip(preds, targets):
        if not t:
            continue
        n += 1
        if set(p) & set(t):
            correct += 1
    return float(correct / max(n, 1))


def recall_at_threshold(scores: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    preds = (scores >= threshold).astype(int)
    tp = float(((preds == 1) & (labels == 1)).sum())
    fn = float(((preds == 0) & (labels == 1)).sum())
    return tp / max(tp + fn, 1.0)
