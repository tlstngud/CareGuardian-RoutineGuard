"""Cold-start detection."""
from __future__ import annotations

import numpy as np
import torch


def is_coldstart(history_mask, min_slots: int = 30) -> bool:
    """history_mask [90] or [B, 90]. Returns True if too few valid history slots."""
    if isinstance(history_mask, torch.Tensor):
        if history_mask.dim() <= 1:
            s = history_mask.sum().item()
        else:
            s = history_mask.sum(dim=-1).min().item()
    else:
        arr = np.asarray(history_mask)
        s = arr.sum() if arr.ndim <= 1 else arr.sum(axis=-1).min()
    return float(s) < float(min_slots)
