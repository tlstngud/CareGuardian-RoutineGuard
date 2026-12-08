"""Boundary-aware today_neighbor gather (★ v1.3.3 device/dtype preserving)."""
from __future__ import annotations

import torch


def gather_today_neighbor(
    minute_embeds: torch.Tensor,
    minute_mask: torch.Tensor,
    slot: int,
    policy: str = "mask",
) -> tuple[torch.Tensor, torch.Tensor]:
    """minute_embeds [1440, D], minute_mask [1440] → neighbor [3, 60, D], mask [3, 60].

    slot=0  → neighbor[0] zeros, mask[0]=0
    slot=23 → neighbor[2] zeros, mask[2]=0

    ★ 5th-pass: only `policy='mask'` is currently implemented. The function
    accepts `'skip'` for forward-compat with the yaml but its behavior is
    identical — a future change would drop boundary slots from the 24-slot
    loop instead of masking. Audit found 'skip' was a phantom option; we keep
    it only in the validator so existing yamls don't break.
    """
    # ★ Defensive contract: EdgePipeline always passes 0-23 via `for h in range(24)`,
    # but a direct caller with slot=24 would index past the array and produce a
    # cryptic shape error instead of a clear violation.
    assert 0 <= slot <= 23, f"slot must be in [0, 23], got {slot}"
    device = minute_embeds.device
    dtype = minute_embeds.dtype

    neighbor = torch.zeros(3, 60, minute_embeds.size(-1), device=device, dtype=dtype)
    mask = torch.zeros(3, 60, device=minute_mask.device, dtype=minute_mask.dtype)

    if slot > 0:
        neighbor[0] = minute_embeds[(slot - 1) * 60 : slot * 60]
        mask[0] = minute_mask[(slot - 1) * 60 : slot * 60]
    neighbor[1] = minute_embeds[slot * 60 : (slot + 1) * 60]
    mask[1] = minute_mask[slot * 60 : (slot + 1) * 60]
    if slot < 23:
        neighbor[2] = minute_embeds[(slot + 1) * 60 : (slot + 2) * 60]
        mask[2] = minute_mask[(slot + 1) * 60 : (slot + 2) * 60]

    if policy not in ("mask", "skip"):
        raise ValueError(f"unknown boundary policy: {policy}")
    return neighbor, mask
