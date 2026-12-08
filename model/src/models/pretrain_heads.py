"""Auxiliary pretraining heads (Stages 1-4)."""
from __future__ import annotations

import torch
import torch.nn as nn


class PatchReconstructionHead(nn.Module):
    """Stage 1 — simple MLP decoder (avoids ConvTranspose subtlety)."""

    def __init__(self, in_dim: int = 256, out_len: int = 250, out_dim: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 1024),
            nn.GELU(),
            nn.Linear(1024, out_len * out_dim),
        )
        self.out_len = out_len
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).view(-1, self.out_len, self.out_dim)


class MinuteReconstructionHead(nn.Module):
    """Stage 2 — reconstruct the 12-d minute feature from minute embedding."""

    def __init__(self, in_dim: int = 384, out_dim: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.GELU(),
            nn.Linear(256, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SlotContextPredictionHead(nn.Module):
    """Stage 3 — predict next slot embedding from current slot embed."""

    def __init__(self, d_model: int = 512):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, slot_embed: torch.Tensor) -> torch.Tensor:
        return self.proj(slot_embed)


class CrossDayContrastiveHead(nn.Module):
    """Stage 3 — project slot embed to a contrastive space."""

    def __init__(self, d_model: int = 512, proj_dim: int = 128):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, proj_dim))

    def forward(self, slot_embed: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(self.proj(slot_embed), dim=-1)


class DayOrderPredictionHead(nn.Module):
    """Stage 4 — predict whether day A is before day B."""

    def __init__(self, d_model: int = 512):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return self.classifier(torch.cat([a, b], dim=-1))


class NeighborSlotAlignmentHead(nn.Module):
    """Stage 4 — Today neighbor (H2 hypothesis) alignment loss.

    ★ 5th-pass: uses a SHARED projection so `head(x, x) == 1.0` exactly
    (raw alignment, not asymmetric query/key similarity). Independent
    proj_q and proj_k previously produced ~0 self-cosine, making the
    target +1 unreachable.
    """

    def __init__(self, d_model: int = 512):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        q = torch.nn.functional.normalize(self.proj(q), dim=-1)
        k = torch.nn.functional.normalize(self.proj(k), dim=-1)
        return (q * k).sum(dim=-1)
