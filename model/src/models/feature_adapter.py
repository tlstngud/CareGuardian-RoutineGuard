"""ArWISE 1-min feature → minute embedding (Stage 2 / replay route)."""
from __future__ import annotations

import torch
import torch.nn as nn


class FeatureMinuteAdapter(nn.Module):
    """3-layer MLP, ~0.2M.

    Input:  arwise_features [..., 12] normalized
    Output: minute_embed   [..., 384]
    """

    out_dim = 384

    def __init__(self, in_dim: int = 12, hidden_dim: int = 512, out_dim: int = 768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
