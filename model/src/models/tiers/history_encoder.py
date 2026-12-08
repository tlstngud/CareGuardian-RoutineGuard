"""Tier 3a — HistoryEncoder.

Inputs:
  slot_embeds  [B, 90, 512]
  day_offset   [B, 90]   0=oldest, 29=yesterday
  slot_pos     [B, 90]   {0=h-1, 1=h, 2=h+1}
  day_type     [B, 90]   0..6
  history_mask [B, 90]   1=valid

Output: history_context [B, 90, 512]
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.sisa_block import SISABlock


class HistoryEncoder(nn.Module):
    out_dim = 1024

    def __init__(
        self,
        hidden_dim: int = 1024,
        n_blocks: int = 10,
        n_heads: int = 8,
        d_state: int = 32,
        day_offset_levels: int = 30,
        slot_pos_levels: int = 3,
        day_type_levels: int = 7,
    ):
        super().__init__()
        self.day_offset_embed = nn.Embedding(day_offset_levels, hidden_dim)
        self.slot_pos_embed = nn.Embedding(slot_pos_levels, hidden_dim)
        self.day_type_embed = nn.Embedding(day_type_levels, hidden_dim)
        self.blocks = nn.ModuleList(
            [SISABlock(hidden_dim, n_heads=n_heads, d_state=d_state, bidirectional=True) for _ in range(n_blocks)]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.out_dim = hidden_dim

    def forward(
        self,
        slot_embeds: torch.Tensor,
        day_offset: torch.Tensor,
        slot_pos: torch.Tensor,
        day_type: torch.Tensor,
        history_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = slot_embeds + self.day_offset_embed(day_offset) + self.slot_pos_embed(slot_pos) + self.day_type_embed(day_type)
        for block in self.blocks:
            x = block(x, mask=history_mask)
        out = self.norm(x)
        # ★ 4th-pass: re-mask after final LayerNorm.
        # LayerNorm re-normalizes each token independently, so invalid positions
        # that should have been zero-driven get rescaled back to std≈1, leaking
        # garbage into downstream pooling. Explicit final mask ensures invalid
        # rows are zero — downstream consumers can safely mean-pool without
        # re-masking.
        if history_mask is not None:
            out = out * history_mask.unsqueeze(-1).to(out.dtype)
        return out
