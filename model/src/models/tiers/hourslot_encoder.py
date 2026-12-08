"""Tier 2 — HourSlotEncoder.

★ Spec v1.3.6: all-zero minute mask defense (forward_slot boundary h=0/h=23).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.modules.ffn import SinusoidalPE
from src.models.sisa_block import SISABlock


class HourSlotEncoder(nn.Module):
    out_dim = 1024

    def __init__(self, in_dim: int = 768, hidden_dim: int = 1024, n_blocks: int = 10, n_heads: int = 8):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.minute_pe = SinusoidalPE(max_len=60, d_model=hidden_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.blocks = nn.ModuleList(
            [SISABlock(hidden_dim, n_heads=n_heads, d_state=16, bidirectional=True) for _ in range(n_blocks)]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        nn.init.normal_(self.cls_token, std=0.02)
        self.out_dim = hidden_dim

    def forward(
        self,
        minute_embeds: torch.Tensor,
        minute_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """minute_embeds [B, 60, 384] + minute_mask [B, 60] →
        slot_embed [B, 512], slot_minutes [B, 60, 512]."""
        B = minute_embeds.size(0)

        # ★ v1.3.6: all-zero minute mask defense
        all_invalid = None
        if minute_mask is not None:
            all_invalid = minute_mask.sum(dim=-1) == 0
            if all_invalid.any():
                minute_embeds = minute_embeds.clone()
                minute_mask = minute_mask.clone()
                minute_embeds[all_invalid] = 0.0
                minute_mask[all_invalid, 0] = 1.0

        x = self.in_proj(minute_embeds)
        x = self.minute_pe(x)

        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)  # [B, 61, H]

        if minute_mask is not None:
            cls_mask = torch.ones(B, 1, device=minute_mask.device, dtype=minute_mask.dtype)
            full_mask = torch.cat([cls_mask, minute_mask], dim=1)
        else:
            full_mask = None

        for block in self.blocks:
            x = block(x, mask=full_mask)
        x = self.norm(x)

        slot_embed = x[:, 0, :]
        slot_minutes = x[:, 1:, :]

        if all_invalid is not None and all_invalid.any():
            slot_embed = slot_embed.clone()
            slot_minutes = slot_minutes.clone()
            slot_embed[all_invalid] = 0.0
            slot_minutes[all_invalid] = 0.0

        # ★ 5th-pass: re-mask slot_minutes at partial-invalid positions.
        # LayerNorm re-normalizes each token independently, so invalid minutes
        # (e.g., last 30 of 60 in a wear-off slot) emerge with full-magnitude
        # activations identical to valid ones — they would leak into any
        # downstream pooling that doesn't re-mask. Explicit zeroing makes the
        # invariant `slot_minutes[invalid] == 0` hold for ALL invalid types
        # (all-invalid AND partial-invalid).
        if minute_mask is not None:
            slot_minutes = slot_minutes * minute_mask.unsqueeze(-1).to(slot_minutes.dtype)

        return slot_embed, slot_minutes
