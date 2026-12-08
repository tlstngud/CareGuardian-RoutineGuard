"""Tier 1 — Jetson MinuteEncoder.

★ Spec v1.3.7: all-zero patch mask defense — encode_daily_patch_tokens() may flatten
to B*1440 batch and some minutes (e.g. wear-off) have every patch invalid.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.sisa_block import SISABlock


class MinuteEncoder(nn.Module):
    out_dim = 768

    def __init__(self, in_dim: int = 256, hidden_dim: int = 768, n_blocks: int = 6, n_heads: int = 8):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.blocks = nn.ModuleList(
            [SISABlock(hidden_dim, n_heads=n_heads, d_state=16, bidirectional=True) for _ in range(n_blocks)]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        nn.init.normal_(self.cls_token, std=0.02)
        self.out_dim = hidden_dim

    def forward(self, patch_tokens: torch.Tensor, patch_mask: torch.Tensor | None = None) -> torch.Tensor:
        """patch_tokens [B, 6, 256] + patch_mask [B, 6] → minute_embed [B, 384]."""
        B = patch_tokens.size(0)

        # ★ v1.3.7: all-zero patch mask defense
        all_invalid = None
        if patch_mask is not None:
            all_invalid = patch_mask.sum(dim=-1) == 0  # [B] bool
            if all_invalid.any():
                patch_tokens = patch_tokens.clone()
                patch_mask = patch_mask.clone()
                patch_tokens[all_invalid] = 0.0
                patch_mask[all_invalid, 0] = 1.0  # dummy valid → avoids NaN inside attention

        x = self.in_proj(patch_tokens)  # [B, 6, H]
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)  # [B, 7, H]

        if patch_mask is not None:
            cls_mask = torch.ones(B, 1, device=patch_mask.device, dtype=patch_mask.dtype)
            full_mask = torch.cat([cls_mask, patch_mask], dim=1)
        else:
            full_mask = None

        for block in self.blocks:
            x = block(x, mask=full_mask)

        x = self.norm(x)
        minute_embed = x[:, 0, :]

        # ★ v1.3.7: force all-invalid sample output to zero (downstream sanity)
        if all_invalid is not None and all_invalid.any():
            minute_embed = minute_embed.clone()
            minute_embed[all_invalid] = 0.0

        return minute_embed
