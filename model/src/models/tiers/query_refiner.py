"""Tier 3b — QueryRefiner (self-attn + cross-attn + SwiGLU FFN).

★ Spec v1.3.4: all-mask defense on both query and context.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.modules.ffn import SwiGLUFFN, masked_mean


class QueryRefinerBlock(nn.Module):
    """1) Query self-attn  → 2) Cross-attn (Q=query, KV=context)  → 3) SwiGLU FFN."""

    def __init__(self, d_model: int = 1024, n_heads: int = 8, ffn_mult: float = 2.5):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.query_self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, int(d_model * ffn_mult))

    def forward(
        self,
        query: torch.Tensor,
        context: torch.Tensor,
        query_mask: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # ★ v1.3.4: defend all-zero context / query mask (force zero + dummy valid token)
        if context_mask is not None:
            all_ctx_invalid = context_mask.sum(dim=-1) == 0
            if all_ctx_invalid.any():
                context = context.clone()
                context[all_ctx_invalid] = 0.0
                context_mask = context_mask.clone()
                context_mask[all_ctx_invalid, 0] = 1.0

        if query_mask is not None:
            all_q_invalid = query_mask.sum(dim=-1) == 0
            if all_q_invalid.any():
                query = query.clone()
                query[all_q_invalid] = 0.0
                query_mask = query_mask.clone()
                query_mask[all_q_invalid, 0] = 1.0

        # 1. Query self-attention (today neighbor mixing — H2 hypothesis)
        q_norm = self.norm1(query)
        q_pad_mask = (~query_mask.bool()) if query_mask is not None else None
        sa_out, _ = self.query_self_attn(q_norm, q_norm, q_norm, key_padding_mask=q_pad_mask)
        query = query + sa_out
        if query_mask is not None:
            query = query * query_mask.unsqueeze(-1).to(query.dtype)

        # 2. Cross-attention to history
        q_norm = self.norm2(query)
        ctx_pad_mask = (~context_mask.bool()) if context_mask is not None else None
        ca_out, _ = self.cross_attn(q_norm, context, context, key_padding_mask=ctx_pad_mask)
        query = query + ca_out

        # 3. FFN
        query = query + self.ffn(self.norm3(query))
        return query


class QueryRefiner(nn.Module):
    """Refines today {h-1, h, h+1} minute tokens against 30-day history context.

    Input:  query [B, 180, 512], context [B, 90, 512]
    Output: refined [B, 180, 512], center_cls [B, 512]
    """

    out_dim = 1024

    def __init__(self, hidden_dim: int = 1024, n_blocks: int = 6, n_heads: int = 8):
        super().__init__()
        self.slot_id_embed = nn.Embedding(3, hidden_dim)
        self.blocks = nn.ModuleList([QueryRefinerBlock(hidden_dim, n_heads) for _ in range(n_blocks)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.out_dim = hidden_dim

    def forward(
        self,
        query: torch.Tensor,
        context: torch.Tensor,
        query_mask: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B = query.size(0)
        slot_ids = torch.arange(3, device=query.device).repeat_interleave(60)
        slot_ids = slot_ids.unsqueeze(0).expand(B, -1)
        query = query + self.slot_id_embed(slot_ids)

        for block in self.blocks:
            query = block(query, context, query_mask, context_mask)
        query = self.norm(query)

        center_tokens = query[:, 60:120, :]
        center_mask = query_mask[:, 60:120] if query_mask is not None else None
        center_cls = masked_mean(center_tokens, center_mask, dim=1)

        return query, center_cls
