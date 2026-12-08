"""Tier 2 (compact "whole-model SISA" family) — HourSISAEncoder.

Drop-in for ``HourSlotEncoder`` (same interface) built from the official SAC SISA blocks
(``sisa.SISABlock`` from ext/sisa-sac, imported unchanged, NoPE, causal):

    tokens = [ valid minutes (time order) | HOUR_READ | padding ]      L = 61
    slot_embed   = final_norm(x)[HOUR_READ]                            [B', d]
    slot_minutes = final_norm(x)[minute positions], scattered back to their original
                   minute index and re-masked (slot_minutes[invalid] = 0)  [B', 60, d]

Masks (M2, exact, as in ``HistorySISAReader``): the SAC attention takes no mask, so the valid minutes
are stable-sorted to the front and HOUR_READ sits right after them (read index ``valid.sum(1)``,
i.e. ``n_valid``); by causality neither HOUR_READ nor any valid minute ever sees a padded minute.
Minute order comes from causality plus the forget/decay terms (no positional table).

* ``minute_mask=None`` means all 60 minutes are valid (``forward_replay``'s history path); the
  sort is skipped (it would be the identity) and HOUR_READ is at index 60.
* An all-invalid hour gives ``slot_embed = 0`` and ``slot_minutes = 0`` (v7's v1.3.6 defense).
* ``reset_parameters()`` = SAC init per block (W_C=0, alpha_b=-5, forget_b=4, lambda_raw=-1,
  theta std .01, norms 1) + this module's HOUR_READ / final norm / optional in_proj.
  **Never** apply the trainers' ``reinit()``; ``ft_common.safe_reinit`` refuses this class.

``sisa`` is imported lazily inside ``__init__`` (same guard as ``history_reader._import_sisa``), so
importing ``src.models`` keeps working where the SAC package is not installed.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.tiers.history_reader import _import_sisa, sisa_provenance


class HourSISAEncoder(nn.Module):
    """Causal SAC SISA stack over one hour of minute embeddings -> (slot_embed, slot_minutes)."""

    def __init__(
        self,
        in_dim: int = 256,
        d_model: int = 256,
        n_layer: int = 4,
        n_head: int = 4,
        d_ff: int = 688,
        d_state: int = 32,
        attn_impl: str = "auto",
        n_minutes: int = 60,
    ):
        super().__init__()
        sisa = _import_sisa()
        from sisa.modeling import RMSNorm

        self.n_minutes = int(n_minutes)
        # One shared config for every block (set_attn_impl mutates it), as in sisa.SISAModel.
        self.cfg = sisa.SISAConfig(vocab_size=1, d_model=d_model, n_layer=n_layer, n_head=n_head, d_ff=d_ff,
                                   d_state=d_state, max_seq_len=self.n_minutes + 1, attn_impl=attn_impl)
        self.in_proj = nn.Identity() if in_dim == d_model else nn.Linear(in_dim, d_model)
        self.read_token = nn.Parameter(torch.zeros(d_model))
        self.layers = nn.ModuleList([sisa.SISABlock(self.cfg, i) for i in range(n_layer)])
        self.final_norm = RMSNorm(d_model, self.cfg.norm_eps)
        self.out_dim = d_model
        self.sisa_provenance = sisa_provenance(sisa)          # plain attribute, not in state_dict
        self.reset_parameters()

    # ------------------------------------------------------------------ init / backend
    @torch.no_grad()
    def reset_parameters(self) -> None:
        std = self.cfg.init_std
        for layer in self.layers:
            layer.reset_parameters()
        nn.init.ones_(self.final_norm.weight)
        nn.init.normal_(self.read_token, std=std)
        if isinstance(self.in_proj, nn.Linear):
            nn.init.normal_(self.in_proj.weight, std=std)
            nn.init.zeros_(self.in_proj.bias)

    def set_attn_impl(self, impl: str) -> None:
        self.cfg.replace(attn_impl=impl)        # validates (raises on a bad shape for triton*)
        self.cfg.attn_impl = impl

    @property
    def attn_impl(self) -> str:
        return self.cfg.attn_impl

    # ------------------------------------------------------------------ forward
    def forward(self, minute_embeds: torch.Tensor, minute_mask: torch.Tensor | None = None,
                return_hidden: bool = False):
        """minute_embeds [B', 60, in_dim] + minute_mask [B', 60] (1 = valid) | None ->
        slot_embed [B', d], slot_minutes [B', 60, d]."""
        Bp, L, _ = minute_embeds.shape
        dev = minute_embeds.device
        # Residual stream in the parameter dtype (as in HistorySISAReader and sisa.SISAModel, whose embeddings set it):
        # fp32 under bf16 autocast (the adapter hands over bf16; the blocks' matmuls still run in bf16, only the
        # residual adds stay fp32), bf16 for a model cast with .to(bfloat16). No-op in plain fp32.
        x = self.in_proj(minute_embeds).to(self.read_token.dtype)
        r = self.read_token.view(1, 1, -1).expand(Bp, 1, -1).to(x.dtype)
        x = torch.cat([x, r], dim=1)                                        # [B', L+1, d], READ at index L
        if minute_mask is None:
            order = None
            read_idx = torch.full((Bp,), L, dtype=torch.long, device=dev)
        else:
            valid_m = minute_mask.to(device=dev) > 0
            valid = torch.cat([valid_m, torch.ones(Bp, 1, dtype=torch.bool, device=dev)], dim=1)
            # M2 compaction: valid minutes first (time order), then READ, then padding.
            order = torch.argsort((~valid).to(torch.int8), dim=1, stable=True)
            x = x.gather(1, order.unsqueeze(-1).expand(-1, -1, x.size(-1)))
            read_idx = valid.sum(1) - 1                                     # = n_valid minutes

        for layer in self.layers:
            x = layer(x)
        x = self.final_norm(x)

        slot_embed = x[torch.arange(Bp, device=dev), read_idx]
        if order is None:
            slot_minutes = x[:, :L]
        else:
            # scatter-back: inverse permutation, so back[:, j] = state of original token j
            inv = torch.empty_like(order).scatter_(1, order, torch.arange(L + 1, device=dev).expand(Bp, -1))
            back = x.gather(1, inv.unsqueeze(-1).expand(-1, -1, x.size(-1)))
            slot_minutes = back[:, :L] * valid_m.unsqueeze(-1).to(x.dtype)        # re-mask invalid minutes
            # v7's all-invalid defense (multiplying by 1.0 is exact, so no host sync / branch is needed)
            keep = valid_m.any(dim=1).to(x.dtype)
            slot_embed = slot_embed * keep.unsqueeze(-1)
            slot_minutes = slot_minutes * keep.view(-1, 1, 1)
        if return_hidden:
            return slot_embed, slot_minutes, x, order, read_idx
        return slot_embed, slot_minutes
