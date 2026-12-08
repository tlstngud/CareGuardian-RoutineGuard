"""SISA backbone wrapper.

Tries to import the author's NeurIPS 2026 SISA block from $SISA_REPO_PATH.
If unavailable, falls back to a Mamba-MHA hybrid that preserves the documented
forward signature: forward(x, mask=None) → [B, L, D].
"""
from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn

from src.models.modules.ffn import SwiGLUFFN

SISA_AVAILABLE = False
try:  # pragma: no cover — only triggers when $SISA_REPO_PATH is set up
    _sisa_path = os.environ.get("SISA_REPO_PATH")
    if _sisa_path and _sisa_path not in sys.path:
        sys.path.insert(0, _sisa_path)
    from sisa_neurips2026.model import SISABlock as _SISABase  # type: ignore

    SISA_AVAILABLE = True
except Exception:
    _SISABase = None  # type: ignore


class _MambaMHAFallback(nn.Module):
    """Bidirectional MHA + SwiGLU FFN fallback.

    Mamba/SSM-state-space is approximated with a depthwise-convolution gate, so
    the block runs anywhere without a CUDA-Mamba install.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_state: int = 16,
        ffn_mult: float = 2.5,
        bidirectional: bool = True,
        use_ssm_gate: bool = True,
    ):
        super().__init__()
        self.bidirectional = bidirectional
        self.use_ssm_gate = use_ssm_gate          # ★ backbone switch: False = pure Transformer (no SSM gate)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        if use_ssm_gate:
            self.norm_gate = nn.LayerNorm(d_model)
            self.gate_conv_f = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
            self.gate_conv_b = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1, groups=d_model)
            self.gate_proj = nn.Linear(2 * d_model if bidirectional else d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, int(d_model * ffn_mult))
        self.d_state = d_state

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # 1. self-attention (bidirectional)
        h = self.norm1(x)
        key_pad = (~mask.bool()) if mask is not None else None
        attn, _ = self.attn(h, h, h, key_padding_mask=key_pad)
        x = x + attn

        # 2. SSM-style depthwise causal/anti-causal mixing  (skipped for pure-Transformer backbone)
        if self.use_ssm_gate:
            g = self.norm_gate(x)
            if mask is not None:
                g = g * mask.unsqueeze(-1).to(g.dtype)
            g = g.transpose(1, 2)  # [B, D, L]
            f = self.gate_conv_f(g)
            if self.bidirectional:
                b = self.gate_conv_b(torch.flip(g, dims=[-1]))
                b = torch.flip(b, dims=[-1])
                g = torch.cat([f, b], dim=1)
            else:
                g = f
            g = g.transpose(1, 2)  # [B, L, ...]
            gated = self.gate_proj(g)
            if mask is not None:
                gated = gated * mask.unsqueeze(-1).to(gated.dtype)
            x = x + gated

        # 3. SwiGLU FFN
        x = x + self.ffn(self.norm2(x))
        return x


class SISABlock(nn.Module):
    """Public wrapper — delegates to NeurIPS-26 SISA when available."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        d_state: int = 16,
        ffn_mult: float = 2.5,
        bidirectional: bool = True,
    ):
        super().__init__()
        # ★ backbone switch via env RG_BACKBONE: "transformer" drops the SSM gate (pure Transformer).
        _use_gate = os.environ.get("RG_BACKBONE", "sisa").lower() != "transformer"
        if not _use_gate:
            self.block = _MambaMHAFallback(d_model, n_heads, d_state, ffn_mult, bidirectional, use_ssm_gate=False)
        elif SISA_AVAILABLE:  # pragma: no cover
            # ★ 6th-pass: even when the import succeeds, an upstream SISA build
            # may have a different __init__ signature (renamed kwargs, missing
            # `bidirectional`, etc.). Catch TypeError and fall through to the
            # fallback so the wrapper degrades instead of crashing at construction.
            try:
                self.block = _SISABase(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_state=d_state,
                    ffn_mult=ffn_mult,
                    bidirectional=bidirectional,
                )
            except TypeError as e:
                import warnings
                warnings.warn(
                    f"SISA upstream signature mismatch ({e}); using _MambaMHAFallback.",
                    stacklevel=2,
                )
                self.block = _MambaMHAFallback(d_model, n_heads, d_state, ffn_mult, bidirectional)
        else:
            self.block = _MambaMHAFallback(d_model, n_heads, d_state, ffn_mult, bidirectional)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.block(x, mask)
