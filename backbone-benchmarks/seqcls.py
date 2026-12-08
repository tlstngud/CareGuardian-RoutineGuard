"""Shared sequence-classifier head over a swappable backbone (SISA vs Transformer).

Everything (input projection, RoPE, pooling, head, init) is IDENTICAL across
backbones — only the layer type differs, so any metric gap reflects the backbone.
"""
import torch
import torch.nn as nn

from .common import RMSNorm, precompute_rope_freqs
from .sisa import SISALayer
from .transformer import TransformerLayer


class SeqClassifier(nn.Module):
    def __init__(self, backbone: str, in_ch: int, d_model=128, n_head=4,
                 n_layer=4, d_ff=256, d_state=16, n_classes=1, max_len=512):
        super().__init__()
        self.backbone = backbone
        self.in_proj = nn.Linear(in_ch, d_model)
        if backbone == "sisa":
            self.layers = nn.ModuleList(
                [SISALayer(d_model, n_head, d_state, d_ff) for _ in range(n_layer)])
        elif backbone == "transformer":
            self.layers = nn.ModuleList(
                [TransformerLayer(d_model, n_head, d_ff) for _ in range(n_layer)])
        else:
            raise ValueError(f"unknown backbone {backbone}")
        self.final_norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

        d_head = d_model // n_head
        cos, sin = precompute_rope_freqs(d_head, max_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, L, C] -> logits [B]
        h = self.in_proj(x)
        L = h.size(1)
        cos, sin = self.rope_cos[:L], self.rope_sin[:L]
        for layer in self.layers:
            h = layer(h, cos, sin)
        h = self.final_norm(h)
        pooled = h.mean(dim=1)          # mean over time (identical for both backbones)
        return self.head(pooled).squeeze(-1)
