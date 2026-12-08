"""Tier 0 — Phone-resident PatchEncoder (~0.2M)."""
from __future__ import annotations

import torch
import torch.nn as nn


class PatchEncoder(nn.Module):
    """Raw 10s chunk [B, 250, 3] → patch_token [B, 256]."""

    out_dim = 256

    def __init__(self, in_channels: int = 3, out_dim: int = 256):
        super().__init__()
        self.out_dim = out_dim
        # padding = kernel_size // 2 keeps shapes manageable; AdaptiveAvgPool fixes the final length.
        self.conv1 = nn.Conv1d(in_channels, 64, kernel_size=7, stride=2, padding=3)
        self.norm1 = nn.GroupNorm(8, 64)
        self.conv2 = nn.Conv1d(64, 96, kernel_size=5, stride=2, padding=2)
        self.norm2 = nn.GroupNorm(8, 96)
        self.conv3 = nn.Conv1d(96, 128, kernel_size=5, stride=2, padding=2)
        self.norm3 = nn.GroupNorm(8, 128)
        self.conv4 = nn.Conv1d(128, 192, kernel_size=3, stride=2, padding=1)
        self.norm4 = nn.GroupNorm(8, 192)
        self.act = nn.GELU()
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.proj = nn.Linear(192, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, 250, 3] → [B, out_dim]."""
        if x.dim() == 2:
            x = x.unsqueeze(0)
        x = x.transpose(1, 2)  # [B, 3, L]
        x = self.act(self.norm1(self.conv1(x)))
        x = self.act(self.norm2(self.conv2(x)))
        x = self.act(self.norm3(self.conv3(x)))
        x = self.act(self.norm4(self.conv4(x)))
        x = self.pool(x).squeeze(-1)  # [B, 192]
        return self.proj(x)

    def export_onnx(self, path: str, opset: int = 17) -> None:
        """Export to ONNX (Phone inference). dynamic_axes='batch'."""
        dummy = torch.randn(1, 250, 3)
        torch.onnx.export(
            self.eval(),
            dummy,
            path,
            opset_version=opset,
            input_names=["acc"],
            output_names=["patch_token"],
            dynamic_axes={"acc": {0: "batch"}, "patch_token": {0: "batch"}},
        )
