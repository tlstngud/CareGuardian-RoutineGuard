"""VitalGuard — HR-based context module (Spec §9.8)."""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.sisa_block import SISABlock


class VitalGuard(nn.Module):
    """Sample-wise gated HR module.

    Inputs (one slot = 60 min):
      vital_features [B, 60, 5]
      hrv_features   [B, 60, 1] (optional)
      hrv_mask       [B, 60, 1] (optional)
      hr_mask        [B, 60]
      wear_flag      [B, 60]

    Outputs (dict):
      hr_residual_z   [B, 1]  regression (no sigmoid)
      hr_trend_anom   [B, 1]  sigmoid prob
      hr_context_anom [B, 1]  sigmoid prob
      valid_mask      [B, 1]  sample-wise (★ gating)
      gating_info     dict
    """

    out_dim = 256

    HRV_QUALITY_MIN = 0.5  # Plan §4.6 rule 3: HRV quality threshold

    def __init__(
        self,
        hidden_dim: int = 384,
        n_blocks: int = 6,
        n_heads: int = 8,
        use_hrv: bool = True,
        vital_dim: int = 5,
        hrv_dim: int = 1,
    ):
        super().__init__()
        self.use_hrv = use_hrv
        self.vital_dim = vital_dim
        self.hrv_dim = hrv_dim if use_hrv else 0
        # ★ Single projection: weight-sharing across HR-only and HR+HRV branches.
        # When HRV is rejected for a sample, we zero its HRV channels — the
        # `in_proj` then computes vital@W_v + 0·W_hrv = vital@W_v, which is
        # identically the HR-only result. No separate `hr_only_proj` needed.
        in_dim = vital_dim + self.hrv_dim
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.blocks = nn.ModuleList(
            [SISABlock(hidden_dim, n_heads=n_heads, d_state=16, bidirectional=True) for _ in range(n_blocks)]
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.head_residual = nn.Linear(hidden_dim, 1)
        self.head_trend = nn.Linear(hidden_dim, 1)
        self.head_context = nn.Linear(hidden_dim, 1)
        nn.init.normal_(self.cls_token, std=0.02)

    def _hrv_quality_per_sample(self, hrv_mask: torch.Tensor | None, B: int, device) -> torch.Tensor:
        """Plan §4.6 rule 3 (per-sample): HRV usable iff this sample's mask
        coverage ≥ HRV_QUALITY_MIN. Returns [B] bool tensor on `device`.
        """
        if hrv_mask is None:
            return torch.zeros(B, dtype=torch.bool, device=device)
        # hrv_mask shape: [B, 60, 1] (or [B, 60]) — reduce per-sample.
        m = hrv_mask.to(torch.float32)
        per_sample_quality = m.mean(dim=tuple(range(1, m.ndim)))  # [B]
        return per_sample_quality >= self.HRV_QUALITY_MIN

    def forward(
        self,
        vital_features: torch.Tensor,
        hrv_features: torch.Tensor | None = None,
        hrv_mask: torch.Tensor | None = None,
        hr_mask: torch.Tensor | None = None,
        wear_flag: torch.Tensor | None = None,
    ) -> dict:
        B = vital_features.size(0)
        device = vital_features.device

        # ── HRV-quality fallback (Plan §4.6 rule 3) — TRUE PER-SAMPLE ──
        # 1. Compute per-sample gate (broadcast-friendly bool tensor).
        # 2. Always go through `in_proj`; zero HRV channels for rejected samples
        #    so the projection collapses to vital@W_v (= HR-only branch). With
        #    weight sharing this is EXACTLY the HR-only result — no batch-level
        #    branch, no `hr_only_proj` dead weight. Plan §4.6 rule 3 is now
        #    correctly per-sample at the weight level.
        if self.use_hrv and hrv_features is not None:
            use_hrv_per_sample = self._hrv_quality_per_sample(hrv_mask, B, device)  # [B] bool
            hrv_for_proj = hrv_features * use_hrv_per_sample.view(B, 1, 1).to(hrv_features.dtype)
            x = torch.cat([vital_features, hrv_for_proj], dim=-1)
        else:
            use_hrv_per_sample = torch.zeros(B, dtype=torch.bool, device=device)
            # Pad HRV with zeros to match in_proj's expected input dim.
            if self.hrv_dim > 0:
                hrv_zero = torch.zeros(B, vital_features.size(1), self.hrv_dim,
                                       dtype=vital_features.dtype, device=device)
                x = torch.cat([vital_features, hrv_zero], dim=-1)
            else:
                x = vital_features
        x = self.in_proj(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)

        if hr_mask is not None:
            cls_mask = torch.ones(B, 1, device=hr_mask.device, dtype=hr_mask.dtype)
            full_mask = torch.cat([cls_mask, hr_mask], dim=1)
        else:
            full_mask = None

        for block in self.blocks:
            x = block(x, mask=full_mask)
        x = self.norm(x)
        cls_out = x[:, 0, :]

        hr_residual_z = self.head_residual(cls_out)
        hr_trend_logit = self.head_trend(cls_out)
        hr_context_logit = self.head_context(cls_out)
        hr_trend_prob = torch.sigmoid(hr_trend_logit)
        hr_context_prob = torch.sigmoid(hr_context_logit)

        # ── gating ──
        wear_ratio = (
            wear_flag.to(torch.float32).mean(dim=-1, keepdim=True)
            if wear_flag is not None
            else torch.ones(B, 1, device=device)
        )
        if hr_mask is not None:
            hr_missing_rate = 1.0 - hr_mask.to(torch.float32).mean(dim=-1, keepdim=True)
        else:
            hr_missing_rate = torch.zeros(B, 1, device=device)
        if hrv_mask is not None:
            hrv_quality = hrv_mask.to(torch.float32).mean(dim=(1, 2), keepdim=True).squeeze(-1)
        else:
            hrv_quality = torch.zeros(B, 1, device=device)

        valid_mask = ((wear_ratio >= 0.5) & (hr_missing_rate <= 0.3)).to(torch.float32)

        hr_residual_z = hr_residual_z * valid_mask
        hr_trend_prob = hr_trend_prob * valid_mask
        hr_context_prob = hr_context_prob * valid_mask
        # Logits scaled to match: invalid samples zero out — BCEWithLogits gets a
        # large negative shift instead, but the loss is then masked by valid_mask
        # in Stage 6 anyway. Keep raw logits without scaling so trainers can
        # consume them directly.

        return {
            "hr_residual_z": hr_residual_z,
            "hr_trend_anom": hr_trend_prob,
            "hr_context_anom": hr_context_prob,
            "hr_trend_logit": hr_trend_logit,
            "hr_context_logit": hr_context_logit,
            "valid_mask": valid_mask,
            "gating_info": {
                "wear_ratio": wear_ratio,
                "hr_missing_rate": hr_missing_rate,
                "hrv_quality": hrv_quality,
                # Per-sample [B] bool tensor — True iff that sample actually used HRV.
                "hrv_used": use_hrv_per_sample,
            },
        }
