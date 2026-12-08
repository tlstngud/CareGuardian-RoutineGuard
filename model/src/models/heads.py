"""Output heads (anomaly / reason / confidence)."""
from __future__ import annotations

import torch
import torch.nn as nn

REASON_TAGS = [
    "walk_missing",
    "prolonged_inactivity",
    "routine_time_shift",
    "activity_drop",
]


class FP32AnomalyTap:
    """Eval-only: also run ``head_anomaly`` in float32 outside autocast on the heads' own input.

    Under bf16 autocast the anomaly logit is a bf16 number (spacing 1/16 for |z| in [8, 16)), so a saturated
    model gives many samples the exact same score; thresholded metrics (``s >= tau``) then count every tie at
    tau, and AUROC averages the ties. The tap adds ``anomaly_logit_fp32`` / ``anomaly_score_fp32`` to the heads'
    output dict (same weights, same input; the stock keys are untouched). ``remove()`` detaches it."""

    def __init__(self, model: nn.Module):
        self._h = model.heads.register_forward_hook(self._hook)

    @staticmethod
    def _hook(mod, inp, out):
        x = inp[0]
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = mod.head_anomaly(x.float())
        out["anomaly_logit_fp32"] = z
        out["anomaly_score_fp32"] = torch.sigmoid(z)

    def remove(self) -> None:
        self._h.remove()


class OutputHeads(nn.Module):
    """Input: cls_pooled [B, 512] → {anomaly [B,1], reason [B,4], confidence [B,1]}."""

    def __init__(self, in_dim: int = 1024, n_reasons: int = 4):
        super().__init__()
        self.head_anomaly = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2), nn.GELU(), nn.Linear(in_dim // 2, 1)
        )
        self.head_reason = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2), nn.GELU(), nn.Linear(in_dim // 2, n_reasons)
        )
        self.head_confidence = nn.Sequential(
            nn.Linear(in_dim, in_dim // 2), nn.GELU(), nn.Linear(in_dim // 2, 1)
        )

    def forward(self, x: torch.Tensor) -> dict:
        """Returns BOTH logits and sigmoid probabilities.

        ★ 5th-pass: emitting only sigmoid forces callers into the unstable
        `BCE(sigmoid(z), target)` pattern (gradient vanishes at saturation,
        relies on internal `log(0)` clamp). With logits exposed, trainers can
        use the numerically-stable `binary_cross_entropy_with_logits` and
        retain temperature-scaling / calibration options. Inference callers
        continue using `anomaly_score` / `reason_tags` / `confidence`
        unchanged — backward compatible.
        """
        z_a = self.head_anomaly(x)
        z_r = self.head_reason(x)
        z_c = self.head_confidence(x)
        return {
            # Probabilities (inference + backward-compat).
            "anomaly_score": torch.sigmoid(z_a),
            "reason_tags": torch.sigmoid(z_r),
            "confidence": torch.sigmoid(z_c),
            # Logits (for stable BCEWithLogits-based training).
            "anomaly_logit": z_a,
            "reason_logit": z_r,
            "confidence_logit": z_c,
        }
