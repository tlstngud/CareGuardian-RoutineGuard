"""Per-slot alert generator (Spec §11.7).

Contract: EdgePipeline invokes generate_alert with B=1 tensors per slot.
The helpers use `[0]` indexing instead of `.squeeze()` so that an accidental
B>1 future call fails LOUDLY (shape mismatch) instead of silently corrupting.

★ Threshold sourcing — `threshold_config` mirrors `configs/inference/thresholds.yaml`.
  When `None`, hard-coded defaults below are used (kept identical to historic
  behaviour so existing call sites and tests do not regress). EdgePipeline
  forwards its `self.threshold_config` here so a single YAML controls both
  severity tiers and the reason/aux probability cutoffs.
"""
from __future__ import annotations

import torch

from src.data.feature_schema import REASON_TAGS
from src.inference.summary_builder import build_history_average


# Defaults — must mirror configs/inference/thresholds.yaml.
_DEFAULT_SEVERITY_RULES = {
    "high":   {"anomaly": 0.7, "hr_context": 0.6, "combine": "AND"},
    "medium": {"anomaly": 0.7, "combine": "OR"},
    "low":    {"anomaly": 0.5},
}
_DEFAULT_REASON_THRESHOLD = 0.4
_DEFAULT_AUX_THRESHOLD = 0.4


def _scalar(t) -> float:
    """Extract a python float from a [B, 1] or [1] or [] tensor (B=1 contract)."""
    if isinstance(t, torch.Tensor):
        v = t.reshape(-1)
        assert v.numel() == 1, f"generate_alert expects B=1 tensors; got shape {tuple(t.shape)}"
        return float(v.item())
    return float(t)


def _decide_severity(slot_output: dict, vital_context: dict | None, rules: dict) -> str:
    anomaly = _scalar(slot_output["anomaly_score"])
    hr_ctx = 0.0
    valid = False
    if vital_context is not None and vital_context.get("hr_context_anom") is not None:
        valid = _scalar(vital_context["valid_mask"]) > 0.5
        if valid:
            hr_ctx = _scalar(vital_context["hr_context_anom"])

    high = rules.get("high", _DEFAULT_SEVERITY_RULES["high"])
    medium = rules.get("medium", _DEFAULT_SEVERITY_RULES["medium"])
    low = rules.get("low", _DEFAULT_SEVERITY_RULES["low"])

    if (
        anomaly >= high.get("anomaly", 0.7)
        and hr_ctx >= high.get("hr_context", 0.6)
        and valid
    ):
        return "high"
    if anomaly >= medium.get("anomaly", 0.7):
        return "medium"
    if anomaly >= low.get("anomaly", 0.5):
        return "low"
    return "none"


def _extract_reason_tags(slot_output: dict, threshold: float) -> list[dict]:
    rt = slot_output["reason_tags"]
    # [B, 4] with B=1 (EdgePipeline contract) → take first row.
    if isinstance(rt, torch.Tensor):
        assert rt.shape[-1] == len(REASON_TAGS), \
            f"reason_tags last dim must be {len(REASON_TAGS)}, got {tuple(rt.shape)}"
        probs = rt.reshape(-1, len(REASON_TAGS))[0].tolist()
    else:
        probs = list(rt)
    tags = []
    for name, p in zip(REASON_TAGS, probs):
        if p >= threshold:
            tags.append({"name": name, "probability": float(p)})
    tags.sort(key=lambda r: r["probability"], reverse=True)
    return tags


def _extract_auxiliary(vital_context: dict | None, threshold: float) -> list[dict]:
    if vital_context is None:
        return []
    valid = _scalar(vital_context["valid_mask"]) > 0.5
    if not valid:
        return []
    hr_ctx = _scalar(vital_context["hr_context_anom"])
    aux = []
    if hr_ctx >= threshold:
        aux.append({"name": "HR_context_anomaly", "probability": hr_ctx})
    return aux


def _recommend_action(severity: str, reason_tags: list[dict]) -> str:
    if severity == "high":
        return "전화 또는 방문 확인"
    if severity == "medium":
        return "오후 안부 확인"
    if severity == "low":
        return "일정 점검 권장"
    return "조치 불필요"


def generate_alert(
    slot_output: dict,
    today_summary: dict,
    history_summaries: list[dict],
    vital_context: dict | None,
    today_neighbor_summaries: dict | None = None,
    threshold_config: dict | None = None,
) -> dict:
    cfg = threshold_config or {}
    severity_rules = cfg.get("severity_rules", _DEFAULT_SEVERITY_RULES)
    reason_threshold = float(cfg.get("confidence_min", _DEFAULT_REASON_THRESHOLD))
    aux_threshold = float(cfg.get("aux_threshold", _DEFAULT_AUX_THRESHOLD))

    history_avg = build_history_average(history_summaries)

    comparison = {
        "past_30day_avg": f"평균 {history_avg.get('avg_walking_minutes', 0):.0f}분 보행",
        "today": f"{today_summary['walking_minutes']}분 보행",
    }
    if today_neighbor_summaries:
        nxt = today_neighbor_summaries.get("next")
        if nxt and nxt.get("walking_minutes", 0) > 5:
            comparison["extra"] = "다음 슬롯에서 보행 패턴 감지"

    severity = _decide_severity(slot_output, vital_context, severity_rules)
    reason_tags = _extract_reason_tags(slot_output, reason_threshold)
    auxiliary = _extract_auxiliary(vital_context, aux_threshold)
    action = _recommend_action(severity, reason_tags)

    return {
        "severity": severity,
        "reason_tags": reason_tags,
        "auxiliary_tags": auxiliary,
        "comparison": comparison,
        "recommended_action": action,
    }
