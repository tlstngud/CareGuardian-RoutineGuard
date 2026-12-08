"""Aggregate consecutive same-reason slot alerts (Spec §11.8)."""
from __future__ import annotations

SEVERITY_ORDER = {"none": 0, "low": 1, "medium": 2, "high": 3}


def _max_sev(s1: str, s2: str) -> str:
    return s1 if SEVERITY_ORDER[s1] >= SEVERITY_ORDER[s2] else s2


def _init(alert: dict, slot_idx: int, reason: str) -> dict:
    """Initialize a segment from a slot alert.

    ★ 5th-pass: deep-copy `reason_tags` (and `auxiliary_tags`) so subsequent
    `_merge` updates don't mutate the caller's input alert dict. `{**alert}` is
    a SHALLOW spread; mutable lists/dicts would be shared, and `_merge` does
    `existing['probability'] = max(...)` + `current['reason_tags'].append(...)`.
    """
    out = {**alert}
    out["reason_tags"] = [dict(r) for r in alert.get("reason_tags", [])]
    out["auxiliary_tags"] = [dict(a) for a in alert.get("auxiliary_tags", [])]
    out["start_slot"] = slot_idx
    out["end_slot"] = slot_idx
    out["dominant_reason"] = reason
    out["time_range"] = f"{slot_idx:02d}:00–{slot_idx + 1:02d}:00"
    out["merged_count"] = 1
    return out


def _merge(current: dict, alert: dict, slot_idx: int) -> dict:
    current["end_slot"] = slot_idx
    current["time_range"] = f"{current['start_slot']:02d}:00–{slot_idx + 1:02d}:00"
    current["severity"] = _max_sev(current["severity"], alert["severity"])
    current["merged_count"] += 1
    for r in alert["reason_tags"]:
        existing = next((x for x in current["reason_tags"] if x["name"] == r["name"]), None)
        if existing:
            existing["probability"] = max(existing["probability"], r["probability"])
        else:
            current["reason_tags"].append(r)
    return current


def aggregate_alerts(slot_alerts: list[dict | None]) -> list[dict]:
    """Collapse consecutive same-reason alerts into one.

    ★ v1.3.4: empty reason_tags defended (max() on empty list).
    """
    if not slot_alerts:
        return []
    aggregated: list[dict] = []
    current: dict | None = None
    for slot_idx, alert in enumerate(slot_alerts):
        if alert is None or alert.get("severity") == "none":
            if current is not None:
                aggregated.append(current)
                current = None
            continue
        if not alert.get("reason_tags"):
            if current is not None:
                aggregated.append(current)
                current = None
            continue
        dominant_reason = max(alert["reason_tags"], key=lambda r: r["probability"])["name"]
        if current is None:
            current = _init(alert, slot_idx, dominant_reason)
        elif current["dominant_reason"] == dominant_reason and current["end_slot"] == slot_idx - 1:
            current = _merge(current, alert, slot_idx)
        else:
            aggregated.append(current)
            current = _init(alert, slot_idx, dominant_reason)
    if current is not None:
        aggregated.append(current)
    return aggregated
