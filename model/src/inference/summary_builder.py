"""Per-slot summary + history average (Spec §11.6)."""
from __future__ import annotations

import numpy as np

from src.data.feature_schema import FeatureIdx


def build_slot_summary(minute_features: np.ndarray, vital_features: np.ndarray, wear_flag: np.ndarray) -> dict:
    """[60, 12], [60, 5], [60] → dict.

    ★ NaN guard: `json.dumps` emits literal `NaN` (non-standard JSON) for NaN
    floats; any JSON-strict consumer (JS dashboards, exporters) would break.
    Replace NaN/Inf with 0 before reduction.
    """
    mf = np.nan_to_num(np.asarray(minute_features), nan=0.0, posinf=0.0, neginf=0.0)
    vf = np.nan_to_num(np.asarray(vital_features), nan=0.0, posinf=0.0, neginf=0.0)
    wf = np.nan_to_num(np.asarray(wear_flag), nan=0.0, posinf=0.0, neginf=0.0)

    walking_minutes = int((mf[:, int(FeatureIdx.WALKING_FREQ_DOMINANT)] > 0.5).sum())
    mean_activity = float(mf[:, int(FeatureIdx.ACTIVITY_INTENSITY)].mean())
    still_ratio = float(mf[:, int(FeatureIdx.STILL_RATIO)].mean())
    movement_entropy = float(mf[:, int(FeatureIdx.MOVEMENT_ENTROPY)].mean())
    acc_mag = float(mf[:, int(FeatureIdx.ACC_MAGNITUDE_MEAN)].mean())

    valid_mask = wf > 0.5
    if valid_mask.any():
        hr_mean = float(vf[valid_mask, 0].mean())
        hr_std = float(vf[valid_mask, 1].mean())
    else:
        hr_mean = 0.0
        hr_std = 0.0

    return {
        "walking_minutes": walking_minutes,
        "mean_activity_intensity": mean_activity,
        "still_ratio": still_ratio,
        "movement_entropy_mean": movement_entropy,
        "acc_magnitude_mean": acc_mag,
        "hr_mean": hr_mean,
        "hr_std": hr_std,
        "wear_ratio": float(wf.mean()),
    }


def build_history_average(history_summaries: list[dict]) -> dict:
    """Mean over the user's last-30-day same-slot summaries.

    ★ v1.3.3: empty-list NaN defense.
    ★ v1.3.8: drop records with meta.valid_for_model = False.
    """
    if not history_summaries:
        return {}

    valid_summaries = [s for s in history_summaries if s.get("meta", {}).get("valid_for_model", True)]
    if not valid_summaries:
        return {"n_days": 0, "n_excluded_invalid_days": len(history_summaries)}

    walking_list = [s.get("walking_minutes", 0) for s in valid_summaries]
    activity_list = [s.get("mean_activity_intensity", 0) for s in valid_summaries]
    valid_hr = [s.get("hr_mean", 0) for s in valid_summaries if s.get("hr_mean", 0) > 0]

    return {
        "avg_walking_minutes": float(np.mean(walking_list)) if walking_list else 0.0,
        "avg_activity_intensity": float(np.mean(activity_list)) if activity_list else 0.0,
        "avg_hr_mean": float(np.mean(valid_hr)) if valid_hr else 0.0,
        "std_walking_minutes": float(np.std(walking_list)) if len(walking_list) > 1 else 0.0,
        "n_days": len(valid_summaries),
        "n_excluded_invalid_days": len(history_summaries) - len(valid_summaries),
    }
