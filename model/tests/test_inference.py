"""Phase D — EdgePipeline integration smoke tests."""
from __future__ import annotations

from datetime import date

import numpy as np
import pytest
import torch

from src.data.normalization import FeatureNormalizer, default_methods
from src.inference.alert_aggregator import aggregate_alerts
from src.inference.boundary_handler import gather_today_neighbor
from src.inference.coldstart import is_coldstart
from src.inference.edge_pipeline import EdgePipeline
from src.inference.rag import RAGDatabase
from src.inference.summary_builder import build_history_average, build_slot_summary
from src.models.full_model import SISARoutineGuard


@pytest.fixture
def normalizer_path(tmp_path):
    from src.data.normalization import METHOD_LOG1P_ZSCORE
    rng = np.random.default_rng(0)
    data = rng.standard_normal((1024, 12)).astype(np.float32)
    # log1p_zscore columns (std-based features) must be non-negative
    methods = default_methods()
    for i, m in enumerate(methods):
        if m == METHOD_LOG1P_ZSCORE:
            data[:, i] = np.abs(data[:, i])
    n = FeatureNormalizer(methods=methods).fit(data)
    p = tmp_path / "norm.pkl"
    n.save(p)
    return str(p)


@pytest.fixture
def edge_pipeline(tmp_path, normalizer_path):
    rag = RAGDatabase(tmp_path / "rag_test", max_rows=128, enable_slot_tokens=False)
    model = SISARoutineGuard()
    return EdgePipeline(
        model=model,
        rag_db=rag,
        coldstart_config={"min_history_slots": 30, "min_today_minutes": 10},
        normalizer_path=normalizer_path,
        device="cpu",
    )


def test_gather_today_neighbor_preserves_device_dtype():
    minute_embeds = torch.randn(1440, 384)
    minute_mask = torch.ones(1440)
    neighbor, mask = gather_today_neighbor(minute_embeds, minute_mask, slot=0)
    assert neighbor.device == minute_embeds.device
    assert neighbor.dtype == minute_embeds.dtype
    # h=0 → h-1 invalid
    assert float(mask[0].sum()) == 0


def test_gather_today_neighbor_slot_23():
    minute_embeds = torch.randn(1440, 384)
    minute_mask = torch.ones(1440)
    neighbor, mask = gather_today_neighbor(minute_embeds, minute_mask, slot=23)
    assert float(mask[2].sum()) == 0


def test_build_slot_summary_keys():
    mf = np.zeros((60, 12), dtype=np.float32)
    vf = np.zeros((60, 5), dtype=np.float32)
    wf = np.ones(60, dtype=np.float32)
    s = build_slot_summary(mf, vf, wf)
    assert {"walking_minutes", "mean_activity_intensity", "hr_mean"}.issubset(s.keys())


def test_build_history_average_drops_invalid():
    """★ v1.3.8: valid_for_model=False rows excluded."""
    summaries = [
        {"walking_minutes": 10, "mean_activity_intensity": 0.5, "hr_mean": 80, "meta": {"valid_for_model": True}},
        {"walking_minutes": 0, "mean_activity_intensity": 0.0, "hr_mean": 0, "meta": {"valid_for_model": False}},
    ]
    avg = build_history_average(summaries)
    # only first sample contributes
    assert avg["avg_walking_minutes"] == 10
    assert avg["n_excluded_invalid_days"] == 1


def test_aggregate_alerts_does_not_mutate_input():
    """★ 5th-pass: caller's alert dicts must not be mutated by _merge / _init."""
    from src.inference.alert_aggregator import aggregate_alerts
    alert_a = {"severity": "medium", "reason_tags": [{"name": "walk_missing", "probability": 0.6}]}
    alert_b = {"severity": "medium", "reason_tags": [{"name": "walk_missing", "probability": 0.8},
                                                     {"name": "activity_drop", "probability": 0.5}]}
    import copy
    orig_a = copy.deepcopy(alert_a)
    orig_b = copy.deepcopy(alert_b)
    aggregate_alerts([alert_a, alert_b])
    assert alert_a == orig_a, "alert_a was mutated"
    assert alert_b == orig_b, "alert_b was mutated"


def test_aggregate_alerts_empty_reason_defended():
    """★ v1.3.4: aggregate_alerts must defend against empty reason_tags list."""
    alerts = [
        {"severity": "medium", "reason_tags": []},
        {"severity": "medium", "reason_tags": [{"name": "walk_missing", "probability": 0.8}]},
        {"severity": "medium", "reason_tags": [{"name": "walk_missing", "probability": 0.7}]},
    ]
    out = aggregate_alerts(alerts)
    # The two valid consecutive alerts merge to one.
    assert len(out) == 1
    assert out[0]["dominant_reason"] == "walk_missing"


def test_coldstart_detector_thresholds():
    assert is_coldstart(torch.zeros(90), min_slots=30)
    full = torch.ones(90)
    assert not is_coldstart(full, min_slots=30)


def test_process_replay_batch_smoke(edge_pipeline):
    rng = np.random.default_rng(2026)
    minute_features = rng.standard_normal((1440, 12)).astype(np.float32)
    vital_features = rng.standard_normal((1440, 5)).astype(np.float32)
    hr_mask = np.ones(1440, dtype=np.float32)
    wear = np.ones(1440, dtype=np.float32)
    alerts = edge_pipeline.process_replay_batch(
        minute_features_raw=minute_features,
        vital_features=vital_features,
        hr_mask=hr_mask,
        wear_flag=wear,
        user_id="smoke_user",
        date=date(2026, 4, 22),
    )
    # First-day run → every slot routes through cold-start, so aggregated list is empty.
    assert isinstance(alerts, list)


def test_30day_coldstart_accumulation_then_day31_history_full(tmp_path, normalizer_path):
    """★ Spec §11.2 + RAG v1.0.6: 30 valid cold-start days must accumulate → Day 31 history full.

    Regression for the v1.3.7 'valid_for_model=False everywhere' trap that would
    keep the user stuck in cold-start forever.
    """
    from datetime import timedelta

    rag = RAGDatabase(tmp_path / "rag_d31", max_rows=2048, enable_slot_tokens=False)
    pipeline = EdgePipeline(
        model=SISARoutineGuard(),
        rag_db=rag,
        coldstart_config={"min_history_slots": 30, "min_today_minutes": 10},
        normalizer_path=normalizer_path,
        device="cpu",
    )

    rng = np.random.default_rng(0)

    def fake_day(seed_offset):
        return {
            "minute_features": rng.standard_normal((1440, 12)).astype(np.float32),
            "vital": rng.standard_normal((1440, 5)).astype(np.float32),
            "hr_mask": np.ones(1440, dtype=np.float32),
            "wear": np.ones(1440, dtype=np.float32),
        }

    anchor = date(2026, 1, 1)
    user = "regression_user"
    for d in range(30):
        day = fake_day(d)
        pipeline.process_replay_batch(
            minute_features_raw=day["minute_features"],
            vital_features=day["vital"],
            hr_mask=day["hr_mask"],
            wear_flag=day["wear"],
            user_id=user,
            date=anchor + timedelta(days=d),
        )

    # Day 31: verify history retrieval at slot=12 finds the 30 prior days.
    history = rag.query_history_slots(user, anchor + timedelta(days=30), 12, days_back=30)
    # Center slot (slot_pos=1) of each of 30 days must all be valid_for_model=True.
    valid_centers = sum(bool(history["history_mask"][d * 3 + 1].item()) for d in range(30))
    assert valid_centers == 30, (
        f"Expected 30 valid history slots after 30-day accumulation, got {valid_centers}. "
        "valid_for_model bifurcation may be broken — first 30 days will be unreachable."
    )


def test_process_daily_batch_smoke(tmp_path, normalizer_path):
    """Phone route end-to-end: patch_tokens → encode → 24-slot loop."""
    rng = np.random.default_rng(42)
    rag = RAGDatabase(tmp_path / "rag_phone", max_rows=512, enable_slot_tokens=False)
    pipeline = EdgePipeline(
        model=SISARoutineGuard(),
        rag_db=rag,
        coldstart_config={"min_history_slots": 30, "min_today_minutes": 10},
        normalizer_path=normalizer_path,
        device="cpu",
    )
    patch_tokens = rng.standard_normal((1440, 6, 256)).astype(np.float32)
    patch_mask = np.ones((1440, 6), dtype=np.float32)
    minute_features = rng.standard_normal((1440, 12)).astype(np.float32)
    vital = rng.standard_normal((1440, 5)).astype(np.float32)
    alerts = pipeline.process_daily_batch(
        patch_tokens=patch_tokens, patch_mask=patch_mask,
        minute_features=minute_features, vital_features=vital,
        hr_mask=np.ones(1440, dtype=np.float32), wear_flag=np.ones(1440, dtype=np.float32),
        user_id="phone_user_1", date=date(2026, 4, 22),
    )
    assert isinstance(alerts, list)
    # Day 1 → 24 cold-start inserts.
    assert rag.get_stats("phone_user_1")["total_slots"] == 24


def test_alert_generator_b1_contract():
    """★ generate_alert is B=1; B>1 must fail loudly, not silently corrupt."""
    from src.inference.alert_generator import generate_alert

    slot_output_b1 = {
        "anomaly_score": torch.tensor([[0.8]]),
        "reason_tags": torch.tensor([[0.5, 0.6, 0.1, 0.2]]),
        "confidence": torch.tensor([[0.7]]),
    }
    vital_b1 = {
        "hr_context_anom": torch.tensor([[0.65]]),
        "valid_mask": torch.tensor([[1.0]]),
        "hr_residual_z": torch.tensor([[0.5]]),
    }
    today_sum = {"walking_minutes": 5, "mean_activity_intensity": 0.1, "hr_mean": 80}
    alert = generate_alert(slot_output_b1, today_sum, [], vital_b1)
    assert alert["severity"] == "high"  # anomaly>=0.7 AND hr_ctx>=0.6 AND valid

    # B=2 must raise an assertion (loud contract violation).
    slot_output_b2 = {
        "anomaly_score": torch.tensor([[0.8], [0.3]]),
        "reason_tags": torch.tensor([[0.5, 0.6, 0.1, 0.2], [0.1, 0.1, 0.1, 0.1]]),
        "confidence": torch.tensor([[0.7], [0.5]]),
    }
    with pytest.raises(AssertionError, match="B=1"):
        generate_alert(slot_output_b2, today_sum, [], None)


def test_wear_status_alert_long_non_wear(tmp_path, normalizer_path):
    """★ Plan §7.2 wear_status 별도 알림 — daytime non-wear ≥ 1h emits an alert."""
    rag = RAGDatabase(tmp_path / "rag_wear", max_rows=64, enable_slot_tokens=False)
    pipeline = EdgePipeline(model=SISARoutineGuard(), rag_db=rag, normalizer_path=normalizer_path, device="cpu")
    wear = np.ones(1440, dtype=np.float32)
    # 4 hours non-wear during daytime (240 minutes off in 10:00-14:00 window)
    wear[10 * 60 : 14 * 60] = 0
    alerts = pipeline.process_replay_batch(
        minute_features_raw=np.random.RandomState(0).randn(1440, 12).astype(np.float32),
        vital_features=np.zeros((1440, 5), dtype=np.float32),
        hr_mask=np.ones(1440, dtype=np.float32),
        wear_flag=wear,
        user_id="u_wear",
        date=date(2026, 4, 22),
    )
    wear_alerts = [a for a in alerts if a.get("kind") == "wear_status"]
    assert len(wear_alerts) == 1
    assert wear_alerts[0]["severity"] == "medium"  # 240 min → medium tier
    assert wear_alerts[0]["off_minutes_daytime"] == 240


def test_emergency_alert_path():
    """★ Plan §8.2 #4 hard-fall / SOS emergency alert."""
    from src.inference.rag import RAGDatabase
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        rag = RAGDatabase(f"{td}/rag", max_rows=32, enable_slot_tokens=False)
        pipe = EdgePipeline(model=SISARoutineGuard(), rag_db=rag, device="cpu")
        for ev in ("hard_fall", "sos"):
            alert = pipe.report_emergency_event({"event": ev, "timestamp": "2026-04-22T14:30:00"}, "u1", date(2026, 4, 22))
            assert alert["severity"] == "high"
            assert alert["kind"] == "emergency"
            assert alert["event"] == ev
        with pytest.raises(ValueError, match="unknown emergency"):
            pipe.report_emergency_event({"event": "weird"}, "u1", date(2026, 4, 22))


def test_half_day_input_fails_fast(tmp_path, normalizer_path):
    """★ 4th-pass: truncated daily inputs (e.g., 720 min) must fail with a clear AssertionError."""
    rag = RAGDatabase(tmp_path / "rag_half", max_rows=64, enable_slot_tokens=False)
    pipeline = EdgePipeline(model=SISARoutineGuard(), rag_db=rag, normalizer_path=normalizer_path, device="cpu")
    with pytest.raises(AssertionError, match="FULL day"):
        pipeline.process_replay_batch(
            minute_features_raw=np.random.randn(720, 12).astype(np.float32),
            vital_features=np.random.randn(720, 5).astype(np.float32),
            hr_mask=np.ones(720, dtype=np.float32),
            wear_flag=np.ones(720, dtype=np.float32),
            user_id="half", date=date(2026, 4, 22),
        )


def test_nan_input_sanitized_at_entry(tmp_path, normalizer_path):
    """★ 4th-pass: NaN/Inf in inputs must be sanitized at entry,
    not propagate to the downstream RAG NaN-assert crash."""
    rag = RAGDatabase(tmp_path / "rag_nan", max_rows=512, enable_slot_tokens=False)
    pipeline = EdgePipeline(model=SISARoutineGuard(), rag_db=rag, normalizer_path=normalizer_path, device="cpu")
    mf = np.random.RandomState(0).randn(1440, 12).astype(np.float32)
    mf[100, 5] = np.nan
    mf[200, 0] = np.inf
    vf = np.random.RandomState(1).randn(1440, 5).astype(np.float32)
    vf[300, 2] = -np.inf
    alerts = pipeline.process_replay_batch(
        minute_features_raw=mf,
        vital_features=vf,
        hr_mask=np.ones(1440, dtype=np.float32),
        wear_flag=np.ones(1440, dtype=np.float32),
        user_id="nan_test", date=date(2026, 4, 22),
    )
    assert isinstance(alerts, list)
    assert rag.get_stats("nan_test")["total_slots"] == 24


def test_replay_route_requires_normalizer(tmp_path):
    rag = RAGDatabase(tmp_path / "rag", max_rows=32, enable_slot_tokens=False)
    pipeline = EdgePipeline(model=SISARoutineGuard(), rag_db=rag, device="cpu")
    minute_features = np.zeros((1440, 12), dtype=np.float32)
    vital = np.zeros((1440, 5), dtype=np.float32)
    with pytest.raises(RuntimeError, match="FeatureNormalizer"):
        pipeline.process_replay_batch(
            minute_features_raw=minute_features,
            vital_features=vital,
            hr_mask=np.ones(1440),
            wear_flag=np.ones(1440),
            user_id="bad",
            date=date(2026, 4, 22),
        )
