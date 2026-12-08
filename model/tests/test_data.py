"""Phase A — data layer tests."""
from __future__ import annotations

import numpy as np
import torch

from src.data.datasets import (
    ArWISELargeDataset,
    ArWISEReplayDataset,
    Capture24Dataset,
    PPGDaLiADataset,
)
from src.data.feature_extraction import extract_minute_features
from src.data.feature_schema import ANOMALY_AFFECTED_FEATURES, FEATURE_DIM, FeatureIdx
from src.data.masking import make_minute_mask, make_patch_mask
from src.data.normalization import FeatureNormalizer, default_methods
from src.data.synthetic_anomaly import (
    inject_activity_drop,
    inject_prolonged_inactivity,
    inject_walk_missing,
)


def test_feature_schema_constants():
    assert FEATURE_DIM == 12
    # ★ still_ratio = 1.0 (Plan §4.5 + Spec §5)
    assert ANOMALY_AFFECTED_FEATURES["prolonged_inactivity"][FeatureIdx.STILL_RATIO] == 1.0
    # ★ ACC_MAGNITUDE_MEAN never appears (gravity component)
    for sc in ANOMALY_AFFECTED_FEATURES.values():
        assert FeatureIdx.ACC_MAGNITUDE_MEAN not in sc


def test_extract_minute_features_shape():
    rng = np.random.default_rng(0)
    raw = rng.standard_normal((1500, 3)).astype(np.float32)
    out = extract_minute_features(raw, normalize=False)
    assert out.shape == (FEATURE_DIM,)


def test_normalizer_roundtrip():
    from src.data.normalization import METHOD_LOG1P_ZSCORE
    rng = np.random.default_rng(0)
    data = rng.standard_normal((1024, FEATURE_DIM)).astype(np.float32)
    # log1p_zscore columns (acc_std_*, acc_magnitude_std) must be non-negative
    methods = default_methods()
    for i, m in enumerate(methods):
        if m == METHOD_LOG1P_ZSCORE:
            data[:, i] = np.abs(data[:, i])
    norm = FeatureNormalizer(methods=methods).fit(data)
    out = norm.transform(data)
    assert out.shape == data.shape
    assert not np.isnan(out).any()


def test_capture24_synthetic_shapes():
    s_chunk = Capture24Dataset("/nope", mode="chunk", synthetic=True, synthetic_n=4)[0]
    assert tuple(s_chunk["raw_chunk"].shape) == (250, 3)
    s_min = Capture24Dataset("/nope", mode="minute", synthetic=True, synthetic_n=4)[0]
    assert tuple(s_min["raw_minute"].shape) == (1500, 3)
    assert tuple(s_min["minute_features"].shape) == (FEATURE_DIM,)


def test_arwise_replay_shapes():
    s = ArWISEReplayDataset(n_samples=4)[0]
    assert tuple(s["history_minutes"].shape) == (90, 60, FEATURE_DIM)
    assert tuple(s["today_minutes"].shape) == (3, 60, FEATURE_DIM)
    assert tuple(s["day_offset"].shape) == (90,)
    assert tuple(s["today_mask"].shape) == (3, 60)


def test_arwise_large_synthetic_shape():
    s = ArWISELargeDataset("/nope", synthetic=True, synthetic_n=8)[0]
    assert tuple(s["minute_features"].shape) == (FEATURE_DIM,)


def test_vital_dataset_synthetic_shape():
    s = PPGDaLiADataset(n=4)[0]
    assert tuple(s["vital_features"].shape) == (60, 5)
    assert tuple(s["hrv_features"].shape) == (60, 1)


def test_masking_helpers():
    # patch_tokens [B=1, T=1440, P=6, D=256]
    patch = np.random.RandomState(0).rand(1, 1440, 6, 256).astype(np.float32)
    patch[0, 0, 0] = 0  # one patch zeroed
    m_patch = make_patch_mask(patch)
    assert m_patch.shape == (1, 1440, 6)
    assert m_patch[0, 0, 0] == 0
    m_minute = make_minute_mask(m_patch)
    assert m_minute.shape == (1, 1440)


def test_routine_time_shift_one_way_move():
    """★ Spec §7.6 'h의 패턴을 h+1로 이동' — one-way move, not swap."""
    from src.data.synthetic_anomaly import inject_routine_time_shift

    rng = np.random.default_rng(0)
    today = rng.standard_normal((3, 60, FEATURE_DIM)).astype(np.float32) + 1.0
    # mark the center walking strongly so we can track the move
    today[1, :, int(FeatureIdx.WALKING_FREQ_DOMINANT)] = 2.0
    today[1, :, int(FeatureIdx.MOVEMENT_ENTROPY)] = 1.5
    original_center = today[1].copy()
    original_next = today[2].copy()

    _, shifted = inject_routine_time_shift(None, today)
    # h+1 now carries the original center pattern
    assert np.allclose(shifted[2, :, int(FeatureIdx.WALKING_FREQ_DOMINANT)], 2.0)
    assert np.allclose(shifted[2], original_center)
    # center walking signature cleared (one-way move, not swap)
    assert np.allclose(shifted[1, :, int(FeatureIdx.WALKING_FREQ_DOMINANT)], 0.0)
    assert np.allclose(shifted[1, :, int(FeatureIdx.MOVEMENT_ENTROPY)], 0.0)
    # IMPORTANTLY: shifted[1] is NOT the original next slot (swap would do that)
    assert not np.allclose(shifted[1], original_next)


def test_make_hr_mask_int_dtype():
    """★ BLE HR is typically uint8/int16. make_hr_mask must not crash."""
    from src.data.masking import make_hr_mask

    # numpy int
    hr = np.array([0, 60, 70, 0, 80], dtype=np.int16)
    m = make_hr_mask(hr)
    assert m.tolist() == [0, 1, 1, 0, 1]

    # torch int
    hr_t = torch.tensor([0, 60, 70], dtype=torch.int16)
    m_t = make_hr_mask(hr_t)
    assert m_t.tolist() == [0, 1, 1]


def test_dominant_frequency_zero_signal():
    """★ A truly-still minute must not produce a fake 0.5 Hz walking signal."""
    from src.data.feature_extraction import _dominant_frequency

    silent = np.zeros(1500, dtype=np.float32)
    assert _dominant_frequency(silent, fs=25) == 0.0

    constant = np.full(1500, 9.81, dtype=np.float32)
    assert _dominant_frequency(constant - constant.mean(), fs=25) == 0.0


def test_dominant_frequency_rejects_noise():
    """★ 4th-pass: SNR-style gate must reject pure-noise spectra (no fake 1.28 Hz)."""
    from src.data.feature_extraction import _dominant_frequency

    for seed in range(20):
        noise = np.random.default_rng(seed).normal(0, 0.01, 1500).astype(np.float32)
        out = _dominant_frequency(noise - noise.mean(), fs=25)
        assert out == 0.0, f"seed {seed}: noise produced fake walking_freq={out}"

    # Tremor-like signal (slightly larger σ): still no real band signal
    for seed in range(10):
        tremor = np.random.default_rng(seed + 100).normal(0, 0.05, 1500).astype(np.float32)
        out = _dominant_frequency(tremor - tremor.mean(), fs=25)
        assert out == 0.0, f"tremor seed {seed}: fake walking_freq={out}"


def test_dominant_frequency_accepts_walking():
    """★ Real walking signal at 1.6 Hz with reasonable amplitude must be detected."""
    from src.data.feature_extraction import _dominant_frequency

    t = np.linspace(0, 60, 1500)
    rng = np.random.default_rng(0)
    walking = np.sin(2 * np.pi * 1.6 * t).astype(np.float32) + 0.05 * rng.standard_normal(1500).astype(np.float32)
    out = _dominant_frequency(walking - walking.mean(), fs=25)
    assert 1.3 <= out <= 1.9, f"expected ~1.6 Hz, got {out}"

    # Weaker stroll
    stroll = (0.3 * np.sin(2 * np.pi * 0.7 * t)).astype(np.float32) + 0.05 * rng.standard_normal(1500).astype(np.float32)
    out = _dominant_frequency(stroll - stroll.mean(), fs=25)
    assert 0.5 <= out <= 0.9, f"expected ~0.7 Hz, got {out}"


def test_synthetic_anomaly_injection():
    rng = np.random.default_rng(0)
    slot = rng.standard_normal((60, FEATURE_DIM)).astype(np.float32) + 1.0
    walk = inject_walk_missing(slot)
    assert np.allclose(walk[:, FeatureIdx.WALKING_FREQ_DOMINANT], 0.0)
    inact = inject_prolonged_inactivity(slot)
    # ★ still_ratio = 1.0
    assert np.allclose(inact[:, FeatureIdx.STILL_RATIO], 1.0)
    drop = inject_activity_drop(slot)
    # activity drop scales by 0.3 → magnitude std reduced (sign-preserving check)
    assert np.all(np.abs(drop[:, FeatureIdx.ACTIVITY_INTENSITY]) <= np.abs(slot[:, FeatureIdx.ACTIVITY_INTENSITY]) + 1e-5)
