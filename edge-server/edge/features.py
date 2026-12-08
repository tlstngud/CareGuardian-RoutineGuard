"""분 단위 특징 추출 (엣지용)

출처: sisa-routineguard 의 src/data/feature_schema.py, src/data/feature_extraction.py,
      dump_features16.py(gait4). **로직을 바꾸지 말 것** — 이상탐지 모델이 학습한 특징과
      같은 값이 나와야 한다. 원본을 고치면 이 파일도 같이 고친다.

extract_minute_features(raw_25hz[N,3]) -> 12차원 특징
gait4(magnitude[N], f_dom)             -> 보행 질 4차원 (규칙성, 변동성, 지속 비율, 조화비)
"""
from __future__ import annotations

from enum import IntEnum

import numpy as np
from scipy.signal import find_peaks

FS = 25


class FeatureIdx(IntEnum):
    ACC_MEAN_X = 0
    ACC_MEAN_Y = 1
    ACC_MEAN_Z = 2
    ACC_STD_X = 3
    ACC_STD_Y = 4
    ACC_STD_Z = 5
    ACC_MAGNITUDE_MEAN = 6
    ACC_MAGNITUDE_STD = 7
    WALKING_FREQ_DOMINANT = 8
    ACTIVITY_INTENSITY = 9
    STILL_RATIO = 10
    MOVEMENT_ENTROPY = 11


FEATURE_DIM = 12



def _shannon_entropy(values: np.ndarray, bins: int = 20) -> float:
    hist, _ = np.histogram(values, bins=bins, density=False)
    p = hist[hist > 0].astype(np.float64)
    p /= p.sum()
    if p.size == 0:
        return 0.0
    return float(-(p * np.log(p)).sum())


def _dominant_frequency(signal: np.ndarray, fs: int = 25, energy_floor: float = 5.0) -> float:
    """Return walking-band (0.5-3 Hz) peak frequency or 0.0 if no signal.

    ★ A still IMU still has sensor noise (std ~1e-3) whose spectrum lifts the
    band above an absolute eps like 1e-6, producing fake 0.5 Hz walking signals.
    We compare the band peak amplitude against `energy_floor × σ_signal × √(n/2)`:

      - Pure noise N(0, σ): band peak ≈ σ·√n (max over ~50 IID bins lifts 3-5×).
        Threshold scales as `energy_floor × σ × √(n/2)`. Empirical Monte-Carlo
        (4th-pass audit): `energy_floor=5.0` admits 0% noise FP while leaving
        walking signals (peak ≈ A·n/2 >> σ·√n) unaffected.
      - Pure sine A·sin(2πft): band peak ≈ A·n/2. For A=0.3, n=1500 → peak≈225.
        Threshold @ energy_floor=5.0 ≈ 5.0 × 0.21 × 27.4 ≈ 28.7 → easy pass.

    energy_floor=0.05 (an earlier value) was too lax — noise consistently
    produced a false 1.28 Hz "walking" signature.
    """
    n = signal.shape[0]
    if n < 4:
        return 0.0
    detrended = signal - signal.mean()
    if not np.isfinite(detrended).all():
        return 0.0
    sig_std = float(detrended.std())
    if sig_std < 1e-9:
        return 0.0
    spectrum = np.abs(np.fft.rfft(detrended))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    # walking band 0.5–3 Hz
    mask = (freqs >= 0.5) & (freqs <= 3.0)
    if not mask.any():
        return 0.0
    band = spectrum[mask]
    band_freqs = freqs[mask]
    # SNR-style gate: peak band amplitude must exceed energy_floor × σ_signal × √(n/2)
    # (the √(n/2) accounts for spectrum scaling vs time-domain σ).
    if float(band.max()) < energy_floor * sig_std * np.sqrt(n / 2.0):
        return 0.0
    peak = int(band.argmax())
    return float(band_freqs[peak])


def extract_minute_features(raw_25hz: np.ndarray, normalize: bool = False, normalizer=None) -> np.ndarray:
    """raw_25hz: [1500, 3]  → features [12] (unscaled by default).

    `normalize=True` requires a fitted `FeatureNormalizer`.
    """
    assert raw_25hz.ndim == 2 and raw_25hz.shape[1] == 3, f"expected [N, 3], got {raw_25hz.shape}"
    # NaN guard — replace with 0 so downstream features stay finite.
    if not np.isfinite(raw_25hz).all():
        raw_25hz = np.nan_to_num(raw_25hz, nan=0.0, posinf=0.0, neginf=0.0)
    feats = np.zeros(FEATURE_DIM, dtype=np.float32)

    means = raw_25hz.mean(axis=0)
    stds = raw_25hz.std(axis=0)
    feats[FeatureIdx.ACC_MEAN_X] = means[0]
    feats[FeatureIdx.ACC_MEAN_Y] = means[1]
    feats[FeatureIdx.ACC_MEAN_Z] = means[2]
    feats[FeatureIdx.ACC_STD_X] = stds[0]
    feats[FeatureIdx.ACC_STD_Y] = stds[1]
    feats[FeatureIdx.ACC_STD_Z] = stds[2]

    mag = np.linalg.norm(raw_25hz, axis=1)
    feats[FeatureIdx.ACC_MAGNITUDE_MEAN] = float(mag.mean())
    feats[FeatureIdx.ACC_MAGNITUDE_STD] = float(mag.std())

    # use the magnitude signal for walking band detection (gait is omni-axis)
    feats[FeatureIdx.WALKING_FREQ_DOMINANT] = _dominant_frequency(mag - mag.mean(), fs=25)
    feats[FeatureIdx.ACTIVITY_INTENSITY] = float(mag.std())
    feats[FeatureIdx.STILL_RATIO] = float((stds.mean() < 0.05).astype(np.float32))
    feats[FeatureIdx.MOVEMENT_ENTROPY] = _shannon_entropy(mag, bins=20)

    if normalize:
        if normalizer is None:
            raise ValueError("normalize=True but normalizer is None")
        feats = normalizer.transform(feats[None, :])[0]
    return feats


def gait4(mag, f_dom):
    """mag: [1500] gravity-removed magnitude (g). f_dom: dominant walk freq (Hz)."""
    if f_dom <= 0:
        return np.zeros(4, np.float32)
    x = mag - mag.mean()
    n = len(x); var = x.var() + 1e-12
    # 1. step regularity — unbiased autocorr at the swing period (and half period)
    reg = 0.0
    for lag in (int(round(FS / f_dom)), max(1, int(round(FS / f_dom / 2)))):
        if 1 <= lag < n - 8:
            ac = float((x[:-lag] * x[lag:]).sum() / ((n - lag) * var))
            reg = max(reg, ac)
    reg = float(np.clip(reg, 0, 1))
    # 2. gait variability — CV of inter-peak intervals
    dist = max(2, int(0.6 * FS / f_dom))
    sm = np.convolve(x, np.ones(3) / 3, mode="same")
    pk, _ = find_peaks(sm, distance=dist, prominence=0.3 * x.std())
    if len(pk) >= 4:
        iv = np.diff(pk)
        cv = float(np.clip(iv.std() / (iv.mean() + 1e-9), 0, 1))
    else:
        cv = 1.0                     # too few steps to be regular
    # 3. walk ratio — sub-windows (5 s) containing the walking rhythm
    W = 5 * FS; k = n // W
    amp_min = 0.25 * np.abs(np.fft.rfft(x)).max()
    hits = 0
    for i in range(k):
        seg = x[i * W:(i + 1) * W]
        sp = np.abs(np.fft.rfft(seg - seg.mean()))
        fr = np.fft.rfftfreq(W, 1 / FS)
        band = (fr >= 0.4) & (fr <= 3.5)
        if sp[band].size and sp[band].max() >= amp_min * (W / n) * 4:
            hits += 1
    walk_ratio = hits / max(k, 1)
    # 4. harmonic ratio — energy at 2f vs f
    sp = np.abs(np.fft.rfft(x)) ** 2
    fr = np.fft.rfftfreq(n, 1 / FS)
    def band_p(f0):
        m = (fr >= f0 - 0.15) & (fr <= f0 + 0.15)
        return float(sp[m].sum()) if m.any() else 0.0
    p1, p2 = band_p(f_dom), band_p(2 * f_dom)
    hr = p2 / (p1 + p2 + 1e-12)
    return np.array([reg, cv, walk_ratio, hr], np.float32)
