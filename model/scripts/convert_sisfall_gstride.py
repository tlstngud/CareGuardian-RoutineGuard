"""Convert SisFall + GSTRIDE raw IMU -> SISA-RoutineGuard 12-d minute features.

12-d schema (src/data/feature_schema.py FEATURE_NAMES):
  acc_mean_x/y/z, acc_std_x/y/z, acc_magnitude_mean, acc_magnitude_std,
  walking_freq_dominant, activity_intensity, still_ratio, movement_entropy

SisFall: 9-col raw txt, ADXL345 cols 0-2, g = raw/256, 200 Hz. SA(adult)+SE(elderly).
GSTRIDE: calibrated txt, acc m/s^2 cols 0-2, g = val/9.81, ~104 Hz. foot IMU gait sessions.
"""
from __future__ import annotations
import glob, os, sys
import numpy as np

EPS = 1e-9
DST = "/external/sisa-data/new_datasets"


def signal_entropy(sig, nbins=16):
    sig = sig - sig.mean()
    if sig.std() < EPS:
        return 0.0
    hist, _ = np.histogram(sig, bins=nbins)
    p = hist.astype(np.float64); p /= max(p.sum(), 1.0); p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def walking_freq(mag, fs):
    sig = mag - mag.mean()
    if sig.std() < EPS:
        return 0.0
    fftv = np.abs(np.fft.rfft(sig)); freqs = np.fft.rfftfreq(len(sig), d=1.0/fs)
    band = (freqs >= 0.5) & (freqs <= 3.0)
    if not band.any():
        return 0.0
    sub, bf = fftv[band], freqs[band]; peak = sub.argmax()
    return float(bf[peak] if sub[peak] > 0 else 0.0)


def featurize(ax, ay, az, fs):
    mag = np.sqrt(ax*ax + ay*ay + az*az)
    return np.array([
        ax.mean(), ay.mean(), az.mean(),
        ax.std(), ay.std(), az.std(),
        mag.mean(), mag.std(),
        walking_freq(mag, fs),
        ax.std() + ay.std() + az.std(),
        float(mag.std() < 0.05),
        signal_entropy(mag),
    ], dtype=np.float32)


def windowize(ax, ay, az, fs, win_s=60, min_s=8):
    """Non-overlapping win_s-second windows; keep tail >= min_s."""
    w = int(win_s * fs); n = len(ax); rows = []
    i = 0
    while i < n:
        seg = slice(i, min(i + w, n))
        if (min(i + w, n) - i) >= int(min_s * fs):
            rows.append(featurize(ax[seg], ay[seg], az[seg], fs))
        i += w
    return rows


def convert_sisfall():
    FS = 200; ADXL_SCALE = 1.0 / 256.0   # ±16g, 13-bit
    root = f"{DST}/sisfall/extracted/SisFall_dataset"
    files = sorted(glob.glob(f"{root}/S*/*.txt"))
    feats, meta = [], []   # meta: (is_elderly, is_fall)
    for fp in files:
        name = os.path.basename(fp)
        subj = name.split("_")[1] if "_" in name else ""
        is_elderly = subj.startswith("SE")
        is_fall = name.startswith("F")
        try:
            raw = np.loadtxt(fp, delimiter=",", usecols=(0, 1, 2),
                             converters={2: lambda s: float(s.replace(";", ""))})
        except Exception:
            try:
                txt = open(fp).read().replace(";", "")
                raw = np.array([[float(x) for x in ln.split(",")[:3]]
                                for ln in txt.strip().splitlines() if ln.strip()])
            except Exception:
                continue
        if raw.ndim != 2 or raw.shape[0] < int(8*FS):
            # short trial -> single window from whole file
            if raw.ndim == 2 and raw.shape[0] >= 200:
                ax, ay, az = (raw[:, k]*ADXL_SCALE for k in range(3))
                feats.append(featurize(ax, ay, az, FS)); meta.append((is_elderly, is_fall))
            continue
        ax, ay, az = (raw[:, k]*ADXL_SCALE for k in range(3))
        for row in windowize(ax, ay, az, FS):
            feats.append(row); meta.append((is_elderly, is_fall))
    feats = np.array(feats, dtype=np.float32); meta = np.array(meta, dtype=np.int8)
    out = f"{DST}/sisfall_features.npz"
    np.savez_compressed(out, features=feats, meta=meta)
    eld = int(meta[:, 0].sum()); fall = int(meta[:, 1].sum())
    print(f"[sisfall] {feats.shape[0]} windows ({eld} elderly, {fall} fall) -> {out}", flush=True)


def convert_gstride():
    FS = 104; G = 9.81
    root = f"{DST}/gstride/ext/GSTRIDE_database/Test_recordings_calibrated"
    files = sorted(glob.glob(f"{root}/*.txt"))
    feats = []
    for fp in files:
        try:
            raw = np.loadtxt(fp, skiprows=1, usecols=(0, 1, 2))
        except Exception:
            continue
        if raw.ndim != 2 or raw.shape[0] < int(8*FS):
            continue
        ax, ay, az = (raw[:, k]/G for k in range(3))
        feats.extend(windowize(ax, ay, az, FS))
    feats = np.array(feats, dtype=np.float32)
    out = f"{DST}/gstride_features.npz"
    np.savez_compressed(out, features=feats)
    print(f"[gstride] {feats.shape[0]} minute-windows from {len(files)} recordings -> {out}", flush=True)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("sisfall", "both"):
        convert_sisfall()
    if which in ("gstride", "both"):
        convert_gstride()
    print("DONE", flush=True)
