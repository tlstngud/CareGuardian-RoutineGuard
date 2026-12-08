"""HAR-70+ CSV → 1-min 12-d feature npz.

50Hz IMU (back + thigh accelerometers, in g units, gravity-normalized).
Use back accelerometer as torso/waist proxy.
Output: same 12-d schema as ArWISE FEATURE_NAMES.
"""
from __future__ import annotations
import csv
import math
import sys
from pathlib import Path

import numpy as np

SRC = Path("/data/har70/har70plus")
DST = Path("/data/har70/har70plus_minutes_npz")
DST.mkdir(parents=True, exist_ok=True)

FS = 50  # Hz
WIN = FS * 60  # 1-min window samples
EPS = 1e-9


def signal_entropy(sig: np.ndarray, nbins: int = 16) -> float:
    sig = sig - sig.mean()
    if sig.std() < EPS:
        return 0.0
    hist, _ = np.histogram(sig, bins=nbins)
    p = hist.astype(np.float64)
    p /= max(p.sum(), 1.0)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def walking_freq(sig: np.ndarray, fs: int = FS) -> float:
    sig = sig - sig.mean()
    if sig.std() < EPS:
        return 0.0
    fft = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / fs)
    band = (freqs >= 0.5) & (freqs <= 3.0)
    if not band.any():
        return 0.0
    sub = fft[band]
    bf = freqs[band]
    peak = sub.argmax()
    return float(bf[peak] if sub[peak] > 0 else 0.0)


def featurize(ax: np.ndarray, ay: np.ndarray, az: np.ndarray) -> np.ndarray:
    mag = np.sqrt(ax * ax + ay * ay + az * az)
    mean_x, mean_y, mean_z = ax.mean(), ay.mean(), az.mean()
    std_x, std_y, std_z = ax.std(), ay.std(), az.std()
    mag_mean = mag.mean()
    mag_std = mag.std()
    walk_f = walking_freq(mag)
    activity_intensity = std_x + std_y + std_z
    still_ratio = float((mag_std < 0.05))  # binary: 1 if no movement variability
    entropy = signal_entropy(mag)
    return np.array([
        mean_x, mean_y, mean_z,
        std_x, std_y, std_z,
        mag_mean, mag_std,
        walk_f, activity_intensity,
        still_ratio, entropy,
    ], dtype=np.float32)


def process_csv(path: Path) -> np.ndarray:
    minutes = []
    buf_x, buf_y, buf_z, buf_label = [], [], [], []
    with path.open() as f:
        rdr = csv.reader(f)
        header = next(rdr)
        for row in rdr:
            try:
                bx, by, bz = float(row[1]), float(row[2]), float(row[3])
                buf_x.append(bx); buf_y.append(by); buf_z.append(bz)
                buf_label.append(int(row[7]))
                if len(buf_x) >= WIN:
                    ax = np.array(buf_x[:WIN]); ay = np.array(buf_y[:WIN]); az = np.array(buf_z[:WIN])
                    feat = featurize(ax, ay, az)
                    # majority activity label
                    labels = np.array(buf_label[:WIN])
                    label_majority = int(np.bincount(labels).argmax())
                    minutes.append(np.append(feat, label_majority))
                    buf_x = buf_x[WIN:]; buf_y = buf_y[WIN:]; buf_z = buf_z[WIN:]
                    buf_label = buf_label[WIN:]
            except (ValueError, IndexError):
                continue
    return np.array(minutes, dtype=np.float32) if minutes else np.zeros((0, 13), dtype=np.float32)


def main():
    csvs = sorted(SRC.glob("*.csv"))
    print(f"Found {len(csvs)} subject CSVs", flush=True)
    summary = {}
    for csv_path in csvs:
        subj = csv_path.stem
        out_path = DST / f"{subj}.npz"
        if out_path.exists():
            arr = np.load(out_path)["features"]
            summary[subj] = arr.shape[0]
            continue
        arr = process_csv(csv_path)
        if arr.shape[0] > 0:
            features = arr[:, :12]
            labels = arr[:, 12].astype(np.int64)
            np.savez(out_path, features=features, labels=labels)
            summary[subj] = arr.shape[0]
            print(f"  {subj}: {arr.shape[0]} minutes", flush=True)
        else:
            print(f"  {subj}: EMPTY (skipped)", flush=True)
    total = sum(summary.values())
    print(f"\nTotal: {total} minutes across {len(summary)} subjects")
    print(f"Saved to {DST}/")


if __name__ == "__main__":
    main()
