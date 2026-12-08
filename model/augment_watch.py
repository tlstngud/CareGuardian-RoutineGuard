"""Data augmentation on the REAL Galaxy Watch4 IMU (standard HAR augmentations).

Per 1-minute linear-accel window [1500,3] (25Hz, gravity-removed, g), generate K augmented copies:
  rotation  — random 3D rotation of the movement (device-ORIENTATION invariance; the big one for a wrist watch)
  jitter    — Gaussian sensor noise
  scaling   — per-axis intensity scale
  mag_warp  — smooth time-varying magnitude (intensity variation)
  time_warp — smooth time distortion (speed variation)
Then re-extract 12-D features from each augmented window and measure how much the feature space
expands (diversity) while staying inside the model's training range (realism).
"""
import sqlite3
import numpy as np
from scipy.signal import lfilter
from scipy.spatial.transform import Rotation
from scipy.interpolate import CubicSpline

from src.data.feature_extraction import extract_minute_features

DB = "./data/watch_sensors/watch_sensors_20260720.db"
POOL = "./data/synth_routine/real_state_pools.npz"
OUT = "./data/watch_sensors/watch_augmented.npz"
G = 9.80665; K = 10
NAMES = ["mean_x","mean_y","mean_z","std_x","std_y","std_z","mag_mean","mag_std","walk_freq","act_int","still","entropy"]


def windows():
    con = sqlite3.connect(DB)
    rows = con.execute("SELECT x,y,z FROM sensor_samples WHERE device_id='galaxy-watch-4' "
                       "AND sensor_type='accelerometer' ORDER BY timestamp_millis").fetchall()
    con.close()
    acc = np.asarray(rows, np.float64) / G
    grav = lfilter([1 - 0.98], [1, -0.98], acc, axis=0)
    lin = (acc - grav).astype(np.float32)[::2]                   # gravity-removed, 25Hz
    n = len(lin) // 1500
    return lin[:n * 1500].reshape(n, 1500, 3)


def jitter(x, s=0.02): return x + np.random.normal(0, s, x.shape).astype(np.float32)
def scaling(x, s=0.10): return x * np.random.normal(1, s, (1, 3)).astype(np.float32)
def rotate(x): return (x @ Rotation.random().as_matrix().astype(np.float32).T)
def _curve(n, sigma, knots, base):
    kx = np.linspace(0, n - 1, knots + 2)
    ky = np.random.normal(base, sigma, (knots + 2, 3)).astype(np.float32)
    o = np.arange(n)
    return np.stack([CubicSpline(kx, ky[:, c])(o) for c in range(3)], 1).astype(np.float32)
def mag_warp(x, s=0.2, k=4): return x * _curve(len(x), s, k, 1.0)
def time_warp(x, s=0.2, k=4):
    n = len(x); kx = np.linspace(0, n - 1, k + 2)
    ky = np.sort(kx + np.random.normal(0, s * n / (k + 2), k + 2)); ky[0], ky[-1] = 0, n - 1
    warp = np.clip(CubicSpline(kx, ky)(np.arange(n)), 0, n - 1)
    return np.stack([np.interp(np.arange(n), warp, x[:, c]) for c in range(3)], 1).astype(np.float32)


def augment(w, rng):
    y = w.copy()
    if rng.random() < 0.8: y = rotate(y)             # orientation — apply most of the time
    if rng.random() < 0.6: y = scaling(y)
    if rng.random() < 0.6: y = jitter(y)
    if rng.random() < 0.4: y = mag_warp(y)
    if rng.random() < 0.3: y = time_warp(y)
    return y


def main():
    W = windows()
    print(f"[watch] {len(W)} real 1-min windows → 증강 K={K}배", flush=True)
    base = np.stack([extract_minute_features(W[i]) for i in range(len(W))]).astype(np.float32)
    rng = np.random.default_rng(0)
    aug = []
    for i in range(len(W)):
        for _ in range(K):
            aug.append(extract_minute_features(augment(W[i], rng)))
    aug = np.stack(aug).astype(np.float32)
    np.savez(OUT, base_features=base, aug_features=aug, feat_names=np.array(NAMES))
    print(f"[증강] {len(base)} → {len(aug)} 특징벡터 (실 raw 신호 기반)  저장: {OUT}\n", flush=True)

    X = np.load(POOL)["X_all"].astype(np.float64)
    print("── 증강 효과: 특징별 다양성(std) 변화 + 학습범위 유지 ──")
    print(f"{'feature':<10}{'base std':<11}{'aug std':<11}{'다양성배율':<11}{'aug in-range'}")
    inr = 0
    for i, n in enumerate(NAMES):
        bs, as_ = base[:, i].std(), aug[:, i].std()
        fr = float(((aug[:, i] >= X[:, i].min()) & (aug[:, i] <= X[:, i].max())).mean()); inr += fr
        r = as_ / (bs + 1e-9)
        print(f"{n:<10}{bs:<11.4f}{as_:<11.4f}{r:<11.2f}{100*fr:.0f}%")
    print(f"\n평균 학습범위 내 비율: {100*inr/12:.0f}%  ·  증강본은 실 raw 신호에서 나와 현실성 유지")
    # per-axis (orientation) diversity from rotation
    ax = [0, 1, 2, 3, 4, 5]
    print(f"\n[회전 증강 효과] 축별 특징 다양성 배율 평균 = {np.mean([aug[:,i].std()/(base[:,i].std()+1e-9) for i in ax]):.1f}배 "
          f"(워치 착용 방향 불변성 학습)")
    print(f"[한계] still_ratio 분포: base 정지={100*(base[:,10]>0.5).mean():.0f}% / aug 정지={100*(aug[:,10]>0.5).mean():.0f}% "
          f"→ 증강해도 '행동 종류'(정지 편향)는 그대로 = 정보가 아니라 변형")


if __name__ == "__main__":
    main()
