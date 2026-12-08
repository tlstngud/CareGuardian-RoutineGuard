"""Validate the REAL Galaxy Watch4 data through the model's actual feature pipeline.

Watch raw = 50Hz, m/s^2, gravity INCLUDED. Model expects 25Hz, g-units, gravity-REMOVED
(linear accel), per-minute 12-D features via src.data.feature_extraction.extract_minute_features.
So: m/s^2 -> g (/9.80665) -> gravity removal (EMA low-pass subtract) -> downsample 50->25Hz ->
1-min windows (1500 samples) -> extract_minute_features. Then: compare distribution to the model's
training pool (real_state_pools X_all), and run the real minutes end-to-end through the 444M.
"""
import sqlite3
import numpy as np
from scipy.signal import lfilter

from src.data.feature_extraction import extract_minute_features
from src.data.normalization import FeatureNormalizer

DB = "./data/watch_sensors/watch_sensors_20260720.db"
POOL = "./data/synth_routine/real_state_pools.npz"
NORM = "/data/ckpt/normalizer.pkl"
G = 9.80665
NAMES = ["mean_x", "mean_y", "mean_z", "std_x", "std_y", "std_z",
         "mag_mean", "mag_std", "walk_freq", "act_int", "still", "entropy"]


def load_accel():
    con = sqlite3.connect(DB)
    rows = con.execute(
        "SELECT timestamp_millis,x,y,z FROM sensor_samples "
        "WHERE device_id='galaxy-watch-4' AND sensor_type='accelerometer' ORDER BY timestamp_millis"
    ).fetchall()
    con.close()
    a = np.asarray(rows, dtype=np.float64)
    return a[:, 0], a[:, 1:4]   # ts_millis, acc[N,3] m/s^2


def main():
    ts, acc = load_accel()
    dur_h = (ts[-1] - ts[0]) / 1000 / 3600
    print(f"[watch] accelerometer samples={len(acc):,}  span={dur_h:.1f}h  (galaxy-watch-4)", flush=True)

    acc_g = acc / G                                          # m/s^2 -> g
    alpha = 0.98                                             # EMA low-pass ≈ gravity (τ~1s @50Hz)
    grav = lfilter([1 - alpha], [1, -alpha], acc_g, axis=0)
    lin = (acc_g - grav).astype(np.float32)                 # gravity-removed linear accel (g)
    lin25 = lin[::2]                                         # 50Hz -> 25Hz
    WIN = 1500                                               # 60s * 25Hz
    nmin = len(lin25) // WIN
    W = lin25[:nmin * WIN].reshape(nmin, WIN, 3)
    feats = np.stack([extract_minute_features(W[i]) for i in range(nmin)]).astype(np.float32)
    print(f"[watch] extracted {nmin} minute-feature vectors (real Watch data)\n", flush=True)

    X = np.load(POOL)["X_all"].astype(np.float64)
    print("── 실 워치 특징 vs 학습 풀(X_all) 분포 비교 ──")
    print(f"{'feature':<10}{'watch mean':<13}{'train mean':<13}{'watch범위':<20}{'train범위'}")
    inrange = 0
    for i, n in enumerate(NAMES):
        wl, wh = feats[:, i].min(), feats[:, i].max()
        tl, th = X[:, i].min(), X[:, i].max()
        frac = float(((feats[:, i] >= tl) & (feats[:, i] <= th)).mean())
        inrange += frac
        print(f"{n:<10}{feats[:,i].mean():<13.3f}{X[:,i].mean():<13.3f}"
              f"[{wl:.2f},{wh:.2f}]{'':<6}[{tl:.2f},{th:.2f}]  (in-range {100*frac:.0f}%)")
    print(f"\n평균 in-range 비율: {100*inrange/len(NAMES):.0f}%  (높을수록 실데이터가 학습분포와 맞음)")

    # still_ratio / walking sanity
    print(f"\n[상식 점검] still_ratio 평균={feats[:,10].mean():.2f} (앉아있는 비율) · "
          f"walking_freq>0 비율={100*(feats[:,8]>0).mean():.0f}% (걷기 감지된 분)")

    # ── end-to-end: real minutes → 444M (data-flow smoke) ──
    try:
        import torch
        from src.models.full_model import SISARoutineGuard
        norm = FeatureNormalizer.load(NORM)
        dev = torch.device("cuda")
        model = SISARoutineGuard().to(dev).eval()
        ck = torch.load("./data/stage5_full_v7.pt", map_location="cpu")
        model.load_state_dict(ck["model"], strict=False)
        # build one sample: history = 90 slots (tile real 60-min blocks), today = 3 real slots
        blocks = feats[:nmin // 60 * 60].reshape(-1, 60, 12) if nmin >= 60 else None
        if blocks is None or len(blocks) < 4:
            print("\n[모델] 실 데이터가 4시간 미만이라 슬롯 구성 스킵"); return
        hist = np.tile(blocks, (90 // len(blocks) + 1, 1, 1))[:90]     # tile real hours → 90 slots
        today = blocks[-3:] if len(blocks) >= 3 else np.tile(blocks, (3, 1, 1))[:3]
        hn = torch.from_numpy(norm.transform(hist[None])).float().to(dev)
        tn = torch.from_numpy(norm.transform(today[None])).float().to(dev)
        do = torch.from_numpy(np.repeat(np.arange(30), 3)[None]).to(dev)
        sp = torch.from_numpy(np.tile([0, 1, 2], 30)[None]).to(dev)
        dt = torch.from_numpy(((0 - (30 - np.repeat(np.arange(30), 3))) % 7)[None]).to(dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.forward_replay(history_features_norm=hn, today_features_norm=tn,
                                       day_offset=do, slot_pos=sp, day_type=dt,
                                       history_mask=torch.ones(1, 90, device=dev),
                                       today_mask=torch.ones(1, 3, 60, device=dev))
        print(f"\n[모델 엔드투엔드] 실 워치 데이터가 444M을 통과함 ✓")
        print(f"  anomaly_score={out['anomaly_score'].item():.3f}  "
              f"reason_tags={[round(v,2) for v in out['reason_tags'][0].tolist()]}  "
              f"confidence={out['confidence'].item():.3f}")
        print("  (주의: 30일 실 히스토리가 아니라 16h를 타일링한 것 → 데이터 흐름 검증용, 실 추론 아님)")
    except Exception as e:
        print(f"\n[모델] 스킵: {e}")


if __name__ == "__main__":
    main()
