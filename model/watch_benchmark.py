"""Turn the REAL Galaxy Watch4 data into a LABELED benchmark (sim-to-real).

Honest labeling: we CANNOT create real health-anomaly ground truth (1 normal person, no clinical
info). Instead we build a benchmark whose labels are GROUND-TRUTH-BY-CONSTRUCTION:
  - behavior = the person's REAL watch minute-features
  - normal (0) = a real minute-slot as-is
  - anomaly (1) = a real minute-slot with a KNOWN clinical deviation injected (activity_drop /
    walk_missing / prolonged_inactivity) → the injection IS the label
Also emits a weak rule-based ACTIVITY-STATE label per minute (characterisation, not for model bench).
Saves: watch_labeled.npz. Then runs the real 444M v7 on the benchmark → real-behavior AUROC.
"""
import sqlite3
import numpy as np
from scipy.signal import lfilter
from scipy.stats import rankdata

from src.data.feature_extraction import extract_minute_features
from src.data.synthetic_anomaly import inject_walk_missing, inject_prolonged_inactivity, inject_activity_drop
from src.data.normalization import FeatureNormalizer

DB = "./data/watch_sensors/watch_sensors_20260720.db"
POOL = "./data/synth_routine/real_state_pools.npz"
NORM = "/data/ckpt/normalizer.pkl"
OUT = "./data/watch_sensors/watch_labeled.npz"
CKPT = "./data/stage5_full_v7.pt"
G = 9.80665


def extract():
    con = sqlite3.connect(DB)
    rows = con.execute("SELECT x,y,z FROM sensor_samples WHERE device_id='galaxy-watch-4' "
                       "AND sensor_type='accelerometer' ORDER BY timestamp_millis").fetchall()
    con.close()
    acc = np.asarray(rows, np.float64) / G                       # m/s^2 -> g
    grav = lfilter([1 - 0.98], [1, -0.98], acc, axis=0)          # EMA low-pass ≈ gravity
    lin = (acc - grav).astype(np.float32)[::2]                   # gravity-removed, 50->25Hz
    n = len(lin) // 1500
    W = lin[:n * 1500].reshape(n, 1500, 3)
    return np.stack([extract_minute_features(W[i]) for i in range(n)]).astype(np.float32)


def activity_label(f):   # weak rule-based: 0 still, 1 sedentary, 2 light, 3 walk
    walk, mag_std = f[8], f[7]
    if mag_std < 0.02: return 0
    if walk > 0 and mag_std > 0.06: return 3
    return 2 if mag_std > 0.05 else 1


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s, np.float64); npos, nneg = (y == 1).sum(), (y == 0).sum()
    if npos == 0 or nneg == 0: return float("nan")
    r = rankdata(s); return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def main():
    feats = extract()
    acts = np.array([activity_label(f) for f in feats], np.int8)
    names = ["still", "sedentary", "light", "walk"]
    print(f"[watch] {len(feats)} real minutes  ·  활동상태 분포: " +
          ", ".join(f"{names[i]}={int((acts==i).sum())}" for i in range(4)), flush=True)
    np.savez(OUT, features=feats, activity_label=acts,
             feat_names=np.array(["mean_x","mean_y","mean_z","std_x","std_y","std_z",
                                  "mag_mean","mag_std","walk_freq","act_int","still","entropy"]))
    print(f"[저장] 라벨된 실 워치 특징 → {OUT}", flush=True)

    # ── sim-to-real deviation benchmark ──
    import torch
    from src.models.full_model import SISARoutineGuard
    norm = FeatureNormalizer.load(NORM); dev = torch.device("cuda")
    model = SISARoutineGuard().to(dev).eval()
    model.load_state_dict(torch.load(CKPT, map_location="cpu")["model"], strict=False)
    rng = np.random.default_rng(0)
    N = 400; ys, scores = [], []
    hist_pool = feats                                            # this person's real baseline pool
    do = torch.from_numpy(np.repeat(np.arange(30), 3)[None]).to(dev)
    sp = torch.from_numpy(np.tile([0, 1, 2], 30)[None]).to(dev)
    dt = torch.from_numpy(((0 - (30 - np.repeat(np.arange(30), 3))) % 7)[None]).to(dev)
    injs = [inject_walk_missing, inject_prolonged_inactivity, inject_activity_drop]
    with torch.no_grad():
        for i in range(N):
            hist = hist_pool[rng.integers(0, len(hist_pool), 90 * 60)].reshape(90, 60, 12)
            today = hist_pool[rng.integers(0, len(hist_pool), 3 * 60)].reshape(3, 60, 12).copy()
            y = 0
            if rng.random() < 0.5:                              # inject a KNOWN clinical deviation
                today[1] = injs[int(rng.integers(0, 3))](today[1]); y = 1
            hn = torch.from_numpy(norm.transform(hist[None])).float().to(dev)
            tn = torch.from_numpy(norm.transform(today[None])).float().to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_replay(history_features_norm=hn, today_features_norm=tn,
                                           day_offset=do, slot_pos=sp, day_type=dt,
                                           history_mask=torch.ones(1, 90, device=dev),
                                           today_mask=torch.ones(1, 3, 60, device=dev))
            scores.append(out["anomaly_score"].item()); ys.append(y)
    y = np.array(ys); s = np.array(scores)
    print(f"\n── sim-to-real 이탈탐지 벤치 (실 워치 행동 + 주입 이탈, N={N}) ──")
    print(f"  v7 AUROC = {auroc(y, s):.4f}  (정상 score={s[y==0].mean():.3f} / 이상 score={s[y==1].mean():.3f})")
    print("  라벨=주입값(정확) · 행동=진짜 워치 · 히스토리=실 pool 타일링")


if __name__ == "__main__":
    main()
