"""STEP A: a genuinely PERSONALIZED task, then eval the real 444M v7 on it.

Per-person baselines from REAL data (each npz file = one subject). A sample:
  history [90,60,12] = person p's baseline routine (sampled from p's own minutes)
  today   [3,60,12]  = NORMAL  -> drawn from person p  (matches baseline)
                       ANOMALY -> drawn from a DIFFERENT person q  (routine no longer matches p)
Both 'today' options are REAL activity minutes => absolutely normal-looking; the ONLY signal is
"is today consistent with THIS person's history". Solvable WITH history, impossible WITHOUT.

If v7 (which we proved ignores history) is at chance here => it cannot do personalized detection.
Compare with real vs zeroed history to re-confirm history is unused.
"""
import argparse, glob
import numpy as np
import torch
from scipy.stats import rankdata

from src.data.normalization import FeatureNormalizer
from src.models.factory import load_for_eval
from src.models.full_model import SISARoutineGuard  # noqa: F401 (kept for importers)

FD = 12
ROOTS = [
    "./data/new_datasets/weda_fall_npz",
    "./data/new_datasets/sisfall_npz",
    "./data/new_datasets/gstride_npz",
]


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s, np.float64)
    npos, nneg = int((y == 1).sum()), int((y == 0).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def load_persons(min_minutes=8):   # weda_fall = 11 real per-subject files (12-24 min each) + merged sisfall/gstride
    persons = []
    for root in ROOTS:
        for p in sorted(glob.glob(root + "/*.npz")):
            with np.load(p) as z:
                if "minute_features" not in z:
                    continue
                mf = z["minute_features"].astype(np.float32)
            mf = mf[~np.isnan(mf).any(axis=1)]
            if mf.shape[0] >= min_minutes:
                persons.append(mf)
    return persons


def make_sample(persons, rng):
    npers = len(persons)
    pi = int(rng.integers(npers)); P = persons[pi]
    hist = P[rng.integers(0, P.shape[0], size=90 * 60)].reshape(90, 60, FD)
    anom = 1.0 if rng.random() < 0.5 else 0.0
    if anom:
        qi = int(rng.integers(npers - 1)); qi = qi if qi < pi else qi + 1  # q != p
        Q = persons[qi]; today = Q[rng.integers(0, Q.shape[0], size=3 * 60)].reshape(3, 60, FD)
    else:
        today = P[rng.integers(0, P.shape[0], size=3 * 60)].reshape(3, 60, FD)
    return hist.astype(np.float32), today.astype(np.float32), anom


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="./data/stage5_full_v7.pt")
    ap.add_argument("--normalizer-path", default="/data/ckpt/normalizer.pkl")
    ap.add_argument("--n", type=int, default=2048); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--attn-impl", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda")
    # rebuilt from ck["arch"] (strict=True); old checkpoints without arch = v7, strict=False as before
    model, info = load_for_eval(args.ckpt, device, attn_impl=args.attn_impl)
    if info["arch"]["history_path"] != "v7":       # v7: no extra line (stdout as in July)
        print(f"[load] {args.ckpt.split('/')[-1]} history_path={info['arch']['history_path']} strict={info['strict']} "
              f"impl={info.get('attn_impl_resolved', 'n/a')}", flush=True)
    normalizer = FeatureNormalizer.load(args.normalizer_path)
    persons = load_persons()
    print(f"[v7] real per-person pools: {len(persons)} subjects "
          f"(minutes: min={min(len(p) for p in persons)} max={max(len(p) for p in persons)})", flush=True)

    # fixed day_offset/slot_pos/day_type/masks (same as ArWISEReplayDataset)
    day_offset = np.repeat(np.arange(30, dtype=np.int64), 3)
    slot_pos = np.tile(np.array([0, 1, 2], dtype=np.int64), 30)
    day_type = ((0 - (30 - day_offset)) % 7).astype(np.int64)
    hmask = np.ones(90, np.float32); tmask = np.ones((3, 60), np.float32)

    rng = np.random.default_rng(args.seed)
    ys, s_real, s_zero = [], [], []
    with torch.no_grad():
        for b0 in range(0, args.n, args.batch):
            bs = min(args.batch, args.n - b0)
            H = np.zeros((bs, 90, 60, FD), np.float32); T = np.zeros((bs, 3, 60, FD), np.float32); yb = []
            for i in range(bs):
                h, t, a = make_sample(persons, rng); H[i] = h; T[i] = t; yb.append(a)
            ys.extend(yb)
            hn = torch.from_numpy(normalizer.transform(H)).float()
            tn = torch.from_numpy(normalizer.transform(T)).float().to(device)
            kw = dict(today_features_norm=tn,
                      day_offset=torch.from_numpy(np.tile(day_offset, (bs, 1))).to(device),
                      slot_pos=torch.from_numpy(np.tile(slot_pos, (bs, 1))).to(device),
                      day_type=torch.from_numpy(np.tile(day_type, (bs, 1))).to(device),
                      history_mask=torch.from_numpy(np.tile(hmask, (bs, 1))).to(device),
                      today_mask=torch.from_numpy(np.tile(tmask, (bs, 1, 1))).to(device))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                o_real = model.forward_replay(history_features_norm=hn.to(device), **kw)
                o_zero = model.forward_replay(history_features_norm=torch.zeros_like(hn).to(device), **kw)
            s_real.append(o_real["anomaly_score"].float().squeeze(-1).cpu().numpy())
            s_zero.append(o_zero["anomaly_score"].float().squeeze(-1).cpu().numpy())

    y = np.array(ys); sr = np.concatenate(s_real); sz = np.concatenate(s_zero)
    print(f"\nN={len(y)}  anomaly(=today from a DIFFERENT person)={int(y.sum())}  normal={int((y==0).sum())}")
    print("\n── 실제 444M v7, PERSONALIZED(person-relative) 태스크 ──")
    print(f"  AUROC (real history)   = {auroc(y, sr):.4f}")
    print(f"  AUROC (zeroed history) = {auroc(y, sz):.4f}   (Δ={auroc(y,sr)-auroc(y,sz):+.4f}, corr={np.corrcoef(sr,sz)[0,1]:.3f})")
    print(f"  mean anomaly_score: normal={sr[y==0].mean():.3f}  anomaly={sr[y==1].mean():.3f}  (분리 안되면 거의 같음)")
    print("\n대조: 같은 v7이 ABSOLUTE 태스크(기존 학습분포)에선 AUROC 1.000 이었음.")
    print("→ v7이 여기서 ~0.5면: 개인 기준선을 못 써서 person-relative 이탈을 탐지 못함 = 개인화 실패 확정.")


if __name__ == "__main__":
    main()
