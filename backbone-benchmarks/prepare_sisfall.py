"""Prepare SisFall raw IMU recordings into fixed-length windows for fall detection.

Task: binary  fall(F)=1  vs  ADL(D)=0  on real 200Hz IMU sequences.
Channels: ADXL345 acc (x,y,z) + ITG3200 gyro (x,y,z)  -> 6 channels.
Downsample 200Hz -> 40Hz (factor 5). Window L=256 (~6.4s), peak-centered on |acc|.
Subject-grouped random split (no subject leaks across splits).

Output npz (saved on external SSD):
    X      float32 [N, L, 6]   (raw, un-normalized; train script z-scores using TRAIN stats)
    y      int64   [N]         (1=fall, 0=ADL)
    subj   <U8     [N]
    split  <U5     [N]         ('train' | 'val' | 'test')
"""
import os, re, sys
import numpy as np

ROOT = "./data/new_datasets/sisfall/extracted/SisFall_dataset"
OUT  = "./data/new_datasets/sisfall_npz/sisfall_seq.npz"
DS   = 4          # 200Hz -> 50Hz
L    = 512        # window length (~10s, wide temporal context around the event)
CH   = [0, 1, 2, 3, 4, 5]   # ADXL acc + ITG gyro
SEED = 0
INT_RE = re.compile(rb"-?\d+")


def load_txt(path):
    with open(path, "rb") as f:
        raw = f.read()
    nums = INT_RE.findall(raw)
    n = (len(nums) // 9) * 9
    if n == 0:
        return None
    arr = np.array(nums[:n], dtype=np.float32).reshape(-1, 9)
    return arr


def window(arr):
    a = arr[::DS, :]                      # downsample
    a = a[:, CH]                          # 6 channels
    acc = a[:, 0:3]
    mag = np.sqrt((acc ** 2).sum(axis=1))
    peak = int(np.argmax(mag))
    half = L // 2
    s, e = peak - half, peak + half
    if s < 0:
        s, e = 0, L
    if e > a.shape[0]:
        e = a.shape[0]; s = max(0, e - L)
    w = a[s:e]
    if w.shape[0] < L:                    # pad short recordings
        pad = np.zeros((L - w.shape[0], a.shape[1]), dtype=np.float32)
        w = np.concatenate([w, pad], axis=0)
    return w.astype(np.float32)


def main():
    files = []
    for sub in sorted(os.listdir(ROOT)):
        d = os.path.join(ROOT, sub)
        if not os.path.isdir(d) or not re.match(r"S[AE]\d+", sub):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".txt"):
                continue
            act = fn[0]
            if act not in ("D", "F"):
                continue
            files.append((os.path.join(d, fn), 1 if act == "F" else 0, sub))
    print(f"[prep] {len(files)} recordings", flush=True)

    X, y, subj = [], [], []
    for i, (path, lbl, sub) in enumerate(files):
        arr = load_txt(path)
        if arr is None or arr.shape[0] < DS * 8:
            continue
        X.append(window(arr)); y.append(lbl); subj.append(sub)
        if (i + 1) % 500 == 0:
            print(f"[prep] {i+1}/{len(files)}", flush=True)
    X = np.stack(X); y = np.array(y, np.int64); subj = np.array(subj)
    print(f"[prep] X={X.shape} fall={int(y.sum())} adl={int((y==0).sum())}", flush=True)

    # subject-grouped random split 70/15/15
    rng = np.random.default_rng(SEED)
    subs = np.array(sorted(set(subj.tolist())))
    rng.shuffle(subs)
    n = len(subs); n_tr = int(0.70 * n); n_va = int(0.15 * n)
    tr, va, te = set(subs[:n_tr]), set(subs[n_tr:n_tr + n_va]), set(subs[n_tr + n_va:])
    split = np.array(["train" if s in tr else "val" if s in va else "test" for s in subj])
    for nm in ("train", "val", "test"):
        m = split == nm
        print(f"[prep] {nm}: n={m.sum()} fall={int(y[m].sum())} adl={int((y[m]==0).sum())} "
              f"subjects={sorted(set(subj[m].tolist()))}", flush=True)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, X=X, y=y, subj=subj, split=split)
    print(f"[prep] saved -> {OUT}  ({os.path.getsize(OUT)/1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
