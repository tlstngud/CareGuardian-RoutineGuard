"""SisFall raw IMU at 3 REFINEMENT levels, for confusable locomotion classification.
Tests whether LOWERING sensor-data refinement (raw vs summarized) helps detection,
and whether the raw/long regime changes SISA vs Transformer.

Task: 6-class confusable locomotion (D01-D06: walk slow/quick, jog slow/quick, stairs slow/quick)
      — differ mainly in fine cadence/frequency dynamics that summary stats blur.
Representations (all from the same raw window):
  X_raw    [N, 512, 6]  50Hz raw acc+gyro          (LOW refinement, long)
  X_feat   [N, 32, 12]  mean+std per 16-sample win  (MEDIUM)
  X_coarse [N,  8, 12]  mean+std per 64-sample win  (HIGH refinement, short)
"""
import os, re
import numpy as np

ROOT = "./data/new_datasets/sisfall/extracted/SisFall_dataset"
OUT = "./data/synth_routine/sisfall_refine.npz"
DS, L, CH = 4, 512, [0, 1, 2, 3, 4, 5]          # 200Hz->50Hz, window 512 (~10s), acc+gyro
ACTS = ["D01", "D02", "D03", "D04", "D05", "D06"]
INT = re.compile(rb"-?\d+")


def load(path):
    nums = INT.findall(open(path, "rb").read()); n = len(nums) // 9 * 9
    return np.array(nums[:n], np.float32).reshape(-1, 9) if n else None


def feats(X, nwin):                              # [B,L,6] -> [B,nwin,12] (mean+std per sub-window)
    B, Lx, C = X.shape; w = Lx // nwin
    Xw = X[:, :nwin * w].reshape(B, nwin, w, C)
    return np.concatenate([Xw.mean(2), Xw.std(2)], -1).astype(np.float32)


def main():
    Xr, y, subj = [], [], []
    for sub in sorted(os.listdir(ROOT)):
        d = os.path.join(ROOT, sub)
        if not os.path.isdir(d) or not re.match(r"S[AE]\d+", sub):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".txt") or fn[:3] not in ACTS:
                continue
            arr = load(os.path.join(d, fn))
            if arr is None or arr.shape[0] < DS * L:
                continue
            a = arr[::DS][:, CH]
            mag = np.sqrt((a[:, :3] ** 2).sum(1)); pk = int(np.argmax(mag))
            s = max(0, pk - L // 2); e = s + L
            if e > len(a): e = len(a); s = max(0, e - L)
            w = a[s:e]
            if len(w) < L: w = np.pad(w, ((0, L - len(w)), (0, 0)))
            Xr.append(w); y.append(ACTS.index(fn[:3])); subj.append(sub)
    Xr = np.stack(Xr).astype(np.float32); y = np.array(y); subj = np.array(subj)
    print(f"[prep] N={len(Xr)} raw={Xr.shape}")
    import collections
    print("[prep] class counts:", dict(collections.Counter(y.tolist())))
    Xf, Xc = feats(Xr, 32), feats(Xr, 8)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, X_raw=Xr, X_feat=Xf, X_coarse=Xc, y=y, subj=subj, acts=np.array(ACTS))
    print(f"[prep] raw={Xr.shape} feat={Xf.shape} coarse={Xc.shape} -> {OUT} ({os.path.getsize(OUT)/1e6:.1f}MB)")


if __name__ == "__main__":
    main()
