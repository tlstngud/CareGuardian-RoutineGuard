"""TIHM step 3: does MULTI-DAY routine structure detect agitation better than a single day?

Agitation is often a multi-day episode. Tests two temporal ideas on the real data:
  - label window W: a day counts positive if an Agitation flag falls within +/- W days (buildup/aftermath)
  - deviation window K: score = mean personal-baseline-deviation over the trailing K days (sustained change)
Reports within-patient AUROC (the real personalization/detection metric) across the grid, personal vs population.
"""
import argparse
import numpy as np


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s, np.float64)
    npos, nneg = int((y == 1).sum()), int((y == 0).sum())
    if npos == 0 or nneg == 0:
        return None
    r = np.empty(len(s)); r[np.argsort(s)] = np.arange(1, len(s) + 1)
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="./data/new_datasets/tihm/tihm_daily.npz")
    ap.add_argument("--warm", type=int, default=7)
    args = ap.parse_args()
    z = np.load(args.npz, allow_pickle=True)
    X = z["feats"].astype(np.float64); pid = z["pid"]; agit = z["agit"].astype(int); names = list(z["feat_names"])
    Xl = X.copy()
    for i in range(len(names)):
        if names[i] not in ("active_hours", "loc_entropy", "transition_entropy", "revisit_ratio"):
            Xl[:, i] = np.log1p(np.clip(Xl[:, i], 0, None))
    gmu, gsd = Xl.mean(0), Xl.std(0) + 1e-6

    # per-day personal-deviation and population scores (causal), grouped by patient
    pers_raw = {}; pop_raw = {}; agit_by = {}
    for p in np.unique(pid):
        ix = np.where(pid == p)[0]; xp = Xl[ix]; ag = agit[ix]
        pd_ = np.full(len(ix), np.nan); pp_ = np.full(len(ix), np.nan)
        for j in range(len(ix)):
            if j < args.warm:
                continue
            mu = xp[:j].mean(0); sd = xp[:j].std(0) + 1e-6
            pd_[j] = np.linalg.norm((xp[j] - mu) / sd)
            pp_[j] = np.linalg.norm((xp[j] - gmu) / gsd)
        pers_raw[p] = pd_; pop_raw[p] = pp_; agit_by[p] = ag

    print(f"{'labelW':<8}{'devK':<6}{'personal(within-pt AUROC)':<28}{'population':<16}{'n_pts'}")
    print("-" * 66)
    for W in (0, 1, 2):
        for K in (1, 3, 5):
            pw, ppw = [], []
            for p in pers_raw:
                ag = agit_by[p]; n = len(ag)
                yl = np.zeros(n, int)                      # label window
                for t in np.where(ag == 1)[0]:
                    yl[max(0, t - W):min(n, t + W + 1)] = 1
                pd_ = pers_raw[p]; pp_ = pop_raw[p]
                sp = np.full(n, np.nan); sq = np.full(n, np.nan)   # trailing-K mean
                for j in range(n):
                    lo = max(0, j - K + 1)
                    seg_p = pd_[lo:j + 1]; seg_q = pp_[lo:j + 1]
                    if np.isfinite(seg_p).any(): sp[j] = np.nanmean(seg_p)
                    if np.isfinite(seg_q).any(): sq[j] = np.nanmean(seg_q)
                ok = np.isfinite(sp)
                yy = yl[ok]
                if yy.sum() >= 1 and (yy == 0).sum() >= 1:
                    a = auroc(yy, sp[ok]); b = auroc(yy, sq[ok])
                    if a is not None: pw.append(a)
                    if b is not None: ppw.append(b)
            print(f"{'+/-'+str(W):<8}{K:<6}{np.mean(pw):.4f} ± {np.std(pw):.4f}      {np.mean(ppw):.4f}       {len(pw)}")


if __name__ == "__main__":
    main()
