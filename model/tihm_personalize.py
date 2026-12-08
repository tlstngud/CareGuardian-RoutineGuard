"""TIHM real-data pipeline (step 2): does PERSONALIZATION detect real Agitation days?

Model-free, leakage-free test of the project's thesis on REAL clinical labels.
For each patient-day t (with >=WARM prior days), two anomaly scores:
  population  = ||(x_t - global_mean)/global_std||           (absolute, no personal baseline)
  personal    = ||(x_t - mean_{<t}) / std_{<t}||  (causal)    (deviation from THIS patient's OWN baseline)
AUROC of each vs the Agitation flag, pooled AND within-patient (the true personalization metric).
If personal > population, deviation-from-personal-baseline is what flags real agitation.
"""
import argparse
import numpy as np


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s, np.float64)
    npos, nneg = int((y == 1).sum()), int((y == 0).sum())
    if npos == 0 or nneg == 0:
        return None
    order = np.argsort(s); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="./data/new_datasets/tihm/tihm_daily.npz")
    ap.add_argument("--warm", type=int, default=7); ap.add_argument("--target", default="agit", choices=["agit", "anylabel"])
    args = ap.parse_args()

    z = np.load(args.npz, allow_pickle=True)
    X = z["feats"].astype(np.float64); pid = z["pid"]; agit = z[args.target].astype(int); names = list(z["feat_names"])
    # log1p the count features (0-8,10,11,12) to tame heavy tails; leave hours/entropy
    Xl = X.copy()
    for i in range(len(names)):
        if names[i] not in ("active_hours", "loc_entropy"):
            Xl[:, i] = np.log1p(np.clip(Xl[:, i], 0, None))
    gmu, gsd = Xl.mean(0), Xl.std(0) + 1e-6
    gz = (Xl - gmu) / gsd

    pers_score = np.full(len(X), np.nan); pop_score = np.full(len(X), np.nan)
    per_feat_dev = np.zeros((len(X), len(names)))
    for p in np.unique(pid):
        ix = np.where(pid == p)[0]                     # already day-ordered by dayidx build
        xp = Xl[ix]
        for j in range(len(ix)):
            if j < args.warm:
                continue
            mu = xp[:j].mean(0); sd = xp[:j].std(0) + 1e-6
            dev = (xp[j] - mu) / sd
            pers_score[ix[j]] = np.linalg.norm(dev)
            pop_score[ix[j]] = np.linalg.norm(gz[ix[j]])
            per_feat_dev[ix[j]] = np.abs(dev)

    ok = ~np.isnan(pers_score)
    y = agit[ok]; ps = pers_score[ok]; pp = pop_score[ok]; pido = pid[ok]; pfd = per_feat_dev[ok]
    print(f"target={args.target}  eligible patient-days={ok.sum()}  positives={int(y.sum())} ({100*y.mean():.1f}%)\n")
    print("── POOLED AUROC (모든 환자-일) ──")
    print(f"  personal (개인 기준선 편차) = {auroc(y, ps):.4f}")
    print(f"  population (전체 대비 절대) = {auroc(y, pp):.4f}")

    # within-patient AUROC (the true personalization test)
    pw, ppw = [], []
    for p in np.unique(pido):
        m = pido == p
        if y[m].sum() >= 1 and (y[m] == 0).sum() >= 1:
            a = auroc(y[m], ps[m]); b = auroc(y[m], pp[m])
            if a is not None: pw.append(a)
            if b is not None: ppw.append(b)
    print(f"\n── WITHIN-PATIENT AUROC (환자별 평균, n={len(pw)}명; 진짜 개인화 지표) ──")
    print(f"  personal   = {np.mean(pw):.4f} ± {np.std(pw):.4f}")
    print(f"  population  = {np.mean(ppw):.4f} ± {np.std(ppw):.4f}")
    print(f"  → personal이 population보다 높으면: 개인 기준선 편차가 실제 {args.target}를 더 잘 잡음 (논지 실증)")

    # which deviation features flag agitation (pooled AUROC per feature)
    print("\n── 어떤 '개인편차' 특징이 agitation을 잡나 (feature별 pooled AUROC) ──")
    fa = [(names[i], auroc(y, pfd[:, i])) for i in range(len(names))]
    for n, a in sorted([x for x in fa if x[1] is not None], key=lambda x: -x[1])[:8]:
        print(f"  {n:<16} {a:.4f}")


if __name__ == "__main__":
    main()
