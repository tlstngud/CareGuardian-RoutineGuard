"""Extract REAL 12-d minute-feature vectors from the on-SSD datasets and bucket
them into behavioural STATES, so the synthetic routine generator can sample real
feature vectors conditioned on a per-person, per-hour activity schedule.

States (from activity_intensity[9], still_ratio[10], walking_freq_dominant[8]):
    sleep_still | sedentary | light | walk | vigorous
"""
import glob, os
import numpy as np

ND = "./data/new_datasets"
AR = "/data/arwise/v3_npz"
OUT = "./data/synth_routine/real_state_pools.npz"

ACT, STILL, WALK = 9, 10, 8  # feature indices


def load_all():
    srcs = ([f"{ND}/sisfall_npz/sisfall.npz", f"{ND}/gstride_npz/gstride.npz"]
            + sorted(glob.glob(f"{ND}/weda_fall_npz/*.npz"))
            + sorted(glob.glob(f"{AR}/*.npz")))
    parts, prov = [], {}
    for p in srcs:
        try:
            with np.load(p) as z:
                if "minute_features" not in z:
                    continue
                mf = z["minute_features"].astype(np.float32)
                mf = mf[~np.isnan(mf).any(axis=1)]
                if mf.size:
                    parts.append(mf)
                    prov[p.split("/")[-2]] = prov.get(p.split("/")[-2], 0) + len(mf)
        except Exception as e:
            print("skip", p, e)
    X = np.concatenate(parts, 0)
    return X, prov


def main():
    X, prov = load_all()
    print(f"[pools] total real minutes={len(X)}  sources={prov}")
    qs = [0, 10, 25, 50, 75, 90, 100]
    names = ["accmx","accmy","accmz","accsx","accsy","accsz","magmean","magstd",
             "walkfreq","actint","still","entropy"]
    print("feature quantiles (0/10/25/50/75/90/100):")
    for i, nm in enumerate(names):
        p = np.percentile(X[:, i], qs)
        print(f"  {nm:9s} " + " ".join(f"{v:8.3f}" for v in p))

    act, still, walk = X[:, ACT], X[:, STILL], X[:, WALK]
    a50, a85 = np.percentile(act, 50), np.percentile(act, 85)
    wthr = max(np.percentile(walk[walk > 0], 25) if (walk > 0).any() else 0.05, 1e-3)
    state = np.full(len(X), "sedentary", dtype=object)
    state[still >= 0.7] = "sleep_still"
    state[(still < 0.7) & (act >= a50) & (act < a85) & (walk <= wthr)] = "light"
    state[(still < 0.7) & (act >= a85) & (walk <= wthr)] = "vigorous"
    state[(still < 0.7) & (walk > wthr)] = "walk"

    pools = {}
    print("state pools:")
    for s in ["sleep_still", "sedentary", "light", "walk", "vigorous"]:
        m = state == s
        pools[f"pool_{s}"] = X[m].astype(np.float32)
        print(f"  {s:12s} n={int(m.sum()):7d}  ({100*m.mean():5.1f}%)  "
              f"act[med]={np.median(act[m]) if m.any() else 0:.3f} "
              f"walk[med]={np.median(walk[m]) if m.any() else 0:.3f} "
              f"still[med]={np.median(still[m]) if m.any() else 0:.3f}")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, X_all=X.astype(np.float32),
                        wthr=np.float32(wthr), a50=np.float32(a50), a85=np.float32(a85),
                        **pools)
    print(f"[pools] saved -> {OUT}  ({os.path.getsize(OUT)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
