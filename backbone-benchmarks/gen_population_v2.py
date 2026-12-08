"""Scale the elderly archetype library to a large synthetic population (~100k).

Each individual = an archetype (drawn ∝ prevalence_weight) + personal perturbations
(sleep offset, variability, activity scaler, routine noise). Routines + day-to-day
noise + acute/gradual anomalies are applied ON THE FLY at training time (routine_v2.py),
so we only store compact per-individual params (scales to any N cheaply).
"""
import argparse, json, os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archetypes", default="./data/synth_routine/archetypes_v2.json")
    ap.add_argument("--out", default="./data/synth_routine/population_v2.npz")
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    arch = json.load(open(args.archetypes))
    if isinstance(arch, dict):
        arch = arch.get("personas", [])
    A = len(arch)
    pw = np.array([max(float(a.get("prevalence_weight", 0.5)), 1e-3) for a in arch])
    pw = pw / pw.sum()
    rng = np.random.default_rng(args.seed)

    arch_id = rng.choice(A, size=args.n, p=pw)
    sleep_off = rng.normal(0, 0.4, args.n).astype(np.float32)
    base_var = np.array([float(a.get("variability", 0.2)) for a in arch], np.float32)[arch_id]
    var = np.clip(base_var + rng.normal(0, 0.05, args.n), 0.03, 0.6).astype(np.float32)
    act_scale = np.clip(rng.lognormal(0, 0.18, args.n), 0.6, 1.6).astype(np.float32)  # person generally more/less active
    def npf(key, default):
        base = np.array([float(a.get("noise_profile", {}).get(key, default)) for a in arch], np.float32)[arch_id]
        return base
    walk_jit = np.clip(npf("walk_jitter_min", 25) + rng.normal(0, 5, args.n), 5, 90).astype(np.float32)
    skip_prob = np.clip(npf("skip_prob", 0.08) + rng.normal(0, 0.02, args.n), 0.0, 0.4).astype(np.float32)
    offday_prob = np.clip(npf("offday_prob", 0.06) + rng.normal(0, 0.02, args.n), 0.0, 0.3).astype(np.float32)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, arch_id=arch_id.astype(np.int32), sleep_off=sleep_off, var=var,
                        act_scale=act_scale, walk_jit=walk_jit, skip_prob=skip_prob, offday_prob=offday_prob)
    # population realism summary
    import collections
    ag = collections.Counter(arch[i].get("age_group") for i in arch_id[:20000])
    conds = collections.Counter()
    for i in arch_id[:20000]:
        for c in arch[i].get("conditions", []) or ["none"]:
            conds[c] += 1
    print(f"[pop] N={args.n} from {A} archetypes")
    print(f"[pop] age_group(sample20k): {dict(ag)}")
    print(f"[pop] top conditions(sample20k): {conds.most_common(12)}")
    print(f"[pop] saved -> {args.out}  ({os.path.getsize(args.out)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
