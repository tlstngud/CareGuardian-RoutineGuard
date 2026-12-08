"""TIHM real-data pipeline (step 1, v2): RICHER per-patient DAILY routine features.

Crude daily counts threw away temporal/sequence structure. Routine deviation (agitation, wandering
in dementia) shows in WHEN activity happens (time-of-day, nocturnal) and the SEQUENCE of rooms
(transitions, wandering loops). We add time-of-day bins, nocturnal detail, and location-transition
features. Output format unchanged (flat npz) so tihm_personalize.py works as-is.
"""
import csv, collections, argparse, math
import numpy as np

LOCS = ["Back Door", "Bathroom", "Bedroom", "Fridge Door", "Front Door", "Hallway", "Kitchen", "Lounge"]
LOC_IX = {l: i for i, l in enumerate(LOCS)}
BINS = [(0, 6), (6, 10), (10, 14), (14, 18), (18, 22), (22, 24)]
BIN_NAMES = ["tod_night", "tod_morn", "tod_mid", "tod_aft", "tod_eve", "tod_late"]
FEAT_NAMES = (LOCS + ["total_events", "active_hours", "loc_entropy"] + BIN_NAMES +
              ["night_bathroom", "night_bedroom", "meal_events",
               "n_transitions", "n_unique_locs", "transition_entropy", "revisit_ratio"])
F = len(FEAT_NAMES)   # 24


def parse(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def day_feats(evs):
    """evs: list of (timestamp_str, location) for one patient-day."""
    evs = sorted(evs, key=lambda e: e[0])
    f = np.zeros(F, np.float32)
    hours = set(); trans = 0; pairs = collections.Counter(); locs_seen = set(); prev = None
    for ts, loc in evs:
        li = LOC_IX[loc]; hr = int(ts[11:13]) if len(ts) >= 13 else 0
        f[li] += 1; hours.add(hr); locs_seen.add(li)
        for bi, (a, b) in enumerate(BINS):
            if a <= hr < b: f[11 + bi] += 1
        if hr < 6:
            if loc == "Bathroom": f[17] += 1        # night_bathroom
            if loc == "Bedroom": f[18] += 1         # night_bedroom
        if loc in ("Kitchen", "Fridge Door"): f[19] += 1   # meal proxy
        if prev is not None and prev != loc:
            trans += 1; pairs[(prev, loc)] += 1
        prev = loc
    f[8] = len(evs); f[9] = len(hours)
    p = f[:8] / max(f[8], 1); p = p[p > 0]
    f[10] = float(-(p * np.log(p)).sum())            # location entropy
    f[20] = trans; f[21] = len(locs_seen)
    tp = np.array(list(pairs.values()), np.float64); tp = tp / max(tp.sum(), 1)
    f[22] = float(-(tp * np.log(tp + 1e-12)).sum()) if len(tp) else 0.0   # transition entropy
    f[23] = trans / max(len(locs_seen), 1)           # revisit ratio (wandering-loops proxy)
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="./data/new_datasets/tihm/Dataset")
    ap.add_argument("--out", default="./data/new_datasets/tihm/tihm_daily.npz")
    ap.add_argument("--min-days", type=int, default=20)
    args = ap.parse_args()

    act = parse(f"{args.dir}/Activity.csv"); lab = parse(f"{args.dir}/Labels.csv")
    pd_events = collections.defaultdict(list)
    for r in act:
        if r["location_name"] in LOC_IX:
            pd_events[(r["patient_id"], r["date"][:10])].append((r["date"], r["location_name"]))
    agit_days = set(); any_days = set()
    for r in lab:
        key = (r["patient_id"], r["date"][:10]); any_days.add(key)
        if r["type"] == "Agitation": agit_days.add(key)

    by_pat = collections.defaultdict(list)
    for (pid, d), evs in pd_events.items():
        by_pat[pid].append((d, day_feats(evs), int((pid, d) in agit_days), int((pid, d) in any_days)))

    feats, pid, dayidx, agit, anyl, dates = [], [], [], [], [], []
    kept = 0
    for p, rows in by_pat.items():
        if len(rows) < args.min_days:
            continue
        rows.sort(key=lambda x: x[0]); kept += 1
        for i, (d, fv, ag, an) in enumerate(rows):
            feats.append(fv); pid.append(p); dayidx.append(i); agit.append(ag); anyl.append(an); dates.append(d)
    feats = np.stack(feats).astype(np.float32)
    np.savez(args.out, feats=feats, pid=np.array(pid), dayidx=np.array(dayidx, np.int32),
             agit=np.array(agit, np.int8), anylabel=np.array(anyl, np.int8), dates=np.array(dates),
             feat_names=np.array(FEAT_NAMES))
    print(f"saved {args.out}: patients={kept} patient-days={len(feats)} F={F}")
    print(f"Agitation days: {int(np.sum(agit))} ({100*np.mean(agit):.1f}%)")


if __name__ == "__main__":
    main()
