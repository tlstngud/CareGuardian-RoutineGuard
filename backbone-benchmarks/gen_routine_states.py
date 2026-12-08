"""Build per-person, multi-day behavioural STATE GRIDS from the persona library.

A persona's routine -> states[P, D, 24, 60] (int8 state-id per minute), with
weekday/weekend variants + day-to-day variability. Features are NOT materialised
here (too large); the training Dataset samples a REAL feature vector per minute
from the matching state pool. This is what fixes the i.i.d. flaw: every person now
has a temporally-structured, personal 30-day routine to deviate from.

State ids:  0 sleep_still | 1 sedentary | 2 light | 3 walk | 4 vigorous
"""
import argparse, json, os
import numpy as np

STATE_TO_ID = {"sleep": 0, "still": 0, "sedentary": 1, "light": 2, "walk": 3, "vigorous": 4}
ID_SLEEP, ID_SED = 0, 1


def _circular_mark(minutes, start_h, end_h, val):
    """Mark minutes (1440,) in circular hour interval [start_h, end_h) with val."""
    s = int(round((start_h % 24) * 60)); e = int(round((end_h % 24) * 60))
    if s == e:
        return
    if s < e:
        minutes[s:e] = val
    else:  # wraps midnight
        minutes[s:] = val; minutes[:e] = val


def build_day(persona, weekday, rng):
    """Return (1440,) int8 state ids for one day."""
    day_type = "weekend" if weekday >= 5 else "weekday"
    var = float(persona.get("variability", 0.2))
    m = np.full(1440, ID_SED, dtype=np.int8)  # waking base = sedentary

    # waking activity blocks
    def place(start, end, state, drop_p=0.0, jitter_min=0.0):
        if rng.random() < drop_p:
            return
        j = rng.normal(0, jitter_min) / 60.0 if jitter_min else 0.0
        _circular_mark(m, start + j, end + j, STATE_TO_ID.get(state, ID_SED))

    for b in persona.get("blocks", []):
        if day_type not in b.get("day_types", ["weekday", "weekend"]):
            continue
        place(b["start"], b["end"], b["state"],
              drop_p=var * 0.25, jitter_min=var * 45.0)

    # signature routines (the regular habits) -> ensure they appear
    for s in persona.get("signature_routines", []):
        if day_type not in s.get("day_types", ["weekday", "weekend"]):
            continue
        h = float(s["hour"]); mins = max(1, int(s.get("minutes", 30)))
        if rng.random() <= float(s.get("regularity", 0.9)):
            place(h, h + mins / 60.0, s["state"], drop_p=0.0, jitter_min=var * 40.0)

    # sleep overrides (night wins)
    sl = persona.get("sleep", {}).get(day_type, [23.0, 7.0])
    bed, wake = float(sl[0]), float(sl[1])
    bed += rng.normal(0, var * 0.6); wake += rng.normal(0, var * 0.6)
    _circular_mark(m, bed, wake, ID_SLEEP)

    # occasional daytime nap for low-mobility / elderly
    if persona.get("mobility") in ("low", "frail") or persona.get("age_group") in ("old_old", "oldest"):
        if rng.random() < 0.5:
            nap = 13 + rng.random() * 3
            _circular_mark(m, nap, nap + 0.5 + rng.random(), ID_SLEEP)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--personas", default="./data/synth_routine/personas.json")
    ap.add_argument("--out", default="./data/synth_routine/routine_states.npz")
    ap.add_argument("--days", type=int, default=45)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    personas = json.load(open(args.personas))
    if isinstance(personas, dict):
        personas = personas.get("personas", [])
    P, D = len(personas), args.days
    print(f"[gen] {P} personas x {D} days")

    states = np.zeros((P, D, 24, 60), dtype=np.int8)
    day_type = np.zeros((P, D), dtype=np.int8)
    age_group = np.array([p.get("age_group", "unknown") for p in personas])
    pids = np.array([personas[i].get("persona_id", f"p{i}") for i in range(P)])
    sig_hours = np.zeros((P, 24), dtype=np.int8)   # hours with a signature routine
    sig_state = np.full((P, 24), -1, dtype=np.int8)

    rng = np.random.default_rng(args.seed)
    for pi, p in enumerate(personas):
        for s in p.get("signature_routines", []):
            h = int(s["hour"]) % 24
            sig_hours[pi, h] = 1
            sig_state[pi, h] = STATE_TO_ID.get(s["state"], ID_SED)
        for d in range(D):
            wd = d % 7
            day_type[pi, d] = 1 if wd >= 5 else 0
            day_rng = np.random.default_rng(args.seed * 1_000_003 + pi * 97 + d)
            states[pi, d] = build_day(p, wd, day_rng).reshape(24, 60)

    # quick sanity: state distribution
    flat = states.reshape(-1)
    dist = {n: float((flat == i).mean()) for i, n in
            enumerate(["sleep_still", "sedentary", "light", "walk", "vigorous"])}
    print(f"[gen] state distribution: " + " ".join(f"{k}={v:.2f}" for k, v in dist.items()))
    print(f"[gen] personas with >=1 signature hour: {int((sig_hours.sum(1) > 0).sum())}/{P}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.savez_compressed(args.out, states=states, day_type=day_type, age_group=age_group,
                        persona_id=pids, sig_hours=sig_hours, sig_state=sig_state, days=D)
    print(f"[gen] saved -> {args.out}  ({os.path.getsize(args.out)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
