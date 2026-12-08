"""Emit ~20 schema-valid TOY personas to smoke-test gen + training before the real library lands."""
import json, numpy as np
rng = np.random.default_rng(0)
STATES_ACT = ["light", "walk", "vigorous"]
ages = [(25, "young_adult"), (45, "middle_aged"), (68, "young_old"), (78, "old_old"), (88, "oldest")]
out = []
for i in range(20):
    age, ag = ages[i % len(ages)]
    mob = ["high", "moderate", "low", "frail"][min(3, i % 5 // 1 if ag != "oldest" else 3)]
    walk_h = int(rng.integers(7, 11))
    out.append({
        "persona_id": f"toy-{i}", "age": int(age), "age_group": ag,
        "sex": "M" if i % 2 else "F", "mobility": mob,
        "description": f"toy persona {i}", "variability": float(round(0.1 + 0.3 * rng.random(), 2)),
        "sleep": {"weekday": [22 + rng.random() * 2, 6 + rng.random() * 2],
                  "weekend": [23 + rng.random() * 2, 7 + rng.random() * 2]},
        "blocks": [
            {"label": "morning", "day_types": ["weekday", "weekend"], "start": float(walk_h),
             "end": float(walk_h + 1), "state": "walk"},
            {"label": "chores", "day_types": ["weekday"], "start": 11.0, "end": 12.0, "state": "light"},
            {"label": "afternoon", "day_types": ["weekday", "weekend"], "start": 15.0, "end": 16.0,
             "state": str(rng.choice(STATES_ACT))},
        ],
        "signature_routines": [
            {"name": "morning_walk", "day_types": ["weekday", "weekend"], "hour": walk_h,
             "state": "walk", "minutes": int(rng.integers(20, 45)), "regularity": 0.9}],
        "special_cases": [], "hr_baseline": int(rng.integers(60, 80)),
    })
json.dump(out, open("./data/synth_routine/toy_personas.json", "w"))
print("wrote 20 toy personas")
