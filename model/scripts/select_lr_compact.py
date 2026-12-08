"""Pick the learning rate per (family, size, task) from the compact LR sweep (design doc compact_design.md §2).

Rule (pre-registered; grid, sweep seed and edge rule amended 2026-10-27 before any sweep run, design doc section 2):
  * candidates: the sweep summaries ``sweep_{task}_{size}_{family}_lr{tag}_s100.json`` (sweep seed 100, disjoint
    from the final seeds 0 1 2; --eval-split val); a summary on any other split, seed or model is refused;
  * a sweep run that crashed on non-finite values (SAC sync check: FloatingPointError) leaves
    ``sweep_..._s100.excluded.json`` (written by run_compact.sh) instead of a summary: excluded, not missing;
  * metric: the LAST epoch's val ``bce_real`` (mean BCEWithLogits of the real-history logits over the val set);
  * a run with any non-finite loss / AUROC / bce_real (any epoch, init excluded) is excluded;
  * the lowest bce_real wins; every finite LR within 1e-4 of the best counts as a tie -> the smallest of them;
  * grid: BASE_GRID for every family; edge rule (one round, both families alike): if for any family of a
    (size, task) the base-grid choice is the lowest (highest) base LR, the next half-decade outward (EXTENSION)
    joins the grid of every family of that (size, task); a choice still at the extended edge is accepted and
    flagged ``at_edge``;
  * by default every grid LR must be present (--allow-missing to select from a partial grid, reported).
  * ``lr_choice.json`` carries ``"ok": true`` only when selection succeeded (rc 0); run_compact.sh refuses it otherwise.
  * peers (amendment 2): the sisa / v7 and tf / mamba families run in two queues with separate results dirs. A
    ``peer_results.json`` in --results ({"results": DIR, "families": [...]}, or --peer-results / --peer-families)
    adds the peer families' base-grid choices to the edge-rule decision, so the extension points stay shared by
    every family of a (size, task); only this run's families are planned / selected.

    python scripts/select_lr_compact.py --results ./outputs/p2small/results \
        --json-out ./outputs/p2small/results/lr_choice.json
    python scripts/select_lr_compact.py --results ... --plan-out PLAN    # edge-rule sweep points still to run
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys

BASE_GRID = (3e-5, 1e-4, 3e-4, 1e-3, 3e-3)
EXTENSION = {3e-5: 1e-5, 3e-3: 1e-2}        # base-grid edge -> next half-decade outward (edge rule, one round)
GRID = BASE_GRID                            # kept for callers / older imports
FAMILIES = ("sisa", "v7")                    # default --families (the GPU0 queue); tf / mamba queue: "tf mamba"
ALL_FAMILIES = ("sisa", "v7", "tf", "mamba")
SWEEP_SEED = 100
TIE = 1e-4
SWEEP = re.compile(r"^sweep_(decline|absolute|person)_(S5|S10)_(sisa|v7|tf|mamba)_lr([0-9.e+-]+)_s%d(\.excluded)?\.json$"
                   % SWEEP_SEED)
CHECK_KEYS = ("loss", "auroc_real", "auroc_zeroed", "bce_real")


def lr_tag(lr: float) -> str:
    """1e-4 -> '1e-4', 3e-3 -> '3e-3' (the tag run_compact.sh uses in file names)."""
    m, e = f"{lr:.0e}".split("e")
    return f"{int(m)}e{int(e)}"


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def finite_run(s: dict) -> tuple[bool, str]:
    eps = s.get("epochs") or []
    if not eps:
        return False, "no epochs"
    for e in eps:
        for k in CHECK_KEYS:
            if not _finite(e.get(k)):
                return False, f"epoch {e.get('epoch')}: {k}={e.get(k)!r}"
    return True, ""


def collect(results: str):
    groups, problems, seen = {}, [], {}
    for p in sorted(glob.glob(os.path.join(results, "sweep_*.json"))):
        base = os.path.basename(p)
        if base.endswith(".suite.json"):
            continue
        m = SWEEP.match(base)
        if not m:
            continue
        task, size, fam, tag, excl = m.groups()
        with open(p) as f:
            s = json.load(f)
        a = s.get("args") or {}
        lr = a.get("lr")
        bad = []
        if s.get("eval_split", a.get("eval_split")) != "val":
            bad.append(f"eval_split={s.get('eval_split', a.get('eval_split'))}")
        if a.get("model") != "compact" or a.get("compact_preset") != size or a.get("compact_family") != fam:
            bad.append(f"model/preset/family mismatch ({a.get('model')}, {a.get('compact_preset')}, {a.get('compact_family')})")
        if a.get("seed") != SWEEP_SEED:
            bad.append(f"seed={a.get('seed')} (sweep seed is {SWEEP_SEED})")
        if (s.get("task") or "").split("_")[0] != task:
            bad.append(f"task={s.get('task')}")
        if not _finite(lr) or lr_tag(lr) != tag:
            bad.append(f"lr {lr} does not match the file tag {tag}")
        if a.get("reader_tokens", "T1") != "T1":
            bad.append("T2 run in the sweep (the T2 ablation uses the T1 LR)")
        if excl and not s.get("excluded"):
            bad.append("*.excluded.json without excluded=true")
        key = (task, size, fam, tag)
        if key in seen:
            bad.append(f"both a summary and an excluded marker for this run ({seen[key]})")
        seen[key] = p
        if bad:
            problems.append({"file": p, "refused": bad})
            continue
        if excl:
            ok, why = False, f"crashed: {s.get('reason')}"
        else:
            ok, why = finite_run(s)
        fin = s.get("final") or {}
        groups.setdefault(f"{fam}/{size}/{task}", []).append(
            {"lr": float(lr), "bce_real": fin.get("bce_real") if ok else None, "finite": ok, "why": why,
             "auroc_real": fin.get("auroc_real"), "auroc_zeroed": fin.get("auroc_zeroed"), "summary": os.path.abspath(p)})
    return groups, problems


def grid_for(groups: dict, size: str, task: str, families=FAMILIES, peer_groups=None, peer_families=()):
    """Base grid + the edge-rule extension points of (size, task) (shared by every family of the run and its
    peers). Returns (grid, base_complete): the extension is only decided once every family's base grid is present."""
    base_tags = {lr_tag(x) for x in BASE_GRID}
    ext, complete = set(), True
    allg = dict(groups)
    allg.update({k: v for k, v in (peer_groups or {}).items() if k.split("/")[0] in peer_families})
    for fam in tuple(families) + tuple(peer_families):
        cands = [c for c in allg.get(f"{fam}/{size}/{task}", []) if lr_tag(c["lr"]) in base_tags]
        if {lr_tag(c["lr"]) for c in cands} != base_tags:
            complete = False
            continue
        c = choose(cands)
        for edge, out in EXTENSION.items():
            if c is not None and lr_tag(c["lr"]) == lr_tag(edge):
                ext.add(out)
    return tuple(sorted(set(BASE_GRID) | ext)), complete


def choose(cands: list, tie: float = TIE):
    fin = [c for c in cands if c["finite"]]
    if not fin:
        return None
    best = min(c["bce_real"] for c in fin)
    tied = sorted((c for c in fin if c["bce_real"] <= best + tie), key=lambda c: c["lr"])
    return tied[0]


def plan(groups: dict, problems: list, plan_out: str, families=FAMILIES, peer_groups=None, peer_families=()) -> int:
    """Write the edge-rule sweep points still to run ("task size family lrtag" per line). rc 1 when a base grid is
    incomplete or a summary was refused (the extension cannot be decided yet)."""
    rc, lines = (1 if problems else 0), []
    for p in problems:
        print(f"[plan] refused {p}", flush=True)
    keys = sorted({tuple(k.split("/")[1:]) for k in groups})
    for size, task in keys:
        grid, complete = grid_for(groups, size, task, families, peer_groups, peer_families)
        if not complete:
            print(f"[plan] {size}/{task}: base grid incomplete for a family -> extension not decided", flush=True)
            rc = 1
            continue
        for fam in families:
            have = {lr_tag(c["lr"]) for c in groups.get(f"{fam}/{size}/{task}", [])}
            for lr in grid:
                if lr not in BASE_GRID and lr_tag(lr) not in have:
                    lines.append(f"{task} {size} {fam} {lr_tag(lr)}")
    with open(plan_out, "w") as f:
        f.write("".join(x + "\n" for x in lines))
    print(f"[plan] {len(lines)} edge-rule sweep run(s) to add -> {plan_out}", flush=True)
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="./outputs/p2small/results")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--plan-out", default=None, help="only write the edge-rule sweep points still to run")
    ap.add_argument("--allow-missing", action="store_true", help="select from a partial grid (reported)")
    ap.add_argument("--peer-results", default=None, help="results dir of the peer queue (default: peer_results.json)")
    ap.add_argument("--peer-families", default="sisa v7")
    ap.add_argument("--families", default=" ".join(FAMILIES),
                    help="space-separated families of this run (the edge rule is shared among them; others are ignored)")
    args = ap.parse_args()
    families = tuple(args.families.split())
    bad = sorted(set(families) - set(ALL_FAMILIES))
    if bad or not families:
        sys.exit(f"--families: unknown {bad} (allowed {ALL_FAMILIES})")
    groups, problems = collect(args.results)
    groups = {k: v for k, v in groups.items() if k.split("/")[0] in families}
    peer = None
    pf = os.path.join(args.results, "peer_results.json")
    if args.peer_results:
        peer = {"results": args.peer_results, "families": args.peer_families.split()}
    elif os.path.exists(pf):
        with open(pf) as f:
            peer = json.load(f)
    peer_groups, peer_families = {}, ()
    if peer:
        peer_families = tuple(x for x in peer["families"] if x not in families)
        pg, pprob = collect(peer["results"])
        peer_groups = {k: v for k, v in pg.items() if k.split("/")[0] in peer_families}
        problems += [dict(x, peer=True) for x in pprob if any(f"_{fam}_" in os.path.basename(x["file"]) for fam in peer_families)]
        print(f"[peer] edge rule shared with {peer_families} from {peer['results']}", flush=True)
    if args.plan_out:
        sys.exit(plan(groups, problems, args.plan_out, families, peer_groups, peer_families))
    out = {"rule": "argmin last-epoch val bce_real; ties within 1e-4 -> smaller LR; non-finite runs excluded; "
                   "edge rule: a base-grid edge choice adds the next half-decade for every family of that size/task",
           "base_grid": list(BASE_GRID), "extension": {f"{k:g}": v for k, v in EXTENSION.items()},
           "sweep_seed": SWEEP_SEED, "tie": TIE, "allow_missing": bool(args.allow_missing), "families": list(families),
           "peer": (dict(peer, families=list(peer_families)) if peer else None), "choices": {},
           "problems": problems}
    rc = 0
    if problems:
        print(f"[select] refused {len(problems)} summaries: {problems}", flush=True)
        rc = 1
    for key in sorted(groups):
        fam, size, task = key.split("/")
        grid, complete = grid_for(groups, size, task, families, peer_groups, peer_families)
        gtags = {lr_tag(x) for x in grid}
        allc = sorted(groups[key], key=lambda c: c["lr"])
        cands = [c for c in allc if lr_tag(c["lr"]) in gtags]
        unused = [c["lr"] for c in allc if lr_tag(c["lr"]) not in gtags]
        have = {lr_tag(c["lr"]) for c in cands}
        missing = [lr for lr in grid if lr_tag(lr) not in have]
        c = choose(cands)
        at_edge = c is not None and lr_tag(c["lr"]) in (lr_tag(min(grid)), lr_tag(max(grid)))
        out["choices"][key] = {"lr": None if c is None else c["lr"], "bce_real": None if c is None else c["bce_real"],
                               "grid": list(grid), "base_grid_complete": complete, "missing_grid": missing,
                               "at_edge": at_edge, "unused_runs": unused, "candidates": cands}
        line = " ".join(f"{x['lr']:g}:{x['bce_real']:.4f}" if x["finite"] else f"{x['lr']:g}:excluded({x['why']})"
                        for x in cands)
        chosen = "NONE" if c is None else f"{c['lr']:g}"
        print(f"[select] {key:<22} -> lr={chosen}   {line}"
              + (f"   MISSING {missing}" if missing else "") + ("   AT EDGE (accepted, flagged)" if at_edge else "")
              + (f"   unused (outside grid) {unused}" if unused else ""), flush=True)
        if c is None or ((missing or not complete) and not args.allow_missing):
            rc = 1
    if not groups:
        print(f"[select] no sweep summaries under {args.results}", flush=True)
        rc = 1
    out["ok"] = rc == 0
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)) or ".", exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(out, f, indent=1)
        print(f"json -> {args.json_out}", flush=True)
    sys.exit(rc)


if __name__ == "__main__":
    main()
