"""Aggregate the compact (~5M / ~10M) runs: per-seed rows, mean +- std (ddof=0) over seeds, 444M reference rows.

Inputs (one directory, as written by scripts/run_compact.sh):
  {task}_{size}_{fam}_s{seed}.json         trainer summaries        task decline/absolute/person, size S5/S10,
  {task}_{size}_{fam}_s{seed}.suite.json   eval_history_suite.py    fam sisa / sisa_t2 (T2 ablation) / v7
  watch_hard*.json                          watch_hard_benchmark.py --json-out (tags {task}_{size}_{fam}_s{seed})
  lr_choice.json                            scripts/select_lr_compact.py
  bench.json                                scripts/bench_compact.py (s/step + inference rows; optional)
444M reference rows (mean +- std over 3 seeds): --ref-results DIR (the p2sac checkpoints re-evaluated with the
fp32-head fields; trainer summaries symlinked in) or, for --head bf16 only, --ref (the p2sac aggregate.json).

--head fp32 (default, 2026-10-27): AUROC / zeroed / H1 gap / FAR / recall / suite_* / watch_* come from the
fp32-head fields of the suite and watch jsons (``variants_fp32head``, ``fp32head``: same forward, anomaly head
re-run in float32). The trainer's own last-epoch numbers (and --head bf16) use the bf16 score, whose ties at
saturation inflate FAR (``>= tau``) and deflate AUROC. bce_real stays the trainer's (bf16 logit; LR selection);
so does the person task's corr (Pearson r of the bf16 score; not a threshold / rank metric). With --head fp32 a
row is a provenance problem when its suite json lacks the fp32 fields, its suite cross-check failed, or (decline)
its watch result is missing or lacks them.

Columns: the same as scripts/aggregate_p2sac.py per task, plus params, lr (the chosen LR) and bce_real. The
trainers' s/step is renamed ``s_per_step_contended``: run_compact.sh runs P2SMALL_WORKERS jobs on GPU0 at once, so
it is not a speed comparison (no 444M value is shown in it); speed comes from bench.json (GPU0 exclusive).

Provenance is enforced: every compact row must be on the test split and trained with the LR in an ok
lr_choice.json (T2 rows: the sisa T1 LR). Violations are listed in the md / json and the exit code is 1.
A mean +- std cell computed from fewer finite seeds than the row's n shows its own (n=k).

    python scripts/aggregate_compact.py --results ./outputs/p2small/results \
        --json-out .../aggregate.json --md-out .../aggregate.md
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import re
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location("aggregate_p2sac", os.path.join(HERE, "aggregate_p2sac.py"))
ap2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ap2)

TAG = re.compile(r"^(decline|absolute|person)_(S5|S10)_(sisa_t2|sisa|v7|tf|mamba)_s(\d+)$")
TAG_REF = re.compile(r"^(decline|absolute|person)_()(sisa_sac_t2|sisa_sac|v7)_s(\d+)$")   # 444M (p2sac) tags
HEADS = ("fp32", "bf16")
FAR_KEYS = ("far_dip", "benign_far")
SIZES = ("S10", "S5")
FAMS = ("sisa", "sisa_t2", "v7", "tf", "mamba")
REF_PATHS = ("sisa_sac", "sisa_sac_t2", "v7")
EXTRA = ["params", "lr", "bce_real"]
COLS = {t: [("s_per_step_contended" if x == "s_per_step" else x) for x in c] + EXTRA for t, c in ap2.COLS.items()}
REF = "./outputs/p2sac/results/aggregate.json"
# 444M reference constants (tests/test_history_reader.py + tests/test_compact.py; July recipe LR)
REF_CONST = {"sisa_sac": {"params": 444_681_929, "lr": 6e-5}, "sisa_sac_t2": {"params": 444_681_929, "lr": 6e-5},
             "v7": {"params": 444_662_633, "lr": 6e-5}}
_num, _fmt, _load = ap2._num, ap2._fmt, ap2._load


def collect(results: str, head: str = "fp32", tag=TAG):
    """Rows keyed (task, size, fam, seed). Returns (rows, problems): with head fp32 a row whose suite / watch json
    lacks the fp32-head fields is a problem (re-run the eval stage)."""
    rows = defaultdict(dict)
    for p in sorted(glob.glob(os.path.join(results, "*.json"))):
        base = os.path.basename(p)
        if base.endswith(".suite.json"):
            m = tag.match(base[: -len(".suite.json")])
            if not m:
                continue
            s = _load(p)
            r = rows[(m.group(1), m.group(2), m.group(3), int(m.group(4)))]
            r["_suite32"] = s.get("variants_fp32head")
            r["_suite_vars"] = list((s.get("variants") or {}).keys())
            r["_deltas32"] = s.get("deltas_fp32head")
            for var, v in (s.get("variants") or {}).items():
                r[f"suite_{var}"] = _num(v.get("auroc"))
                r[f"suite_{var}_logit"] = _num(v.get("auroc_logit"))
            for dk, dv in (s.get("deltas") or {}).items():
                r[f"suite_{dk}"] = _num(dv)
            if s.get("cross_check") is not None:
                r["suite_xcheck_ok"] = bool(s["cross_check"].get("ok"))
            continue
        if base.startswith("watch_hard"):
            for res in _load(p).get("results", []):
                m = tag.match(res.get("tag", ""))
                if m:
                    rows[(m.group(1), m.group(2), m.group(3), int(m.group(4)))].update(
                        watch_real=_num(res["auroc_real"]), watch_zeroed=_num(res["auroc_zeroed"]),
                        watch_h1_gap=_num(res["h1_gap"]), watch_far_dip=_num(res["far_dip"]),
                        _watch32=res.get("fp32head"))
            continue
        m = tag.match(base[: -len(".json")])
        if not m:
            continue
        s = _load(p)
        fin = s.get("final") or {}
        r = rows[(m.group(1), m.group(2), m.group(3), int(m.group(4)))]
        for k in ("auroc_real", "auroc_zeroed", "h1_gap", "far_dip", "benign_far", "recall", "corr", "loss", "bce_real"):
            if k in fin:
                r[k] = _num(fin[k])
        r["s_per_step_contended"] = _num(s.get("s_per_step"))
        r["max_mem_gib"] = _num(s.get("max_memory_allocated_gib"))
        r["params"] = _num(s.get("params_total") or ((s.get("setup") or {}).get("params") or {}).get("total"))
        r["lr"] = _num((s.get("args") or {}).get("lr"))
        r["attn_impl"] = s.get("attn_impl_resolved")
        r["eval_split"] = s.get("eval_split")
        sd = s.get("sac_diag")
        if isinstance(sd, list) and sd:
            r["ssm_over_content_mean"] = float(np.nanmean([_num(l.get("ssm_over_content")) for l in sd]))
    problems = []
    for key, r in sorted(rows.items()):
        v32, d32, w32 = r.pop("_suite32", None), r.pop("_deltas32", None), r.pop("_watch32", None)
        r["head"] = head
        if head != "fp32":
            continue
        name = "_".join(str(x) for x in key if x != "")
        if r.get("suite_xcheck_ok") is False:
            problems.append(f"{name}: suite cross-check vs the trainer failed")
        if not v32:
            r["head"] = "bf16 (fp32 fields missing)"
            problems.append(f"{name}: suite json has no fp32-head fields (re-run eval)")
        else:
            missing = sorted(set((r.get("_suite_vars") or [])) - set(v32))
            if missing or "zeroed" not in v32:
                problems.append(f"{name}: fp32-head variants lack {missing or ['zeroed']} (bf16 cells would remain)")
            real, zer = v32.get("real") or {}, v32.get("zeroed") or {}
            r["auroc_real"], r["recall"] = _num(real.get("auroc")), _num(real.get("recall"))
            if zer:
                r["auroc_zeroed"] = _num(zer.get("auroc"))
                r["h1_gap"] = r["auroc_real"] - r["auroc_zeroed"]
            for fk in FAR_KEYS:
                if fk in real:
                    r[fk] = _num(real[fk])
            for var, v in v32.items():
                r[f"suite_{var}"] = _num(v.get("auroc"))
                r[f"suite_{var}_logit"] = _num(v.get("auroc_logit"))
            for dk, dv in (d32 or {}).items():
                r[f"suite_{dk}"] = _num(dv)
        if key[0] == "decline" and "watch_real" not in r:
            problems.append(f"{name}: no watch_hard result for this decline row")
        if "watch_real" in r:
            if not w32:
                problems.append(f"{name}: watch json has no fp32-head fields (re-run eval)")
            else:
                r.update(watch_real=_num(w32["auroc_real"]), watch_zeroed=_num(w32["auroc_zeroed"]),
                         watch_h1_gap=_num(w32["h1_gap"]), watch_far_dip=_num(w32["far_dip"]))
    for r in rows.values():
        r.pop("_suite_vars", None)
    return rows, problems


def summarize(rows, sizes=SIZES, fams=FAMS):
    out = {}
    for task, cols in COLS.items():
        for size in sizes:
            for fam in fams:
                seeds = sorted(s for (t, z, f, s) in rows if (t, z, f) == (task, size, fam))
                if not seeds:
                    continue
                per = {s: rows[(task, size, fam, s)] for s in seeds}
                agg = {}
                for c in cols:
                    v = np.array([_num(per[s].get(c)) for s in seeds], float)
                    v = v[np.isfinite(v)]
                    if v.size:
                        agg[c] = {"mean": float(v.mean()), "std": float(v.std(ddof=0)), "n": int(v.size)}
                out[f"{task}/{size}/{fam}"] = {"seeds": seeds, "per_seed": per, "agg": agg,
                                               "test_split_only": all(per[s].get("eval_split") in (None, "test") for s in seeds)}
    return out


def provenance_problems(summary, lr_choice):
    """Rows that must not be aggregated silently: not on the test split, or not at the selected LR."""
    probs = []
    if summary and not lr_choice:
        probs.append("lr_choice.json missing: the LR of the rows cannot be checked")
    elif summary and lr_choice.get("ok") is not True:
        probs.append("lr_choice.json is not ok (selection failed or predates the ok flag)")
    choices = (lr_choice or {}).get("choices", {})
    for key, blk in sorted(summary.items()):
        task, size, fam = key.split("/")
        want = (choices.get(f"{'sisa' if fam == 'sisa_t2' else fam}/{size}/{task}") or {}).get("lr")
        for seed, r in sorted(blk["per_seed"].items()):
            if r.get("eval_split") != "test":
                probs.append(f"{task}_{size}_{fam}_s{seed}: eval_split={r.get('eval_split')!r} (must be 'test')")
            lr = r.get("lr")
            if lr_choice and (want is None or not np.isfinite(lr) or abs(lr - want) > 1e-12 * max(1.0, abs(want))):
                probs.append(f"{task}_{size}_{fam}_s{seed}: lr={lr:g} but lr_choice says {want}")
    return probs


def ref_rows_from_dir(results: str, head: str):
    """444M rows from a p2sac-style dir ({task}_{path}_s{seed}[.suite].json + watch_hard*.json)."""
    rows, problems = collect(results, head, tag=TAG_REF)
    summ = summarize(rows, sizes=("",), fams=REF_PATHS)
    for blk in summ.values():                  # not comparable to the contended compact column (as before)
        blk["agg"].pop("s_per_step_contended", None)
    return {k.replace("//", "/"): v for k, v in summ.items()}, [f"[444M ref] {x}" for x in problems]


def ref_rows(path: str):
    if not path or not os.path.exists(path):
        return {}
    summ = _load(path).get("summary", {})
    return {k: v for k, v in summ.items() if "/" in k and k.split("/", 1)[1] in REF_PATHS}


def to_markdown(summary, refs, lr_choice, bench, problems=(), head="fp32"):
    L = [f"_score head: **{head}**" + (" (anomaly head re-run in float32: the numbers to report)" if head == "fp32"
          else " (stock bf16 score: tie-inflated FAR / tie-deflated AUROC at saturation)") + "_"]
    if problems:
        L.append("\n### PROVENANCE PROBLEMS (rows below are not valid results until these are resolved)\n")
        L += [f"- {x}" for x in problems]
    for task, cols in COLS.items():
        L.append(f"\n### {task}  (primary: AUROC on the sigmoid score; task metric: {ap2.TASK_METRIC[task]}; "
                 "rows = test split, last epoch)\n")
        L.append("| run | " + " | ".join(cols) + " |")
        L.append("|" + "---|" * (len(cols) + 1))
        for size in SIZES:
            for fam in FAMS:
                blk = summary.get(f"{task}/{size}/{fam}")
                if not blk:
                    continue
                for s in blk["seeds"]:
                    r = blk["per_seed"][s]
                    L.append(f"| {size} {fam} s{s} | " + " | ".join(_cell(c, r.get(c)) for c in cols) + " |")
                n = len(blk["seeds"])
                L.append(f"| **{size} {fam} mean±std (n={n})** | " + " | ".join(
                    (_agg(c, blk["agg"][c], n) if c in blk["agg"] else "") for c in cols) + " |")
        for path in REF_PATHS:
            blk = refs.get(f"{task}/{path}")
            if blk:
                L.append(f"| *444M {path} (p2sac, n={len(blk.get('seeds', []))})* | " + " | ".join(
                    (_agg(c, blk["agg"][c], len(blk.get("seeds", []))) if c in blk.get("agg", {})
                     else _cell(c, REF_CONST[path].get(c)))
                    for c in cols) + " |")
        L.append("\ns_per_step_contended = trainer wall time per step with several jobs sharing GPU0 (not a speed "
                 "comparison; see the bench table).")
    if lr_choice:
        L.append(f"\n### LR choice (val split, sweep seed {lr_choice.get('sweep_seed', '?')}; argmin last-epoch "
                 f"bce_real, ties within 1e-4 -> smaller; ok={lr_choice.get('ok')})\n")
        L.append("| family/size/task | lr | val bce_real | at grid edge | grid (lr: bce) |")
        L.append("|---|---|---|---|---|")
        for k, v in sorted(lr_choice.get("choices", {}).items()):
            grid = ", ".join(f"{c['lr']:g}: {c['bce_real']:.4f}" if c.get("finite") else f"{c['lr']:g}: excluded"
                             for c in v.get("candidates", []))
            L.append(f"| {k} | {_fmt(v.get('lr'))} | {_fmt(v.get('bce_real'))} | "
                     f"{'yes' if v.get('at_edge') else ''} | {grid} |")
    if bench and bench.get("train_step"):
        L.append("\n### bench (scripts/bench_compact.py, GPU0 exclusive; median, batch 4 train / batch 1 inference; "
                 "inference = eager, fp32 weights + bf16 autocast)\n")
        L.append("| model | impl | params | train s/step | peak GiB | infer GPU bf16 ms | infer CPU fp32 ms |")
        L.append("|---|---|---|---|---|---|---|")
        dep = bench.get("deploy", {})
        for r in bench["train_step"]:
            d = dep.get(r["model"], {})
            g = (d.get("gpu_bf16") or {}).get(r["impl"]) or {}
            cpu = (d.get("cpu_fp32") or {}).get("median_s") if r["impl"] in ("torch", "n/a") else None
            L.append(f"| {r['model']} | {r['impl']} | {r['params']:,} | {r['median_s']:.4f} | {r['peak_mem_gib']:.2f} | "
                     f"{(g.get('median_s', float('nan')) * 1e3):.2f} | {'' if cpu is None else f'{cpu * 1e3:.1f}'} |")
    return "\n".join(L)


def _cell(c, v):
    if c == "params" and isinstance(v, (int, float)) and np.isfinite(v):
        return f"{int(v):,}"
    if c == "lr" and isinstance(v, (int, float)) and np.isfinite(v):
        return f"{v:g}"
    return _fmt(v)


def _agg(c, a, n_row=None):
    if c == "params":
        return f"{int(a['mean']):,}"
    if c == "lr":
        return f"{a['mean']:g}"
    return f"{a['mean']:.4f}±{a['std']:.4f}" + (f" (n={a['n']})" if n_row is not None and a["n"] != n_row else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", action="append", default=None,
                    help="results dir (repeatable: the GPU0 sisa / v7 queue and the GPU1 tf / mamba queue; each dir's "
                         "rows are checked against its own lr_choice.json). Default: p2small/results")
    ap.add_argument("--ref", default=REF, help="--head bf16 only: the p2sac aggregate.json")
    ap.add_argument("--ref-results", default=None, help="444M rows from this p2sac-style dir (needed for --head fp32)")
    ap.add_argument("--head", choices=HEADS, default="fp32")
    ap.add_argument("--bench", default=None, help="bench.json (default: the first results dir's)")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--md-out", default=None)
    args = ap.parse_args()
    dirs = args.results or ["./outputs/p2small/results"]
    rows, problems, lr_choice = {}, [], None
    for d in dirs:
        rows_d, hp = collect(d, args.head)
        problems += [(f"[{d}] " + x if len(dirs) > 1 else x) for x in hp]
        lrp = os.path.join(d, "lr_choice.json")
        lr_d = _load(lrp) if os.path.exists(lrp) else None
        problems += [(f"[{d}] " + x if len(dirs) > 1 else x) for x in provenance_problems(summarize(rows_d), lr_d)]
        for k, v in rows_d.items():
            if k in rows:
                problems.append(f"{'_'.join(map(str, k))}: present in more than one results dir")
            rows[k] = v
        if lr_d is not None:
            if lr_choice is None:
                lr_choice = dict(lr_d, choices=dict(lr_d.get("choices", {})))
            else:
                lr_choice["ok"] = bool(lr_choice.get("ok")) and lr_d.get("ok") is True
                lr_choice["choices"].update(lr_d.get("choices", {}))
    summary = summarize(rows)
    if args.ref_results:
        refs, rp = ref_rows_from_dir(args.ref_results, args.head)
        problems += rp
    elif args.head == "bf16":
        refs = ref_rows(args.ref)
    else:
        refs = {}
        problems.append("--head fp32 needs --ref-results for the 444M rows (the p2sac aggregate.json is bf16)")
    bp = args.bench or os.path.join(dirs[0], "bench.json")
    bench = _load(bp) if os.path.exists(bp) else None
    md = to_markdown(summary, refs, lr_choice, bench, problems, args.head)
    print(md)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"head": args.head, "summary": summary, "results_dirs": [os.path.abspath(d) for d in dirs],
                       "ref_444m": refs,
                       "ref_source": os.path.abspath(args.ref_results or args.ref) if (args.ref_results or args.ref) else None,
                       "lr_choice": lr_choice, "bench_train_step": (bench or {}).get("train_step"),
                       "provenance_problems": problems}, f, indent=1, default=str)
    if args.md_out:
        with open(args.md_out, "w") as f:
            f.write(md + "\n")
    if problems:
        raise SystemExit(f"[aggregate] {len(problems)} provenance problem(s); see the top of the md")


if __name__ == "__main__":
    main()
