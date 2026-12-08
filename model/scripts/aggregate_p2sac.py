"""Aggregate the paper-2 SAC-vs-v7 runs: per-seed rows, mean +- std (ddof=0) over seeds, July references.

Inputs (one directory, as written by scripts/run_p2sac.sh):
  {task}_{path}_s{seed}.json         trainer summaries (--summary-json)     task in decline/absolute/person
  {task}_{path}_s{seed}.suite.json   eval_history_suite.py --json-out       path in v7/sisa_sac/sisa_sac_t2
  watch_hard.json, watch_hard_t2.json  watch_hard_benchmark.py --json-out (tags decline_{path}_s{seed})
  parity_fused_vs_torch.json         verify_p2sac.py --parity-ckpt (plan risk 12; optional, reported only)

    python scripts/aggregate_p2sac.py --results ./outputs/p2sac/results \
        [--json-out agg.json] [--md-out agg.md]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

TAG = re.compile(r"^(decline|absolute|person)_(v7|sisa_sac_t2|sisa_sac)_s(\d+)$")
PATHS = ("sisa_sac", "sisa_sac_t2", "v7")   # sisa_sac_t2 = pre-registered T2 reader-token ablation
TASK_METRIC = {"decline": "far_dip", "absolute": "benign_far", "person": "corr"}
# July single unseeded v7 runs (GPU0 before the quarantine) — reference rows only.
JULY = {
    "decline": {"auroc_real": 1.0000, "auroc_zeroed": 0.8628, "h1_gap": 0.1372, "far_dip": 0.171, "recall": 1.000},
    "person": {"auroc_real": 0.8210, "auroc_zeroed": 0.5166, "h1_gap": 0.3044, "corr": 0.068},
    "absolute": {"auroc_real": 1.0000, "auroc_zeroed": 0.9973, "h1_gap": 0.0027, "benign_far": 0.057},
}
JULY_WATCH = {"v7_init": {"auroc_real": 0.7056}, "decline_ft": {"auroc_real": 0.9276, "auroc_zeroed": 0.7322,
                                                                "h1_gap": 0.195, "far_dip": 0.171}}


def _load(path):
    with open(path) as f:
        return json.load(f)


def _num(x):
    return float(x) if isinstance(x, (int, float)) and x is not None and np.isfinite(x) else float("nan")


def collect(results_dir: str):
    rows = defaultdict(dict)          # (task, path, seed) -> metrics
    diag = {}
    for p in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        base = os.path.basename(p)
        if base.endswith(".suite.json"):
            m = TAG.match(base[: -len(".suite.json")])
            if not m:
                continue
            key = (m.group(1), m.group(2), int(m.group(3)))
            s = _load(p)
            v = s.get("variants", {})
            r = rows[key]
            for var in ("real", "zeroed", "other", "missing"):
                if var in v:
                    r[f"suite_{var}"] = _num(v[var].get("auroc"))
                    r[f"suite_{var}_logit"] = _num(v[var].get("auroc_logit"))
            for dk, dv in (s.get("deltas") or {}).items():
                r[f"suite_{dk}"] = _num(dv)
            if s.get("cross_check") is not None:
                r["suite_xcheck_ok"] = bool(s["cross_check"].get("ok"))
            continue
        if base in ("watch_hard.json", "watch_hard_t2.json"):
            for res in _load(p).get("results", []):
                if res.get("tag") == "v7_init":
                    rows[("_ref", "v7_init", 0)].update(watch_real=_num(res["auroc_real"]), watch_zeroed=_num(res["auroc_zeroed"]))
                    continue
                m = TAG.match(res.get("tag", ""))
                if m:
                    r = rows[(m.group(1), m.group(2), int(m.group(3)))]
                    r.update(watch_real=_num(res["auroc_real"]), watch_zeroed=_num(res["auroc_zeroed"]),
                             watch_h1_gap=_num(res["h1_gap"]), watch_far_dip=_num(res["far_dip"]))
            continue
        m = TAG.match(base[: -len(".json")])
        if not m:
            continue
        key = (m.group(1), m.group(2), int(m.group(3)))
        s = _load(p)
        fin = s.get("final") or {}
        r = rows[key]
        for k in ("auroc_real", "auroc_zeroed", "h1_gap", "far_dip", "benign_far", "recall", "corr", "loss"):
            if k in fin:
                r[k] = _num(fin[k])
        r["s_per_step"] = _num(s.get("s_per_step"))
        r["wall_min"] = _num(s.get("wall_s")) / 60 if s.get("wall_s") is not None else float("nan")
        r["max_mem_gib"] = _num(s.get("max_memory_allocated_gib"))
        r["attn_impl"] = s.get("attn_impl_resolved")
        sd = s.get("sac_diag")
        if isinstance(sd, list) and sd:
            ratios = [_num(l.get("ssm_over_content")) for l in sd]
            diag[key] = {"ssm_over_content_mean": float(np.nanmean(ratios)), "ssm_over_content_max": float(np.nanmax(ratios)),
                         "W_C_fro_mean": float(np.mean([_num(l.get("W_C_fro")) for l in sd])),
                         "lambda_mean": float(np.mean([np.mean(l.get("lambda", [np.nan])) for l in sd])),
                         "forget_per_token_mean": float(np.mean([_num(l.get("forget_per_token")) for l in sd])),
                         "per_layer_ssm_over_content": ratios}
            r["ssm_over_content_mean"] = diag[key]["ssm_over_content_mean"]
    return rows, diag


COLS = {
    "decline": ["auroc_real", "auroc_zeroed", "h1_gap", "far_dip", "recall", "suite_other", "suite_real_minus_other",
                "suite_missing", "suite_real_minus_missing", "suite_real_logit", "suite_zeroed_logit",
                "watch_real", "watch_zeroed", "watch_h1_gap", "watch_far_dip", "ssm_over_content_mean",
                "s_per_step", "max_mem_gib"],
    "absolute": ["auroc_real", "auroc_zeroed", "h1_gap", "benign_far", "recall", "suite_other", "suite_real_minus_other",
                 "suite_missing", "suite_real_minus_missing", "suite_real_logit", "ssm_over_content_mean",
                 "s_per_step", "max_mem_gib"],
    "person": ["auroc_real", "auroc_zeroed", "h1_gap", "corr", "suite_other", "suite_real_minus_other",
               "suite_missing", "suite_real_minus_missing", "suite_real_logit", "ssm_over_content_mean",
               "s_per_step", "max_mem_gib"],
}


def summarize(rows):
    out = {}
    if ("_ref", "v7_init", 0) in rows:
        out["_ref_v7_init"] = rows[("_ref", "v7_init", 0)]
    for task, cols in COLS.items():
        for path in PATHS:
            seeds = sorted(s for (t, p, s) in rows if t == task and p == path)
            if not seeds:
                continue
            per_seed = {s: rows[(task, path, s)] for s in seeds}
            agg = {}
            for c in cols:
                vals = np.array([_num(per_seed[s].get(c)) for s in seeds], dtype=float)
                vals = vals[np.isfinite(vals)]
                if vals.size:
                    agg[c] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=0)), "n": int(vals.size)}
            out[f"{task}/{path}"] = {"seeds": seeds, "per_seed": per_seed, "agg": agg}
    return out


def to_markdown(summary, diag):
    lines = []
    for task, cols in COLS.items():
        lines.append(f"\n### {task}  (primary metric: AUROC on the sigmoid score; task metric: {TASK_METRIC[task]})\n")
        lines.append("| run | " + " | ".join(cols) + " |")
        lines.append("|" + "---|" * (len(cols) + 1))
        for path in PATHS:
            blk = summary.get(f"{task}/{path}")
            if not blk:
                continue
            for s in blk["seeds"]:
                r = blk["per_seed"][s]
                lines.append(f"| {path} s{s} | " + " | ".join(_fmt(r.get(c)) for c in cols) + " |")
            lines.append(f"| **{path} mean±std (n={len(blk['seeds'])}, ddof=0)** | " + " | ".join(
                (f"{blk['agg'][c]['mean']:.4f}±{blk['agg'][c]['std']:.4f}" if c in blk["agg"] else "") for c in cols) + " |")
        j = JULY.get(task, {})
        lines.append("| July v7 (1 unseeded run, GPU0 pre-quarantine) | " + " | ".join(_fmt(j.get(c)) for c in cols) + " |")
    lines.append("\nwatch_hard July references (clean re-eval): " + json.dumps(JULY_WATCH))
    ref = summary.get("_ref_v7_init")
    if ref:
        lines.append(f"watch_hard v7 init re-measured in this queue: {json.dumps(ref)}")
    if diag:
        lines.append("\n### sac_diag (trained SAC readers): mean |SSM term| / mean |content term| over layers\n")
        lines.append("| run | ssm/content mean | max | ||W_C|| mean | lambda mean | forget/token |")
        lines.append("|---|---|---|---|---|---|")
        for (t, p, s), d in sorted(diag.items()):
            lines.append(f"| {t}_{p}_s{s} | {d['ssm_over_content_mean']:.4f} | {d['ssm_over_content_max']:.4f} | "
                         f"{d['W_C_fro_mean']:.4f} | {d['lambda_mean']:.4f} | {d['forget_per_token_mean']:.4f} |")
        lines.append("\n(ssm/content about 0 => the trained reader is effectively FoX-NoPE; see plan risk 7.)")
    return "\n".join(lines)


def parity_lines(results_dir: str) -> list:
    """torch vs triton_fused on the trained SAC checkpoints (deployment check; not part of any table)."""
    p = os.path.join(results_dir, "parity_fused_vs_torch.json")
    if not os.path.exists(p):
        return []
    rows = _load(p).get("parity") or []
    lines = ["\n### torch vs triton_fused on trained sisa_sac checkpoints (plan risk 12, deployment only)\n",
             "| checkpoint | ok | rel err center_cls (bf16 noise) | max d logit (noise) | fused bf16 vs torch fp32: max d score |"
             " ssm/content min..max |", "|---|---|---|---|---|---|"]
    for r in rows:
        g, sc = r.get("deployment_gap") or {}, [x for x in (r.get("ssm_over_content") or []) if x is not None]
        lines.append(f"| {r.get('tag')} | {r.get('ok')} | {_num(r.get('rel_center')):.2e} ({_num(r.get('rel_center_noise')):.2e}) | "
                     f"{_num(r.get('d_logit')):.2e} ({_num(r.get('d_logit_noise')):.2e}) | {_num(g.get('max_d_score')):.2e} | "
                     + (f"{min(sc):.3f}..{max(sc):.3f} |" if sc else " |"))
    return lines


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, float)):
        return "" if not np.isfinite(v) else f"{v:.4f}"
    return str(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="./outputs/p2sac/results")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--md-out", default=None)
    args = ap.parse_args()
    rows, diag = collect(args.results)
    summary = summarize(rows)
    md = to_markdown(summary, diag)
    par = parity_lines(args.results)
    if par:
        md += "\n" + "\n".join(par)
    print(md)
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"summary": summary, "sac_diag": {f"{t}_{p}_s{s}": d for (t, p, s), d in diag.items()},
                       "july": JULY, "july_watch": JULY_WATCH}, f, indent=1, default=str)
    if args.md_out:
        with open(args.md_out, "w") as f:
            f.write(md + "\n")


if __name__ == "__main__":
    main()
