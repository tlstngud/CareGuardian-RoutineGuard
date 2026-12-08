"""History-use evaluation suite for the paper-2 fine-tunes (v7 path and SAC SISA path).

Rebuilds a task's eval set EXACTLY as its trainer does (same pool + NaN filter, eval persons
n_train..n_train+n_eval, erng = default_rng(9999) called the same number of times, the trainer's own
make_batch / to_kw / auroc), then scores every sample under several history variants. ``--eval-split val``
(compact LR selection) uses the trainers' val split instead: persons n_train+n_eval..n_train+2 n_eval and
default_rng(7777); without the flag the split is taken from --trainer-summary (else test). Works on every
checkpoint ``load_for_eval`` rebuilds (444M v7 / sisa_sac, compact sisa / v7):

  real     the sampled history (as in the trainer)
  zeroed   history_features_norm = 0, history_mask stays 1 (the trainer's "zeroed" metric)
  other    torch.roll(hn, 1, 0) inside each batch of 4 = another person's history (personal_eval.py:83)
  missing  history_mask = 0 -> M2 packs it away = a true no-history baseline (reader paths: SAC / tf / mamba; on the v7
           path an MHA with every key masked is undefined, so it is not reported there)

Per variant: AUROC on anomaly_score (primary, the paper's sigmoid score under bf16), AUROC on
anomaly_logit (secondary, no ties), the task FAR (decline: FAR_dip = kind 2 recovered dips; absolute:
benign_FAR = kind 2 all benign) at tau = 90th pct of that variant's normal scores, recall, and the
deltas real - variant. ``--trainer-summary`` cross-checks real/zeroed against the trainer's last epoch.

``variants_fp32head`` / ``deltas_fp32head`` (2026-10-27): the same metrics on the same forward with the anomaly
head re-run in float32 outside autocast (src.models.heads.FP32AnomalyTap). The bf16 logit is quantised (1/16
steps at |z| 8..16), so a saturated model ties most normals at tau and ``s >= tau`` counts every tied benign
sample as a false alarm; the fp32-head numbers are the ones to report. The stock fields above are unchanged
(they reproduce the trainer, which the cross-check gates).

Reading 'other' on the person task: it turns label-0 samples into mismatched pairs, so an AUROC far
below 'real' (even < 0.5) means the model uses the history; it is not an accuracy figure.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import time

import numpy as np
import torch

from src.data.normalization import FeatureNormalizer
from src.models.factory import load_for_eval
from src.models.heads import FP32AnomalyTap

TASKS = {
    "decline": dict(module="personal_finetune_decline", eval_batches=64, far="far_dip"),
    "absolute": dict(module="personal_finetune2", eval_batches=48, far="benign_far"),
    "person": dict(module="personal_finetune", eval_batches=64, far=None),
}
POOL = "./data/synth_routine/real_state_pools.npz"
NORM = "/data/ckpt/normalizer.pkl"


EVAL_RNG_SEED = {"test": 9999, "val": 7777}    # = ft_common.EVAL_RNG_SEED


def build_evalset(task: str, eval_batches: int, batch: int = 4, pool: str = POOL, n_train_persons: int = 4000,
                  n_eval_persons: int = 1000, PS: float = 1.0, subtle: bool = False, R=None, eval_split: str = "test"):
    """The trainer's eval set, bit-for-bit. Returns (trainer module, [(H, T, y, kind), ...])."""
    mod = importlib.import_module(TASKS[task]["module"])
    if R is None:
        R = np.load(pool)["X_all"].astype(np.float32)
        R = R[~np.isnan(R).any(axis=1)]
    lo = n_train_persons + (n_eval_persons if eval_split == "val" else 0)
    eval_pids = np.arange(lo, lo + n_eval_persons)
    erng = np.random.default_rng(EVAL_RNG_SEED[eval_split])
    if task == "decline":
        evalset = [mod.make_batch(R, eval_pids, erng, batch) for _ in range(eval_batches)]
    elif task == "absolute":
        evalset = [mod.make_batch(R, eval_pids, erng, 0, batch, subtle=subtle) for _ in range(eval_batches)]
    else:
        s = (R.std(0) + 1e-6).astype(np.float32)
        evalset = []
        for _ in range(eval_batches):
            H, T, y = mod.make_batch(R, s, eval_pids, erng, PS, 0, batch)
            evalset.append((H, T, y, y.astype(np.int64)))          # kind: 0 same person, 1 other person
    return mod, evalset


@torch.no_grad()
def score_variants(model, normalizer, device, evalset, to_kw, variants, fp32=None):
    """Scores and logits [N] per variant; one forward per (batch, variant), batch as in the trainer.
    ``fp32`` (a dict, optional) also receives {"logit": {v: [N]}} from FP32AnomalyTap and "score" = float64
    sigmoid of that logit (no saturation ties)."""
    model.eval()
    dev = torch.device(device)
    sc = {v: [] for v in variants}; lg = {v: [] for v in variants}; ys, ks = [], []
    lg32 = {v: [] for v in variants}
    tap = FP32AnomalyTap(model) if fp32 is not None else None
    for H, T, y, kind in evalset:
        bs = H.shape[0]; ys.extend(y); ks.extend(kind)
        hn = torch.from_numpy(normalizer.transform(H)).float()
        tn = torch.from_numpy(normalizer.transform(T)).float().to(dev)
        kw = to_kw(bs, dev, tn)
        for v in variants:
            kw_v = dict(kw)
            if v == "real":
                h = hn
            elif v == "zeroed":
                h = torch.zeros_like(hn)
            elif v == "other":
                h = torch.roll(hn, 1, dims=0)
            elif v == "missing":
                h = hn
                kw_v["history_mask"] = torch.zeros_like(kw["history_mask"])
            else:
                raise ValueError(v)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                o = model.forward_replay(history_features_norm=h.to(dev), **kw_v)
            sc[v].append(o["anomaly_score"].float().squeeze(-1).cpu().numpy())
            lg[v].append(o["anomaly_logit"].float().squeeze(-1).cpu().numpy())
            if tap is not None:
                lg32[v].append(o["anomaly_logit_fp32"].squeeze(-1).cpu().numpy())
    if tap is not None:
        tap.remove()
        fp32["logit"] = {v: np.concatenate(lg32[v]) for v in variants}
        # score = sigmoid of the fp32 logit in float64: a float32 sigmoid rounds to exactly 1.0 above z ~16.6
        fp32["score"] = {v: 1.0 / (1.0 + np.exp(-fp32["logit"][v].astype(np.float64))) for v in variants}
    return (np.array(ys), np.array(ks), {v: np.concatenate(sc[v]) for v in variants},
            {v: np.concatenate(lg[v]) for v in variants})


def variant_metrics(auroc, y, k, s, logit, far_name):
    tau = float(np.quantile(s[k == 0], 0.90)) if (k == 0).any() else 0.5
    yf, zf = np.asarray(y, np.float64), np.asarray(logit, np.float64)
    bce = float(np.mean(np.maximum(zf, 0.0) - zf * yf + np.log1p(np.exp(-np.abs(zf)))))
    out = {"auroc": auroc(y, s), "auroc_logit": auroc(y, logit), "bce": bce, "tau": tau,
           "recall": float((s[k == 1] >= tau).mean()) if (k == 1).any() else float("nan"),
           "mean_score_normal": float(s[y == 0].mean()) if (y == 0).any() else float("nan"),
           "mean_score_anomaly": float(s[y == 1].mean()) if (y == 1).any() else float("nan"),
           "n_ties_at_max": int((s >= s.max()).sum())}
    if far_name:
        out[far_name] = float((s[k == 2] >= tau).mean()) if (k == 2).any() else float("nan")
    return out


def cross_check(res: dict, summary_path: str, far_name: str | None, tol: float = 1e-3) -> dict:
    with open(summary_path) as f:
        summ = json.load(f)
    fin = summ.get("final") or {}
    pairs = {"auroc_real": (res["variants"]["real"]["auroc"], fin.get("auroc_real")),
             "auroc_zeroed": (res["variants"]["zeroed"]["auroc"], fin.get("auroc_zeroed"))}
    if far_name and far_name in fin:
        pairs[far_name] = (res["variants"]["real"][far_name], fin.get(far_name))
    if "bce_real" in fin:                                  # reported, not gated (like FAR)
        pairs["bce_real"] = (res["variants"]["real"]["bce"], fin.get("bce_real"))
    out = {"summary": os.path.abspath(summary_path), "tol": tol, "items": {}}
    ok = True
    for name, (a, b) in pairs.items():
        diff = None if (a is None or b is None) else abs(a - b)
        out["items"][name] = {"suite": a, "trainer": b, "abs_diff": diff}
        if name.startswith("auroc"):                       # gate on the AUROCs only; FAR is reported
            good = diff is not None and diff <= tol
            out["items"][name]["ok"] = bool(good)
            ok &= bool(good)
    out["ok"] = ok
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=sorted(TASKS), required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval-batches", type=int, default=None, help="default: 64 decline / 48 absolute / 64 person")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--PS", type=float, default=1.0, help="person task shift scale (ft_full used 1.0)")
    ap.add_argument("--subtle", action="store_true", help="absolute task: the --subtle variant")
    ap.add_argument("--n-train-persons", type=int, default=4000); ap.add_argument("--n-eval-persons", type=int, default=1000)
    ap.add_argument("--pool", default=POOL); ap.add_argument("--normalizer-path", default=NORM)
    ap.add_argument("--variants", default="real,zeroed,other,missing")
    ap.add_argument("--attn-impl", default="auto")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default=None, help="e.g. decline_sisa_sac_s0 (used by aggregate_p2sac.py)")
    ap.add_argument("--trainer-summary", default=None, help="cross-check real/zeroed vs the trainer's last epoch")
    ap.add_argument("--eval-split", choices=sorted(EVAL_RNG_SEED), default=None,
                    help="default: the trainer summary's eval_split if --trainer-summary is given, else test")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    t0 = time.time()
    split = args.eval_split
    if args.trainer_summary:
        with open(args.trainer_summary) as f:
            s_split = (json.load(f).get("args") or {}).get("eval_split", "test")
        if split is not None and split != s_split:
            raise SystemExit(f"--eval-split {split} but the trainer summary was evaluated on {s_split}")
        split = s_split
    split = split or "test"
    eb = args.eval_batches or TASKS[args.task]["eval_batches"]
    far_name = TASKS[args.task]["far"]

    model, info = load_for_eval(args.ckpt, args.device, attn_impl=args.attn_impl)
    hp = info["arch"]["history_path"]
    variants = [v for v in args.variants.split(",") if v]
    if hp == "v7" and "missing" in variants:
        variants.remove("missing")                     # undefined on the v7 path (all-masked MHA)
    mod, evalset = build_evalset(args.task, eb, args.batch, args.pool, args.n_train_persons, args.n_eval_persons,
                                 args.PS, args.subtle, eval_split=split)
    normalizer = FeatureNormalizer.load(args.normalizer_path)
    f32 = {}
    y, k, sc, lg = score_variants(model, normalizer, args.device, evalset, mod.to_kw, variants, fp32=f32)

    res = {"suite": True, "task": args.task, "tag": args.tag, "ckpt": os.path.abspath(args.ckpt), "load": info,
           "history_path": hp, "model": "compact" if info["arch"].get("family") == "compact" else "v7_444m",
           "eval_split": split, "eval_batches": eb, "batch": args.batch, "n": int(len(y)),
           "class_counts": {str(int(c)): int((k == c).sum()) for c in np.unique(k)},
           "variants": {v: variant_metrics(mod.auroc, y, k, sc[v], lg[v], far_name) for v in variants}}
    real = res["variants"]["real"]
    res["deltas"] = {f"real_minus_{v}": real["auroc"] - res["variants"][v]["auroc"] for v in variants if v != "real"}
    res["deltas_logit"] = {f"real_minus_{v}": real["auroc_logit"] - res["variants"][v]["auroc_logit"]
                           for v in variants if v != "real"}
    v32 = {v: variant_metrics(mod.auroc, y, k, f32["score"][v], f32["logit"][v], far_name) for v in variants}
    for v in variants:
        v32[v]["n_normal_eq_tau_bf16"] = int((sc[v][k == 0] == res["variants"][v]["tau"]).sum())
    res["variants_fp32head"] = v32
    res["deltas_fp32head"] = {f"real_minus_{v}": v32["real"]["auroc"] - v32[v]["auroc"] for v in variants if v != "real"}
    if "zeroed" in variants:
        res["corr_real_zeroed"] = float(np.corrcoef(sc["real"], sc["zeroed"])[0, 1])
    if args.trainer_summary:
        res["cross_check"] = cross_check(res, args.trainer_summary, far_name)
    res["wall_s"] = time.time() - t0

    fam = (f"compact {info['arch']['preset']}/{info['arch']['hour']}, " if res["model"] == "compact" else "")
    print(f"[{args.task}] {os.path.basename(args.ckpt)} ({fam}{hp}, impl={info.get('attn_impl_resolved', 'n/a')}) "
          f"N={res['n']} classes={res['class_counts']}" + ("" if split == "test" else f" eval_split={split}"), flush=True)
    for v in variants:
        m = res["variants"][v]
        extra = f" {far_name}={m[far_name]:.3f}" if far_name else ""
        delta = "" if v == "real" else f" Δ(real-{v})={real['auroc'] - m['auroc']:+.4f}"
        print(f"  {v:<8} AUROC={m['auroc']:.4f} AUROC(logit)={m['auroc_logit']:.4f}{extra} recall={m['recall']:.3f}{delta}",
              flush=True)
    for v in variants:
        m = v32[v]
        extra = f" {far_name}={m[far_name]:.3f}" if far_name else ""
        print(f"  {v:<8} fp32 head: AUROC={m['auroc']:.4f}{extra} recall={m['recall']:.3f} "
              f"(bf16 ties at tau among normals: {m['n_normal_eq_tau_bf16']})", flush=True)
    if "cross_check" in res:
        print(f"  cross-check vs trainer last epoch: {'OK' if res['cross_check']['ok'] else 'MISMATCH'} "
              f"{res['cross_check']['items']}", flush=True)
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)) or ".", exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(res, f, indent=1, default=str)
        print(f"json -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
