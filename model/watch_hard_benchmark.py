"""HARD, PERSONALIZED benchmark on REAL Galaxy Watch behavior — subtle early decline.

Uses the real watch minute-features as the person's baseline pool. Anomaly = a SUBTLE sustained
decline in the RECENT history (activity gradually drops below the person's older baseline, continuing
into today) — within the person's normal range, so only the recent-vs-older comparison (personal
history) reveals it. Benign = a one-off dip that RECOVERS. Runs BOTH the original v7 (which ignores
history) and the decline-finetuned model → shows personalization is needed & works, on REAL data.
Reports AUROC(real history) vs AUROC(zeroed history) [= H1 gap] and benign false-alarm.

--ckpt TAG=PATH (repeatable; default = the two checkpoints above). Each checkpoint is rebuilt from its
'arch' (444M v7 / sisa_sac, or compact sisa / v7) by src.models.factory.load_for_eval; old checkpoints without 'arch' load as v7
with strict=False exactly as before. --json-out writes the numbers. make(), rng(0), evaluate() unchanged.
Each result also carries ``fp32head`` (2026-10-27): evaluate() again on the same evalset with the anomaly head
re-run in float32 (src.models.heads.FP32AnomalyTap), ranked on the fp32 logit -- the bf16 score ties saturated samples, which deflates
AUROC (ties averaged) and inflates benign_FAR (``>= tau``); report the fp32-head numbers.
"""
import argparse, json, os

import numpy as np
import torch
from scipy.stats import rankdata

from src.data.normalization import FeatureNormalizer
from src.models.factory import load_for_eval
from src.models.heads import FP32AnomalyTap
from src.models.full_model import SISARoutineGuard  # noqa: F401 (kept for importers)

WATCH = "./data/watch_sensors/watch_labeled.npz"
NORM = "/data/ckpt/normalizer.pkl"
V7 = "./data/stage5_full_v7.pt"
DECLINE = "/data/ckpt/stage5_decline_ft.pt"
ACT = np.array([3, 4, 5, 7, 8, 9, 11]); STILL = 10; SLOT_DAY = np.arange(90) // 3
DO = np.repeat(np.arange(30), 3); SP = np.tile([0, 1, 2], 30); DT = (0 - (30 - DO)) % 7


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s, np.float64); npos, nneg = (y == 1).sum(), (y == 0).sum()
    if npos == 0 or nneg == 0: return float("nan")
    r = rankdata(s); return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def scale(x, lvl):   # reduce activity by lvl. x=[S,60,12]; lvl scalar OR [S] per-slot
    lvl = np.asarray(lvl, np.float32)
    if lvl.ndim == 0:
        x[..., ACT] = x[..., ACT] * lvl
        x[..., STILL] = np.clip(x[..., STILL] / max(float(lvl), 0.3), 0, 1)
    else:                                                        # per-slot: broadcast over (60,ACT)
        x[..., ACT] = x[..., ACT] * lvl[:, None, None]
        x[..., STILL] = np.clip(x[..., STILL] / np.maximum(lvl, 0.3)[:, None], 0, 1)
    return x


def make(R, rng, bs):
    N = R.shape[0]; H = np.empty((bs, 90, 60, 12), np.float32); T = np.empty((bs, 3, 60, 12), np.float32)
    y = np.zeros(bs, np.float32); kind = np.zeros(bs, np.int64)
    for i in range(bs):
        a = 0.4 + rng.random() * 1.2                                    # ★ 이 '사람'의 활동수준 (다양한 기준선)
        levels = np.full(30, a, np.float32); today = a; u = rng.random()
        if u < 0.40:
            pass                                                        # normal (기준선 유지)
        elif u < 0.75:                                                  # SUBTLE early decline (기준선 대비 상대적)
            t0 = int(rng.integers(8, 24)); ramp = int(rng.integers(4, 10)); d = rng.uniform(0.25, 0.45)
            dd = np.arange(30); rv = np.clip((dd - t0) / ramp, 0, 1); rv[dd < t0] = 0
            levels = (a * (1 - d * rv)).astype(np.float32); today = a * (1 - d); y[i], kind[i] = 1.0, 1
        else:                                                          # benign
            if rng.random() < 0.6:                                     # one-off dip that recovered
                s = int(rng.integers(19, 27)); w = int(rng.integers(2, 5))
                levels[s:min(s + w, 30)] = a * rng.uniform(0.55, 0.78); today = a; kind[i] = 2
            else:                                                      # reshuffled today
                kind[i] = 4
        Hs = R[rng.integers(0, N, 90 * 60)].reshape(90, 60, 12).astype(np.float32)
        H[i] = scale(Hs, levels[SLOT_DAY])
        Ts = R[rng.integers(0, N, 180)].reshape(3, 60, 12).astype(np.float32)
        Ts = scale(Ts, np.float32(today))
        if kind[i] == 4: Ts[1] = Ts[1][rng.permutation(60)]
        T[i] = Ts
    return H, T, y, kind


def evaluate(model, norm, dev, evalset, key="anomaly_score"):
    """``key``: "anomaly_score" (stock bf16 head) or "anomaly_logit_fp32" (needs an FP32AnomalyTap; AUROC and
    ``>= tau`` are monotone-invariant, and the fp32 logit has no float32-sigmoid saturation ties)."""
    model.eval(); ys, ks, sr, sz = [], [], [], []
    kw0 = dict(day_offset=torch.from_numpy(DO[None]).to(dev), slot_pos=torch.from_numpy(SP[None]).to(dev),
               day_type=torch.from_numpy(DT[None]).to(dev))
    with torch.no_grad():
        for H, T, y, k in evalset:
            for j in range(len(H)):
                ys.append(y[j]); ks.append(k[j])
                hn = torch.from_numpy(norm.transform(H[j][None])).float().to(dev)
                tn = torch.from_numpy(norm.transform(T[j][None])).float().to(dev)
                kw = dict(today_features_norm=tn, history_mask=torch.ones(1, 90, device=dev),
                          today_mask=torch.ones(1, 3, 60, device=dev), **kw0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    or_ = model.forward_replay(history_features_norm=hn, **kw)
                    oz = model.forward_replay(history_features_norm=torch.zeros_like(hn), **kw)
                sr.append(or_[key].item()); sz.append(oz[key].item())
    y = np.array(ys); k = np.array(ks); sr = np.array(sr); sz = np.array(sz)
    tau = np.quantile(sr[k == 0], 0.90) if (k == 0).any() else 0.5
    farb = float((sr[k == 2] >= tau).mean()) if (k == 2).any() else float("nan")
    return auroc(y, sr), auroc(y, sz), farb


def parse_ckpts(items):
    out = []
    for it in items:
        if "=" not in it:
            raise SystemExit(f"--ckpt expects TAG=PATH, got {it!r}")
        tag, path = it.split("=", 1)
        out.append((tag, path))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", action="append", default=None, metavar="TAG=PATH",
                    help="repeatable; default: the v7 and decline_ft checkpoints")
    ap.add_argument("--attn-impl", default="auto", help="SAC reader backend for eval (auto -> triton_fused under bf16)")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    ckpts = parse_ckpts(args.ckpt) if args.ckpt else [("v7 (개인화 안함)", V7), ("조기저하 모델 (decline_ft)", DECLINE)]
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)) or ".", exist_ok=True)

    R = np.load(WATCH)["features"].astype(np.float32)
    print(f"[watch-hard] 실 워치 pool={R.shape} (이 사람 기준선)", flush=True)
    norm = FeatureNormalizer.load(NORM); dev = torch.device("cuda")
    rng = np.random.default_rng(0)
    evalset = [make(R, rng, 8) for _ in range(40)]                     # 320 samples

    results = []
    for tag, ck in ckpts:
        m, info = load_for_eval(ck, dev, attn_impl=args.attn_impl)
        ar, az, fb = evaluate(m, norm, dev, evalset)
        tap = FP32AnomalyTap(m)                                       # same model + evalset, fp32 anomaly head
        ar32, az32, fb32 = evaluate(m, norm, dev, evalset, key="anomaly_logit_fp32")   # rank / tau on the logit
        tap.remove()
        line = (f"\n[{tag}]  AUROC(실 history)={ar:.4f}  AUROC(history 0)={az:.4f}  "
                f"H1_gap={ar-az:+.4f}  benign_FAR={fb:.3f}")
        compact = info["arch"].get("family") == "compact"
        if compact or info["arch"]["history_path"] != "v7":   # 444M v7 checkpoints: the July line, literally
            fam = f"compact {info['arch']['preset']}/{info['arch']['hour']}, " if compact else ""
            line += (f"   [{fam}{info['arch']['history_path']}, strict={info['strict']}, "
                     f"impl={info.get('attn_impl_resolved', 'n/a')}]")
        print(line, flush=True)
        print(f"   fp32 head: AUROC(실 history)={ar32:.4f}  AUROC(history 0)={az32:.4f}  H1_gap={ar32-az32:+.4f}  "
              f"benign_FAR={fb32:.3f}", flush=True)
        results.append({"tag": tag, "ckpt": os.path.abspath(ck), "auroc_real": ar, "auroc_zeroed": az,
                        "h1_gap": ar - az, "far_dip": fb, "n": int(sum(len(b[0]) for b in evalset)), "load": info,
                        "fp32head": {"auroc_real": ar32, "auroc_zeroed": az32, "h1_gap": ar32 - az32, "far_dip": fb32}})
        del m; torch.cuda.empty_cache()
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"benchmark": "watch_hard", "watch": WATCH, "rng": 0, "results": results}, f, indent=1)
    print("\n→ 조기저하 모델이 AUROC(실history)≫(history0) 이고 v7은 그렇지 않으면:")
    print("  실 워치 데이터에서도 '개인 과거로 미묘한 조기저하를 잡는' 개인화가 실증됨.")
    if args.json_out:                               # after the July lines (opt-in flag only)
        print(f"json -> {args.json_out}", flush=True)


if __name__ == "__main__":
    main()
