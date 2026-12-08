"""DIAGNOSTIC on the REAL 444M v7: does it actually USE the personal 30-day history?

The project's thesis is personalized routine-deviation detection. But Stage-5 trained v7 on
ArWISEReplayDataset, which draws every minute i.i.d. from a global pool => the 'history' is
crowd-noise, and 3 of 4 injected anomalies mutate only today[1] (absolute). So we test whether
v7's anomaly detection depends on the history at all, by re-evaluating with the history:
  real     — the sampled history (as trained)
  zeroed   — history replaced by zeros
  shuffled — each sample gets ANOTHER sample's history (wrong 'person')
If AUROC(real) == AUROC(zeroed) == AUROC(shuffled), v7 ignores history => NOT personalized.
Reported overall and for routine_time_shift (the ONE anomaly that edits history).
"""
import argparse
import numpy as np
import torch
from scipy.stats import rankdata
from torch.utils.data import DataLoader

from src.data.collate import collate_arwise_replay
from src.data.datasets import ArWISEReplayDataset
from src.data.normalization import FeatureNormalizer
from src.models.factory import load_for_eval
from src.models.full_model import SISARoutineGuard  # noqa: F401 (kept for importers)
from src.training.stage5_synthetic import _maybe_inject


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s, np.float64)
    npos, nneg = int((y == 1).sum()), int((y == 0).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="./data/stage5_full_v7.pt")
    ap.add_argument("--normalizer-path", default="/data/ckpt/normalizer.pkl")
    ap.add_argument("--n-samples", type=int, default=2048)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--attn-impl", default="auto")
    args = ap.parse_args()

    device = torch.device("cuda")
    # rebuilt from ck["arch"] (strict=True); old checkpoints without arch = v7, strict=False as before
    model, info = load_for_eval(args.ckpt, device, attn_impl=args.attn_impl)
    npar = sum(p.numel() for p in model.parameters())
    line = (f"[{info['arch']['history_path']}] loaded {args.ckpt.split('/')[-1]} params={npar/1e6:.1f}M "
            f"missing={info['n_missing']} unexpected={info['n_unexpected']}")
    if info["arch"]["history_path"] != "v7":       # v7: the July line, literally
        line += f" strict={info['strict']} impl={info.get('attn_impl_resolved', 'n/a')}"
    print(line, flush=True)
    normalizer = FeatureNormalizer.load(args.normalizer_path)

    ds = ArWISEReplayDataset(n_samples=args.n_samples)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, collate_fn=collate_arwise_replay)

    variants = ["real", "zeroed", "shuffled"]
    sc = {v: [] for v in variants}; ys = []; scen = []
    gstep = 0
    with torch.no_grad():
        for batch in dl:
            hist = batch["history_minutes"].numpy().copy()   # [B,90,60,12]
            today = batch["today_minutes"].numpy().copy()     # [B,3,60,12]
            B = hist.shape[0]
            for i in range(B):
                rng = np.random.default_rng(args.seed + gstep * 1024 + i)
                h_i, t_i, info = _maybe_inject(hist[i].copy(), today[i].copy(), rng)
                hist[i] = h_i; today[i] = t_i
                ys.append(info["anomaly"]); scen.append(info["scenario"])
            gstep += 1
            hist_norm = torch.from_numpy(normalizer.transform(hist)).float()
            today_norm = torch.from_numpy(normalizer.transform(today)).float().to(device)
            kw = dict(today_features_norm=today_norm,
                      day_offset=batch["day_offset"].to(device), slot_pos=batch["slot_pos"].to(device),
                      day_type=batch["day_type"].to(device), history_mask=batch["history_mask"].to(device),
                      today_mask=batch["today_mask"].to(device))
            for v in variants:
                if v == "real":
                    h = hist_norm
                elif v == "zeroed":
                    h = torch.zeros_like(hist_norm)
                else:  # shuffled — roll history across the batch (wrong person's baseline)
                    h = torch.roll(hist_norm, 1, dims=0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model.forward_replay(history_features_norm=h.to(device), **kw)
                sc[v].append(out["anomaly_score"].float().squeeze(-1).cpu().numpy())

    y = np.array(ys); scen = np.array(scen)
    print(f"\nN={len(y)}  anomalies={int((y==1).sum())} normals={int((y==0).sum())}")
    print(f"\n{'variant':<12}{'AUROC(all)':<14}{'AUROC(routine_time_shift vs normal)':<20}")
    print("-" * 60)
    rts = (scen == "routine_time_shift") | (scen == "normal")   # history-dependent anomaly subset
    for v in variants:
        s = np.concatenate(sc[v])
        a_all = auroc(y, s)
        a_rts = auroc(y[rts], s[rts])
        print(f"{v:<12}{a_all:<14.4f}{a_rts:<20.4f}")
    # verdict
    s_real = np.concatenate(sc["real"]); s_zero = np.concatenate(sc["zeroed"]); s_shuf = np.concatenate(sc["shuffled"])
    d_zero = auroc(y, s_real) - auroc(y, s_zero); d_shuf = auroc(y, s_real) - auroc(y, s_shuf)
    corr_zero = float(np.corrcoef(s_real, s_zero)[0, 1]); corr_shuf = float(np.corrcoef(s_real, s_shuf)[0, 1])
    print(f"\nΔAUROC(real−zeroed)={d_zero:+.4f}  ΔAUROC(real−shuffled)={d_shuf:+.4f}")
    print(f"score correlation real-vs-zeroed={corr_zero:.3f}  real-vs-shuffled={corr_shuf:.3f}")
    print("→ history를 지우거나 뒤섞어도 AUROC/점수가 그대로면 v7은 개인 히스토리를 무시 (개인화 안 함).")


if __name__ == "__main__":
    main()
