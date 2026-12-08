"""Backbone comparison on a REAL-WATCH-grounded decline task (SISA vs Transformer vs Mamba).

Each sample = a 30-'day' sequence of real Galaxy-Watch minute-features, scaled per-day by a
person activity level a_p (diverse baselines). Anomaly = a subtle sustained recent decline relative
to the sequence's OWN early baseline (needs within-sequence comparison, not absolute). Benign =
one-off dip. Last-token SeqCls readout ⇒ the backbone does the integration. Compares AUROC.
"""
import argparse, math, json, os
import numpy as np
import torch, torch.nn as nn

from backbone_compare.routine_trend import SeqCls, roc_auc

WATCH = "./data/watch_sensors/watch_labeled.npz"
ACT = np.array([3, 4, 5, 7, 8, 9, 11]); STILL = 10


def gen(R, mu, sd, L, bs, rng):
    X = np.empty((bs, L, 12), np.float32); y = np.zeros(bs, np.float32)
    for i in range(bs):
        a = 0.4 + rng.random() * 1.2; lv = np.full(L, a, np.float32); u = rng.random()
        if u < 0.40:
            pass
        elif u < 0.75:
            t0 = int(rng.integers(int(L * 0.3), int(L * 0.8))); ramp = int(rng.integers(3, 8)); d = rng.uniform(0.25, 0.45)
            dd = np.arange(L); rv = np.clip((dd - t0) / ramp, 0, 1); rv[dd < t0] = 0
            lv = (a * (1 - d * rv)).astype(np.float32); y[i] = 1.0
        else:
            s = int(rng.integers(int(L * 0.6), L - 2)); w = int(rng.integers(2, 4)); lv[s:min(s + w, L)] = a * rng.uniform(0.55, 0.78)
        days = R[rng.integers(0, len(R), L)].astype(np.float32).copy()
        days[:, ACT] *= lv[:, None]; days[:, STILL] = np.clip(days[:, STILL] / np.maximum(lv, 0.3), 0, 1)
        X[i] = (days - mu) / sd
    return torch.from_numpy(X), torch.from_numpy(y)


@torch.no_grad()
def ev(model, R, mu, sd, L, n, batch, device, rng):
    model.eval(); ys, ps = [], []
    for _ in range((n + batch - 1) // batch):
        x, y = gen(R, mu, sd, L, batch, rng)
        ps.append(torch.sigmoid(model(x.to(device))).float().cpu().numpy()); ys.append(y.numpy())
    return roc_auc(np.concatenate(ys), np.concatenate(ps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["sisa", "transformer", "sisa2", "mamba2", "sisa_sac"])
    ap.add_argument("--L", type=int, default=30); ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--steps", type=int, default=150); ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    R = np.load(WATCH)["features"].astype(np.float32)
    mu = R.mean(0); sd = R.std(0) + 1e-6
    np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    model = SeqCls(args.backbone, 128, 4, 3, 256, ds=32, max_len=args.L + 8).to(device)
    npar = sum(p.numel() for p in model.parameters())
    print(f"[{args.backbone}] params={npar/1e6:.2f}M L={args.L} (real-watch decline)", flush=True)

    if args.backbone == "sisa2":
        from backbone_compare.sisa2_pkg.warmup import WarmupSchedule, build_optimizer
        opt = build_optimizer(model, base_lr=args.lr, weight_decay=0.01); ws = WarmupSchedule(model, warmup_steps=500); ws.initialize_for_run(0)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True); ws = None
    total = args.steps * args.epochs; warm = max(40, total // 12)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    bce = nn.BCEWithLogitsLoss(); rng = np.random.default_rng(args.seed + 1)
    best = -1
    for ep in range(args.epochs):
        model.train()
        for _ in range(args.steps):
            x, y = gen(R, mu, sd, args.L, args.batch, rng)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = bce(model(x.to(device)), y.to(device))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sch.step()
            if ws is not None: model.on_train_step(); ws.step(model._step.item())
        a = ev(model, R, mu, sd, args.L, 2000, args.batch, device, np.random.default_rng(7))
        best = max(best, a)
    auc = ev(model, R, mu, sd, args.L, 4000, args.batch, device, np.random.default_rng(99))
    print(f"[{args.backbone}] TEST auc={auc:.4f} best={best:.4f} params={npar/1e6:.2f}M", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump({"backbone": args.backbone, "seed": args.seed, "test_auc": auc, "params": int(npar)}, open(args.out, "w"))


if __name__ == "__main__":
    main()
