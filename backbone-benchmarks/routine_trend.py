"""Decisive long-range test: detect a SUSTAINED DOWNWARD TREND vs a FLAT routine,
where the two classes have MATCHED MEAN and heavy per-day noise — so no local window
suffices and the model MUST integrate the whole ordered sequence. Order is the only signal.

This is the regime where SSM/SISA is claimed to beat Transformers, and where it should
grow with sequence length. Pure causal sequence classifier (last-token readout), so the
backbone (SISA vs Transformer) — not a shared cross-attention — does the work.

Sweep --days (sequence length) and compare SISA vs Transformer test AUC.
"""
import argparse, json, time, os, math
import numpy as np
from scipy.stats import rankdata
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.checkpoint import checkpoint

from backbone_compare.sisa import SISALayer
from backbone_compare.run_meta import annotate
from backbone_compare.transformer import TransformerLayer
from backbone_compare.common import precompute_rope_freqs, RMSNorm

POOLS = ["sleep_still", "sedentary", "light", "vigorous", "walk"]   # ascending activity
GRID = np.array([0.0, 0.25, 0.5, 0.75, 1.0], np.float32)


class TrendDataset(Dataset):
    def __init__(self, pools_npz, D, n, seed=0, noise=0.20, feat_noise=0.05, task="trend", amp=0.15, period=7):
        pl = np.load(pools_npz, allow_pickle=True)
        self.M = np.stack([pl[f"pool_{s}"].mean(0) for s in POOLS]).astype(np.float32)  # [5,12] state means
        X = pl["X_all"]; self.mean = X.mean(0).astype(np.float32); self.std = (X.std(0) + 1e-6).astype(np.float32)
        self.D = D; self.n = n; self.seed = seed; self.sg = noise; self.fn = feat_noise; self.task = task
        self.amp = amp; self.period = period

    def __len__(self): return self.n

    def _seq(self, a, rng):                      # a:[L] activity in [0,1] -> [L,12] real-ish features
        x = np.stack([np.interp(a, GRID, self.M[:, j]) for j in range(12)], axis=1).astype(np.float32)
        x += rng.normal(0, self.fn, x.shape).astype(np.float32)
        return (x - self.mean) / self.std

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed * 10_000_019 + i)
        D = self.D; b = rng.uniform(0.45, 0.7); L = D + 1
        y = 1.0 if rng.random() < 0.5 else 0.0
        if self.task == "trend":                  # linear down-trend vs flat, MEAN matched (easy: averaging)
            amp = rng.uniform(0.25, 0.45)
            base = b + amp * (0.5 - np.arange(L, dtype=np.float32) / D) if y == 1.0 else np.full(L, b, np.float32)
            a = base + rng.normal(0, self.sg, L)
        elif self.task == "persist":              # sustained regime-drop vs transient distractor dips
            drop = rng.uniform(0.30, 0.50); base = np.full(L, b, np.float32)
            if y == 1.0:
                t0 = int(rng.integers(int(0.1 * D), int(0.9 * D))); base[t0:] -= drop
            else:
                for _ in range(int(rng.integers(0, 5))):
                    s = int(rng.integers(0, L)); base[s:s + int(rng.integers(1, 4))] -= drop
            a = base + rng.normal(0, self.sg, L)
        else:  # rhythm: periodic routine (label1) vs SAME VALUES time-shuffled (label0).
               # ★ MARGINALS IDENTICAL by construction -> only long-range temporal STRUCTURE separates.
            P = self.period; z = rng.standard_normal(P).astype(np.float32)
            a = b + self.amp * z[np.arange(L) % P] + rng.normal(0, self.sg, L).astype(np.float32)
            if y == 0.0:
                a = rng.permutation(a)            # destroy order, keep exact value multiset
        a = np.clip(a, 0.02, 1.0).astype(np.float32)
        return torch.from_numpy(self._seq(a, rng)), torch.tensor(y, dtype=torch.float32)


class SeqCls(nn.Module):
    def __init__(self, backbone, d=128, h=4, nl=3, dff=256, ds=16, max_len=1600, gc=False, warmup_steps=500):
        super().__init__()
        self.backbone = backbone
        self.inp = nn.Linear(12, d)
        if backbone == "sisa2":
            from backbone_compare.sisa2_pkg.sisa2 import SISA2Block          # v8 candidate backbone (correct config)
            self.layers = nn.ModuleList([SISA2Block(d, h, ds, dff, layer_idx=i,
                                                    use_qk_norm=True, log_lambda_init=-2.0) for i in range(nl)])
            self.register_buffer("_step", torch.tensor(0, dtype=torch.long))
            self.warmup_steps = warmup_steps
        elif backbone in ("mamba", "mamba2", "mamba3"):
            from backbone_compare.mamba3_block import Mamba3Block            # Mamba baseline (ICLR26 selective SSM)
            var = "mamba3" if backbone == "mamba" else backbone
            self.layers = nn.ModuleList([Mamba3Block(d, h, ds, variant=var) for _ in range(nl)])
        elif backbone in ("sisa_sac", "sisa_sac_nossm"):
            from backbone_compare.sisa_sac_layer import SISASACLayer          # official SAC SISAAttention, NoPE
            self.layers = nn.ModuleList([SISASACLayer(d, h, ds, dff, layer_idx=i, max_len=max_len, no_ssm=(backbone == "sisa_sac_nossm")) for i in range(nl)])
        else:
            if backbone not in ("sisa", "transformer"): raise ValueError(f"unknown backbone {backbone}")
            L = (lambda: SISALayer(d, h, ds, dff)) if backbone == "sisa" else (lambda: TransformerLayer(d, h, dff))
            self.layers = nn.ModuleList([L() for _ in range(nl)])
        self.norm = RMSNorm(d); self.head = nn.Linear(d, 1); self.gc = gc
        cos, sin = precompute_rope_freqs(d // h, max_len)
        self.register_buffer("cos", cos, persistent=False); self.register_buffer("sin", sin, persistent=False)

    def on_train_step(self):
        if self.backbone == "sisa2":
            self._step += 1

    def forward(self, x):
        h = self.inp(x); L = h.size(1)
        if self.backbone == "sisa2":
            warmup = self.training and bool(self._step.item() < self.warmup_steps)  # proper warmup protocol
            imp = None
            for lyr in self.layers:                                          # cross-layer importance threaded
                h, imp = lyr(h, imp_prev=imp, warmup=warmup)
        elif self.backbone in ("mamba", "mamba2", "mamba3"):
            for lyr in self.layers:                                          # recurrent SSM, no positional enc
                h = lyr(h)
        else:
            cos, sin = self.cos[:L], self.sin[:L]
            for lyr in self.layers:
                h = checkpoint(lyr, h, cos, sin, use_reentrant=False) if (self.gc and self.training) else lyr(h, cos, sin)
        h = self.norm(h)
        return self.head(h[:, -1]).squeeze(-1)     # last token — causal, integrates the whole history


def roc_auc(y, s):
    y = np.asarray(y); s = np.asarray(s, np.float64)
    npos, nneg = (y == 1).sum(), (y == 0).sum()
    if npos == 0 or nneg == 0: return float("nan")
    r = rankdata(s); return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


@torch.no_grad()
def evaluate(model, dl, device):
    model.eval(); ys, ps = [], []
    for x, y in dl:
        ps.append(torch.sigmoid(model(x.to(device))).float().cpu().numpy()); ys.append(y.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return roc_auc(y, p), float(((p >= 0.5) == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["sisa", "transformer", "sisa2", "mamba", "mamba2", "mamba3", "sisa_sac", "sisa_sac_nossm"])
    ap.add_argument("--days", type=int, default=90)
    ap.add_argument("--pools", default="./data/synth_routine/real_state_pools.npz")
    ap.add_argument("--out", default=""); ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--n-layer", type=int, default=3); ap.add_argument("--d-ff", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=6); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--task", default="rhythm", choices=["trend", "persist", "rhythm"])
    ap.add_argument("--noise", type=float, default=0.20)
    ap.add_argument("--amp", type=float, default=0.15); ap.add_argument("--period", type=int, default=7)
    ap.add_argument("--d-state", type=int, default=16); ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--test-days", default="")   # comma list for LENGTH EXTRAPOLATION (train args.days, test these)
    args = ap.parse_args()

    test_days = [int(x) for x in args.test_days.split(",")] if args.test_days else [args.days]
    np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    model = SeqCls(args.backbone, args.d, max(1, args.d // 32), args.n_layer, args.d_ff, ds=args.d_state,
                   max_len=max(test_days + [args.days]) + 8, gc=args.grad_ckpt, warmup_steps=args.warmup_steps).to(device)
    npar = sum(p.numel() for p in model.parameters())
    mkD = lambda ns, sd, D: DataLoader(TrendDataset(args.pools, D, ns, seed=sd, noise=args.noise, task=args.task,
                                                    amp=args.amp, period=args.period),
                                       batch_size=args.batch, shuffle=True, num_workers=6, drop_last=True, persistent_workers=True)
    mk = lambda ns, sd: mkD(ns, sd, args.days)
    tr, va = mk(args.steps * args.batch, 1), mk(3000, 2)
    print(f"[{args.backbone}|D={args.days}] params={npar:,} ({npar/1e6:.2f}M) seq_len={args.days+1}", flush=True)

    wsched = None
    if args.backbone == "sisa2":                                    # correct SISA-2 warmup protocol
        from backbone_compare.sisa2_pkg.warmup import WarmupSchedule, build_optimizer
        opt = build_optimizer(model, base_lr=args.lr, weight_decay=0.01)
        wsched = WarmupSchedule(model, warmup_steps=args.warmup_steps); wsched.initialize_for_run(0)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    total = len(tr) * args.epochs; warm = max(40, total // 12)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    bce = nn.BCEWithLogitsLoss()
    best, best_state, best_ep, pat, hist = -1, None, -1, 0, []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        for x, y in tr:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = bce(model(x.to(device)), y.to(device))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if wsched is not None:
                model.on_train_step(); wsched.step(model._step.item())
        auc, acc = evaluate(model, va, device); hist.append({"epoch": ep, "val_auc": auc})
        tag = ""
        if best_state is None or auc > best:
            best, best_ep, pat = auc, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; tag = " *"
        else: pat += 1
        print(f"[{args.backbone}|D={args.days}] ep={ep} loss={loss.item():.3f} val_auc={auc:.4f} acc={acc:.3f}{tag}", flush=True)
        if pat >= args.patience: print("early stop", flush=True); break
    model.load_state_dict(best_state)
    ttime = time.time() - t0
    ext = {}
    for D in test_days:
        auc, acc = evaluate(model, mkD(4000, 3, D), device); ext[str(D)] = auc
        print(f"[{args.backbone}|train{args.days}] TEST D={D:<5} auc={auc:.4f} acc={acc:.3f}", flush=True)
    print(f"[{args.backbone}] params={npar/1e6:.2f}M time={ttime:.0f}s", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(annotate({"backbone": args.backbone, "train_days": args.days, "test_days": test_days, "params": int(npar),
                   "test_auc": ext, "best_epoch": best_ep, "train_time_sec": round(ttime, 1),
                   "history": hist}, args, model), open(args.out, "w"), indent=2)
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
