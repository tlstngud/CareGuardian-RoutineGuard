"""Can we TEACH length-invariant counting? (the user's idea: SISA has attention+SSM,
so train it to actually count, LLM-style, instead of learning density.)

Two LLM-inspired interventions vs the naive fixed-length baseline that collapsed:
  1. LENGTH CURRICULUM  — train on many lengths {16..128}. Now "count>=C" and "density=C/L"
     DISAGREE across lengths, so SGD is forced to learn the length-invariant rule (count).
  2. RUNNING-COUNT SUPERVISION (scratchpad) — an aux head predicts the cumulative event count
     at every step, teaching the backbone (esp. the SSM path) to maintain a true accumulator.
Eval is the SAME hard test: absolute threshold C, count-only positives, extrapolate to 16x.
"""
import argparse, json, time, os, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

from backbone_compare.sisa import SISALayer
from backbone_compare.run_meta import annotate
from backbone_compare.transformer import TransformerLayer
from backbone_compare.common import precompute_rope_freqs, RMSNorm
from backbone_compare.routine_trend import roc_auc

POOLS = ["sleep_still", "sedentary", "light", "vigorous", "walk"]
GRID = np.array([0.0, 0.25, 0.5, 0.75, 1.0], np.float32)


def load_pools(path):
    pl = np.load(path, allow_pickle=True)
    M = np.stack([pl[f"pool_{s}"].mean(0) for s in POOLS]).astype(np.float32)   # [5,12]
    X = pl["X_all"]; mean = X.mean(0).astype(np.float32); std = (X.std(0) + 1e-6).astype(np.float32)
    return M, mean, std


def gen_batch(M, mean, std, L, B, C, noise, fn, rng):
    """Vectorised count-task batch. Events (crisp dips) at random positions; label = (#events >= C)."""
    b = rng.uniform(0.55, 0.72, B).astype(np.float32)
    delta = rng.uniform(0.30, 0.42, B).astype(np.float32)
    n_bad = rng.integers(max(0, C - 5), C + 6, B)
    a = np.repeat(b[:, None], L, axis=1)
    mask = np.zeros((B, L), np.float32)
    for i in range(B):
        k = int(min(n_bad[i], L))
        if k > 0:
            pos = rng.choice(L, size=k, replace=False)
            a[i, pos] -= delta[i]; mask[i, pos] = 1.0
    a = np.clip(a + rng.normal(0, noise, (B, L)).astype(np.float32), 0.02, 1.0)
    flat = a.ravel()
    xs = np.stack([np.interp(flat, GRID, M[:, j]) for j in range(12)], axis=1).reshape(B, L, 12).astype(np.float32)
    xs = ((xs + rng.normal(0, fn, xs.shape).astype(np.float32)) - mean) / std
    cum = np.cumsum(mask, axis=1).astype(np.float32)
    y = (n_bad >= C).astype(np.float32)
    return torch.from_numpy(xs), torch.from_numpy(y), torch.from_numpy(cum)


class CountModel(nn.Module):
    def __init__(self, backbone, d=160, h=5, nl=5, dff=320, ds=32, max_len=560, aux=False, warmup_steps=500):
        super().__init__()
        self.backbone = backbone; self.aux = aux
        self.inp = nn.Linear(12, d)
        if backbone == "sisa2":
            from backbone_compare.sisa2_pkg.sisa2 import SISA2Block
            self.layers = nn.ModuleList([SISA2Block(d, h, ds, dff, layer_idx=i, use_qk_norm=True,
                                                    log_lambda_init=-2.0) for i in range(nl)])
            self.register_buffer("_step", torch.tensor(0, dtype=torch.long)); self.warmup_steps = warmup_steps
        elif backbone in ("mamba2", "mamba3"):
            from backbone_compare.mamba3_block import Mamba3Block
            self.layers = nn.ModuleList([Mamba3Block(d, h, ds, variant=backbone) for _ in range(nl)])
        elif backbone in ("sisa_sac", "sisa_sac_nossm"):
            from backbone_compare.sisa_sac_layer import SISASACLayer          # official SAC SISAAttention, NoPE
            self.layers = nn.ModuleList([SISASACLayer(d, h, ds, dff, layer_idx=i, max_len=max_len, no_ssm=(backbone == "sisa_sac_nossm")) for i in range(nl)])
        else:
            if backbone not in ("sisa", "transformer"): raise ValueError(f"unknown backbone {backbone}")
            L = (lambda: SISALayer(d, h, ds, dff)) if backbone == "sisa" else (lambda: TransformerLayer(d, h, dff))
            self.layers = nn.ModuleList([L() for _ in range(nl)])
        self.norm = RMSNorm(d); self.head_cls = nn.Linear(d, 1)
        self.head_aux = nn.Linear(d, 1) if aux else None
        cos, sin = precompute_rope_freqs(d // h, max_len)
        self.register_buffer("cos", cos, persistent=False); self.register_buffer("sin", sin, persistent=False)

    def on_train_step(self):
        if self.backbone == "sisa2": self._step += 1

    def forward(self, x):
        h = self.inp(x); L = h.size(1)
        if self.backbone == "sisa2":
            warmup = self.training and bool(self._step.item() < self.warmup_steps); imp = None
            for lyr in self.layers: h, imp = lyr(h, imp_prev=imp, warmup=warmup)
        elif self.backbone in ("mamba2", "mamba3"):
            for lyr in self.layers: h = lyr(h)
        else:
            cos, sin = self.cos[:L], self.sin[:L]
            for lyr in self.layers: h = lyr(h, cos, sin)
        h = self.norm(h)
        cls = self.head_cls(h[:, -1]).squeeze(-1)
        aux = self.head_aux(h).squeeze(-1) if self.aux else None
        return cls, aux


def best_tau(y, p):
    bj, bt = -1.0, 0.5
    for t in np.quantile(p, np.linspace(0.05, 0.95, 37)):
        pred = p >= t
        j = (pred[y == 1].mean() if (y == 1).any() else 0) - (pred[y == 0].mean() if (y == 0).any() else 0)
        if j > bj: bj, bt = j, float(t)
    return bt


@torch.no_grad()
def evaluate(model, batches, device, C, tau=None):
    model.eval(); ys, ps, ns = [], [], []
    for x, y, nb in batches:
        c, _ = model(x.to(device)); ps.append(torch.sigmoid(c).float().cpu().numpy())
        ys.append(y.numpy()); ns.append(nb.numpy())
    y, p, nb = np.concatenate(ys), np.concatenate(ps), np.concatenate(ns)
    out = {"auc": roc_auc(y, p), "n": int(len(y))}
    if tau is not None:
        pred = p >= tau; out["acc"] = float((pred == y).mean())
        near = np.isin(nb, [C - 1, C]); out["acc_boundary"] = float((pred[near] == y[near]).mean()) if near.any() else float("nan")
    return out, (y, p)


def make_eval(M, mean, std, L, n, C, noise, fn, batch, seed):
    rng = np.random.default_rng(seed); out = []
    for _ in range((n + batch - 1) // batch):
        x, y, cum = gen_batch(M, mean, std, L, batch, C, noise, fn, rng)
        out.append((x, y, cum[:, -1]))            # keep final count for boundary analysis
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["sisa", "transformer", "sisa2", "mamba2", "mamba3", "sisa_sac", "sisa_sac_nossm"])
    ap.add_argument("--mode", required=True, choices=["baseline", "curriculum", "curriculum_aux"])
    ap.add_argument("--pools", default="./data/synth_routine/real_state_pools.npz")
    ap.add_argument("--train-lengths", default="16,20,24,28,32,40,48,64,96,128")
    ap.add_argument("--test-lens", default="32,64,128,256,512")
    ap.add_argument("--C", type=int, default=4); ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--d", type=int, default=160); ap.add_argument("--n-layer", type=int, default=5)
    ap.add_argument("--d-ff", type=int, default=320); ap.add_argument("--d-state", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=22); ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--aux-w", type=float, default=0.3); ap.add_argument("--test-n", type=int, default=2000)
    ap.add_argument("--warmup-steps", type=int, default=500); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    aux = args.mode == "curriculum_aux"
    train_lengths = [32] if args.mode == "baseline" else [int(x) for x in args.train_lengths.split(",")]
    test_lens = [int(x) for x in args.test_lens.split(",")]
    fn = 0.05
    np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    M, mean, std = load_pools(args.pools)
    model = CountModel(args.backbone, args.d, max(1, args.d // 32), args.n_layer, args.d_ff, ds=args.d_state,
                       max_len=max(test_lens) + 8, aux=aux, warmup_steps=args.warmup_steps).to(device)
    npar = sum(p.numel() for p in model.parameters())
    print(f"[{args.backbone}|{args.mode}] params={npar/1e6:.2f}M train_lengths={train_lengths} "
          f"aux={aux} C={args.C} test={test_lens}", flush=True)

    if args.backbone == "sisa2":
        from backbone_compare.sisa2_pkg.warmup import WarmupSchedule, build_optimizer
        opt = build_optimizer(model, base_lr=args.lr, weight_decay=0.01)
        wsched = WarmupSchedule(model, warmup_steps=args.warmup_steps); wsched.initialize_for_run(0)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True); wsched = None
    total = args.steps * args.epochs; warm = max(40, total // 12)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    bce = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(args.seed + 1)
    va = {L: make_eval(M, mean, std, L, 1200, args.C, args.noise, fn, args.batch, 100 + i) for i, L in enumerate(train_lengths[:1] + [train_lengths[-1]])}
    tests = {L: make_eval(M, mean, std, L, args.test_n, args.C, args.noise, fn, args.batch, 500 + i) for i, L in enumerate(test_lens)}

    t0 = time.time()
    for ep in range(args.epochs):
        model.train(); lasts = 0.0
        for _ in range(args.steps):
            L = int(rng.choice(train_lengths))
            x, y, cum = gen_batch(M, mean, std, L, args.batch, args.C, args.noise, fn, rng)
            x, y, cum = x.to(device), y.to(device), cum.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                cls, ax = model(x); loss = bce(cls, y)
                if aux: loss = loss + args.aux_w * F.mse_loss(ax, cum / 4.0)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if wsched is not None: model.on_train_step(); wsched.step(model._step.item())
            lasts = loss.item()
        vaucs = {L: evaluate(model, va[L], device, args.C)[0]["auc"] for L in va}
        print(f"[{args.backbone}|{args.mode}] ep={ep} loss={lasts:.3f} " +
              " ".join(f"vauc@{L}={a:.3f}" for L, a in vaucs.items()), flush=True)

    # tau from the longest training-length val, then eval all test lengths
    _, (vy, vp) = evaluate(model, va[train_lengths[-1]], device, args.C, tau=0.5); tau = best_tau(vy, vp)
    res = {}
    for L in test_lens:
        o, _ = evaluate(model, tests[L], device, args.C, tau=tau); res[str(L)] = o
        print(f"[{args.backbone}|{args.mode}] L={L:<4} auc={o['auc']:.4f} acc_boundary={o.get('acc_boundary',0):.3f}", flush=True)
    ttime = time.time() - t0
    maxtrain = max(train_lengths)
    print(f"[{args.backbone}|{args.mode}] DONE auc@{test_lens[-1]}={res[str(test_lens[-1])]['auc']:.4f} (max_train_len={maxtrain}) "
          f"tau={tau:.3f} time={ttime:.0f}s", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(annotate({"backbone": args.backbone, "mode": args.mode, "aux": aux, "seed": args.seed,
                   "train_lengths": train_lengths, "params": int(npar), "C": args.C, "tau": tau,
                   "results": res, "train_time_sec": round(ttime, 1)}, args, model), open(args.out, "w"), indent=2)
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
