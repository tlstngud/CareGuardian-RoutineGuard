"""REALISTIC personalized routine-deviation benchmark + teaching recipe.

More real than the count probe: per-person baselines (H1), 5 clinical deviation types,
3 BENIGN-novelty hard negatives (changed-but-healthy => must NOT flag), multi-channel
correlated signatures, missing days, variable H/M lengths.

Input = [H (personal baseline) ; M (monitor)] as one causal sequence; decision at last token.
Channels (7): daytime_act, nocturnal, sleep_time, wake_time, bouts, out_of_home, missing_flag.

Teaching = in-context personal baseline (H prefix) + per-day latent-DEVIATION supervision
(aux head; benign target=0 so "change != deviation") + length/type curriculum + missing aug.

Metrics: deviation AUC, benign false-alarm rate @healthy-calibrated op-point, H1 gap
(personal-H vs shuffled-H), per test-M length (incl. extrapolation).
"""
import argparse, json, time, os, math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

from backbone_compare.common import precompute_rope_freqs, RMSNorm
from backbone_compare.run_meta import annotate
from backbone_compare.routine_trend import roc_auc

CH = 7
MEAN = np.array([0.55, 0.20, 0.0, 0.0, 0.50, 0.35], np.float32)
STD = np.array([0.16, 0.14, 1.30, 1.20, 0.16, 0.18], np.float32)
TYPES = ["healthy", "decline", "nocturnal", "routine_shift", "sustained_drop", "accumulation",
         "benign_goodspell", "benign_transient", "benign_erratic", "benign_seasonal"]  # 0 healthy;1-5 dev;6-9 benign
BENIGN = [6, 7, 8, 9]


def gen_batch(B, H, M, rng, p_miss=0.0):
    T = H + M
    b = rng.uniform(0.30, 0.80, B).astype(np.float32); noc0 = rng.uniform(0.05, 0.22, B).astype(np.float32)
    slp = rng.uniform(-1, 1, B).astype(np.float32); wak = rng.uniform(-1, 1, B).astype(np.float32)
    bt = rng.uniform(0.28, 0.72, B).astype(np.float32); out = rng.uniform(0.10, 0.60, B).astype(np.float32)
    sig = rng.uniform(0.06, 0.13, B).astype(np.float32); wk = (rng.standard_normal((B, 7)) * 0.06).astype(np.float32)
    dow = np.arange(T) % 7
    day = b[:, None] + wk[np.arange(B)[:, None], dow[None, :]] + rng.standard_normal((B, T)) * sig[:, None]
    noc = noc0[:, None] + np.abs(rng.standard_normal((B, T))) * sig[:, None] * 0.7
    slpt = slp[:, None] + rng.standard_normal((B, T)) * sig[:, None] * 3
    wakt = wak[:, None] + rng.standard_normal((B, T)) * sig[:, None] * 3
    bts = bt[:, None] + rng.standard_normal((B, T)) * sig[:, None]
    o = out[:, None] + rng.standard_normal((B, T)) * sig[:, None]
    dev = np.zeros((B, T), np.float32); y = np.zeros(B, np.float32); typ = np.zeros(B, np.int64); onset = np.full(B, -1)
    idx = np.arange(T)
    for i in range(B):
        u = rng.random()
        ti = 0 if u < 0.35 else (int(rng.integers(1, 6)) if u < 0.75 else int(rng.integers(6, 10)))
        typ[i] = ti
        if ti == 0: continue
        t0 = int(rng.integers(2, max(3, int(M * 0.5)))); a0 = H + t0; onset[i] = t0
        r = np.zeros(T, np.float32); r[a0:] = np.clip((idx[a0:] - a0) / max(M * 0.8, 1), 0, 1)
        step = (idx >= a0).astype(np.float32)
        # deviation magnitudes are SMALL (~ inter-person baseline spread) => absolute M is ambiguous,
        # the model MUST use the personal baseline H to judge (forces personalization / H1).
        if ti == 1:      # decline — small, multi-channel correlated + nocturnal
            day[i] -= 0.16 * r; bts[i] -= 0.13 * r; o[i] -= 0.12 * r; noc[i] += 0.08 * r; dev[i] = r
        elif ti == 2:    # nocturnal onset (sundowning)
            noc[i] += 0.16 * step * (0.5 + 0.5 * r); slpt[i] += 0.3 * r; dev[i] = step * (0.4 + 0.6 * r)
        elif ti == 3:    # routine-time shift (circadian)
            slpt[i] += 0.6 * r; wakt[i] += 0.5 * r; dev[i] = r
        elif ti == 4:    # sustained level drop (needs baseline to see)
            day[i] -= 0.17 * step; o[i] -= 0.12 * step; dev[i] = step
        elif ti == 5:    # accumulation of bad days (rate rises)
            for t in range(a0, T):
                if rng.random() < 0.08 + 0.4 * r[t]: day[i, t] -= 0.25; bts[i, t] -= 0.20
            dev[i] = r
        elif ti == 6:    # BENIGN good spell — healthy UPtick (multi-channel up)
            day[i] += 0.15 * step; bts[i] += 0.10 * step; o[i] += 0.12 * step
        elif ti == 7:    # BENIGN transient dip that REVERTS (mimics onset, then recovers)
            w = int(rng.integers(4, max(5, M // 3))); e = min(a0 + w, T)
            day[i, a0:e] -= 0.16; bts[i, a0:e] -= 0.12; o[i, a0:e] -= 0.10
        elif ti == 8:    # BENIGN erratic period — more day-to-day variance, no trend
            ex = (rng.standard_normal((3, T - a0)) * 0.13).astype(np.float32)
            day[i, a0:] += ex[0]; bts[i, a0:] += ex[1]; o[i, a0:] += ex[2]
        elif ti == 9:    # BENIGN slow single-channel seasonal drift
            day[i] += (1 if rng.random() < 0.5 else -1) * 0.14 * r
        y[i] = 1.0 if 1 <= ti <= 5 else 0.0
    ch = np.stack([day, noc, slpt, wakt, bts, o], axis=-1).astype(np.float32)
    ch = (ch - MEAN) / STD
    miss = (rng.random((B, T)) < p_miss).astype(np.float32)
    ch = ch * (1 - miss)[..., None]
    x = np.concatenate([ch, miss[..., None]], axis=-1).astype(np.float32)
    return (torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(dev),
            torch.from_numpy(typ), torch.from_numpy(onset), H)


class RealDevModel(nn.Module):
    def __init__(self, backbone, d=160, h=5, nl=5, dff=320, ds=32, max_len=560, aux=False, warmup_steps=500):
        super().__init__()
        self.backbone = backbone; self.aux = aux
        self.inp = nn.Linear(CH, d)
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
            from backbone_compare.sisa import SISALayer
            from backbone_compare.transformer import TransformerLayer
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


@torch.no_grad()
def score(model, batches, device):
    model.eval(); ys, ps, ts = [], [], []
    for x, y, typ in batches:
        c, _ = model(x.to(device)); ps.append(torch.sigmoid(c).float().cpu().numpy()); ys.append(y.numpy()); ts.append(typ.numpy())
    return np.concatenate(ys), np.concatenate(ps), np.concatenate(ts)


def metrics(y, p, typ, tau=None):
    out = {"auc": roc_auc(y, p)}
    if tau is not None:
        pred = p >= tau
        benign = np.isin(typ, BENIGN); healthy = typ == 0
        out["far_benign"] = float(pred[benign].mean()) if benign.any() else float("nan")
        out["far_healthy"] = float(pred[healthy].mean()) if healthy.any() else float("nan")
        out["recall"] = float(pred[y == 1].mean()) if (y == 1).any() else float("nan")
    return out


def build_eval(H, M, n, batch, p_miss, seed):
    rng = np.random.default_rng(seed); B = []
    for _ in range((n + batch - 1) // batch):
        x, y, dev, typ, onset, _ = gen_batch(batch, H, M, rng, p_miss)
        B.append((x, y, typ))
    return B, H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["sisa", "transformer", "sisa2", "mamba2", "mamba3", "sisa_sac", "sisa_sac_nossm"])
    ap.add_argument("--mode", required=True, choices=["naive", "taught"])
    ap.add_argument("--H", type=int, default=40); ap.add_argument("--M", type=int, default=60)
    ap.add_argument("--test-Ms", default="60,120,240")
    ap.add_argument("--d", type=int, default=160); ap.add_argument("--n-layer", type=int, default=5)
    ap.add_argument("--d-ff", type=int, default=320); ap.add_argument("--d-state", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--aux-w", type=float, default=0.5); ap.add_argument("--test-n", type=int, default=1600)
    ap.add_argument("--warmup-steps", type=int, default=500); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    aux = args.mode == "taught"
    test_Ms = [int(x) for x in args.test_Ms.split(",")]
    Hset = [20, 26, 32, 40, 45] if aux else [args.H]
    Mset = [30, 45, 60, 80, 90] if aux else [args.M]
    p_miss_tr = 0.10 if aux else 0.0
    max_len = args.H + max(test_Ms) + 8
    np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    model = RealDevModel(args.backbone, args.d, max(1, args.d // 32), args.n_layer, args.d_ff, ds=args.d_state,
                         max_len=max_len, aux=aux, warmup_steps=args.warmup_steps).to(device)
    npar = sum(p.numel() for p in model.parameters())
    print(f"[{args.backbone}|{args.mode}] params={npar/1e6:.2f}M aux={aux} Hset={Hset} Mset={Mset} test_Ms={test_Ms}", flush=True)

    if args.backbone == "sisa2":
        from backbone_compare.sisa2_pkg.warmup import WarmupSchedule, build_optimizer
        opt = build_optimizer(model, base_lr=args.lr, weight_decay=0.01)
        wsched = WarmupSchedule(model, warmup_steps=args.warmup_steps); wsched.initialize_for_run(0)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True); wsched = None
    total = args.steps * args.epochs; warm = max(40, total // 12)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    bce = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(args.seed + 7)
    # calibration + test eval sets (fixed)
    cal, _ = build_eval(args.H, args.M, 1600, args.batch, 0.0, 900)
    tests = {Mv: build_eval(args.H, Mv, args.test_n, args.batch, 0.0, 500 + i)[0] for i, Mv in enumerate(test_Ms)}

    t0 = time.time()
    for ep in range(args.epochs):
        model.train(); last = 0.0
        for _ in range(args.steps):
            H = int(rng.choice(Hset)); Mv = int(rng.choice(Mset))
            x, y, dev, typ, onset, _ = gen_batch(args.batch, H, Mv, rng, p_miss_tr)
            x, y, dev = x.to(device), y.to(device), dev.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                cls, ax = model(x); loss = bce(cls, y)
                if aux: loss = loss + args.aux_w * F.mse_loss(ax, dev)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if wsched is not None: model.on_train_step(); wsched.step(model._step.item())
            last = loss.item()
        vy, vp, vt = score(model, tests[test_Ms[0]], device)
        print(f"[{args.backbone}|{args.mode}] ep={ep} loss={last:.3f} auc@M{test_Ms[0]}={roc_auc(vy,vp):.3f}", flush=True)

    # calibrate tau so healthy FAR ~= 10%
    cy, cp, ct = score(model, cal, device)
    tau = float(np.quantile(cp[ct == 0], 0.90)) if (ct == 0).any() else 0.5
    res = {}
    for Mv in test_Ms:
        y, p, typ = score(model, tests[Mv], device)
        m = metrics(y, p, typ, tau)
        # H1 gap: re-score with SHUFFLED personal-history prefix (wrong baseline)
        ys2, ps2 = [], []
        with torch.no_grad():
            for x, yy, tt in tests[Mv]:
                xw = x.clone(); xw[:, :args.H] = torch.roll(x[:, :args.H], 1, dims=0)   # swap H across samples
                c, _ = model(xw.to(device)); ps2.append(torch.sigmoid(c).float().cpu().numpy()); ys2.append(yy.numpy())
        auc_wrongH = roc_auc(np.concatenate(ys2), np.concatenate(ps2))
        m["auc_wrongH"] = auc_wrongH; m["h1_gap"] = m["auc"] - auc_wrongH
        res[str(Mv)] = m
        print(f"[{args.backbone}|{args.mode}] M={Mv:<4} auc={m['auc']:.4f} far_benign={m['far_benign']:.3f} "
              f"far_healthy={m['far_healthy']:.3f} recall={m['recall']:.3f} H1_gap={m['h1_gap']:+.3f}", flush=True)
    ttime = time.time() - t0
    print(f"[{args.backbone}|{args.mode}] DONE auc@M{test_Ms[-1]}={res[str(test_Ms[-1])]['auc']:.4f} "
          f"tau={tau:.3f} params={npar/1e6:.2f}M time={ttime:.0f}s", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(annotate({"backbone": args.backbone, "mode": args.mode, "aux": aux, "seed": args.seed,
                   "params": int(npar), "tau": tau, "results": res, "train_time_sec": round(ttime, 1)}, args, model),
                  open(args.out, "w"), indent=2)
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
