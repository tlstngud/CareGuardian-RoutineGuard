"""RETRIEVAL axis — associative recall (the task where ATTENTION beats pure SSM).

Clinical framing: over the history, K distinct 'notable days' are each tagged with an id
and marked good/bad. At decision time a query asks about one tag id — recall that specific
day's status. To answer the model must RETRIEVE a specific past position (attention's home
turf); a fixed-size SSM state must instead memorise all K (tag->value) pairs and degrades as
the context grows (more distractor days) or K rises.

This is the complement of the counting/length axis (where recurrence wins). If a hybrid
(sisa1 / sisa2, which keep softmax attention) HOLDS here like transformer while pure-SSM
(mamba2) drops => the hybrid genuinely keeps attention's retrieval strength (best-of-both).

Channels: [activity_distractor, tag_onehot(K), value(+1/-1 on landmarks), query_flag].
Label = value of the landmark whose tag matches the query. Metric = accuracy / AUC vs context length L.
"""
import argparse, json, time, os, math
import numpy as np
import torch, torch.nn as nn

from backbone_compare.common import precompute_rope_freqs, RMSNorm
from backbone_compare.run_meta import annotate
from backbone_compare.routine_trend import roc_auc


def gen_recall(B, L, K, rng):
    Cin = 1 + K + 1 + 1
    x = np.zeros((B, L, Cin), np.float32)
    x[:, :, 0] = rng.standard_normal((B, L)) * 0.3               # background distractor
    y = np.zeros(B, np.float32)
    for i in range(B):
        pos = rng.choice(L - 1, size=K, replace=False)          # K landmark positions
        tags = rng.permutation(K)                               # unique tag id per landmark
        vals = rng.integers(0, 2, K)
        for j in range(K):
            x[i, pos[j], 1 + tags[j]] = 1.0
            x[i, pos[j], 1 + K] = 1.0 if vals[j] == 1 else -1.0
        q = int(rng.integers(0, K))                            # query one tag id
        x[i, L - 1, 1 + q] = 1.0; x[i, L - 1, 1 + K + 1] = 1.0
        y[i] = float(vals[int(np.where(tags == q)[0][0])])
    return torch.from_numpy(x), torch.from_numpy(y)


class RecallModel(nn.Module):
    def __init__(self, backbone, Cin, d=160, h=5, nl=5, dff=320, ds=32, max_len=280, warmup_steps=500):
        super().__init__()
        self.backbone = backbone
        self.inp = nn.Linear(Cin, d)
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
        self.norm = RMSNorm(d); self.head = nn.Linear(d, 1)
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
        return self.head(self.norm(h)[:, -1]).squeeze(-1)


@torch.no_grad()
def evaluate(model, L, K, n, batch, device, rng):
    model.eval(); ys, ps = [], []
    for _ in range((n + batch - 1) // batch):
        x, y = gen_recall(batch, L, K, rng)
        ps.append(torch.sigmoid(model(x.to(device))).float().cpu().numpy()); ys.append(y.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return roc_auc(y, p), float(((p >= 0.5) == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["sisa", "transformer", "sisa2", "mamba2", "mamba3", "sisa_sac", "sisa_sac_nossm"])
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--train-Ls", default="32,48,64,96")
    ap.add_argument("--test-Ls", default="32,64,128,256")
    ap.add_argument("--d", type=int, default=160); ap.add_argument("--n-layer", type=int, default=5)
    ap.add_argument("--d-ff", type=int, default=320); ap.add_argument("--d-state", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=18); ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--test-n", type=int, default=1600); ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="")
    args = ap.parse_args()

    Cin = 1 + args.K + 1 + 1
    train_Ls = [int(x) for x in args.train_Ls.split(",")]; test_Ls = [int(x) for x in args.test_Ls.split(",")]
    np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    model = RecallModel(args.backbone, Cin, args.d, max(1, args.d // 32), args.n_layer, args.d_ff,
                        ds=args.d_state, max_len=max(test_Ls) + 8, warmup_steps=args.warmup_steps).to(device)
    npar = sum(p.numel() for p in model.parameters())
    print(f"[{args.backbone}] retrieval params={npar/1e6:.2f}M K={args.K} train_Ls={train_Ls} test_Ls={test_Ls}", flush=True)

    if args.backbone == "sisa2":
        from backbone_compare.sisa2_pkg.warmup import WarmupSchedule, build_optimizer
        opt = build_optimizer(model, base_lr=args.lr, weight_decay=0.01)
        wsched = WarmupSchedule(model, warmup_steps=args.warmup_steps); wsched.initialize_for_run(0)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True); wsched = None
    total = args.steps * args.epochs; warm = max(40, total // 12)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    bce = nn.BCEWithLogitsLoss(); rng = np.random.default_rng(args.seed + 3)

    t0 = time.time()
    for ep in range(args.epochs):
        model.train(); last = 0.0
        for _ in range(args.steps):
            L = int(rng.choice(train_Ls)); x, y = gen_recall(args.batch, L, args.K, rng)
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = bce(model(x), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if wsched is not None: model.on_train_step(); wsched.step(model._step.item())
            last = loss.item()
        a32, _ = evaluate(model, train_Ls[0], args.K, 800, args.batch, device, np.random.default_rng(999))
        print(f"[{args.backbone}] ep={ep} loss={last:.3f} auc@L{train_Ls[0]}={a32:.3f}", flush=True)

    res = {}
    for L in test_Ls:
        auc, acc = evaluate(model, L, args.K, args.test_n, args.batch, device, np.random.default_rng(500 + L))
        res[str(L)] = {"auc": auc, "acc": acc}
        print(f"[{args.backbone}] L={L:<4} auc={auc:.4f} acc={acc:.3f}", flush=True)
    ttime = time.time() - t0
    print(f"[{args.backbone}] DONE auc@L{test_Ls[-1]}={res[str(test_Ls[-1])]['auc']:.4f} params={npar/1e6:.2f}M time={ttime:.0f}s", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(annotate({"backbone": args.backbone, "seed": args.seed, "K": args.K, "params": int(npar),
                   "results": res, "train_time_sec": round(ttime, 1)}, args, model), open(args.out, "w"), indent=2)
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
