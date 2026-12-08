"""Model-size scaling sweep: SISA vs Transformer at matched sizes (up to ~1B) on the
v2 elderly routine-deviation task. Find whether/where SISA's gap over Transformer
turns positive as model size grows.

Reuses the v2 dataset (RoutineV2) and evaluator; only the model is size-parameterised,
with gradient checkpointing + bf16 autocast so large sizes fit on a single 24GB GPU.
"""
import argparse, json, time, os, math
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.checkpoint import checkpoint

from backbone_compare.routine_v2 import RoutineV2, evaluate, set_seed, REASON
from backbone_compare.sisa import SISALayer
from backbone_compare.transformer import TransformerLayer
from backbone_compare.common import precompute_rope_freqs, RMSNorm


class SeqEnc(nn.Module):
    def __init__(self, backbone, d, h, nl, dff, ds, max_len=128, gc=False):
        super().__init__()
        L = (lambda: SISALayer(d, h, ds, dff)) if backbone == "sisa" else (lambda: TransformerLayer(d, h, dff))
        self.layers = nn.ModuleList([L() for _ in range(nl)])
        self.norm = RMSNorm(d); self.gc = gc
        cos, sin = precompute_rope_freqs(d // h, max_len)
        self.register_buffer("cos", cos, persistent=False); self.register_buffer("sin", sin, persistent=False)

    def forward(self, x, pool=True):
        L = x.size(1); cos, sin = self.cos[:L], self.sin[:L]
        for lyr in self.layers:
            x = checkpoint(lyr, x, cos, sin, use_reentrant=False) if (self.gc and self.training) else lyr(x, cos, sin)
        x = self.norm(x)
        return x.mean(1) if pool else x


class Net(nn.Module):
    def __init__(self, backbone, d=128, h=None, nl=2, dff=256, ds=16, gc=False, n_reason=8, max_days=30):
        super().__init__()
        h = h or max(1, d // 64)
        self.adapter = nn.Sequential(nn.Linear(12, d), nn.GELU(), nn.Linear(d, d))
        self.slot_enc = SeqEnc(backbone, d, h, nl, dff, ds, max_len=64, gc=gc)
        self.day_emb = nn.Embedding(max_days, d); self.pos_emb = nn.Embedding(3, d); self.dt_emb = nn.Embedding(2, d)
        self.hist_enc = SeqEnc(backbone, d, h, nl, dff, ds, max_len=3 * max_days + 8, gc=gc)
        self.cross = nn.MultiheadAttention(d, h, batch_first=True)
        self.cnorm = RMSNorm(3 * d)
        self.anom_head = nn.Linear(3 * d, 1); self.reason_head = nn.Linear(3 * d, n_reason)

    def forward(self, b):
        B = b["history_minutes"].size(0); S = b["history_minutes"].size(1)
        hm = self.adapter(b["history_minutes"]).reshape(B * S, 60, -1)
        hslot = self.slot_enc(hm).reshape(B, S, -1)
        hslot = hslot + self.day_emb(b["day_offset"]) + self.pos_emb(b["slot_pos"]) + self.dt_emb(b["day_type"])
        hctx = self.hist_enc(hslot, pool=False)
        tm = self.adapter(b["today_minutes"]).reshape(B * 3, 60, -1)
        tslot = self.slot_enc(tm).reshape(B, 3, -1)
        att, _ = self.cross(tslot, hctx, hctx, key_padding_mask=b["history_mask"] < 0.5)
        ctx = self.cnorm(torch.cat([att[:, 1], att[:, 0], att[:, 2]], dim=-1))
        return self.anom_head(ctx).squeeze(-1), self.reason_head(ctx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["sisa", "transformer"])
    ap.add_argument("--d", type=int, default=128); ap.add_argument("--n-layer", type=int, default=2)
    ap.add_argument("--d-ff", type=int, default=256); ap.add_argument("--n-head", type=int, default=0)
    ap.add_argument("--grad-ckpt", action="store_true"); ap.add_argument("--count-only", action="store_true")
    ap.add_argument("--pop", default="./data/synth_routine/population_v2.npz")
    ap.add_argument("--arch", default="./data/synth_routine/archetypes_v2.json")
    ap.add_argument("--pools", default="./data/synth_routine/real_state_pools.npz")
    ap.add_argument("--out", default=""); ap.add_argument("--tag", default="")
    ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=5); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-n", type=int, default=800); ap.add_argument("--test-n", type=int, default=1200)
    ap.add_argument("--hard", action="store_true"); ap.add_argument("--days-back", type=int, default=30)
    args = ap.parse_args()

    h = args.n_head or max(1, args.d // 64)
    model = Net(args.backbone, args.d, h, args.n_layer, args.d_ff, gc=args.grad_ckpt, max_days=args.days_back)
    npar = sum(p.numel() for p in model.parameters())
    if args.count_only:
        print(f"COUNT backbone={args.backbone} d={args.d} h={h} nl={args.n_layer} dff={args.d_ff} -> {npar:,} ({npar/1e6:.1f}M)")
        return

    set_seed(args.seed)
    device = torch.device("cuda")
    model = model.to(device)
    print(f"[{args.tag}|{args.backbone}] params={npar:,} ({npar/1e6:.1f}M) d={args.d} nl={args.n_layer} "
          f"dff={args.d_ff} batch={args.batch} gc={args.grad_ckpt}", flush=True)

    N = len(np.load(args.pop, allow_pickle=True)["arch_id"])
    rng = np.random.default_rng(123); perm = rng.permutation(N)
    tr, va, te = perm[:int(.8 * N)], perm[int(.8 * N):int(.9 * N)], perm[int(.9 * N):]
    mk = lambda idx, ns, sd, ph=False: DataLoader(
        RoutineV2(args.pop, args.arch, args.pools, idx, ns, population_history=ph, seed=sd, hard=args.hard, days_back=args.days_back),
        batch_size=args.batch, shuffle=True, num_workers=6, drop_last=True, persistent_workers=True)
    tr_dl = mk(tr, args.steps * args.batch, 1); va_dl = mk(va, args.val_n, 2); te_dl = mk(te, args.test_n, 3)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True)
    total = max(len(tr_dl) * args.epochs, 1); warm = max(40, total // 12)   # ★ LR warmup (fixes large-model divergence)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    bce = nn.BCEWithLogitsLoss()
    best, best_state, best_ep, pat, hist = -1, None, -1, 0, []
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        for b in tr_dl:
            b = {k: v.to(device) for k, v in b.items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                al, rl = model(b)
                loss = bce(al, b["anomaly"].squeeze(-1)) + bce(rl, b["reason"])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        vm = evaluate(model, va_dl, device)
        ag = 0.0 if np.isnan(vm["auc_gradual"]) else vm["auc_gradual"]
        score = ag + vm["reason_match"] - vm["false_alert"]
        tag = ""
        if best_state is None or score > best:
            best, best_ep, pat = score, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; tag = " *"
        else: pat += 1
        hist.append({"epoch": ep, "auc_gradual": vm["auc_gradual"], "reason_match": vm["reason_match"], "false_alert": vm["false_alert"]})
        print(f"[{args.tag}|{args.backbone}] ep={ep} loss={loss.item():.3f} auc_grad={vm['auc_gradual']:.4f} "
              f"rmatch={vm['reason_match']:.3f} fa={vm['false_alert']:.3f}{tag}", flush=True)
        if pat >= args.patience:
            print(f"[{args.tag}|{args.backbone}] early stop @ {ep}", flush=True); break
    ttime = time.time() - t0
    model.load_state_dict(best_state)
    test = evaluate(model, te_dl, device)
    print(f"[{args.tag}|{args.backbone}] TEST auc_all={test['auc_all']:.4f} auc_grad={test['auc_gradual']:.4f} "
          f"rmatch={test['reason_match']:.3f} fa={test['false_alert']:.3f}  params={npar/1e6:.1f}M time={ttime:.0f}s", flush=True)
    if args.out:
        res = {"backbone": args.backbone, "tag": args.tag, "params": int(npar),
               "d": args.d, "n_layer": args.n_layer, "d_ff": args.d_ff, "batch": args.batch,
               "best_epoch": best_ep, "test": test, "train_time_sec": round(ttime, 1), "history": hist}
        os.makedirs(os.path.dirname(args.out), exist_ok=True); json.dump(res, open(args.out, "w"), indent=2)
        print(f"[{args.tag}|{args.backbone}] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
