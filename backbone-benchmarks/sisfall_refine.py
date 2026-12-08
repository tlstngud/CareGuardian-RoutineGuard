"""SISA vs Transformer across sensor-data REFINEMENT levels (raw / feat / coarse)
on confusable SisFall locomotion classification. Subject-grouped split.
Answers: (1) does lower refinement (rawer/longer) help? (2) does it change SISA vs TF?
"""
import argparse, json, time, os, math
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from torch.utils.checkpoint import checkpoint

from backbone_compare.sisa import SISALayer
from backbone_compare.transformer import TransformerLayer
from backbone_compare.common import precompute_rope_freqs, RMSNorm


class Cls(nn.Module):
    def __init__(self, backbone, in_ch, n_cls, d=128, h=4, nl=3, dff=256, ds=16, max_len=600, gc=False):
        super().__init__()
        self.inp = nn.Linear(in_ch, d)
        Lyr = (lambda: SISALayer(d, h, ds, dff)) if backbone == "sisa" else (lambda: TransformerLayer(d, h, dff))
        self.layers = nn.ModuleList([Lyr() for _ in range(nl)]); self.norm = RMSNorm(d)
        self.head = nn.Linear(d, n_cls); self.gc = gc
        cos, sin = precompute_rope_freqs(d // h, max_len)
        self.register_buffer("cos", cos, persistent=False); self.register_buffer("sin", sin, persistent=False)

    def forward(self, x):
        h = self.inp(x); L = h.size(1); cos, sin = self.cos[:L], self.sin[:L]
        for lyr in self.layers:
            h = checkpoint(lyr, h, cos, sin, use_reentrant=False) if (self.gc and self.training) else lyr(h, cos, sin)
        return self.head(self.norm(h).mean(1))


def macro_f1(y, p, C):
    f = []
    for c in range(C):
        tp = int(((p == c) & (y == c)).sum()); fp = int(((p == c) & (y != c)).sum()); fn = int(((p != c) & (y == c)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        f.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(f))


@torch.no_grad()
def evaluate(model, dl, device, C):
    model.eval(); ys, ps = [], []
    for x, y in dl:
        ps.append(model(x.to(device)).argmax(-1).cpu().numpy()); ys.append(y.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return float((p == y).mean()), macro_f1(y, p, C)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["sisa", "transformer"])
    ap.add_argument("--rep", required=True, choices=["raw", "feat", "coarse"])
    ap.add_argument("--data", default="./data/synth_routine/sisfall_refine.npz")
    ap.add_argument("--out", default=""); ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=12); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ds", type=int, default=1)   # temporal downsample of raw (1=full res)
    args = ap.parse_args()

    np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    d = np.load(args.data, allow_pickle=True)
    X = d[f"X_{args.rep}"].astype(np.float32)[:, ::args.ds]; y = d["y"].astype(np.int64); subj = d["subj"].astype(str)
    C = int(y.max() + 1); in_ch = X.shape[2]

    rng = np.random.default_rng(7); subs = np.array(sorted(set(subj))); rng.shuffle(subs)
    n = len(subs); tr_s = set(subs[:int(.7 * n)]); va_s = set(subs[int(.7 * n):int(.85 * n)]); te_s = set(subs[int(.85 * n):])
    m = lambda S: np.array([s in S for s in subj])
    tr, va, te = m(tr_s), m(va_s), m(te_s)
    mu = X[tr].mean((0, 1), keepdims=True); sd = X[tr].std((0, 1), keepdims=True) + 1e-6
    Xn = (X - mu) / sd
    dl = lambda mask, sh: DataLoader(TensorDataset(torch.from_numpy(Xn[mask]), torch.from_numpy(y[mask])),
                                     batch_size=args.batch, shuffle=sh)
    tr_dl, va_dl, te_dl = dl(tr, True), dl(va, False), dl(te, False)

    gc = X.shape[1] > 300
    model = Cls(args.backbone, in_ch, C, max_len=X.shape[1] + 8, gc=gc).to(device)
    npar = sum(p.numel() for p in model.parameters())
    print(f"[{args.backbone}|{args.rep}] in_ch={in_ch} seq_len={X.shape[1]} params={npar/1e6:.2f}M "
          f"train/val/test={tr.sum()}/{va.sum()}/{te.sum()}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, fused=True)
    total = max(len(tr_dl) * args.epochs, 1); warm = max(20, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    ce = nn.CrossEntropyLoss()
    best, best_state, best_ep, pat = -1, None, -1, 0
    t0 = time.time()
    for ep in range(args.epochs):
        model.train()
        for x, yb in tr_dl:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = ce(model(x.to(device)), yb.to(device))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        acc, f1 = evaluate(model, va_dl, device, C)
        if best_state is None or f1 > best:
            best, best_ep, pat = f1, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else: pat += 1
        if pat >= args.patience: break
    model.load_state_dict(best_state)
    tacc, tf1 = evaluate(model, te_dl, device, C); ttime = time.time() - t0
    print(f"[{args.backbone}|{args.rep}] TEST acc={tacc:.4f} macroF1={tf1:.4f} seq_len={X.shape[1]} "
          f"params={npar/1e6:.2f}M time={ttime:.0f}s best_ep={best_ep}", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump({"backbone": args.backbone, "rep": args.rep, "seq_len": int(X.shape[1]), "in_ch": in_ch,
                   "params": int(npar), "test_acc": tacc, "test_f1": tf1, "train_time_sec": round(ttime, 1)},
                  open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
