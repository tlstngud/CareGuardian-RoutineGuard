"""HARDEST benchmark — SUSTAINED-DECLINE change-point detection with hysteresis + hard
negatives, tested for LENGTH EXTRAPOLATION (train short, evaluate 2/4/8x longer).

This is the ONLY regime where recurrence/SSM should beat attention, by design:
  (1) run-length COUNTING under noise  ("low for >=K SUSTAINED days")   -> recurrence-native, attention-hard
  (2) LENGTH EXTRAPOLATION with an ABSOLUTE day-threshold K             -> SSM holds, RoPE-Transformer degrades
  (3) long-range TRANSITION detection (healthy prefix ~L steps back)    -> retrieval, attention-friendly (fair)

Balanced 50/50; the negative half is split over 4 HARD types so no single shortcut wins:
  positive : healthy(b) -> low(b-d) SUSTAINED to end, run>=K       (1)
  flat     : healthy(b) throughout                                 (0)
  revert   : healthy -> low for R<K -> recover to b                (0)  defeats threshold/pooling
  chronic  : low(b-d) from t=0, no transition                      (0)  defeats snapshot/mean
  late     : healthy -> low for R<K at the very end                (0)  defeats last-token -> needs COUNTING
No trigger marker: the noisy level trajectory is the only cue -> the model MUST integrate.

Backbones (fair, same d/n_layer): transformer(RoPE) vs sisa(aug-QK attn, RoPE) vs
sisa2(parallel-scan recurrence, no positional enc, proper warmup protocol).
"""
import argparse, json, time, os, math
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader

from backbone_compare.routine_trend import TrendDataset, SeqCls, roc_auc

SUB_NAMES = ["positive", "flat", "revert", "chronic", "late"]


class DeclineDataset(TrendDataset):
    def __init__(self, pools_npz, L, n, seed=0, K=14, noise=0.15, feat_noise=0.05, task="decline", C=6):
        super().__init__(pools_npz, D=L, n=n, seed=seed, noise=noise, feat_noise=feat_noise, task=task)
        self.L = L; self.K = K; self.dtask = task; self.C = C

    def _traj_count(self, rng):
        # PURE COUNTING + length-generalisation: label = (#bad-days >= C), bad days placed at RANDOM
        # positions. NO retrieval cue, NO ordering cue -> only a length-invariant running COUNT separates.
        # At test length 8x train, C is unchanged -> density drops 8x; a density(mean)-based model fails.
        L, C = self.L, self.C
        b = rng.uniform(0.55, 0.72); delta = rng.uniform(0.30, 0.42)
        n_bad = int(rng.integers(max(0, C - 5), C + 6))          # [C-5, C+5], straddles the boundary
        a = np.full(L, b, np.float32)
        if n_bad > 0:
            a[rng.choice(L, size=min(n_bad, L), replace=False)] = b - delta
        a = np.clip(a + rng.normal(0, self.sg, L).astype(np.float32), 0.02, 1.0).astype(np.float32)
        return a, n_bad

    def _traj(self, rng):
        L, K = self.L, self.K
        b = rng.uniform(0.50, 0.72); d = rng.uniform(0.28, 0.42)
        a = np.full(L, b, np.float32)
        sub = 0 if rng.random() < 0.5 else int(rng.integers(1, 5))
        if sub == 0:                                        # positive: transition -> sustained low >=K to end
            t0 = int(rng.integers(3, max(4, L - K - 2))); a[t0:] = b - d
        elif sub == 1:                                      # flat healthy
            pass
        elif sub == 2:                                      # revert: low run R<K then recover
            R = int(rng.integers(4, K)); t0 = int(rng.integers(3, max(5, L - R - 3))); a[t0:t0 + R] = b - d
        elif sub == 3:                                      # chronic low (no transition)
            a[:] = b - d
        else:                                              # late-brief: low run R<K at the end
            R = int(rng.integers(4, K)); a[L - R:] = b - d
        a = np.clip(a + rng.normal(0, self.sg, L).astype(np.float32), 0.02, 1.0).astype(np.float32)
        return a, sub

    def __getitem__(self, i):
        rng = np.random.default_rng(self.seed * 10_000_019 + i)
        if self.dtask == "count":
            a, nbad = self._traj_count(rng)
            y = 1.0 if nbad >= self.C else 0.0; meta = nbad          # meta = #bad-days (boundary analysis)
        else:
            a, sub = self._traj(rng)
            y = 1.0 if sub == 0 else 0.0; meta = sub                 # meta = subtype id
        x = self._seq(a, rng)
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.float32), torch.tensor(meta, dtype=torch.long)


def best_tau(y, p):                                         # threshold maximising Youden J on val
    bj, bt = -1.0, 0.5
    for t in np.quantile(p, np.linspace(0.05, 0.95, 37)):
        pred = p >= t
        tpr = pred[y == 1].mean() if (y == 1).any() else 0.0
        fpr = pred[y == 0].mean() if (y == 0).any() else 0.0
        if tpr - fpr > bj: bj, bt = tpr - fpr, float(t)
    return bt


@torch.no_grad()
def evaluate(model, dl, device, tau=None, task="decline", C=6):
    model.eval(); ys, ps, ss = [], [], []
    for x, y, s in dl:
        ps.append(torch.sigmoid(model(x.to(device))).float().cpu().numpy()); ys.append(y.numpy()); ss.append(s.numpy())
    y, p, s = np.concatenate(ys), np.concatenate(ps), np.concatenate(ss)
    out = {"auc": roc_auc(y, p), "n": int(len(y))}
    if tau is not None:
        pred = p >= tau
        out["recall"] = float(pred[y == 1].mean()) if (y == 1).any() else float("nan")
        out["acc"] = float((pred == y).mean())
        if task == "count":
            near = np.isin(s, [C - 1, C])                            # the razor boundary: n_bad in {C-1, C}
            out["acc_boundary"] = float((pred[near] == y[near]).mean()) if near.any() else float("nan")
            out["far_neg"] = float(pred[y == 0].mean()) if (y == 0).any() else float("nan")
        else:
            for si, name in enumerate(SUB_NAMES):
                if si == 0: continue
                m = s == si
                out[f"far_{name}"] = float(pred[m].mean()) if m.any() else float("nan")
    return out, (y, p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["sisa", "transformer", "sisa2", "mamba", "sisa_sac"])
    ap.add_argument("--pools", default="./data/synth_routine/real_state_pools.npz")
    ap.add_argument("--task", default="decline", choices=["decline", "count"])
    ap.add_argument("--train-len", type=int, default=64)
    ap.add_argument("--test-lens", default="64,128,256,512")
    ap.add_argument("--K", type=int, default=14)
    ap.add_argument("--C", type=int, default=6)                       # count task: personal event budget
    ap.add_argument("--noise", type=float, default=0.15)
    ap.add_argument("--d", type=int, default=192); ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--d-ff", type=int, default=384); ap.add_argument("--d-state", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--steps", type=int, default=140)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-n", type=int, default=2400); ap.add_argument("--test-n", type=int, default=2400)
    ap.add_argument("--patience", type=int, default=7); ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="")
    args = ap.parse_args()

    test_lens = [int(x) for x in args.test_lens.split(",")]
    max_len = max(test_lens + [args.train_len])
    np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    model = SeqCls(args.backbone, args.d, max(1, args.d // 32), args.n_layer, args.d_ff, ds=args.d_state,
                   max_len=max_len + 8, warmup_steps=args.warmup_steps).to(device)
    npar = sum(p.numel() for p in model.parameters())
    print(f"[{args.backbone}] task={args.task} params={npar:,} ({npar/1e6:.2f}M) train_len={args.train_len} "
          f"{'C='+str(args.C) if args.task=='count' else 'K='+str(args.K)} test_lens={test_lens}", flush=True)

    DK = dict(K=args.K, noise=args.noise, task=args.task, C=args.C)
    mk = lambda L, ns, sd: DataLoader(DeclineDataset(args.pools, L, ns, seed=sd, **DK), batch_size=args.batch,
                                      shuffle=True, num_workers=6, drop_last=True, persistent_workers=True)
    tr = mk(args.train_len, args.steps * args.batch, 1)
    va = mk(args.train_len, args.val_n, 2)
    tests = {L: mk(L, args.test_n, 3 + li) for li, L in enumerate(test_lens)}

    if args.backbone == "sisa2":
        from backbone_compare.sisa2_pkg.warmup import WarmupSchedule, build_optimizer
        opt = build_optimizer(model, base_lr=args.lr, weight_decay=0.01)
        wsched = WarmupSchedule(model, warmup_steps=args.warmup_steps); wsched.initialize_for_run(0)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, fused=True); wsched = None
    total = len(tr) * args.epochs; warm = max(40, total // 12)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(total - warm, 1))))
    bce = nn.BCEWithLogitsLoss()

    best, best_state, best_ep, pat, hist, t0 = -1, None, -1, 0, [], time.time()
    for ep in range(args.epochs):
        model.train()
        for x, y, _ in tr:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = bce(model(x.to(device)), y.to(device))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if wsched is not None: model.on_train_step(); wsched.step(model._step.item())
        vo, _ = evaluate(model, va, device, task=args.task, C=args.C); auc = vo["auc"]; hist.append({"epoch": ep, "val_auc": auc})
        tag = ""
        if best_state is None or auc > best:
            best, best_ep, pat = auc, ep, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; tag = " *"
        else: pat += 1
        print(f"[{args.backbone}] ep={ep} loss={loss.item():.3f} val_auc={auc:.4f}{tag}", flush=True)
        if pat >= args.patience: print("early stop", flush=True); break
    model.load_state_dict(best_state)

    # calibrate tau on val (train length), then evaluate at every test length with the SAME tau
    vo, (vy, vp) = evaluate(model, va, device, task=args.task, C=args.C); tau = best_tau(vy, vp)
    res = {}
    for L in test_lens:
        o, _ = evaluate(model, tests[L], device, tau=tau, task=args.task, C=args.C); res[str(L)] = o
        if args.task == "count":
            print(f"[{args.backbone}] L={L:<4} auc={o['auc']:.4f} acc={o.get('acc',0):.3f} "
                  f"acc_boundary={o.get('acc_boundary',0):.3f} recall={o.get('recall',0):.3f} "
                  f"FAR_neg={o.get('far_neg',0):.3f}", flush=True)
        else:
            print(f"[{args.backbone}] L={L:<4} auc={o['auc']:.4f} recall={o.get('recall',0):.3f} "
                  f"FAR revert={o.get('far_revert',0):.3f} chronic={o.get('far_chronic',0):.3f} "
                  f"late={o.get('far_late',0):.3f} flat={o.get('far_flat',0):.3f}", flush=True)
    ttime = time.time() - t0
    print(f"[{args.backbone}] DONE train_auc@{args.train_len}={res[str(args.train_len)]['auc']:.4f} "
          f"tau={tau:.3f} params={npar/1e6:.2f}M time={ttime:.0f}s", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump({"backbone": args.backbone, "task": args.task, "seed": args.seed, "params": int(npar),
                   "train_len": args.train_len, "K": args.K, "C": args.C, "tau": tau, "results": res,
                   "best_epoch": best_ep, "train_time_sec": round(ttime, 1), "history": hist}, open(args.out, "w"), indent=2)
        print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
