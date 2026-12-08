"""HARDER composite = CONTENT-retrieval + COUNTING (true best-of-both test).

"Count events after the reset TAGGED q" (q asked at the end, among K distinctly-tagged resets).
Needs BOTH: content-addressable retrieval of reset-q among many (attention; a recurrent state can't
hold all K tag→position pairs → Mamba fails as K grows) AND length-invariant counting after it
(recurrence; attention fails to extrapolate). Only a hybrid (SISA-2) should do BOTH.
Channels: [background, event_flag, reset_tag_onehot(K), query_onehot(K)]  → Cin = 2 + 2K.
"""
import argparse, json, time, os, math
import numpy as np
import torch, torch.nn as nn

from backbone_compare.recall import RecallModel
from backbone_compare.run_meta import annotate
from backbone_compare.routine_trend import roc_auc


def gen(B, L, K, nev_lo, nev_hi, C, rng):
    Cin = 2 + 2 * K
    x = np.zeros((B, L, Cin), np.float32); x[:, :, 0] = rng.standard_normal((B, L)) * 0.3
    y = np.zeros(B, np.float32)
    for i in range(B):
        nev = int(rng.integers(nev_lo, nev_hi + 1))
        pos = rng.choice(L - 1, size=min(K + nev, L - 1), replace=False)
        rpos, epos = pos[:K], pos[K:K + nev]
        tags = rng.permutation(K)
        for j in range(len(rpos)):
            x[i, rpos[j], 2 + tags[j]] = 1.0
        x[i, epos, 1] = 1.0
        q = int(rng.integers(0, K)); x[i, L - 1, 2 + K + q] = 1.0
        qpos = int(rpos[int(np.where(tags == q)[0][0])])
        y[i] = 1.0 if int((epos > qpos).sum()) >= C else 0.0
    return torch.from_numpy(x), torch.from_numpy(y)


@torch.no_grad()
def ev(model, L, n, batch, device, rng, **g):
    model.eval(); ys, ps = [], []
    for _ in range((n + batch - 1) // batch):
        x, y = gen(batch, L, rng=rng, **g)
        ps.append(torch.sigmoid(model(x.to(device))).float().cpu().numpy()); ys.append(y.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return roc_auc(y, p), float(((p >= 0.5) == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", required=True, choices=["sisa", "transformer", "sisa2", "mamba2", "mamba3", "sisa_sac", "sisa_sac_nossm"])
    ap.add_argument("--K", type=int, default=8); ap.add_argument("--C", type=int, default=5)
    ap.add_argument("--nev-lo", type=int, default=2); ap.add_argument("--nev-hi", type=int, default=14)
    ap.add_argument("--train-Ls", default="64,96,128"); ap.add_argument("--test-Ls", default="96,192,384,640")
    ap.add_argument("--d", type=int, default=160); ap.add_argument("--n-layer", type=int, default=5)
    ap.add_argument("--d-ff", type=int, default=320); ap.add_argument("--d-state", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=22); ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--test-n", type=int, default=1600); ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="")
    args = ap.parse_args()

    trLs = [int(x) for x in args.train_Ls.split(",")]; teLs = [int(x) for x in args.test_Ls.split(",")]
    Cin = 2 + 2 * args.K
    g = dict(K=args.K, nev_lo=args.nev_lo, nev_hi=args.nev_hi, C=args.C)
    np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    model = RecallModel(args.backbone, Cin, args.d, max(1, args.d // 32), args.n_layer, args.d_ff,
                        ds=args.d_state, max_len=max(teLs) + 8, warmup_steps=args.warmup_steps).to(device)
    npar = sum(p.numel() for p in model.parameters())
    print(f"[{args.backbone}] tagged-composite Cin={Cin} K={args.K} C={args.C} train={trLs} test={teLs} params={npar/1e6:.2f}M", flush=True)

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
            L = int(rng.choice(trLs)); x, y = gen(args.batch, L, rng=rng, **g)
            x, y = x.to(device), y.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = bce(model(x), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if wsched is not None: model.on_train_step(); wsched.step(model._step.item())
            last = loss.item()
        a, _ = ev(model, trLs[0], 800, args.batch, device, np.random.default_rng(999), **g)
        print(f"[{args.backbone}] ep={ep} loss={last:.3f} auc@{trLs[0]}={a:.3f}", flush=True)
    res = {}
    for L in teLs:
        a, ac = ev(model, L, args.test_n, args.batch, device, np.random.default_rng(500 + L), **g)
        res[str(L)] = a
        print(f"[{args.backbone}] L={L:<4} auc={a:.4f} acc={ac:.3f}", flush=True)
    print(f"[{args.backbone}] DONE auc@{teLs[-1]}={res[str(teLs[-1])]:.4f} time={time.time()-t0:.0f}s", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump(annotate({"backbone": args.backbone, "seed": args.seed, "results": res, "params": int(npar)}, args, model), open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
