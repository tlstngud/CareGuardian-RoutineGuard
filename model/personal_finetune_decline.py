"""STEP B (final, correct): detect SUBTLE EARLY DECLINE relative to the elder's OWN baseline —
the one regime where personalization is genuinely essential.

The decline signal lives in the HISTORY's structure (recent days drifting DOWN from this person's
older baseline, continuing into today), NOT in today's absolute value. So:
  - today's absolute level (a_p*(1-δ)) overlaps other persons' normal ⇒ today alone is uninformative
  - only comparing THIS person's recent vs older history reveals the decline ⇒ history REQUIRED
  - must be told apart from a BENIGN one-off dip that RECOVERED (recent dip then back to baseline)

Persons have diverse baselines a_p. Classes:
  normal(0): all 30 days + today at a_p
  decline(1): gradual drop over recent days to a_p*(1-δ), today continues at the low level
  benign(0): one-off dip that recovered (today back to a_p) / a more-active spell / reshuffled day
Reset history-path + warmup. If AUROC(real)≫AUROC(zeroed) PERSISTENTLY ⇒ personalization is essential here.
"""
import argparse, math, time
import numpy as np
import torch
from scipy.stats import rankdata

import ft_common as ftc
from src.data.normalization import FeatureNormalizer
from src.models.full_model import SISARoutineGuard  # noqa: F401 (kept for importers)

FD = 12
ACT = np.array([3, 4, 5, 7, 8, 9, 11]); STILL = 10
DAY_OFFSET = np.repeat(np.arange(30, dtype=np.int64), 3)
SLOT_POS = np.tile(np.array([0, 1, 2], dtype=np.int64), 30)
DAY_TYPE = ((0 - (30 - DAY_OFFSET)) % 7).astype(np.int64)
HMASK = np.ones(90, np.float32); TMASK = np.ones((3, 60), np.float32)
SLOT_DAY = np.arange(90) // 3


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s, np.float64)
    npos, nneg = int((y == 1).sum()), int((y == 0).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    r = rankdata(s)
    return float((r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def reinit(module):
    norm_ids = set()
    for m in module.modules():
        if "Norm" in type(m).__name__:
            for attr in ("weight", "bias"):
                p = getattr(m, attr, None)
                if p is not None:
                    (torch.nn.init.ones_ if attr == "weight" else torch.nn.init.zeros_)(p); norm_ids.add(id(p))
    for p in module.parameters():
        if id(p) in norm_ids:
            continue
        torch.nn.init.normal_(p, std=0.02) if p.dim() >= 2 else torch.nn.init.zeros_(p)


def scale_hist(H, lps):     # H [90,60,12], lps [90]
    H[..., ACT] *= lps[:, None, None]
    H[..., STILL] = np.clip(H[..., STILL] / np.maximum(lps, 0.3)[:, None], 0, 1)
    return H


def scale_slot(t, lv):      # t [.,60,12]
    t[..., ACT] *= lv
    t[..., STILL] = np.clip(t[..., STILL] / max(lv, 0.3), 0, 1)
    return t


def make_batch(R, pids, rng, bs):
    H = np.empty((bs, 90, 60, FD), np.float32); T = np.empty((bs, 3, 60, FD), np.float32)
    y = np.empty(bs, np.float32); kind = np.empty(bs, np.int64)   # 0 normal,1 decline,2 dip,3 active,4 shuffle
    N = R.shape[0]
    for i in range(bs):
        p = int(rng.choice(pids))
        a = 0.5 + np.random.default_rng(100_003 + p).random() * 1.1     # a_p in [0.5,1.6]
        levels = np.full(30, a, np.float32); today_lv = a; k = 0
        u = rng.random()
        if u < 0.40:
            k = 0; yy = 0.0
        elif u < 0.75:                                                  # EARLY DECLINE (sustained, into today)
            t0 = int(rng.integers(8, 24)); ramp = int(rng.integers(4, 10)); delta = rng.uniform(0.25, 0.45)
            dd = np.arange(30); rv = np.clip((dd - t0) / ramp, 0, 1); rv[dd < t0] = 0
            levels = (a * (1 - delta * rv)).astype(np.float32); today_lv = a * (1 - delta); k = 1; yy = 1.0
        else:                                                          # BENIGN
            b = rng.random()
            if b < 0.5:                                                # one-off dip that RECOVERED
                s = int(rng.integers(19, 27)); w = int(rng.integers(2, 5))
                levels[s:min(s + w, 30)] = a * rng.uniform(0.55, 0.78); today_lv = a; k = 2
            elif b < 0.8:                                              # more-active recent spell (healthy)
                s = int(rng.integers(20, 28)); lv = a * rng.uniform(1.3, 1.8); levels[s:] = lv; today_lv = lv; k = 3
            else:
                k = 4                                                 # reshuffled today (healthy)
            yy = 0.0
        Hs = (R[rng.integers(0, N, 90 * 60)].reshape(90, 60, FD)).astype(np.float32)
        H[i] = scale_hist(Hs, levels[SLOT_DAY])
        Ts = (R[rng.integers(0, N, 180)].reshape(3, 60, FD)).astype(np.float32)
        Ts = scale_slot(Ts, today_lv)
        if k == 4:
            Ts[1] = Ts[1][rng.permutation(60)]
        T[i] = Ts; y[i] = yy; kind[i] = k
    return H, T, y, kind


def to_kw(bs, device, tn):
    return dict(today_features_norm=tn,
                day_offset=torch.from_numpy(np.tile(DAY_OFFSET, (bs, 1))).to(device),
                slot_pos=torch.from_numpy(np.tile(SLOT_POS, (bs, 1))).to(device),
                day_type=torch.from_numpy(np.tile(DAY_TYPE, (bs, 1))).to(device),
                history_mask=torch.from_numpy(np.tile(HMASK, (bs, 1))).to(device),
                today_mask=torch.from_numpy(np.tile(TMASK, (bs, 1, 1))).to(device))


@torch.no_grad()
def evaluate(model, normalizer, device, evalset, stats=None):
    """Returns (AUROC real, AUROC zeroed, FAR_dip, recall); ``stats`` (a dict) also gets bce_real =
    mean BCEWithLogits of the real-history logits over the eval set."""
    model.eval(); ys, ks, sr, sz, lr = [], [], [], [], []
    for H, T, y, kind in evalset:
        bs = H.shape[0]; ys.extend(y); ks.extend(kind)
        hn = torch.from_numpy(normalizer.transform(H)).float()
        tn = torch.from_numpy(normalizer.transform(T)).float().to(device)
        kw = to_kw(bs, device, tn)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o_r = model.forward_replay(history_features_norm=hn.to(device), **kw)
            o_z = model.forward_replay(history_features_norm=torch.zeros_like(hn).to(device), **kw)
        sr.append(o_r["anomaly_score"].float().squeeze(-1).cpu().numpy())
        sz.append(o_z["anomaly_score"].float().squeeze(-1).cpu().numpy())
        lr.append(o_r["anomaly_logit"].float().squeeze(-1).cpu().numpy())
    y = np.array(ys); k = np.array(ks); sr = np.concatenate(sr); sz = np.concatenate(sz)
    if stats is not None:
        stats["bce_real"] = ftc.bce_logits(y, np.concatenate(lr))
    a_r, a_z = auroc(y, sr), auroc(y, sz)
    tau = np.quantile(sr[k == 0], 0.90) if (k == 0).any() else 0.5
    far_dip = float((sr[k == 2] >= tau).mean()) if (k == 2).any() else float("nan")
    recall = float((sr[k == 1] >= tau).mean()) if (k == 1).any() else float("nan")
    return a_r, a_z, far_dip, recall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="./data/stage5_full_v7.pt")
    ap.add_argument("--pool", default="./data/synth_routine/real_state_pools.npz")
    ap.add_argument("--normalizer-path", default="/data/ckpt/normalizer.pkl")
    ap.add_argument("--out-ckpt", default="/data/ckpt/stage5_decline_ft.pt")
    ap.add_argument("--epochs", type=int, default=16); ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--batch", type=int, default=4); ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--n-train-persons", type=int, default=4000); ap.add_argument("--n-eval-persons", type=int, default=1000)
    ap.add_argument("--eval-batches", type=int, default=48); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reset-history", action="store_true")
    ftc.add_arch_args(ap)
    args = ap.parse_args()
    ftc.validate_args(args)
    ftc.check_writable(args.out_ckpt, min_free_gb=2.5)
    if args.summary_json:
        ftc.check_writable(args.summary_json)
    ftc.seed_all(args.seed)

    device = torch.device("cuda")
    R = np.load(args.pool)["X_all"].astype(np.float32); R = R[~np.isnan(R).any(axis=1)]
    train_pids = np.arange(0, args.n_train_persons)
    eval_pids = ftc.eval_pids(args)       # test: arange(n_train, n_train+n_eval) as before; val: the next n_eval
    print(f"pool R={R.shape} train={len(train_pids)} eval={len(eval_pids)} (disjoint){ftc.split_note(args)}", flush=True)

    model, rep = ftc.setup_model(args, device, reinit)   # v7: SISARoutineGuard()+load+reinit(HE,QR,heads) as before
    if args.reset_history:
        print(ftc.reset_message(rep, "[reset-history] re-init history_encoder+query_refiner+heads"), flush=True)
    normalizer = FeatureNormalizer.load(args.normalizer_path)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.epochs * args.steps; warm = max(50, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: st / warm if st < warm else 0.5 * (1 + math.cos(math.pi * (st - warm) / max(total - warm, 1))))
    bce = torch.nn.BCEWithLogitsLoss()

    erng = ftc.eval_rng(args)              # test: default_rng(9999) as before; val: default_rng(7777)
    evalset = [make_batch(R, eval_pids, erng, args.batch) for _ in range(args.eval_batches)]
    run = ftc.RunLog("decline", args, rep, device)
    st = {}
    a_r, a_z, fd, rc = evaluate(model, normalizer, device, evalset, st)
    print(f"[init] AUROC(real)={a_r:.4f} AUROC(zeroed)={a_z:.4f} H1_gap={a_r-a_z:+.4f} FAR_dip={fd:.3f} recall={rc:.3f}"
          f"{ftc.bce_suffix(rep, st)}", flush=True)
    run.log_init(auroc_real=a_r, auroc_zeroed=a_z, h1_gap=a_r - a_z, far_dip=fd, recall=rc, **st)

    rng = np.random.default_rng(args.seed + 1)
    sd_gen = ftc.make_slot_dropout_gen(args.seed) if args.slot_dropout > 0 else None
    for ep in range(args.epochs):
        model.train(); losses = []; t_ep = time.perf_counter()
        for _ in range(args.steps):
            H, T, y, _ = make_batch(R, train_pids, rng, args.batch)
            hn = torch.from_numpy(normalizer.transform(H)).float().to(device)
            tn = torch.from_numpy(normalizer.transform(T)).float().to(device)
            yt = torch.from_numpy(y).float().to(device)
            kw = to_kw(args.batch, device, tn)
            if sd_gen is not None:
                ftc.apply_slot_dropout(kw, args.slot_dropout, sd_gen)
            if args.grad_accum == 1:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model.forward_replay(history_features_norm=hn, **kw)
                    loss = bce(out["anomaly_logit"].squeeze(-1), yt)
                opt.zero_grad(set_to_none=True); loss.backward()
            else:
                opt.zero_grad(set_to_none=True); loss = ftc.accum_backward(model, bce, hn, kw, yt, args.grad_accum)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            losses.append(loss.item())
        t_tr = time.perf_counter() - t_ep; t_ev = time.perf_counter()
        st = {}
        a_r, a_z, fd, rc = evaluate(model, normalizer, device, evalset, st)
        print(f"[ep {ep}] loss={np.mean(losses):.4f} AUROC(real)={a_r:.4f} AUROC(zeroed)={a_z:.4f} "
              f"H1_gap={a_r-a_z:+.4f} FAR_dip={fd:.3f} recall={rc:.3f}{ftc.bce_suffix(rep, st)}", flush=True)
        run.log_epoch(ep, t_tr, time.perf_counter() - t_ev, args.steps, loss=float(np.mean(losses)),
                      auroc_real=a_r, auroc_zeroed=a_z, h1_gap=a_r - a_z, far_dip=fd, recall=rc, **st)

    torch.save({"model": model.state_dict(), "arch": rep["arch"]}, args.out_ckpt)
    print(f"saved -> {args.out_ckpt}", flush=True)
    sac = ftc.safe_sac_diag(model, evalset[0][0], evalset[0][1], normalizer, device, to_kw)
    run.finish(model, args.out_ckpt, sac=sac)
    print("→ AUROC(real)≫AUROC(zeroed) 지속 + FAR_dip 낮음 이면: 개인 과거로 '지속적 조기저하'를 잡고 회복된 일시딥엔 안 터짐 = 목표 달성.", flush=True)


if __name__ == "__main__":
    main()
