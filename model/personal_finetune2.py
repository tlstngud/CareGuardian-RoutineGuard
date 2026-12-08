"""STEP B (corrected framing): make the real 444M detect HEALTH-RELEVANT personalized
deviations — NOT person-identity. Anomaly = a clinical DETERIORATION relative to THIS elder's
baseline (activity loss / walk missing / prolonged inactivity / routine time-shift); BENIGN
novelty (a healthy DIFFERENT day — more active / reshuffled) must NOT fire.

Persons have DIVERSE activity baselines (a_p) so absolute activity is ambiguous ⇒ the model must
compare today to the person's own history. today ∈ {normal(0), health-deviation(1), benign(0)}.
Reset history-path + warmup (the proven recipe). Reports AUROC, benign false-alarm rate, and H1
(real vs zeroed history).
"""
import argparse, math, time
import numpy as np
import torch
from scipy.stats import rankdata

import ft_common as ftc
from src.data.normalization import FeatureNormalizer
from src.data.synthetic_anomaly import (inject_walk_missing, inject_prolonged_inactivity,
                                        inject_activity_drop, inject_routine_time_shift)
from src.models.full_model import SISARoutineGuard  # noqa: F401 (kept for importers)

FD = 12
ACT = np.array([3, 4, 5, 7, 8, 9, 11])   # activity-carrying features
STILL = 10
DAY_OFFSET = np.repeat(np.arange(30, dtype=np.int64), 3)
SLOT_POS = np.tile(np.array([0, 1, 2], dtype=np.int64), 30)
DAY_TYPE = ((0 - (30 - DAY_OFFSET)) % 7).astype(np.int64)
HMASK = np.ones(90, np.float32); TMASK = np.ones((3, 60), np.float32)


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
            if getattr(m, "weight", None) is not None:
                torch.nn.init.ones_(m.weight); norm_ids.add(id(m.weight))
            if getattr(m, "bias", None) is not None:
                torch.nn.init.zeros_(m.bias); norm_ids.add(id(m.bias))
    for p in module.parameters():
        if id(p) in norm_ids:
            continue
        torch.nn.init.normal_(p, std=0.02) if p.dim() >= 2 else torch.nn.init.zeros_(p)


def person_minutes(R, a, rng, n):
    x = R[rng.integers(0, R.shape[0], n)].copy()
    x[:, ACT] *= a                                       # person activity level
    x[:, STILL] = np.clip(x[:, STILL] / max(a, 0.3), 0.0, 1.0)
    return x.astype(np.float32)


def make_batch(R, pids, rng, salt, bs, subtle=False):
    """label 1 = health deterioration; 0 = normal OR benign-novelty (hard negative).
    subtle=True: deviation = a moderate RELATIVE drop (stays within population-normal for high-baseline
    persons) ⇒ only detectable vs THIS person's history ⇒ isolates where personalization matters."""
    H = np.empty((bs, 90, 60, FD), np.float32); T = np.empty((bs, 3, 60, FD), np.float32)
    y = np.empty(bs, np.float32); kind = np.empty(bs, np.int64)   # 0 normal,1 dev,2 benign
    for i in range(bs):
        p = int(rng.choice(pids))
        a = 0.5 + (np.random.default_rng(salt * 100_003 + p).random()) * 1.1   # a_p in [0.5,1.6], per-person
        H[i] = person_minutes(R, a, rng, 90 * 60).reshape(90, 60, FD)
        t = person_minutes(R, a, rng, 180).reshape(3, 60, FD)
        u = rng.random()
        if u < 0.45:                                     # normal
            y[i], kind[i] = 0.0, 0
        elif u < 0.75:                                   # HEALTH deterioration (label 1)
            if subtle:                                   # moderate RELATIVE drop (needs baseline)
                t[1, :, ACT] *= rng.uniform(0.55, 0.75)
                t[1, :, STILL] = np.clip(t[1, :, STILL] * rng.uniform(1.2, 1.6), 0, 1)
            else:
                sc = int(rng.integers(0, 4))
                if sc == 0: t[1] = inject_walk_missing(t[1])
                elif sc == 1: t[1] = inject_prolonged_inactivity(t[1])
                elif sc == 2: t[1] = inject_activity_drop(t[1])
                else: _, t = inject_routine_time_shift(H[i], t)
            y[i], kind[i] = 1.0, 1
        else:                                            # BENIGN novelty (label 0, hard negative)
            if rng.random() < 0.5:                       # a MORE-active healthy day
                t[1, :, ACT] *= rng.uniform(1.4, 2.2); t[1, :, STILL] *= rng.uniform(0.3, 0.7)
            else:                                        # reshuffled minutes (same content, healthy)
                t[1] = t[1][rng.permutation(60)]
            y[i], kind[i] = 0.0, 2
        T[i] = t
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
    """Returns (AUROC real, AUROC zeroed, benign_FAR, recall); ``stats`` (a dict) also gets bce_real =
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
    tau = np.quantile(sr[k == 0], 0.90) if (k == 0).any() else 0.5      # 10% FAR on normal
    far_benign = float((sr[k == 2] >= tau).mean()) if (k == 2).any() else float("nan")
    recall = float((sr[k == 1] >= tau).mean()) if (k == 1).any() else float("nan")
    return a_r, a_z, far_benign, recall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="./data/stage5_full_v7.pt")
    ap.add_argument("--pool", default="./data/synth_routine/real_state_pools.npz")
    ap.add_argument("--normalizer-path", default="/data/ckpt/normalizer.pkl")
    ap.add_argument("--out-ckpt", default="/data/ckpt/stage5_health_ft.pt")
    ap.add_argument("--epochs", type=int, default=20); ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--batch", type=int, default=4); ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--n-train-persons", type=int, default=4000); ap.add_argument("--n-eval-persons", type=int, default=1000)
    ap.add_argument("--eval-batches", type=int, default=64); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reset-history", action="store_true")
    ap.add_argument("--subtle", action="store_true")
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
    eval_pids = ftc.eval_pids(args)   # DISJOINT; test: arange(n_train, n_train+n_eval) as before; val: next n_eval
    print(f"pool R={R.shape} train_persons={len(train_pids)} eval_persons={len(eval_pids)} (disjoint){ftc.split_note(args)}", flush=True)

    model, rep = ftc.setup_model(args, device, reinit)   # v7: SISARoutineGuard()+load+reinit(HE,QR,heads) as before
    if args.reset_history:
        print(ftc.reset_message(rep, "[reset-history] re-init history_encoder+query_refiner+heads"), flush=True)
    normalizer = FeatureNormalizer.load(args.normalizer_path)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.epochs * args.steps; warm = max(50, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: st / warm if st < warm else 0.5 * (1 + math.cos(math.pi * (st - warm) / max(total - warm, 1))))
    bce = torch.nn.BCEWithLogitsLoss()

    erng = ftc.eval_rng(args)              # test: default_rng(9999) as before; val: default_rng(7777)
    evalset = [make_batch(R, eval_pids, erng, 0, args.batch, subtle=args.subtle) for _ in range(args.eval_batches)]
    run = ftc.RunLog("absolute_subtle" if args.subtle else "absolute", args, rep, device)
    st = {}
    a_r, a_z, fb, rc = evaluate(model, normalizer, device, evalset, st)
    print(f"[init] AUROC(real)={a_r:.4f} AUROC(zeroed)={a_z:.4f} H1_gap={a_r-a_z:+.4f} benign_FAR={fb:.3f} recall={rc:.3f}"
          f"{ftc.bce_suffix(rep, st)}", flush=True)
    run.log_init(auroc_real=a_r, auroc_zeroed=a_z, h1_gap=a_r - a_z, benign_far=fb, recall=rc, **st)

    rng = np.random.default_rng(args.seed + 1)
    sd_gen = ftc.make_slot_dropout_gen(args.seed) if args.slot_dropout > 0 else None
    for ep in range(args.epochs):
        model.train(); losses = []; t_ep = time.perf_counter()
        for _ in range(args.steps):
            H, T, y, _ = make_batch(R, train_pids, rng, 0, args.batch, subtle=args.subtle)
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
        a_r, a_z, fb, rc = evaluate(model, normalizer, device, evalset, st)
        print(f"[ep {ep}] loss={np.mean(losses):.4f} AUROC(real)={a_r:.4f} AUROC(zeroed)={a_z:.4f} "
              f"H1_gap={a_r-a_z:+.4f} benign_FAR={fb:.3f} recall={rc:.3f}{ftc.bce_suffix(rep, st)}", flush=True)
        run.log_epoch(ep, t_tr, time.perf_counter() - t_ev, args.steps, loss=float(np.mean(losses)),
                      auroc_real=a_r, auroc_zeroed=a_z, h1_gap=a_r - a_z, benign_far=fb, recall=rc, **st)

    torch.save({"model": model.state_dict(), "arch": rep["arch"]}, args.out_ckpt)
    print(f"saved -> {args.out_ckpt}", flush=True)
    sac = ftc.safe_sac_diag(model, evalset[0][0], evalset[0][1], normalizer, device, to_kw)
    run.finish(model, args.out_ckpt, sac=sac)
    print("→ AUROC(real) 높고 benign_FAR 낮고 H1_gap>0 이면: 개인 기준선 대비 '건강 악화'를 잡고 benign엔 안 터짐 = 목표 달성.", flush=True)


if __name__ == "__main__":
    main()
