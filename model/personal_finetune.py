"""STEP B: fine-tune the real 444M so it LEARNS to use the personal history.

Data forces history-use: many distinct 'persons' = the real 118k feature pool (real_state_pools
X_all) + a person-specific shift delta_p (~PS*featurestd). A sample:
  history = R[..]+delta_p           (person p's baseline routine)
  today   = NORMAL  R[..]+delta_p   (matches p)        label 0
          = ANOMALY R[..]+delta_q   (a DIFFERENT person q) label 1
delta ~ 0.6 sigma => today is absolutely normal-looking; only comparison to THIS person's history
separates the classes. TRAIN and EVAL persons are DISJOINT => the model must learn the general
"does today match this person's baseline" skill (cold-start), not memorise persons.

Init from v7 (which ignores history, ~0.5 here). If AUROC climbs 0.5->high and real!=zeroed-history
=> personalization has emerged in the REAL 444M.
"""
import argparse, math, time
import numpy as np
import torch
from scipy.stats import rankdata

import ft_common as ftc
from src.data.normalization import FeatureNormalizer
from src.models.full_model import SISARoutineGuard  # noqa: F401 (kept for importers)

FD = 12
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
    """Fresh init of a submodule (kills v7's 'ignore-history' prior). Norms→1/0, weights→N(0,.02), biases→0."""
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
        if p.dim() >= 2:
            torch.nn.init.normal_(p, std=0.02)
        else:
            torch.nn.init.zeros_(p)


def shift(pid, s, PS, salt):
    return (np.random.default_rng(salt * 1_000_003 + pid).normal(0, PS, FD).astype(np.float32)) * s


def make_batch(R, s, pids, rng, PS, salt, bs, eval_pure=False):
    H = np.empty((bs, 90, 60, FD), np.float32); T = np.empty((bs, 3, 60, FD), np.float32); y = np.empty(bs, np.float32)
    N = R.shape[0]
    for i in range(bs):
        p = int(rng.choice(pids)); dp = shift(p, s, PS, salt)
        H[i] = R[rng.integers(0, N, 90 * 60)].reshape(90, 60, FD) + dp
        anom = rng.random() < 0.5
        if anom:
            q = int(rng.choice(pids))
            while q == p:
                q = int(rng.choice(pids))
            dq = shift(q, s, PS, salt)
            T[i] = R[rng.integers(0, N, 180)].reshape(3, 60, FD) + dq; y[i] = 1.0
        else:
            T[i] = R[rng.integers(0, N, 180)].reshape(3, 60, FD) + dp; y[i] = 0.0
    return H, T, y


def to_kw(bs, device, batch_norm_today):
    return dict(today_features_norm=batch_norm_today,
                day_offset=torch.from_numpy(np.tile(DAY_OFFSET, (bs, 1))).to(device),
                slot_pos=torch.from_numpy(np.tile(SLOT_POS, (bs, 1))).to(device),
                day_type=torch.from_numpy(np.tile(DAY_TYPE, (bs, 1))).to(device),
                history_mask=torch.from_numpy(np.tile(HMASK, (bs, 1))).to(device),
                today_mask=torch.from_numpy(np.tile(TMASK, (bs, 1, 1))).to(device))


@torch.no_grad()
def eval_auroc(model, normalizer, device, evalset, stats=None):
    """Returns (AUROC real, AUROC zeroed, corr); ``stats`` (a dict) also gets bce_real =
    mean BCEWithLogits of the real-history logits over the eval set."""
    model.eval(); ys, sr, sz, lr = [], [], [], []
    for H, T, y in evalset:
        bs = H.shape[0]; ys.extend(y)
        hn = torch.from_numpy(normalizer.transform(H)).float()
        tn = torch.from_numpy(normalizer.transform(T)).float().to(device)
        kw = to_kw(bs, device, tn)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            o_r = model.forward_replay(history_features_norm=hn.to(device), **kw)
            o_z = model.forward_replay(history_features_norm=torch.zeros_like(hn).to(device), **kw)
        sr.append(o_r["anomaly_score"].float().squeeze(-1).cpu().numpy())
        sz.append(o_z["anomaly_score"].float().squeeze(-1).cpu().numpy())
        lr.append(o_r["anomaly_logit"].float().squeeze(-1).cpu().numpy())
    y = np.array(ys); sr = np.concatenate(sr); sz = np.concatenate(sz)
    if stats is not None:
        stats["bce_real"] = ftc.bce_logits(y, np.concatenate(lr))
    return auroc(y, sr), auroc(y, sz), float(np.corrcoef(sr, sz)[0, 1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="./data/stage5_full_v7.pt")
    ap.add_argument("--pool", default="./data/synth_routine/real_state_pools.npz")
    ap.add_argument("--normalizer-path", default="/data/ckpt/normalizer.pkl")
    ap.add_argument("--out-ckpt", default="/data/ckpt/stage5_personal_ft.pt")
    ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--batch", type=int, default=4); ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--PS", type=float, default=0.6)
    ap.add_argument("--n-train-persons", type=int, default=4000); ap.add_argument("--n-eval-persons", type=int, default=1000)
    ap.add_argument("--eval-batches", type=int, default=64); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reset-history", action="store_true")   # re-init history_encoder+query_refiner+heads
    ftc.add_arch_args(ap)
    args = ap.parse_args()
    ftc.validate_args(args)
    ftc.check_writable(args.out_ckpt, min_free_gb=2.5)
    if args.summary_json:
        ftc.check_writable(args.summary_json)
    ftc.seed_all(args.seed)

    device = torch.device("cuda")
    R = np.load(args.pool)["X_all"].astype(np.float32)
    R = R[~np.isnan(R).any(axis=1)]
    s = (R.std(0) + 1e-6).astype(np.float32)
    train_pids = np.arange(0, args.n_train_persons)
    eval_pids = ftc.eval_pids(args)   # DISJOINT; test: arange(n_train, n_train+n_eval) as before; val: next n_eval
    print(f"pool R={R.shape} train_persons={len(train_pids)} eval_persons={len(eval_pids)} (disjoint) PS={args.PS}"
          f"{ftc.split_note(args)}", flush=True)

    model, rep = ftc.setup_model(args, device, reinit)   # v7: SISARoutineGuard()+load+reinit(HE,QR,heads) as before
    if args.reset_history:
        print(ftc.reset_message(rep, "[reset-history] re-initialized history_encoder + query_refiner + heads (kept v7 feature extractors)",
                                "[reset-history] re-initialized {} (kept v7 feature extractors)"), flush=True)
    normalizer = FeatureNormalizer.load(args.normalizer_path)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.epochs * args.steps; warm = max(50, total // 20)                 # warmup avoids collapse
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: st / warm if st < warm else 0.5 * (1 + math.cos(math.pi * (st - warm) / max(total - warm, 1))))
    bce = torch.nn.BCEWithLogitsLoss()

    # fixed eval set on DISJOINT eval persons (salt=1 so shifts differ from train salt=0 too)
    erng = ftc.eval_rng(args)              # test: default_rng(9999) as before; val: default_rng(7777)
    evalset = [make_batch(R, s, eval_pids, erng, args.PS, 0, args.batch) for _ in range(args.eval_batches)]

    run = ftc.RunLog("person", args, rep, device)
    st = {}
    a_r, a_z, corr = eval_auroc(model, normalizer, device, evalset, st)
    print(f"[init v7] eval AUROC(real_hist)={a_r:.4f}  AUROC(zeroed)={a_z:.4f}  corr={corr:.3f}  "
          f"(개인화 전: ~0.5 & real==zeroed 예상){ftc.bce_suffix(rep, st)}", flush=True)
    run.log_init(auroc_real=a_r, auroc_zeroed=a_z, h1_gap=a_r - a_z, corr=corr, **st)

    rng = np.random.default_rng(args.seed + 1)
    sd_gen = ftc.make_slot_dropout_gen(args.seed) if args.slot_dropout > 0 else None
    for ep in range(args.epochs):
        model.train(); losses = []; t_ep = time.perf_counter()
        for _ in range(args.steps):
            H, T, y = make_batch(R, s, train_pids, rng, args.PS, 0, args.batch)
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
        a_r, a_z, corr = eval_auroc(model, normalizer, device, evalset, st)
        print(f"[ep {ep}] loss={np.mean(losses):.4f}  eval AUROC(real)={a_r:.4f}  AUROC(zeroed)={a_z:.4f}  "
              f"corr={corr:.3f}  H1_gap={a_r-a_z:+.4f}{ftc.bce_suffix(rep, st)}", flush=True)
        run.log_epoch(ep, t_tr, time.perf_counter() - t_ev, args.steps, loss=float(np.mean(losses)),
                      auroc_real=a_r, auroc_zeroed=a_z, h1_gap=a_r - a_z, corr=corr, **st)

    torch.save({"model": model.state_dict(), "arch": rep["arch"]}, args.out_ckpt)
    print(f"saved fine-tuned -> {args.out_ckpt}", flush=True)
    sac = ftc.safe_sac_diag(model, evalset[0][0], evalset[0][1], normalizer, device, to_kw)
    run.finish(model, args.out_ckpt, sac=sac)
    print("→ AUROC(real)가 0.5→↑ 이고 real≠zeroed(H1_gap>0)면 개인화가 실제 444M에 emerge한 것.", flush=True)


if __name__ == "__main__":
    main()
