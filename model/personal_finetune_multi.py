"""ONE model for both deterioration tasks (paper-2, 2026-10-27): trained once on the decline and absolute
generators mixed, then tested on both (and on the real-watch benchmark).

User: "통합 모델로 해야지 한번에 학습한다음 3개 다 시험봐야지" / person task dropped ("사람 식별은 빼"): at
inference the system always reads the history of the same person from the DB, so telling persons apart is
not a deployment question.

Label (one anomaly head, the deployed score): 1 = deterioration relative to this person (decline: gradual drop
into today; absolute: walk missing / prolonged inactivity / activity drop / routine time shift today); 0 = normal
or a benign change (recovered dip, more-active spell/day, reshuffled day). The two label definitions agree.

Data budget = the single-task trainers' exactly: per epoch ``--dec-steps`` decline batches and ``--abs-steps``
absolute batches (defaults 250 / 50 over 18 epochs = 4500 / 900 batches of 4, as personal_finetune_decline
18x250 and personal_finetune2 6x150), in a seeded random order. Same optimiser / warmup + cosine / clip /
bf16 autocast as the single-task trainers. Each task's eval set is built exactly as its own trainer (and
eval_history_suite) builds it: a fresh ``ftc.eval_rng(args)`` per task.

Outputs: the checkpoint and summary of the run (tag ``multi_...``) plus, with ``--views``, one per-task view of
the summary (``decline_...json`` / ``absolute_...json``: that task's metrics as ``final`` / ``epochs``, the rest
shared) and a symlink of the checkpoint under the same per-task tag, so eval_history_suite (trainer cross-check),
watch_hard_benchmark and scripts/aggregate_compact.py read the unified model through the per-task tags.
"""
import argparse, copy, json, math, os, time

import numpy as np
import torch

import ft_common as ftc
import personal_finetune2 as pf2
import personal_finetune_decline as pfd
from src.data.normalization import FeatureNormalizer

TASKS = ("decline", "absolute")
FAR = {"decline": "far_dip", "absolute": "benign_far"}


def view_path(path: str, task: str) -> str:
    d, b = os.path.split(path)
    if not b.startswith("multi_"):
        raise SystemExit(f"--views needs output names starting with 'multi_' (got {b})")
    return os.path.join(d, task + b[len("multi"):])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="./data/stage5_full_v7.pt")
    ap.add_argument("--pool", default="./data/synth_routine/real_state_pools.npz")
    ap.add_argument("--normalizer-path", default="/data/ckpt/normalizer.pkl")
    ap.add_argument("--out-ckpt", required=True)
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--dec-steps", type=int, default=250); ap.add_argument("--abs-steps", type=int, default=50)
    ap.add_argument("--dec-eval-batches", type=int, default=64); ap.add_argument("--abs-eval-batches", type=int, default=48)
    ap.add_argument("--batch", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--n-train-persons", type=int, default=4000); ap.add_argument("--n-eval-persons", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reset-history", action="store_true")
    ap.add_argument("--views", action="store_true", help="also write the per-task summary views + checkpoint symlinks")
    ftc.add_arch_args(ap)
    args = ap.parse_args()
    args.steps = args.dec_steps + args.abs_steps            # per epoch (RunLog: s/step = train time / epochs*steps)
    if args.grad_accum != 1 or args.slot_dropout > 0:
        raise SystemExit("personal_finetune_multi: --grad-accum / --slot-dropout are not supported")
    ftc.validate_args(args)
    ftc.check_writable(args.out_ckpt, min_free_gb=2.5)
    if args.summary_json:
        ftc.check_writable(args.summary_json)
    ftc.seed_all(args.seed)

    device = torch.device("cuda")
    R = np.load(args.pool)["X_all"].astype(np.float32); R = R[~np.isnan(R).any(axis=1)]
    train_pids = np.arange(0, args.n_train_persons)
    eval_pids = ftc.eval_pids(args)
    print(f"pool R={R.shape} train={len(train_pids)} eval={len(eval_pids)} (disjoint){ftc.split_note(args)}", flush=True)

    model, rep = ftc.setup_model(args, device, pfd.reinit)    # pfd.reinit == pf2.reinit (same function body)
    normalizer = FeatureNormalizer.load(args.normalizer_path)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.epochs * args.steps; warm = max(50, total // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda st: st / warm if st < warm else 0.5 * (1 + math.cos(math.pi * (st - warm) / max(total - warm, 1))))
    bce = torch.nn.BCEWithLogitsLoss()

    evalsets = {}
    erng = ftc.eval_rng(args)
    evalsets["decline"] = [pfd.make_batch(R, eval_pids, erng, args.batch) for _ in range(args.dec_eval_batches)]
    erng = ftc.eval_rng(args)
    evalsets["absolute"] = [pf2.make_batch(R, eval_pids, erng, 0, args.batch) for _ in range(args.abs_eval_batches)]
    evaluate = {"decline": pfd.evaluate, "absolute": pf2.evaluate}

    def eval_all():
        out = {}
        for t in TASKS:
            st = {}
            a_r, a_z, far, rc = evaluate[t](model, normalizer, device, evalsets[t], st)
            out[t] = {"auroc_real": a_r, "auroc_zeroed": a_z, "h1_gap": a_r - a_z, FAR[t]: far, "recall": rc, **st}
        return out

    def flat(m: dict, loss=None) -> dict:
        """Top level = mean over the two tasks (finiteness checks / a glance); per task under '<task>_<key>'."""
        f = {k: float(np.mean([m[t][k] for t in TASKS])) for k in ("auroc_real", "auroc_zeroed", "h1_gap", "recall", "bce_real")}
        for t in TASKS:
            f.update({f"{t}_{k}": v for k, v in m[t].items()})
        if loss is not None:
            f.update(loss)
        return f

    def line(m):
        return "  ".join(f"{t}: AUROC(real)={m[t]['auroc_real']:.4f} AUROC(zeroed)={m[t]['auroc_zeroed']:.4f} "
                         f"{FAR[t]}={m[t][FAR[t]]:.3f} recall={m[t]['recall']:.3f} bce={m[t]['bce_real']:.4f}" for t in TASKS)

    run = ftc.RunLog("multi", args, rep, device)
    m = eval_all()
    print(f"[init] {line(m)}", flush=True)
    run.log_init(**flat(m))
    per_task_epochs = {t: [] for t in TASKS}

    rng = np.random.default_rng(args.seed + 1)            # training batches
    order_rng = np.random.default_rng(args.seed + 2)      # interleaving order
    for ep in range(args.epochs):
        model.train(); losses = {t: [] for t in TASKS}; t_ep = time.perf_counter()
        order = np.array(["decline"] * args.dec_steps + ["absolute"] * args.abs_steps)
        order_rng.shuffle(order)
        for t in order:
            if t == "decline":
                H, T, y, _ = pfd.make_batch(R, train_pids, rng, args.batch)
            else:
                H, T, y, _ = pf2.make_batch(R, train_pids, rng, 0, args.batch)
            hn = torch.from_numpy(normalizer.transform(H)).float().to(device)
            tn = torch.from_numpy(normalizer.transform(T)).float().to(device)
            yt = torch.from_numpy(y).float().to(device)
            kw = pfd.to_kw(args.batch, device, tn)          # identical to pf2.to_kw (same constants)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model.forward_replay(history_features_norm=hn, **kw)
                loss = bce(out["anomaly_logit"].squeeze(-1), yt)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            losses[str(t)].append(loss.item())
        t_tr = time.perf_counter() - t_ep; t_ev = time.perf_counter()
        m = eval_all()
        lo = {"loss": float(np.mean(losses["decline"] + losses["absolute"])),
              "loss_decline": float(np.mean(losses["decline"])), "loss_absolute": float(np.mean(losses["absolute"]))}
        print(f"[ep {ep}] loss={lo['loss']:.4f} (decline {lo['loss_decline']:.4f}, absolute {lo['loss_absolute']:.4f})  {line(m)}",
              flush=True)
        ev_s = time.perf_counter() - t_ev
        run.log_epoch(ep, t_tr, ev_s, args.steps, **flat(m, lo))
        for t in TASKS:
            per_task_epochs[t].append({"epoch": ep, "train_s": t_tr, "eval_s": ev_s, "s_per_step": t_tr / args.steps,
                                       "loss": lo[f"loss_{t}"], **m[t]})

    torch.save({"model": model.state_dict(), "arch": rep["arch"]}, args.out_ckpt)
    print(f"saved -> {args.out_ckpt}", flush=True)
    sac = ftc.safe_sac_diag(model, evalsets["decline"][0][0], evalsets["decline"][0][1], normalizer, device, pfd.to_kw)
    payload = run.finish(model, args.out_ckpt, sac=sac, extra={"multi_tasks": list(TASKS)})

    if args.views:
        if not args.summary_json:
            raise SystemExit("--views needs --summary-json")
        for t in TASKS:
            v = copy.deepcopy(payload)
            v.update(task=t, epochs=per_task_epochs[t], final=per_task_epochs[t][-1],
                     init={k[len(t) + 1:]: val for k, val in payload["init"].items() if k.startswith(t + "_")},
                     view_of=os.path.abspath(args.summary_json), trained_on=list(TASKS))
            vp = view_path(args.summary_json, t)
            ftc.write_summary(vp, v)
            ck = view_path(args.out_ckpt, t)
            if os.path.lexists(ck):
                os.remove(ck)
            os.symlink(os.path.basename(args.out_ckpt), ck)
            print(f"view [{t}] -> {vp} (ckpt link {ck})", flush=True)


if __name__ == "__main__":
    main()
