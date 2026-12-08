"""Full-444M-model backbone benchmark.

Trains the REAL SISARoutineGuard (444M) via the actual Stage-5 loop (reused verbatim),
FROM SCRATCH, for the env-selected backbone (RG_BACKBONE=sisa | transformer).
Fair full-model head-to-head: same model/data/training, only the backbone (SSM gate on/off) differs.
Metric = best validation loss (what v7 optimised).
"""
import argparse, json, os, time
import torch
from torch.utils.data import DataLoader, random_split

from src.data.collate import collate_arwise_replay
from src.data.datasets import ArWISEReplayDataset
from src.data.normalization import FeatureNormalizer
from src.models.full_model import SISARoutineGuard
from src.training.utils import build_optimizer, build_scheduler, load_yaml
from src.training.stage5_synthetic import run_one_epoch          # ← exact Stage-5 epoch logic


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/training/stage5_synthetic.yaml")
    ap.add_argument("--normalizer-path", default="/data/ckpt/normalizer.pkl")
    ap.add_argument("--synthetic-n", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=0)             # 0 = use cfg
    ap.add_argument("--batch", type=int, default=0)              # 0 = use cfg
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    bb = os.environ.get("RG_BACKBONE", "sisa")
    torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    cfg = load_yaml(args.config)
    if args.epochs:
        cfg["epochs"] = args.epochs
    if args.batch:
        cfg["batch_size"] = args.batch
    cfg["seed"] = args.seed                                      # varies anomaly injection per seed
    device = torch.device("cuda")
    normalizer = FeatureNormalizer.load(args.normalizer_path)

    full_ds = ArWISEReplayDataset(n_samples=args.synthetic_n)
    n_val = max(int(0.2 * len(full_ds)), 8); n_tr = len(full_ds) - n_val
    tr_ds, va_ds = random_split(full_ds, [n_tr, n_val], generator=torch.Generator().manual_seed(42))
    tr = DataLoader(tr_ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate_arwise_replay)
    va = DataLoader(va_ds, batch_size=cfg["batch_size"], shuffle=False, collate_fn=collate_arwise_replay)

    model = SISARoutineGuard().to(device)                        # backbone chosen by RG_BACKBONE env
    npar = sum(p.numel() for p in model.parameters())
    print(f"[{bb}] params={npar:,} ({npar/1e6:.1f}M) train={n_tr} val={n_val} bs={cfg['batch_size']} ep={cfg['epochs']}", flush=True)

    opt = build_optimizer(model, cfg["optimizer"])
    sched = build_scheduler(opt, cfg["scheduler"], total_steps=max(len(tr), 1) * cfg["epochs"])
    w_anom = float(cfg["losses"].get("anomaly_bce", 1.0)); w_reason = float(cfg["losses"].get("reason_multi_bce", 1.0))
    rcw = cfg.get("losses", {}).get("reason_class_weights", [1., 1., 1., 1.]); w_conf = float(cfg["losses"].get("confidence_mse", 0.3))
    seed_base = int(cfg.get("seed", 42))

    best, best_ep, sc, hist, t0 = float("inf"), -1, 0, [], time.time()
    for ep in range(cfg["epochs"]):
        trst = run_one_epoch(model, tr, normalizer, w_anom, w_reason, w_conf, rcw, opt, sched, cfg, device, sc, seed_base, True)
        sc = trst["step_counter"]
        with torch.no_grad():
            vast = run_one_epoch(model, va, normalizer, w_anom, w_reason, w_conf, rcw, opt, sched, cfg, device, 0, seed_base, False)
        hist.append({"epoch": ep, "val_loss": vast["loss"], "val_anom": vast["anom"], "val_reason": vast["reason"]})
        if vast["loss"] < best: best, best_ep = vast["loss"], ep
        print(f"[{bb}] ep={ep} train={trst['loss']:.4f} val={vast['loss']:.4f} "
              f"(anom={vast['anom']:.3f} reason={vast['reason']:.3f}) best={best:.4f}", flush=True)
    ttime = time.time() - t0
    print(f"[{bb}] DONE best_val={best:.4f}@ep{best_ep} params={npar/1e6:.1f}M time={ttime:.0f}s", flush=True)
    if args.out:
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        json.dump({"backbone": bb, "params": int(npar), "best_val_loss": best, "best_epoch": best_ep,
                   "train_time_sec": round(ttime, 1), "history": hist}, open(args.out, "w"), indent=2)
        print(f"[{bb}] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
