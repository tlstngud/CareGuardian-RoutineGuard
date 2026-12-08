"""Stage 5 — full model fine-tuning with synthetic anomaly injection.

★ v5: train/val split (80/20) + best-val-loss ckpt saving (early stopping).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split

from src.data.collate import collate_arwise_replay
from src.data.datasets import ArWISEReplayDataset
from src.data.normalization import FeatureNormalizer
from src.data.synthetic_anomaly import (
    ANOMALY_RATIO,
    inject_activity_drop,
    inject_prolonged_inactivity,
    inject_routine_time_shift,
    inject_walk_missing,
)
from src.models.full_model import SISARoutineGuard
from src.training.utils import (
    autocast_bf16,
    build_optimizer,
    build_scheduler,
    load_checkpoint,
    load_yaml,
    save_checkpoint,
)


REASON_NAMES = ["walk_missing", "prolonged_inactivity", "routine_time_shift", "activity_drop"]


def _maybe_inject(
    history: np.ndarray,
    today: np.ndarray,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    if rng is None:
        rng = np.random.default_rng()
    if float(rng.random()) >= ANOMALY_RATIO:
        return history, today, {"anomaly": 0.0, "reason": [0.0] * 4, "scenario": "normal"}
    scenario = REASON_NAMES[int(rng.integers(0, len(REASON_NAMES)))]
    reason_vec = [0.0] * 4
    reason_vec[REASON_NAMES.index(scenario)] = 1.0
    if scenario == "walk_missing":
        today[1] = inject_walk_missing(today[1])
    elif scenario == "prolonged_inactivity":
        today[1] = inject_prolonged_inactivity(today[1])
    elif scenario == "routine_time_shift":
        history, today = inject_routine_time_shift(history, today)
    elif scenario == "activity_drop":
        today[1] = inject_activity_drop(today[1])
    return history, today, {"anomaly": 1.0, "reason": reason_vec, "scenario": scenario}


def run_one_epoch(model, dl, normalizer, w_anom, w_reason, w_conf, reason_class_weights, opt, sched, cfg, device,
                  step_counter_start, seed_base, train: bool):
    if train:
        model.train()
    else:
        model.eval()

    losses = []
    losses_anom, losses_reason, losses_conf = [], [], []
    step_counter = step_counter_start

    for batch in dl:
        B = batch["history_minutes"].size(0)
        hist_np = batch["history_minutes"].numpy()
        today_np = batch["today_minutes"].numpy()
        anomaly_target = []
        reason_target = []
        for i in range(B):
            # Val uses different seed offset to avoid label leakage
            offset = 0 if train else 7_000_000
            rng = np.random.default_rng(seed_base + offset + step_counter * 1024 + i)
            hist_np[i], today_np[i], lbl = _maybe_inject(hist_np[i], today_np[i], rng=rng)
            anomaly_target.append(lbl["anomaly"])
            reason_target.append(lbl["reason"])
        step_counter += 1
        anomaly_target = torch.tensor(anomaly_target, dtype=torch.float32, device=device).unsqueeze(-1)
        reason_target = torch.tensor(reason_target, dtype=torch.float32, device=device)

        hist_norm = torch.from_numpy(normalizer.transform(hist_np)).float().to(device)
        today_norm = torch.from_numpy(normalizer.transform(today_np)).float().to(device)

        with torch.set_grad_enabled(train):
            with autocast_bf16(cfg.get("amp") == "bf16"):
                out = model.forward_replay(
                    history_features_norm=hist_norm,
                    today_features_norm=today_norm,
                    day_offset=batch["day_offset"].to(device),
                    slot_pos=batch["slot_pos"].to(device),
                    day_type=batch["day_type"].to(device),
                    history_mask=batch["history_mask"].to(device),
                    today_mask=batch["today_mask"].to(device),
                )
            anomaly_logit = out["anomaly_logit"].float()
            reason_logit = out["reason_logit"].float()
            anomaly_p = out["anomaly_score"].float()
            conf_p = out["confidence"].float()
            loss_anom = F.binary_cross_entropy_with_logits(anomaly_logit, anomaly_target)
            # Per-class pos_weight to fix activity_drop regression (index 3)
            reason_pos_weight = torch.tensor(reason_class_weights, dtype=torch.float32, device=device)
            loss_reason = F.binary_cross_entropy_with_logits(reason_logit, reason_target, pos_weight=reason_pos_weight)
            conf_target = 1.0 - (anomaly_p.detach() - anomaly_target).abs()
            loss_conf = F.mse_loss(conf_p, conf_target)
            loss = w_anom * loss_anom + w_reason * loss_reason + w_conf * loss_conf

        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

        losses.append(loss.item())
        losses_anom.append(loss_anom.item())
        losses_reason.append(loss_reason.item())
        losses_conf.append(loss_conf.item())

    return {
        "loss": float(np.mean(losses)),
        "anom": float(np.mean(losses_anom)),
        "reason": float(np.mean(losses_reason)),
        "conf": float(np.mean(losses_conf)),
        "step_counter": step_counter,
    }


def main(args):
    cfg = load_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    normalizer = FeatureNormalizer.load(args.normalizer_path)

    # ★ Train/val split (80/20)
    full_ds = ArWISEReplayDataset(n_samples=args.synthetic_n)
    n_total = len(full_ds)
    n_val = max(int(0.2 * n_total), 8)
    n_train = n_total - n_val
    train_ds, val_ds = random_split(full_ds, [n_train, n_val],
                                     generator=torch.Generator().manual_seed(42))
    train_dl = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                          collate_fn=collate_arwise_replay)
    val_dl = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                        collate_fn=collate_arwise_replay)
    print(f"[stage5] train={n_train} / val={n_val} samples", flush=True)

    model = SISARoutineGuard().to(device)
    init_ckpts = getattr(args, "init_ckpts", None) or {}
    for tier, path in init_ckpts.items():
        if path and Path(path).exists():
            load_checkpoint(getattr(model, tier), path, strict=False)

    opt = build_optimizer(model, cfg["optimizer"])
    sched = build_scheduler(opt, cfg["scheduler"], total_steps=max(len(train_dl), 1) * cfg["epochs"])

    w_anom = float(cfg["losses"].get("anomaly_bce", 1.0))
    w_reason = float(cfg["losses"].get("reason_multi_bce", 1.0))
    reason_class_weights = cfg.get("losses", {}).get("reason_class_weights", [1.0, 1.0, 1.0, 1.0])
    w_conf = float(cfg["losses"].get("confidence_mse", 0.3))
    seed_base = int(cfg.get("seed", 42))

    best_val = float("inf")
    patience_counter = 0
    patience = int(cfg.get("patience", 8))
    step_counter = 0

    for epoch in range(cfg["epochs"]):
        train_stats = run_one_epoch(model, train_dl, normalizer, w_anom, w_reason, w_conf, reason_class_weights,
                                     opt, sched, cfg, device, step_counter, seed_base, train=True)
        step_counter = train_stats["step_counter"]
        with torch.no_grad():
            val_stats = run_one_epoch(model, val_dl, normalizer, w_anom, w_reason, w_conf, reason_class_weights,
                                       opt, sched, cfg, device, 0, seed_base, train=False)

        # save best
        improved = ""
        if val_stats["loss"] < best_val:
            best_val = val_stats["loss"]
            patience_counter = 0
            save_checkpoint(model, Path(args.ckpt_dir) / "stage5_full.pt", extras={"config": cfg, "epoch": epoch, "val_loss": best_val})
            improved = "  ✓ best"
        else:
            patience_counter += 1

        print(f"[stage5] epoch={epoch} train_loss={train_stats['loss']:.4f} val_loss={val_stats['loss']:.4f} "
              f"(anom={val_stats['anom']:.3f} reason={val_stats['reason']:.3f}) best_val={best_val:.4f}{improved}",
              flush=True)

        if patience_counter >= patience:
            print(f"[stage5] early stopping at epoch {epoch} (patience={patience})", flush=True)
            break

    print(f"[stage5] DONE — best_val={best_val:.4f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/training/stage5_synthetic.yaml")
    p.add_argument("--normalizer-path", default="ckpt/normalizer.pkl")
    p.add_argument("--ckpt-dir", default="ckpt")
    p.add_argument("--synthetic-n", type=int, default=512)
    args = p.parse_args()
    args.init_ckpts = {
        "patch_encoder": "ckpt/stage1_patch.pt",
        "minute_encoder": "ckpt/stage2_minute.pt",
        "feature_adapter": "ckpt/stage2_adapter.pt",
        "hourslot_encoder": "ckpt/stage3_hourslot.pt",
        "history_encoder": "ckpt/stage4_history.pt",
        "query_refiner": "ckpt/stage4_refiner.pt",
    }
    main(args)
