"""Stage 6 — VitalGuard (HR module) supervised pretraining.

★ Spec §10.4: loss × valid_mask, division-by-zero defended via clamp_min(1.0).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader

from src.data.collate import collate_vitalguard
from src.data.datasets import MHEALTHDataset, PPGDaLiADataset, WESADDataset
from src.models.vitalguard import VitalGuard
from src.training.utils import autocast_bf16, build_optimizer, build_scheduler, load_yaml, save_checkpoint


def main(args):
    cfg = load_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = ConcatDataset([PPGDaLiADataset(root="/data/ppgdalia/PPG_FieldStudy", n=args.synthetic_n), WESADDataset(root="/data/wesad/WESAD", n=args.synthetic_n), MHEALTHDataset(root="/data/mhealth/MHEALTHDATASET", n=args.synthetic_n)])
    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate_vitalguard, num_workers=4, pin_memory=True)

    model = nn.DataParallel(VitalGuard().to(device)) if torch.cuda.device_count() > 1 else VitalGuard().to(device)
    opt = build_optimizer(model, cfg["optimizer"])
    sched = build_scheduler(opt, cfg["scheduler"], total_steps=max(len(dl), 1) * cfg["epochs"])

    w_residual = float(cfg["losses"].get("hr_residual_mse", 1.0))
    w_trend = float(cfg["losses"].get("hr_trend_bce", 0.5))
    w_context = float(cfg["losses"].get("hr_context_bce", 0.5))

    for epoch in range(cfg["epochs"]):
        for batch in dl:
            vf = batch["vital_features"].to(device)
            hrv = batch["hrv_features"].to(device)
            hrv_mask = batch["hrv_mask"].to(device)
            hr_mask = batch["hr_mask"].to(device)
            wear = batch["wear_flag"].to(device)

            target_z = batch["target_hr_residual_z"].to(device)
            target_trend = batch["target_hr_trend"].to(device)
            target_context = batch["target_hr_context"].to(device)

            with autocast_bf16(cfg.get("amp") == "bf16"):
                out = model(vf, hrv, hrv_mask, hr_mask, wear)
            # ★ 5th-pass: BCEWithLogits for stability under bf16. The model now
            # exposes logits alongside probabilities (vitalguard.py change).
            residual = out["hr_residual_z"].float()
            trend_logit = out["hr_trend_logit"].float()
            context_logit = out["hr_context_logit"].float()
            valid = out["valid_mask"].float()
            denom = valid.sum().clamp_min(1.0)
            loss_residual = (F.mse_loss(residual, target_z, reduction="none") * valid).sum() / denom
            loss_trend = (
                F.binary_cross_entropy_with_logits(trend_logit, target_trend, reduction="none") * valid
            ).sum() / denom
            loss_context = (
                F.binary_cross_entropy_with_logits(context_logit, target_context, reduction="none") * valid
            ).sum() / denom
            loss = w_residual * loss_residual + w_trend * loss_trend + w_context * loss_context

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        print(f"[stage6] epoch={epoch} loss={loss.item():.4f}")

    save_checkpoint(model.module if hasattr(model, "module") else model, Path(args.ckpt_dir) / "stage6_vitalguard.pt", extras={"config": cfg})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/training/stage6_vitalguard.yaml")
    p.add_argument("--ckpt-dir", default="ckpt")
    p.add_argument("--synthetic-n", type=int, default=256)
    main(p.parse_args())
