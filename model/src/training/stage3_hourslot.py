"""Stage 3 — HourSlotEncoder pretraining (slot context + cross-day contrastive)."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.datasets import ArWISEReplayDataset
from src.data.normalization import FeatureNormalizer
from src.models.feature_adapter import FeatureMinuteAdapter
from src.models.pretrain_heads import CrossDayContrastiveHead, SlotContextPredictionHead
from src.models.tiers.hourslot_encoder import HourSlotEncoder
from src.training.utils import autocast_bf16, build_optimizer, build_scheduler, load_yaml, save_checkpoint


def main(args):
    cfg = load_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = ArWISEReplayDataset(n_samples=args.synthetic_n)
    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True)

    # ★ Bug fix: FeatureAdapter was trained on NORMALIZED inputs in Stage 2.
    # Feeding raw history_minutes here breaks alignment. Load the normalizer.
    normalizer = FeatureNormalizer.load(args.normalizer)

    adapter = FeatureMinuteAdapter().to(device)
    if args.adapter_ckpt and Path(args.adapter_ckpt).exists():
        adapter.load_state_dict(torch.load(args.adapter_ckpt, map_location="cpu")["model"], strict=False)
    for p in adapter.parameters():
        p.requires_grad = False
    adapter.eval()

    hourslot = nn.DataParallel(HourSlotEncoder().to(device)) if torch.cuda.device_count() > 1 else HourSlotEncoder().to(device)
    head_ctx = SlotContextPredictionHead(d_model=(hourslot.module.out_dim if hasattr(hourslot, "module") else hourslot.out_dim)).to(device)
    head_contr = CrossDayContrastiveHead(d_model=(hourslot.module.out_dim if hasattr(hourslot, "module") else hourslot.out_dim)).to(device)

    opt = build_optimizer(nn.ModuleList([hourslot, head_ctx, head_contr]), cfg["optimizer"])
    sched = build_scheduler(opt, cfg["scheduler"], total_steps=max(len(dl), 1) * cfg["epochs"])

    w_ctx = float(cfg["losses"].get("slot_context", 1.0))
    w_contr = float(cfg["losses"].get("cross_day_contrastive", 0.3))

    for epoch in range(cfg["epochs"]):
        for batch in dl:
            # 90 history slots × 60 min × 12 features → flatten to (B*90, 60, 12)
            hist_raw = batch["history_minutes"].numpy()
            # ★ Normalize BEFORE FeatureAdapter (adapter was fit on normalized features).
            hist_norm = normalizer.transform(hist_raw)
            hist = torch.from_numpy(hist_norm).float().to(device)
            B = hist.size(0)
            flat = hist.reshape(B * 90, 60, 12)
            with torch.no_grad():
                me = adapter(flat.reshape(-1, 12)).view(B * 90, 60, -1)
            with autocast_bf16(cfg.get("amp") == "bf16"):
                slot_embed, _ = hourslot(me)
                slot_embed = slot_embed.view(B, 90, -1)

                # slot-context: predict slot_pos=1 (h) from slot_pos=0 (h-1)
                pred = head_ctx(slot_embed[:, 0])
                target = slot_embed[:, 1].detach()
                loss_ctx = F.mse_loss(pred, target)

                # cross-day contrastive: same slot across days should be close
                z = head_contr(slot_embed[:, 1])
                logits = z @ z.T / 0.07
                target = torch.arange(B, device=device)
                loss_contr = F.cross_entropy(logits, target)
                loss = w_ctx * loss_ctx + w_contr * loss_contr

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        print(f"[stage3] epoch={epoch} loss={loss.item():.4f}")

    save_checkpoint(hourslot.module if hasattr(hourslot, "module") else hourslot, Path(args.ckpt_dir) / "stage3_hourslot.pt", extras={"config": cfg})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/training/stage3_hourslot.yaml")
    p.add_argument("--adapter-ckpt", default="ckpt/stage2_adapter.pt")
    p.add_argument("--normalizer", default="ckpt/normalizer.pkl")
    p.add_argument("--ckpt-dir", default="ckpt")
    p.add_argument("--synthetic-n", type=int, default=512)
    main(p.parse_args())
