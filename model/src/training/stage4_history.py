"""Stage 4 — HistoryEncoder + QueryRefiner pretraining."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.collate import collate_arwise_replay
from src.data.datasets import ArWISEReplayDataset
from src.data.normalization import FeatureNormalizer
from src.models.feature_adapter import FeatureMinuteAdapter
from src.models.pretrain_heads import DayOrderPredictionHead, NeighborSlotAlignmentHead
from src.models.tiers.history_encoder import HistoryEncoder
from src.models.tiers.hourslot_encoder import HourSlotEncoder
from src.models.tiers.query_refiner import QueryRefiner
from src.training.utils import autocast_bf16, build_optimizer, build_scheduler, load_yaml, save_checkpoint


def main(args):
    cfg = load_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = ArWISEReplayDataset(n_samples=args.synthetic_n)
    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate_arwise_replay)

    # ★ Bug fix: FeatureAdapter requires normalized features (trained that way in Stage 2).
    normalizer = FeatureNormalizer.load(args.normalizer)

    adapter = FeatureMinuteAdapter().to(device).eval()
    if args.adapter_ckpt and Path(args.adapter_ckpt).exists():
        adapter.load_state_dict(torch.load(args.adapter_ckpt, map_location="cpu")["model"], strict=False)
    hourslot = HourSlotEncoder().to(device).eval()
    if args.hourslot_ckpt and Path(args.hourslot_ckpt).exists():
        hourslot.load_state_dict(torch.load(args.hourslot_ckpt, map_location="cpu")["model"], strict=False)
    for m in (adapter, hourslot):
        for p in m.parameters():
            p.requires_grad = False

    history = nn.DataParallel(HistoryEncoder().to(device)) if torch.cuda.device_count() > 1 else HistoryEncoder().to(device)
    refiner = nn.DataParallel(QueryRefiner().to(device)) if torch.cuda.device_count() > 1 else QueryRefiner().to(device)
    head_order = DayOrderPredictionHead(d_model=(history.module.out_dim if hasattr(history, "module") else history.out_dim)).to(device)
    head_align = NeighborSlotAlignmentHead(d_model=(history.module.out_dim if hasattr(history, "module") else history.out_dim)).to(device)

    opt = build_optimizer(nn.ModuleList([history, refiner, head_order, head_align]), cfg["optimizer"])
    sched = build_scheduler(opt, cfg["scheduler"], total_steps=max(len(dl), 1) * cfg["epochs"])

    w_order = float(cfg["losses"].get("day_order", 1.0))
    w_align = float(cfg["losses"].get("neighbor_slot_alignment", 0.5))

    for epoch in range(cfg["epochs"]):
        for batch in dl:
            # ★ Normalize BEFORE FeatureAdapter (adapter was fit on normalized features).
            hist = torch.from_numpy(normalizer.transform(batch["history_minutes"].numpy())).float().to(device)
            today = torch.from_numpy(normalizer.transform(batch["today_minutes"].numpy())).float().to(device)
            B = hist.size(0)

            with torch.no_grad():
                # 90 history slot embeddings
                h_flat = hist.reshape(B * 90, 60, 12)
                h_me = adapter(h_flat.reshape(-1, 12)).view(B * 90, 60, -1)
                h_slot, _ = hourslot(h_me)
                h_slot = h_slot.view(B, 90, -1)

                # 3 today slots
                t_flat = today.reshape(B * 3, 60, 12)
                t_me = adapter(t_flat.reshape(-1, 12)).view(B * 3, 60, -1)
                _, t_slot_minutes = hourslot(t_me)
                t_slot_minutes = t_slot_minutes.reshape(B, 3 * 60, -1)

            with autocast_bf16(cfg.get("amp") == "bf16"):
                ctx = history(
                    h_slot,
                    batch["day_offset"].to(device),
                    batch["slot_pos"].to(device),
                    batch["day_type"].to(device),
                    history_mask=batch["history_mask"].to(device),
                )
                refined, center_cls = refiner(t_slot_minutes, ctx)

                # day_order: predict if day i < day j  (Spec §9.2)
                idx_a = torch.randint(0, 90, (B,), device=device)
                idx_b = torch.randint(0, 90, (B,), device=device)
                target = (idx_a < idx_b).float().unsqueeze(-1)
                a = ctx[torch.arange(B, device=device), idx_a]
                b = ctx[torch.arange(B, device=device), idx_b]
                logits = head_order(a, b)
                loss_order = F.binary_cross_entropy_with_logits(logits, target)

                # neighbor alignment: today h-1 vs today h
                aligned = head_align(refined[:, :60].mean(dim=1), refined[:, 60:120].mean(dim=1))
                loss_align = (1.0 - aligned).mean()

                loss = w_order * loss_order + w_align * loss_align

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        print(f"[stage4] epoch={epoch} loss={loss.item():.4f}")

    save_checkpoint(history.module if hasattr(history, "module") else history, Path(args.ckpt_dir) / "stage4_history.pt", extras={"config": cfg})
    save_checkpoint(refiner.module if hasattr(refiner, "module") else refiner, Path(args.ckpt_dir) / "stage4_refiner.pt", extras={"config": cfg})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/training/stage4_history.yaml")
    p.add_argument("--adapter-ckpt", default="ckpt/stage2_adapter.pt")
    p.add_argument("--hourslot-ckpt", default="ckpt/stage3_hourslot.pt")
    p.add_argument("--normalizer", default="ckpt/normalizer.pkl")
    p.add_argument("--ckpt-dir", default="ckpt")
    p.add_argument("--synthetic-n", type=int, default=512)
    main(p.parse_args())
