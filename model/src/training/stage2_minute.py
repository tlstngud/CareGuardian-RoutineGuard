"""Stage 2 — MinuteEncoder + FeatureAdapter alignment (Spec §10.2)."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.collate import collate_capture24
from src.data.datasets import Capture24Dataset
from src.data.normalization import FeatureNormalizer, default_methods
from src.models.feature_adapter import FeatureMinuteAdapter
from src.models.pretrain_heads import MinuteReconstructionHead
from src.models.tiers.minute_encoder import MinuteEncoder
from src.models.tiers.patch_encoder import PatchEncoder
from src.training.utils import (
    autocast_bf16,
    build_optimizer,
    build_scheduler,
    load_yaml,
    save_checkpoint,
)


def info_nce(a: torch.Tensor, b: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    a = F.normalize(a, dim=-1)
    b = F.normalize(b, dim=-1)
    logits = a @ b.T / temperature
    target = torch.arange(a.size(0), device=a.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target))


def main(args):
    cfg = load_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ds = Capture24Dataset(
        root=args.data_root,
        mode="minute",
        synthetic=args.synthetic,
        synthetic_n=args.synthetic_n,
    )
    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate_capture24, num_workers=4, pin_memory=True, )

    patch_encoder = PatchEncoder().to(device).eval()
    if args.patch_ckpt and Path(args.patch_ckpt).exists():
        sd = torch.load(args.patch_ckpt, map_location="cpu")["model"]
        patch_encoder.load_state_dict(sd, strict=False)
    for p in patch_encoder.parameters():
        p.requires_grad = False

    minute_encoder = nn.DataParallel(MinuteEncoder().to(device)) if torch.cuda.device_count() > 1 else MinuteEncoder().to(device)
    feature_adapter = nn.DataParallel(FeatureMinuteAdapter().to(device)) if torch.cuda.device_count() > 1 else FeatureMinuteAdapter().to(device)
    # ★ Bug fix: the spec's literal `.detach()` (§10.2) zeros out gradient for
    # MinuteEncoder, so MinuteEncoder never trains. Plan §6.1 calls Stage 2
    # "MinuteEncoder + Feature Adapter" — both must learn. We add a small
    # self-supervised reconstruction head so MinuteEncoder gets gradient from
    # reconstructing its own 12-d feature, while keeping the alignment loss
    # (FeatureAdapter aligns to MinuteEncoder; .detach() stays so the adapter
    # never pulls the encoder toward the lossy 12-d space).
    minute_recon_head = MinuteReconstructionHead(
        in_dim=minute_encoder.module.out_dim if hasattr(minute_encoder, "module") else minute_encoder.out_dim, out_dim=12
    ).to(device)

    # Fit normalizer on this synthetic distribution.
    sample_feats = torch.stack([ds[i]["minute_features"] for i in range(min(len(ds), 4096))]).cpu().numpy()
    normalizer = FeatureNormalizer(methods=default_methods()).fit(sample_feats)
    Path(args.ckpt_dir).mkdir(parents=True, exist_ok=True)
    normalizer.save(Path(args.ckpt_dir) / "normalizer.pkl")

    trained_modules = nn.ModuleList([minute_encoder, feature_adapter, minute_recon_head])
    opt = build_optimizer(trained_modules, cfg["optimizer"])
    steps = max(len(dl), 1) * cfg["epochs"]
    sched = build_scheduler(opt, cfg["scheduler"], total_steps=steps)
    mse = nn.MSELoss()

    weights = cfg.get("losses", {})
    w_mse = float(weights.get("alignment_mse", 1.0))
    w_nce = float(weights.get("infonce", 0.3))
    w_recon = float(weights.get("minute_recon", 0.5))

    for epoch in range(cfg["epochs"]):
        for batch in dl:
            raw_minute = batch["raw_minute"].to(device)  # [B, 1500, 3]
            mf_raw = batch["minute_features"].cpu().numpy()
            mf_norm_np = normalizer.transform(mf_raw)
            mf_norm = torch.from_numpy(mf_norm_np).float().to(device)

            B = raw_minute.size(0)
            chunks = raw_minute.view(B, 6, 250, 3).reshape(B * 6, 250, 3)
            with torch.no_grad(), autocast_bf16(cfg.get("amp") == "bf16"):
                patch_tok = patch_encoder(chunks).view(B, 6, -1)

            with autocast_bf16(cfg.get("amp") == "bf16"):
                emb_raw = minute_encoder(patch_tok)                       # WITH gradient
                emb_raw_detached = emb_raw.detach()                       # for alignment target
                emb_feat = feature_adapter(mf_norm)

                # 1. MinuteEncoder self-supervised: reconstruct the 12-d feature.
                loss_recon = mse(minute_recon_head(emb_raw), mf_norm)
                # 2. FeatureAdapter alignment to (frozen) MinuteEncoder output.
                loss_align = mse(emb_feat, emb_raw_detached)
                loss_nce = info_nce(emb_feat, emb_raw_detached)
                loss = w_recon * loss_recon + w_mse * loss_align + w_nce * loss_nce

            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        print(
            f"[stage2] epoch={epoch} loss={loss.item():.4f} "
            f"recon={loss_recon.item():.4f} align={loss_align.item():.4f} nce={loss_nce.item():.4f}"
        )

    save_checkpoint(minute_encoder.module if hasattr(minute_encoder, "module") else minute_encoder, Path(args.ckpt_dir) / "stage2_minute.pt", extras={"config": cfg})
    save_checkpoint(feature_adapter.module if hasattr(feature_adapter, "module") else feature_adapter, Path(args.ckpt_dir) / "stage2_adapter.pt", extras={"config": cfg})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/training/stage2_minute.yaml")
    p.add_argument("--data-root", default="data/capture24")
    p.add_argument("--patch-ckpt", default="ckpt/stage1_patch.pt")
    p.add_argument("--ckpt-dir", default="ckpt")
    p.add_argument("--synthetic", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--synthetic-n", type=int, default=1024)
    main(p.parse_args())
