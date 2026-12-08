"""Stage 1 — PatchEncoder + PatchReconstructionHead on CAPTURE-24 raw."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.collate import collate_capture24
from src.data.datasets import Capture24Dataset, ArWISEV3RawDataset
from torch.utils.data import ConcatDataset
from src.models.pretrain_heads import PatchReconstructionHead
from src.models.tiers.patch_encoder import PatchEncoder
from src.training.utils import (
    autocast_bf16,
    build_optimizer,
    build_scheduler,
    load_yaml,
    save_checkpoint,
)


def main(args):
    cfg = load_yaml(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class _V3AsChunk(ArWISEV3RawDataset):
        def __getitem__(self, idx):
            s = super().__getitem__(idx)
            ch = s["raw_chunks"]
            # pick one chunk [6, 250, 3] -> [250, 3]
            pick = int(idx) % ch.shape[0]
            return {
                "raw_chunk": ch[pick],
                "label": -1,
                "participant_id": s["participant_id"],
                "timestamp": float(idx),
            }
    ds_capture = Capture24Dataset(
        root=args.data_root,
        mode="chunk",
        synthetic=args.synthetic,
        synthetic_n=args.synthetic_n,
    )
    ds_v3 = _V3AsChunk(root="/data/arwise/v3_npz", channels="acc_only", synthetic=False)
    if ds_v3.synthetic:
        ds = ds_capture
    else:
        ds = ConcatDataset([ds_capture, ds_v3])
        print(f"[stage1] concat ds: capture24={len(ds_capture)} + v3={len(ds_v3)}", flush=True)
    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, collate_fn=collate_capture24, num_workers=0, pin_memory=True, )

    encoder = nn.DataParallel(PatchEncoder().to(device)) if torch.cuda.device_count() > 1 else PatchEncoder().to(device)
    decoder = nn.DataParallel(PatchReconstructionHead().to(device)) if torch.cuda.device_count() > 1 else PatchReconstructionHead().to(device)
    params = list(encoder.parameters()) + list(decoder.parameters())

    opt = build_optimizer(nn.ModuleList([encoder, decoder]), cfg["optimizer"])
    steps_per_epoch = max(len(dl), 1)
    sched = build_scheduler(opt, cfg["scheduler"], total_steps=steps_per_epoch * cfg["epochs"])
    loss_fn = nn.MSELoss()

    global_step = 0
    for epoch in range(cfg["epochs"]):
        encoder.train()
        decoder.train()
        for batch in dl:
            raw = batch["raw_chunk"].to(device)
            with autocast_bf16(cfg.get("amp") == "bf16"):
                z = encoder(raw)
                recon = decoder(z)
                loss = loss_fn(recon, raw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            global_step += 1
        print(f"[stage1] epoch={epoch} loss={loss.item():.4f}")

    save_checkpoint(encoder.module if hasattr(encoder, "module") else encoder, Path(args.ckpt_dir) / "stage1_patch.pt", extras={"config": cfg})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/training/stage1_patch.yaml")
    p.add_argument("--data-root", default="data/capture24")
    p.add_argument("--ckpt-dir", default="ckpt")
    p.add_argument("--synthetic", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--synthetic-n", type=int, default=1024)
    main(p.parse_args())
