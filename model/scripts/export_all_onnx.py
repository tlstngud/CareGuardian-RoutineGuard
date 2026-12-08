"""Export SISA-RoutineGuard tiers to ONNX from full ckpt — corrected shapes."""
from __future__ import annotations

import sys
sys.path.insert(0, "/workspace/sisa-routineguard")

from pathlib import Path
import torch

from src.models.full_model import SISARoutineGuard


OUT = Path("/data/ckpt/onnx_v7")
OUT.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_full_v7():
    model = SISARoutineGuard().to(device).eval()
    ck = torch.load("/data/ckpt/stage5_full.pt", map_location="cpu")
    model.load_state_dict(ck["model"], strict=False)
    vg = torch.load("/data/ckpt/stage6_vitalguard.pt", map_location="cpu")
    model.vitalguard.load_state_dict(vg["model"], strict=False)
    print("[load] v7 + Stage6 VitalGuard loaded")
    return model


def export_patch(model):
    # PatchEncoder.export_onnx uses (1, 250, 3) — last dim is channels
    enc = model.patch_encoder.eval()
    p = OUT / "patch_encoder.onnx"
    enc.export_onnx(p.as_posix(), opset=17)
    print(f"  ✓ {p.name}  ({p.stat().st_size//1024} KB)")


def export_minute(model):
    enc = model.minute_encoder
    # (B, n_patches, 256)
    dummy = torch.randn(1, 6, 256, device=device)
    p = OUT / "minute_encoder.onnx"
    torch.onnx.export(
        enc, (dummy,), p.as_posix(),
        input_names=["patch_tokens"], output_names=["minute_embed"],
        dynamic_axes={"patch_tokens": {0: "B"}, "minute_embed": {0: "B"}},
        opset_version=17,
    )
    print(f"  ✓ {p.name}  ({p.stat().st_size//1024} KB)")


def export_feature_adapter(model):
    adapter = model.feature_adapter
    dummy = torch.randn(1, 60, 12, device=device)
    p = OUT / "feature_adapter.onnx"
    torch.onnx.export(
        adapter, (dummy,), p.as_posix(),
        input_names=["features"], output_names=["minute_embed"],
        dynamic_axes={"features": {0: "B"}, "minute_embed": {0: "B"}},
        opset_version=17,
    )
    print(f"  ✓ {p.name}  ({p.stat().st_size//1024} KB)")


def export_hourslot(model):
    enc = model.hourslot_encoder
    minutes = torch.randn(1, 60, 768, device=device)
    mask = torch.ones(1, 60, dtype=torch.bool, device=device)
    p = OUT / "hourslot_encoder.onnx"
    torch.onnx.export(
        enc, (minutes, mask), p.as_posix(),
        input_names=["minute_embeds", "minute_mask"],
        output_names=["slot_embed", "slot_tokens"],
        dynamic_axes={
            "minute_embeds": {0: "B"}, "minute_mask": {0: "B"},
            "slot_embed": {0: "B"}, "slot_tokens": {0: "B"},
        },
        opset_version=17,
    )
    print(f"  ✓ {p.name}  ({p.stat().st_size//1024} KB)")


def export_history(model):
    enc = model.history_encoder
    slot_dim = 1024
    slots = torch.randn(1, 90, slot_dim, device=device)
    day_offset = torch.zeros(1, 90, dtype=torch.long, device=device)
    slot_pos = torch.zeros(1, 90, dtype=torch.long, device=device)
    day_type = torch.zeros(1, 90, dtype=torch.long, device=device)
    history_mask = torch.ones(1, 90, dtype=torch.bool, device=device)
    p = OUT / "history_encoder.onnx"
    torch.onnx.export(
        enc, (slots, day_offset, slot_pos, day_type, history_mask), p.as_posix(),
        input_names=["slot_embeds", "day_offset", "slot_pos", "day_type", "history_mask"],
        output_names=["history_embed"],
        dynamic_axes={k: {0: "B"} for k in
                      ["slot_embeds", "day_offset", "slot_pos", "day_type", "history_mask", "history_embed"]},
        opset_version=17,
    )
    print(f"  ✓ {p.name}  ({p.stat().st_size//1024} KB)")


def export_vitalguard(model):
    vg = model.vitalguard
    # vital_features [B, 60, 5]
    dummy = torch.randn(1, 60, 5, device=device)
    p = OUT / "vitalguard.onnx"
    torch.onnx.export(
        vg, (dummy,), p.as_posix(),
        input_names=["vital_features"],
        output_names=["vital_out"],
        dynamic_axes={"vital_features": {0: "B"}},
        opset_version=17,
    )
    print(f"  ✓ {p.name}  ({p.stat().st_size//1024} KB)")


def export_output_heads(model):
    heads = model.heads  # ★ name is 'heads' not 'output_heads'
    fused_dim = 1024
    fused = torch.randn(1, fused_dim, device=device)
    p = OUT / "output_heads.onnx"
    torch.onnx.export(
        heads, (fused,), p.as_posix(),
        input_names=["fused"],
        output_names=["anomaly_logit", "reason_logit", "confidence"],
        dynamic_axes={"fused": {0: "B"}},
        opset_version=17,
    )
    print(f"  ✓ {p.name}  ({p.stat().st_size//1024} KB)")


if __name__ == "__main__":
    model = load_full_v7()
    print(f"\n[export] writing to {OUT}/")
    for fn in [export_patch, export_minute, export_feature_adapter,
               export_hourslot, export_history, export_vitalguard, export_output_heads]:
        try:
            fn(model)
        except Exception as e:
            print(f"  ✗ {fn.__name__} skipped: {type(e).__name__}: {e}")
    print("\nFinal inventory:")
    for f in sorted(OUT.glob("*.onnx")):
        print(f"  {f.name:30s} {f.stat().st_size/1024:10.1f} KB")
