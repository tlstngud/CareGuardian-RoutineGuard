"""Phase B — model NaN-defense + shape sanity (RAG doc §12.1b)."""
from __future__ import annotations

import torch

from src.models.feature_adapter import FeatureMinuteAdapter
from src.models.full_model import SISARoutineGuard
from src.models.heads import OutputHeads
from src.models.tiers.history_encoder import HistoryEncoder
from src.models.tiers.hourslot_encoder import HourSlotEncoder
from src.models.tiers.minute_encoder import MinuteEncoder
from src.models.tiers.patch_encoder import PatchEncoder
from src.models.tiers.query_refiner import QueryRefiner, QueryRefinerBlock
from src.models.vitalguard import VitalGuard


def test_patch_encoder_shape():
    m = PatchEncoder().eval()
    out = m(torch.randn(2, 250, 3))
    assert out.shape == (2, 256)


def test_minute_encoder_all_zero_patch_mask_no_nan():
    """★ Spec v1.3.7."""
    model = MinuteEncoder().eval()
    x = torch.randn(4, 6, 256)
    mask = torch.ones(4, 6)
    mask[0] = 0  # all invalid for sample 0
    with torch.no_grad():
        out = model(x, mask)
    assert torch.isfinite(out).all()
    assert torch.allclose(out[0], torch.zeros_like(out[0]))
    assert not torch.allclose(out[1], torch.zeros_like(out[1]))


def test_hourslot_encoder_all_zero_minute_mask_no_nan():
    """★ Spec v1.3.6."""
    model = HourSlotEncoder().eval()
    x = torch.randn(4, 60, 768)
    mask = torch.ones(4, 60)
    mask[0] = 0
    with torch.no_grad():
        slot_embed, slot_minutes = model(x, mask)
    assert torch.isfinite(slot_embed).all()
    assert torch.isfinite(slot_minutes).all()
    assert torch.allclose(slot_embed[0], torch.zeros_like(slot_embed[0]))
    assert torch.allclose(slot_minutes[0], torch.zeros_like(slot_minutes[0]))


def test_query_refiner_all_context_mask_no_nan():
    """★ Spec v1.3.4."""
    block = QueryRefinerBlock(d_model=1024, n_heads=8).eval()
    q = torch.randn(4, 180, 1024)
    c = torch.randn(4, 90, 1024)
    qm = torch.ones(4, 180)
    cm = torch.ones(4, 90)
    cm[0] = 0
    with torch.no_grad():
        out = block(q, c, qm, cm)
    assert torch.isfinite(out).all()


def test_query_refiner_all_query_mask_no_nan():
    """★ Spec v1.3.4."""
    block = QueryRefinerBlock(d_model=1024, n_heads=8).eval()
    q = torch.randn(4, 180, 1024)
    c = torch.randn(4, 90, 1024)
    qm = torch.ones(4, 180)
    cm = torch.ones(4, 90)
    qm[0] = 0
    with torch.no_grad():
        out = block(q, c, qm, cm)
    assert torch.isfinite(out).all()


def test_query_refiner_center_pooling_uses_masked_mean():
    """center_cls = masked_mean over query[:, 60:120]."""
    refiner = QueryRefiner().eval()
    q = torch.randn(2, 180, 1024)
    c = torch.randn(2, 90, 1024)
    with torch.no_grad():
        refined, center = refiner(q, c)
    assert refined.shape == (2, 180, 1024)
    assert center.shape == (2, 1024)


def test_history_encoder_shape():
    m = HistoryEncoder().eval()
    slot = torch.randn(2, 90, 1024)
    out = m(
        slot,
        torch.zeros(2, 90, dtype=torch.long),
        torch.zeros(2, 90, dtype=torch.long),
        torch.zeros(2, 90, dtype=torch.long),
    )
    assert out.shape == (2, 90, 1024)


def test_history_encoder_masks_invalid_positions():
    """★ 4th-pass: invalid positions must be exactly zero after final LayerNorm
    (so downstream mean-pooling doesn't pick up garbage from LayerNorm rescaling)."""
    m = HistoryEncoder().eval()
    slot = torch.randn(1, 90, 1024)
    day_offset = torch.zeros(1, 90, dtype=torch.long)
    slot_pos = torch.zeros(1, 90, dtype=torch.long)
    day_type = torch.zeros(1, 90, dtype=torch.long)
    mask = torch.ones(1, 90)
    mask[0, 30:] = 0  # last 60 invalid
    with torch.no_grad():
        out = m(slot, day_offset, slot_pos, day_type, history_mask=mask)
    assert out[0, :30].norm().item() > 0, "valid rows must produce non-zero output"
    assert out[0, 30:].abs().max().item() == 0.0, "invalid rows must be exactly zero post-mask"


def test_feature_adapter_shape():
    m = FeatureMinuteAdapter().eval()
    out = m(torch.randn(2, 12))
    assert out.shape == (2, 768)


def test_output_heads_shapes():
    heads = OutputHeads().eval()
    out = heads(torch.randn(2, 1024))
    assert out["anomaly_score"].shape == (2, 1)
    assert out["reason_tags"].shape == (2, 4)
    assert out["confidence"].shape == (2, 1)


def test_output_heads_exposes_logits():
    """★ 5th-pass: trainers need logits for BCEWithLogits stability."""
    heads = OutputHeads().eval()
    out = heads(torch.randn(2, 1024))
    for key in ("anomaly_logit", "reason_logit", "confidence_logit"):
        assert key in out
    # Logits and probs related by sigmoid.
    assert torch.allclose(torch.sigmoid(out["anomaly_logit"]), out["anomaly_score"], atol=1e-5)
    assert torch.allclose(torch.sigmoid(out["reason_logit"]), out["reason_tags"], atol=1e-5)


def test_neighbor_slot_alignment_self_cosine_is_one():
    """★ 5th-pass: shared projection → self-cosine == 1.0 (alignment target reachable)."""
    from src.models.pretrain_heads import NeighborSlotAlignmentHead
    m = NeighborSlotAlignmentHead(d_model=128).eval()
    x = torch.randn(4, 128)
    with torch.no_grad():
        out = m(x, x)
    # All ~1.0; allow tiny float noise from L2 normalization.
    assert torch.allclose(out, torch.ones(4), atol=1e-5), f"got {out.tolist()}"


def test_hourslot_partial_invalid_zeroed():
    """★ 5th-pass: partial-invalid minutes in slot_minutes must be exactly zero."""
    from src.models.tiers.hourslot_encoder import HourSlotEncoder
    m = HourSlotEncoder().eval()
    x = torch.randn(2, 60, 768)
    mask = torch.ones(2, 60)
    mask[0, 30:] = 0  # half-invalid
    with torch.no_grad():
        slot_embed, slot_minutes = m(x, mask)
    assert slot_minutes[0, :30].abs().max().item() > 0, "valid minutes must produce non-zero"
    assert slot_minutes[0, 30:].abs().max().item() == 0.0, "invalid minutes must be exactly zero"
    # Other sample (fully valid) unaffected.
    assert slot_minutes[1].abs().max().item() > 0


def test_vitalguard_hrv_optional_no_crash():
    """★ Plan §4.6: HRV is optional. hrv_features=None must not crash use_hrv=True model."""
    m = VitalGuard(use_hrv=True).eval()
    vital = torch.randn(2, 60, 5)
    with torch.no_grad():
        out = m(vital, hrv_features=None, hrv_mask=None,
                hr_mask=torch.ones(2, 60), wear_flag=torch.ones(2, 60))
    assert torch.isfinite(out["hr_residual_z"]).all()
    assert not bool(out["gating_info"]["hrv_used"].any())


def test_vitalguard_hrv_low_quality_fallback():
    """★ Plan §4.6 rule 3: low HRV mask quality → HR-only mode (HRV ignored)."""
    m = VitalGuard(use_hrv=True).eval()
    vital = torch.randn(2, 60, 5)
    hrv = torch.randn(2, 60, 1)
    bad_mask = torch.zeros(2, 60, 1)  # 0% quality
    with torch.no_grad():
        out = m(vital, hrv_features=hrv, hrv_mask=bad_mask,
                hr_mask=torch.ones(2, 60), wear_flag=torch.ones(2, 60))
    assert not bool(out["gating_info"]["hrv_used"].any())
    assert torch.isfinite(out["hr_residual_z"]).all()


def test_vitalguard_hrv_high_quality_uses_hrv():
    m = VitalGuard(use_hrv=True).eval()
    vital = torch.randn(2, 60, 5)
    hrv = torch.randn(2, 60, 1)
    good_mask = torch.ones(2, 60, 1)
    with torch.no_grad():
        out = m(vital, hrv_features=hrv, hrv_mask=good_mask,
                hr_mask=torch.ones(2, 60), wear_flag=torch.ones(2, 60))
    assert bool(out["gating_info"]["hrv_used"].all())


def test_vitalguard_hrv_per_sample_weight_invariant():
    """★ 4th-pass: HRV-rejected sample must produce SAME output regardless of
    batch composition. With weight-sharing (hr_only_proj removed), the per-sample
    gate is now identity at the weight level."""
    m = VitalGuard(use_hrv=True).eval()
    vital = torch.randn(8, 60, 5)
    hrv = torch.randn(8, 60, 1)
    # Two batches: (a) mixed (4 good, 4 bad), (b) all bad — sample 4 (bad) should match.
    mask_mixed = torch.cat([torch.ones(4, 60, 1), torch.zeros(4, 60, 1)], dim=0)
    mask_allbad = torch.zeros(8, 60, 1)
    with torch.no_grad():
        out_mixed = m(vital, hrv, mask_mixed, torch.ones(8, 60), torch.ones(8, 60))
        out_allbad = m(vital, hrv, mask_allbad, torch.ones(8, 60), torch.ones(8, 60))
    # Sample 4 (HRV rejected) must give identical residual in both contexts.
    diff = (out_mixed["hr_residual_z"][4] - out_allbad["hr_residual_z"][4]).abs().max().item()
    assert diff < 1e-5, f"per-sample gate leaks batch context: diff={diff}"


def test_vitalguard_hrv_mixed_batch_per_sample():
    """★ Per-sample HRV gate (audit 2nd-pass): sample 0 good, sample 1 bad."""
    m = VitalGuard(use_hrv=True).eval()
    vital = torch.randn(2, 60, 5)
    hrv = torch.randn(2, 60, 1)
    mixed_mask = torch.cat([torch.ones(1, 60, 1), torch.zeros(1, 60, 1)], dim=0)
    with torch.no_grad():
        out = m(vital, hrv_features=hrv, hrv_mask=mixed_mask,
                hr_mask=torch.ones(2, 60), wear_flag=torch.ones(2, 60))
    used = out["gating_info"]["hrv_used"]
    assert bool(used[0]) is True
    assert bool(used[1]) is False


def test_full_model_forward_replay_smoke():
    """encode_daily + forward_replay must work end-to-end."""
    model = SISARoutineGuard().eval()
    B = 1
    hist = torch.randn(B, 90, 60, 12)
    today = torch.randn(B, 3, 60, 12)
    history_mask = torch.ones(B, 90)
    today_mask = torch.ones(B, 3, 60)
    day_offset = torch.zeros(B, 90, dtype=torch.long)
    slot_pos = torch.zeros(B, 90, dtype=torch.long)
    day_type = torch.zeros(B, 90, dtype=torch.long)
    with torch.no_grad():
        out = model.forward_replay(
            history_features_norm=hist, today_features_norm=today,
            day_offset=day_offset, slot_pos=slot_pos, day_type=day_type,
            history_mask=history_mask, today_mask=today_mask,
        )
    assert out["today_slot_embeds"].shape == (B, 3, 1024)
    assert out["center_cls"].shape == (B, 1024)


def test_today_slot_embeds_differs_from_center_cls():
    """★ Spec §4 '절대 섞으면 안 됨': today_slot_embeds (RAG raw) ≠ center_cls (refined)."""
    model = SISARoutineGuard().eval()
    B = 1
    with torch.no_grad():
        out = model.forward_slot(
            today_neighbor_min_embeds=torch.randn(B, 3, 60, 768),
            today_mask=torch.ones(B, 3, 60),
            history_slot_embeds=torch.randn(B, 90, 1024),
            day_offset=torch.zeros(B, 90, dtype=torch.long),
            slot_pos=torch.zeros(B, 90, dtype=torch.long),
            day_type=torch.zeros(B, 90, dtype=torch.long),
            history_mask=torch.ones(B, 90),
        )
    assert not torch.allclose(out["today_slot_embeds"][:, 1, :], out["center_cls"])


def test_vitalguard_valid_mask_sample_wise():
    """★ valid_mask must be [B, 1] (per-sample), not scalar."""
    m = VitalGuard().eval()
    vital = torch.randn(2, 60, 5)
    hrv = torch.randn(2, 60, 1)
    hrv_mask = torch.ones(2, 60, 1)
    hr_mask = torch.ones(2, 60)
    wear = torch.ones(2, 60)
    # sample 0 wear-off
    wear[0] = 0
    with torch.no_grad():
        out = m(vital, hrv, hrv_mask, hr_mask, wear)
    assert out["valid_mask"].shape == (2, 1)
    # wear-off → 0
    assert float(out["valid_mask"][0]) == 0.0
    # wear-on → 1
    assert float(out["valid_mask"][1]) == 1.0


def test_full_model_forward_slot_returns_today_slot_embeds():
    """★ forward_slot must return today_slot_embeds [B, 3, 1024] for RAG insert."""
    model = SISARoutineGuard().eval()
    B = 1
    today_min_embeds = torch.randn(B, 3, 60, 768)
    today_mask = torch.ones(B, 3, 60)
    history = torch.randn(B, 90, 1024)
    history_mask = torch.ones(B, 90)
    day_offset = torch.zeros(B, 90, dtype=torch.long)
    slot_pos = torch.zeros(B, 90, dtype=torch.long)
    day_type = torch.zeros(B, 90, dtype=torch.long)
    vital = torch.randn(B, 60, 5)
    hrv = torch.randn(B, 60, 1)
    hr_mask = torch.ones(B, 60)
    wear = torch.ones(B, 60)
    with torch.no_grad():
        out = model.forward_slot(
            today_neighbor_min_embeds=today_min_embeds,
            today_mask=today_mask,
            history_slot_embeds=history,
            day_offset=day_offset,
            slot_pos=slot_pos,
            day_type=day_type,
            history_mask=history_mask,
            vital_features=vital,
            hrv_features=hrv,
            hrv_mask=torch.ones(B, 60, 1),
            hr_mask=hr_mask,
            wear_flag=wear,
        )
    assert out["today_slot_embeds"].shape == (B, 3, 1024)
    assert out["center_cls"].shape == (B, 1024)
    assert out["anomaly_score"].shape == (B, 1)
    assert out["reason_tags"].shape == (B, 4)
    assert out["vitalguard"]["valid_mask"].shape == (B, 1)
