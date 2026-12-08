"""SISARoutineGuard — orchestrates all tiers.

★ Spec strict separation:
  center_cls          → output head input (refined)
  today_slot_embeds   → RAG insert source (HourSlotEncoder raw)

history_path:
  "v7"       (default) history_encoder + query_refiner, exactly the v7 module tree / behaviour.
  "sisa_sac" history_reader = HistorySISAReader (official SAC SISA blocks, causal) over
             [90 history slot CLS | today | READ]; history_encoder / query_refiner are NOT built.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from src.models.feature_adapter import FeatureMinuteAdapter
from src.models.heads import OutputHeads
from src.models.tiers import HistoryEncoder, HourSlotEncoder, MinuteEncoder, PatchEncoder, QueryRefiner
from src.models.vitalguard import VitalGuard

HISTORY_PATHS = ("v7", "sisa_sac")
READER_PATHS = ("sisa_sac", "tf", "mamba")   # history_reader-based paths (tf / mamba: compact baselines only)


class SISARoutineGuard(nn.Module):
    def __init__(
        self,
        patch_encoder: PatchEncoder | None = None,
        minute_encoder: MinuteEncoder | None = None,
        feature_adapter: FeatureMinuteAdapter | None = None,
        hourslot_encoder: HourSlotEncoder | None = None,
        history_encoder: HistoryEncoder | None = None,
        query_refiner: QueryRefiner | None = None,
        vitalguard: VitalGuard | None = None,
        heads: OutputHeads | None = None,
        history_path: str = "v7",
        reader_cfg: dict | None = None,
    ):
        super().__init__()
        if history_path not in HISTORY_PATHS:
            raise ValueError(f"history_path must be one of {HISTORY_PATHS}, got {history_path!r}")
        self.history_path = history_path
        self.patch_encoder = patch_encoder or PatchEncoder()
        self.minute_encoder = minute_encoder or MinuteEncoder()
        self.feature_adapter = feature_adapter or FeatureMinuteAdapter()
        self.hourslot_encoder = hourslot_encoder or HourSlotEncoder()
        if history_path == "v7":
            if reader_cfg is not None:
                raise ValueError("reader_cfg is only valid with history_path='sisa_sac'")
            self.history_encoder = history_encoder or HistoryEncoder()
            self.query_refiner = query_refiner or QueryRefiner()
        else:
            if history_encoder is not None or query_refiner is not None:
                raise ValueError("history_path='sisa_sac' builds no history_encoder/query_refiner")
            from src.models.tiers.history_reader import HistorySISAReader   # sisa itself is imported lazily inside
            self.history_reader = HistorySISAReader(in_dim=self.hourslot_encoder.out_dim, **(reader_cfg or {}))
        self.vitalguard = vitalguard or VitalGuard()
        if history_path == "v7":
            self.heads = heads or OutputHeads()
        else:
            self.heads = heads or OutputHeads(in_dim=self.history_reader.cfg.d_model)

    # ─── Phone route helpers ───
    def encode_daily_patch_tokens(
        self,
        patch_tokens: torch.Tensor,
        patch_mask: torch.Tensor,
    ) -> dict:
        """patch_tokens [B, 1440, 6, 256] → minute_embeds [B, 1440, 384], minute_mask [B, 1440]."""
        B, T, P, D = patch_tokens.shape
        flat = patch_tokens.reshape(B * T, P, D)
        flat_mask = patch_mask.reshape(B * T, P)

        minute_embeds = self.minute_encoder(flat, flat_mask)
        minute_embeds = minute_embeds.reshape(B, T, -1)
        minute_mask = (patch_mask.sum(dim=-1) >= 3).to(torch.float32)
        return {"minute_embeds": minute_embeds, "minute_mask": minute_mask}

    # ─── single hour-slot inference ───
    def forward_slot(
        self,
        today_neighbor_min_embeds: torch.Tensor,  # [B, 3, 60, 384]
        today_mask: torch.Tensor,                  # [B, 3, 60]
        history_slot_embeds: torch.Tensor,         # [B, 90, 512]
        day_offset: torch.Tensor,
        slot_pos: torch.Tensor,
        day_type: torch.Tensor,
        history_mask: torch.Tensor,
        vital_features: torch.Tensor | None = None,
        hrv_features: torch.Tensor | None = None,
        hrv_mask: torch.Tensor | None = None,
        hr_mask: torch.Tensor | None = None,
        wear_flag: torch.Tensor | None = None,
    ) -> dict:
        B = today_neighbor_min_embeds.size(0)

        flat = today_neighbor_min_embeds.reshape(B * 3, 60, -1)
        flat_mask = today_mask.reshape(B * 3, 60)
        slot_embed, slot_minutes = self.hourslot_encoder(flat, flat_mask)
        today_slot_embeds = slot_embed.reshape(B, 3, -1)            # ★ raw → RAG
        slot_minutes = slot_minutes.reshape(B, 3, 60, -1)

        if getattr(self, "history_path", "v7") in READER_PATHS:
            if self.history_reader.today_tokens == "slot":            # T1: 3 today slot CLS tokens
                today_tok = today_slot_embeds
                today_valid = today_mask.reshape(B, 3, -1).sum(-1) > 0
            else:                                                      # T2 (ablation): 180 minute tokens
                today_tok = slot_minutes.reshape(B, 180, -1)
                today_valid = today_mask.reshape(B, 180) > 0
            center_cls = self.history_reader(
                history_slot_embeds, slot_pos, day_type, history_mask, today_tok, today_valid, day_offset
            )
        else:
            query = slot_minutes.reshape(B, 180, -1)
            query_mask = today_mask.reshape(B, 180)

            history_context = self.history_encoder(
                history_slot_embeds, day_offset, slot_pos, day_type, history_mask=history_mask
            )
            refined, center_cls = self.query_refiner(
                query, history_context, query_mask=query_mask, context_mask=history_mask
            )

        head_out = self.heads(center_cls)

        vg_out = None
        if vital_features is not None:
            vg_out = self.vitalguard(vital_features, hrv_features, hrv_mask, hr_mask, wear_flag)

        return {
            **head_out,
            "center_cls": center_cls,               # → output head
            "today_slot_embeds": today_slot_embeds,  # ★ → RAG (raw HourSlot output)
            "slot_minutes": slot_minutes,
            "vitalguard": vg_out,
        }

    # ─── ArWISE replay route (training / replay eval) ───
    def forward_replay(
        self,
        history_features_norm: torch.Tensor,  # [B, 90, 60, 12]  normalized
        today_features_norm: torch.Tensor,    # [B, 3, 60, 12]   normalized
        day_offset: torch.Tensor,
        slot_pos: torch.Tensor,
        day_type: torch.Tensor,
        history_mask: torch.Tensor,
        today_mask: torch.Tensor,
        vital_features: torch.Tensor | None = None,
        hrv_features: torch.Tensor | None = None,
        hrv_mask: torch.Tensor | None = None,
        hr_mask: torch.Tensor | None = None,
        wear_flag: torch.Tensor | None = None,
    ) -> dict:
        B = today_features_norm.size(0)

        h_flat = history_features_norm.reshape(B * 90, 60, 12)
        h_min_embeds = self.feature_adapter(h_flat.reshape(-1, 12)).reshape(B * 90, 60, -1)
        h_slot_embeds, _ = self.hourslot_encoder(h_min_embeds)
        h_slot_embeds = h_slot_embeds.reshape(B, 90, -1)

        t_flat = today_features_norm.reshape(B * 3, 60, 12)
        t_min_embeds = self.feature_adapter(t_flat.reshape(-1, 12)).reshape(B * 3, 60, -1)
        t_min_embeds = t_min_embeds.reshape(B, 3, 60, -1)

        return self.forward_slot(
            today_neighbor_min_embeds=t_min_embeds,
            today_mask=today_mask,
            history_slot_embeds=h_slot_embeds,
            day_offset=day_offset,
            slot_pos=slot_pos,
            day_type=day_type,
            history_mask=history_mask,
            vital_features=vital_features,
            hrv_features=hrv_features,
            hrv_mask=hrv_mask,
            hr_mask=hr_mask,
            wear_flag=wear_flag,
        )
