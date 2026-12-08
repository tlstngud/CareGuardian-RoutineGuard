"""EdgePipeline — 3-layer inference orchestrator (Spec §11.2).

Phone route        : process_daily_batch(patch_tokens, patch_mask, minute_features, ...)
Replay route       : process_replay_batch(minute_features_raw, ...)
Shared post-encode : process_daily_embeddings(minute_embeds, minute_mask, ...)
"""
from __future__ import annotations

from datetime import date as _date
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.data.normalization import FeatureNormalizer
from src.inference.alert_aggregator import aggregate_alerts
from src.inference.alert_generator import generate_alert
from src.inference.boundary_handler import gather_today_neighbor
from src.inference.calendar_utils import is_holiday
from src.inference.coldstart import is_coldstart
from src.inference.summary_builder import build_slot_summary
from src.models.full_model import SISARoutineGuard


class EdgePipeline:
    def __init__(
        self,
        model: SISARoutineGuard,
        rag_db: Any,
        threshold_config: dict | None = None,
        boundary_config: dict | str | None = None,
        coldstart_config: dict | None = None,
        normalizer_path: str | Path | None = None,
        device: str = "cuda",
    ):
        self.model = model.to(device).eval()
        self.rag = rag_db
        self.device = device
        self.threshold_config = threshold_config or {}
        self.boundary_policy = boundary_config or {"today_neighbor": {"policy": "mask"}}
        self.coldstart_policy = coldstart_config or {"min_history_slots": 30, "min_today_minutes": 10}

        if normalizer_path:
            self.normalizer: FeatureNormalizer | None = FeatureNormalizer.load(normalizer_path)
        else:
            self.normalizer = None

    # ── Phone route ──
    def process_daily_batch(
        self,
        patch_tokens: np.ndarray,
        patch_mask: np.ndarray,
        minute_features: np.ndarray,
        vital_features: np.ndarray,
        hr_mask: np.ndarray,
        wear_flag: np.ndarray,
        user_id: str,
        date: _date,
    ) -> list[dict]:
        """One day of patch tokens from the Phone.

        ★ Contract: `minute_features` MUST be UNSCALED (raw) 12-d features
        produced by `extract_minute_features(..., normalize=False)`. They are
        used for slot_summary (which thresholds raw values like
        `WALKING_FREQ_DOMINANT > 0.5`) and stored verbatim in the RAG
        `minute_features` column. The Phone-side `PhonePatchEncoder.process_minute`
        already returns unscaled features. Sending normalized features here would
        collapse `walking_minutes` to 0 for every slot.

        ★ v1.3.9: self.model.eval() at entry (before MinuteEncoder runs).
        """
        self.model.eval()
        # ★ 4th-pass: validate input shapes loudly. Truncated days (network drop)
        # used to crash with a cryptic broadcast error inside build_slot_summary.
        self._validate_daily_inputs(
            minute_features=minute_features, vital_features=vital_features,
            hr_mask=hr_mask, wear_flag=wear_flag,
            extra_shape_checks={"patch_tokens": (patch_tokens, (1440, 6, 256)), "patch_mask": (patch_mask, (1440, 6))},
        )
        # ★ 4th-pass: sanitize NaN/Inf at entry so a single bad reading doesn't
        # propagate through normalizer→adapter→RAG-assert.
        minute_features, vital_features = self._sanitize_inputs(minute_features, vital_features, patch_tokens=patch_tokens)
        with torch.no_grad():
            patch_tokens_t = torch.from_numpy(patch_tokens).float().unsqueeze(0).to(self.device)
            patch_mask_t = torch.from_numpy(patch_mask).float().unsqueeze(0).to(self.device)
            daily = self.model.encode_daily_patch_tokens(patch_tokens_t, patch_mask_t)
            minute_embeds = daily["minute_embeds"][0]
            minute_mask = daily["minute_mask"][0]

        return self.process_daily_embeddings(
            minute_embeds=minute_embeds,
            minute_mask=minute_mask,
            minute_features=minute_features,
            vital_features=vital_features,
            hr_mask=hr_mask,
            wear_flag=wear_flag,
            user_id=user_id,
            date=date,
        )

    # ── Replay route ──
    def process_replay_batch(
        self,
        minute_features_raw: np.ndarray,
        vital_features: np.ndarray,
        hr_mask: np.ndarray,
        wear_flag: np.ndarray,
        user_id: str,
        date: _date,
        minute_mask: np.ndarray | None = None,
    ) -> list[dict]:
        """ArWISE replay — no patch_tokens, only minute features.

        ★ v1.3.9: self.model.eval() at entry (before FeatureAdapter runs).
        ★ v1.3.3: mask is computed from RAW features (pre-normalize).
        """
        self.model.eval()
        if self.normalizer is None:
            raise RuntimeError(
                "Replay route requires FeatureNormalizer. Pass normalizer_path in __init__."
            )

        # ★ 4th-pass: shape + NaN guards at entry.
        self._validate_daily_inputs(
            minute_features=minute_features_raw, vital_features=vital_features,
            hr_mask=hr_mask, wear_flag=wear_flag,
        )
        minute_features_raw, vital_features = self._sanitize_inputs(minute_features_raw, vital_features)

        if minute_mask is None:
            minute_mask_np = (np.abs(minute_features_raw).sum(axis=-1) > 1e-6).astype(np.float32)
        else:
            minute_mask_np = minute_mask.astype(np.float32)

        mf_norm = self.normalizer.transform(minute_features_raw)
        with torch.no_grad():
            mf_tensor = torch.from_numpy(mf_norm).float().to(self.device)
            minute_embeds = self.model.feature_adapter(mf_tensor)
            minute_mask_tensor = torch.from_numpy(minute_mask_np).float().to(self.device)

        return self.process_daily_embeddings(
            minute_embeds=minute_embeds,
            minute_mask=minute_mask_tensor,
            minute_features=minute_features_raw,
            vital_features=vital_features,
            hr_mask=hr_mask,
            wear_flag=wear_flag,
            user_id=user_id,
            date=date,
        )

    # ── Shared 24-slot loop ──
    def process_daily_embeddings(
        self,
        minute_embeds: torch.Tensor,
        minute_mask: torch.Tensor,
        minute_features: np.ndarray,
        vital_features: np.ndarray,
        hr_mask: np.ndarray,
        wear_flag: np.ndarray,
        user_id: str,
        date: _date,
    ) -> list[dict]:
        """All 24 hour-slots processed inside one for loop (★ v1.3.4 indentation rule).

        Returns aggregated routine alerts. Wear-status alerts (Plan §7.1/§7.2) are
        appended AFTER the routine alerts as a separate category — see
        `_check_wear_status` for the contract.

        ★ streaming-refactor: the per-slot body is factored into `_process_slot`
        so `StreamingEdgePipeline` can run a SINGLE slot with byte-identical logic.
        This daily loop is behaviour-preserving — slots run 0→23 with the same RAG
        side-effects and alert order as the previous inline version.
        """
        self.model.eval()
        boundary_str, min_today_minutes, min_history_slots = self._slot_loop_config()

        raw_alerts: list[dict | None] = [
            self._process_slot(
                h, minute_embeds, minute_mask, minute_features,
                vital_features, hr_mask, wear_flag, user_id, date,
                boundary_str, min_today_minutes, min_history_slots,
            )
            for h in range(24)
        ]

        # ★ Wear-status alert (Plan §7.1 line 337, §7.2 line 351) — long non-wear
        # produces a SEPARATE alert distinct from routine reasons.
        routine_alerts = aggregate_alerts(raw_alerts)
        wear_alert = self._check_wear_status(wear_flag, date)
        if wear_alert is not None:
            routine_alerts.append(wear_alert)
        return routine_alerts

    def _slot_loop_config(self) -> tuple[str, int, int]:
        if isinstance(self.boundary_policy, dict):
            boundary_str = self.boundary_policy.get("today_neighbor", {}).get("policy", "mask")
        else:
            boundary_str = str(self.boundary_policy)
        min_today_minutes = self.coldstart_policy.get("min_today_minutes", 10)
        min_history_slots = self.coldstart_policy.get("min_history_slots", 30)
        return boundary_str, min_today_minutes, min_history_slots

    def _process_slot(
        self,
        h: int,
        minute_embeds: torch.Tensor,
        minute_mask: torch.Tensor,
        minute_features: np.ndarray,
        vital_features: np.ndarray,
        hr_mask: np.ndarray,
        wear_flag: np.ndarray,
        user_id: str,
        date: _date,
        boundary_str: str,
        min_today_minutes: int,
        min_history_slots: int,
    ) -> dict | None:
        """Process ONE hour-slot `h`; return its raw alert (or None on cold-start/skip).

        Side-effect: inserts this slot into the RAG. Depends only on today's slot h
        (+ its ±1 minute-neighbors from `minute_embeds`) and the past `days_back` days
        at slot h (from RAG) — never on today's OTHER slots — so it is safe to call
        slot-by-slot as data streams in. Slots not yet filled in `minute_embeds`
        (future / gaps) read as zero and are masked by `gather_today_neighbor`.
        """
        with torch.no_grad():
            # 2a. Today neighbor (boundary-safe)
            today_neighbor, today_mask = gather_today_neighbor(
                minute_embeds, minute_mask, h, policy=boundary_str
            )

            # 2b. today center valid?
            center_valid_minutes = int(today_mask[1].sum().item())
            if center_valid_minutes < min_today_minutes:
                slot_summary = build_slot_summary(
                    minute_features[h * 60 : (h + 1) * 60],
                    vital_features[h * 60 : (h + 1) * 60],
                    wear_flag[h * 60 : (h + 1) * 60],
                )
                self._insert_to_rag_coldstart(
                    user_id, date, h,
                    minute_embeds, minute_mask,
                    minute_features, vital_features, wear_flag,
                    slot_summary=slot_summary,
                    valid_for_model=False,   # ★ v1.3.7: today missing → no model history
                )
                return None

            # 2c. RAG history retrieval
            history_data = self.rag.query_history_slots(
                user_id=user_id, anchor_date=date, slot=h, days_back=30
            )
            history_summaries = self.rag.query_history_summaries(
                user_id=user_id, anchor_date=date, slot=h, days_back=30
            )

            # 2d. all-zero history mask → forced cold-start (today valid → accumulate)
            if int(history_data["history_mask"].sum().item()) == 0:
                self._insert_to_rag_coldstart(
                    user_id, date, h,
                    minute_embeds, minute_mask,
                    minute_features, vital_features, wear_flag,
                    valid_for_model=True,
                )
                return None

            # 2e. history-deficient cold-start (today valid)
            if is_coldstart(history_data["history_mask"], min_slots=min_history_slots):
                slot_summary = build_slot_summary(
                    minute_features[h * 60 : (h + 1) * 60],
                    vital_features[h * 60 : (h + 1) * 60],
                    wear_flag[h * 60 : (h + 1) * 60],
                )
                self._insert_to_rag_coldstart(
                    user_id, date, h,
                    minute_embeds, minute_mask,
                    minute_features, vital_features, wear_flag,
                    slot_summary=slot_summary,
                    valid_for_model=True,
                )
                return None

            # 2f. Slot inference
            slot_out = self.model.forward_slot(
                today_neighbor_min_embeds=today_neighbor.unsqueeze(0),
                today_mask=today_mask.unsqueeze(0),
                history_slot_embeds=history_data["slot_embeds"].unsqueeze(0).float().to(self.device),
                day_offset=history_data["day_offset"].unsqueeze(0).to(self.device),
                slot_pos=history_data["slot_pos"].unsqueeze(0).to(self.device),
                day_type=history_data["day_type"].unsqueeze(0).to(self.device),
                history_mask=history_data["history_mask"].unsqueeze(0).float().to(self.device),
                vital_features=torch.from_numpy(vital_features[h * 60 : (h + 1) * 60])
                .float()
                .unsqueeze(0)
                .to(self.device),
                hr_mask=torch.from_numpy(hr_mask[h * 60 : (h + 1) * 60])
                .float()
                .unsqueeze(0)
                .to(self.device),
                wear_flag=torch.from_numpy(wear_flag[h * 60 : (h + 1) * 60])
                .float()
                .unsqueeze(0)
                .to(self.device),
            )

            # 2g. Summary
            slot_summary = build_slot_summary(
                minute_features[h * 60 : (h + 1) * 60],
                vital_features[h * 60 : (h + 1) * 60],
                wear_flag[h * 60 : (h + 1) * 60],
            )

            # 2h. Neighbor summaries (for shift explanation)
            neighbor_summaries = self._build_neighbor_summaries(
                minute_features, vital_features, wear_flag, h
            )

            # 2i. Alert
            raw_alert = generate_alert(
                slot_output=slot_out,
                today_summary=slot_summary,
                history_summaries=history_summaries,
                vital_context=slot_out["vitalguard"],
                today_neighbor_summaries=neighbor_summaries,
                threshold_config=self.threshold_config,
            )

            # 2j. RAG insert  — today_slot_embeds[:, 1, :] (NOT center_cls!)
            self.rag.insert(
                user_id=user_id,
                date=date,
                slot=h,
                slot_embedding=slot_out["today_slot_embeds"][0, 1, :].cpu().numpy().astype(np.float16),
                minute_embeddings=minute_embeds[h * 60 : (h + 1) * 60].cpu().numpy().astype(np.float16),
                slot_tokens=slot_out["slot_minutes"][0, 1, :, :].cpu().numpy().astype(np.float16),
                minute_features=minute_features[h * 60 : (h + 1) * 60].astype(np.float32),
                slot_summary=slot_summary,
                meta={
                    "weekday": date.weekday(),
                    "holiday_flag": is_holiday(date),
                    "wear_completeness": float(wear_flag[h * 60 : (h + 1) * 60].mean()),
                    "mode": "normal",
                },
            )
            return raw_alert

    # ── 4th-pass entry guards ──
    def _validate_daily_inputs(
        self,
        minute_features: np.ndarray,
        vital_features: np.ndarray,
        hr_mask: np.ndarray,
        wear_flag: np.ndarray,
        extra_shape_checks: dict[str, tuple] | None = None,
    ) -> None:
        """Fail fast on truncated/malformed daily inputs.

        ★ 4th-pass: previously a half-day patch_tokens crashed with a cryptic
        broadcast error from inside build_slot_summary. Validate at entry.
        """
        expected = {
            "minute_features": (minute_features, (1440, 12)),
            "vital_features": (vital_features, (1440, 5)),
            "hr_mask": (hr_mask, (1440,)),
            "wear_flag": (wear_flag, (1440,)),
        }
        if extra_shape_checks:
            expected.update(extra_shape_checks)
        for name, (arr, expected_shape) in expected.items():
            assert arr.shape == expected_shape, (
                f"{name} shape mismatch: expected {expected_shape}, got {arr.shape}. "
                "EdgePipeline daily routes require a FULL day (1440 minutes)."
            )

    def _sanitize_inputs(
        self,
        minute_features: np.ndarray,
        vital_features: np.ndarray,
        patch_tokens: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Replace NaN/Inf with 0 in numeric inputs at entry.

        ★ 4th-pass: a single NaN in minute_features used to propagate through
        normalizer→adapter→slot_embedding and crash on the RAG insert NaN assert.
        Sanitizing once at entry contains the blast radius.
        """
        if not np.isfinite(minute_features).all():
            minute_features = np.nan_to_num(minute_features, nan=0.0, posinf=0.0, neginf=0.0)
        if not np.isfinite(vital_features).all():
            vital_features = np.nan_to_num(vital_features, nan=0.0, posinf=0.0, neginf=0.0)
        if patch_tokens is not None and not np.isfinite(patch_tokens).all():
            # Phone-route patch_tokens: caller already passed by reference; we
            # only sanitize the local view via overwrite. Caller's array stays
            # unchanged (np.nan_to_num returns a new array unless copy=False).
            patch_tokens[~np.isfinite(patch_tokens)] = 0.0
        return minute_features, vital_features

    def report_emergency_event(self, event: dict, user_id: str, date: _date) -> dict:
        """Real-time emergency alert path (Plan §8.2 #4).

        Phone forwards hard-fall / SOS events directly — no model inference.
        Produces an immediate high-severity alert independent of routine analysis.

        event['event'] ∈ {'hard_fall', 'sos'}.
        """
        kind = event.get("event", "unknown")
        if kind not in ("hard_fall", "sos"):
            raise ValueError(f"unknown emergency event: {kind}")
        return {
            "severity": "high",
            "kind": "emergency",
            "event": kind,
            "user_id": user_id,
            "time_range": event.get("timestamp", date.isoformat()),
            "recommended_action": "즉시 안부 확인 (응급)",
            "reason_tags": [{"name": kind, "probability": 1.0}],
            "auxiliary_tags": [],
            "comparison": {},
        }

    def _check_wear_status(self, wear_flag: np.ndarray, date: _date) -> dict | None:
        """Detect long non-wear periods and emit a wear_status alert.

        Plan §7.2 "워치 미착용 (장기) → wear_status 별도 알림". Distinct from
        routine alerts: severity reflects daytime non-wear duration only (sleep
        slots 0-6 + 22-23 don't count toward off-body).
        """
        wf = np.asarray(wear_flag)
        if wf.shape[0] != 1440:
            return None
        # Daytime minutes (07:00-22:00) — sleep hours excluded.
        day_window = wf[7 * 60 : 22 * 60]
        off_minutes = int((day_window <= 0.5).sum())
        if off_minutes < 60:  # under 1h non-wear → no alert
            return None
        if off_minutes < 180:
            severity, action = "low", "착용 안내"
        elif off_minutes < 360:
            severity, action = "medium", "보호자 확인"
        else:
            severity, action = "high", "직접 안부 확인"
        return {
            "severity": severity,
            "kind": "wear_status",
            "off_minutes_daytime": off_minutes,
            "time_range": f"{date.isoformat()} 일일 미착용 {off_minutes}분",
            "recommended_action": action,
            "reason_tags": [{"name": "wear_status", "probability": 1.0}],
            "auxiliary_tags": [],
            "comparison": {"today": f"낮 시간 미착용 {off_minutes}분"},
        }

    # ── helpers ──
    def _build_neighbor_summaries(
        self,
        minute_features: np.ndarray,
        vital_features: np.ndarray,
        wear_flag: np.ndarray,
        h: int,
    ) -> dict:
        out: dict[str, dict | None] = {"prev": None, "center": None, "next": None}
        if h > 0:
            out["prev"] = build_slot_summary(
                minute_features[(h - 1) * 60 : h * 60],
                vital_features[(h - 1) * 60 : h * 60],
                wear_flag[(h - 1) * 60 : h * 60],
            )
        out["center"] = build_slot_summary(
            minute_features[h * 60 : (h + 1) * 60],
            vital_features[h * 60 : (h + 1) * 60],
            wear_flag[h * 60 : (h + 1) * 60],
        )
        if h < 23:
            out["next"] = build_slot_summary(
                minute_features[(h + 1) * 60 : (h + 2) * 60],
                vital_features[(h + 1) * 60 : (h + 2) * 60],
                wear_flag[(h + 1) * 60 : (h + 2) * 60],
            )
        return out

    def _insert_to_rag_coldstart(
        self,
        user_id: str,
        date: _date,
        slot: int,
        minute_embeds: torch.Tensor,
        minute_mask: torch.Tensor,
        minute_features: np.ndarray,
        vital_features: np.ndarray,
        wear_flag: np.ndarray,
        slot_summary: dict | None = None,
        valid_for_model: bool | None = None,
    ) -> None:
        if slot_summary is None:
            slot_summary = build_slot_summary(
                minute_features[slot * 60 : (slot + 1) * 60],
                vital_features[slot * 60 : (slot + 1) * 60],
                wear_flag[slot * 60 : (slot + 1) * 60],
            )

        with torch.no_grad():
            center_min = minute_embeds[slot * 60 : (slot + 1) * 60].unsqueeze(0)
            center_mask = minute_mask[slot * 60 : (slot + 1) * 60].unsqueeze(0)
            center_valid_minutes = int(center_mask.sum().item())

            if valid_for_model is None:
                valid_for_model = center_valid_minutes >= self.coldstart_policy.get("min_today_minutes", 10)

            if center_valid_minutes == 0:
                D_slot = getattr(self.model.hourslot_encoder, "out_dim", 512)
                slot_embed = torch.zeros(1, D_slot, device=minute_embeds.device)
                slot_tokens = torch.zeros(1, 60, D_slot, device=minute_embeds.device)
            else:
                slot_embed, slot_tokens = self.model.hourslot_encoder(center_min, center_mask)

        self.rag.insert(
            user_id=user_id,
            date=date,
            slot=slot,
            slot_embedding=slot_embed[0].cpu().numpy().astype(np.float16),
            minute_embeddings=center_min[0].cpu().numpy().astype(np.float16),
            slot_tokens=slot_tokens[0].cpu().numpy().astype(np.float16),
            minute_features=minute_features[slot * 60 : (slot + 1) * 60].astype(np.float32),
            slot_summary=slot_summary,
            meta={
                "mode": "cold_start" if valid_for_model else "missing_today",
                "valid_for_model": bool(valid_for_model),
            },
        )
