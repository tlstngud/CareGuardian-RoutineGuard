"""ArWISE Replay builder (RAG §6)."""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np
import torch

from src.data.feature_schema import FEATURE_DIM, FeatureIdx
from src.data.synthetic_anomaly import (
    inject_activity_drop,
    inject_prolonged_inactivity,
    inject_walk_missing,
)
from src.inference.rag.database import RAGDatabase


def build_slot_summary_from_features(minute_features: np.ndarray) -> dict:
    """[60, 12] → slot_summary dict (unscaled raw input)."""
    walking_minutes = int((minute_features[:, int(FeatureIdx.WALKING_FREQ_DOMINANT)] > 0.5).sum())
    return {
        "walking_minutes": walking_minutes,
        "mean_activity_intensity": float(minute_features[:, int(FeatureIdx.ACTIVITY_INTENSITY)].mean()),
        "still_ratio": float(minute_features[:, int(FeatureIdx.STILL_RATIO)].mean()),
        "movement_entropy_mean": float(minute_features[:, int(FeatureIdx.MOVEMENT_ENTROPY)].mean()),
        "acc_magnitude_mean": float(minute_features[:, int(FeatureIdx.ACC_MAGNITUDE_MEAN)].mean()),
        "hr_mean": 0.0,
        "hr_std": 0.0,
        "wear_ratio": 1.0,
    }


@dataclass
class ArWISEReplayBuilder:
    """Builds a synthetic 30-day history per scenario and writes it into the RAG."""

    arwise_dataset: Any
    feature_adapter: Any
    hourslot_encoder: Any
    normalizer: Any
    rag: RAGDatabase
    replay_user_prefix: str = "replay_"
    device: str = "cuda"

    def build_user_30day(
        self,
        arwise_user_id: str,
        anchor_date: date,
        scenario: str = "normal",
        scenario_idx: int = 0,
        replay_user_id: str | None = None,
    ) -> dict:
        if replay_user_id is None:
            replay_user_id = f"{self.replay_user_prefix}{scenario}_{scenario_idx:03d}_{arwise_user_id}"

        history_dates = [anchor_date - timedelta(days=days_back) for days_back in range(1, 31)]
        history_dates.reverse()

        history_records = self._extract_user_records(arwise_user_id, history_dates)
        today_records = self._extract_user_records(arwise_user_id, [anchor_date])

        target_slot = self._choose_target_slot(scenario) if scenario != "normal" else 12
        today_records = self._apply_scenario_today(today_records, anchor_date, target_slot, scenario, history_records)

        n_inserted = self._insert_history_to_rag(replay_user_id, history_records, source_arwise_user_id=arwise_user_id)

        today_minute_features = self._assemble_today_features(today_records, anchor_date)
        today_minute_mask = (np.abs(today_minute_features).sum(axis=-1) > 1e-6).astype(np.float32)

        today_vital_features = self._generate_mock_vital(today_records)
        today_hr_mask = np.ones(1440, dtype=np.float32)
        today_wear_flag = np.ones(1440, dtype=np.float32)

        return {
            "replay_user_id": replay_user_id,
            "anchor_date": anchor_date,
            "target_slot": target_slot,
            "scenario": scenario,
            "n_inserted_history_slots": n_inserted,
            "today_minute_features": today_minute_features,
            "today_minute_mask": today_minute_mask,
            "today_vital_features": today_vital_features,
            "today_hr_mask": today_hr_mask,
            "today_wear_flag": today_wear_flag,
            "ground_truth": self._get_ground_truth(scenario, target_slot),
        }

    # ── helpers ──
    def _extract_user_records(self, arwise_user_id: str, dates: list[date]) -> dict:
        """Returns {(date, slot): minute_features [60, 12] raw}.

        ArWISE dataset access is project-specific; here we fall back to deterministic
        synthetic features so the pipeline boots end-to-end.
        """
        rng = np.random.default_rng(abs(hash(arwise_user_id)) % (2**32))
        out: dict[tuple[date, int], np.ndarray] = {}
        for d in dates:
            for slot in range(24):
                feats = rng.standard_normal((60, FEATURE_DIM)).astype(np.float32)
                # bias activity toward day-time slots
                if 7 <= slot <= 20:
                    feats[:, int(FeatureIdx.ACTIVITY_INTENSITY)] += 0.6
                    feats[:, int(FeatureIdx.WALKING_FREQ_DOMINANT)] = np.abs(feats[:, int(FeatureIdx.WALKING_FREQ_DOMINANT)])
                out[(d, slot)] = feats
        return out

    def _insert_history_to_rag(self, replay_user_id, history_records, source_arwise_user_id: str | None = None) -> int:
        n = 0
        for (d, slot), minute_features in history_records.items():
            mf_norm = self.normalizer.transform(minute_features)
            with torch.no_grad():
                me = self.feature_adapter(torch.from_numpy(mf_norm).float().to(self.device))  # [60, 384]
                me_batch = me.unsqueeze(0)
                slot_embed, slot_tokens = self.hourslot_encoder(me_batch)
            self.rag.insert(
                user_id=replay_user_id,
                date=d,
                slot=slot,
                slot_embedding=slot_embed[0].detach().cpu().numpy().astype(np.float16),
                minute_embeddings=me.detach().cpu().numpy().astype(np.float16),
                slot_tokens=slot_tokens[0].detach().cpu().numpy().astype(np.float16),
                minute_features=minute_features,
                slot_summary=build_slot_summary_from_features(minute_features),
                meta={
                    "mode": "replay",
                    "scenario": "history",
                    "source_arwise_user": source_arwise_user_id or "unknown",
                },
            )
            n += 1
        return n

    def _apply_scenario_today(self, today_records, anchor_date, target_slot, scenario, history_records):
        if scenario == "normal":
            return today_records
        anchor_key = (anchor_date, target_slot)
        if anchor_key not in today_records:
            return today_records

        if scenario == "shift":
            # ★ Audit fix: use the canonical synthetic_anomaly.inject_routine_time_shift
            # (one-way move: center → h+1, center cleared) so replay and Stage 5
            # training produce the SAME shift signal. _merge_patterns dropped 9 of 12
            # channels — training distribution mismatch.
            next_key = (anchor_date, target_slot + 1)
            if next_key in today_records and target_slot + 1 <= 23:
                # Replay operates on a {(date, slot): [60, 12]} dict, not [3, 60, 12].
                # Apply the one-way move directly.
                today_records[next_key] = today_records[anchor_key].copy()
            today_records[anchor_key] = inject_walk_missing(today_records[anchor_key])
        elif scenario == "missing":
            today_records[anchor_key] = inject_walk_missing(today_records[anchor_key])
        elif scenario == "prolonged_inactivity":
            for s in range(target_slot, min(target_slot + 4, 24)):
                k = (anchor_date, s)
                if k in today_records:
                    today_records[k] = inject_prolonged_inactivity(today_records[k])
        elif scenario == "activity_drop":
            today_records[anchor_key] = inject_activity_drop(today_records[anchor_key])
        return today_records

    @staticmethod
    def _merge_patterns(target: np.ndarray, donor: np.ndarray) -> np.ndarray:
        # take donor's walking-like channels, keep target's gravity-related channels
        out = target.copy()
        out[:, int(FeatureIdx.WALKING_FREQ_DOMINANT)] = donor[:, int(FeatureIdx.WALKING_FREQ_DOMINANT)]
        out[:, int(FeatureIdx.MOVEMENT_ENTROPY)] = donor[:, int(FeatureIdx.MOVEMENT_ENTROPY)]
        out[:, int(FeatureIdx.ACTIVITY_INTENSITY)] = donor[:, int(FeatureIdx.ACTIVITY_INTENSITY)]
        return out

    def _assemble_today_features(self, today_records, anchor_date) -> np.ndarray:
        out = np.zeros((1440, FEATURE_DIM), dtype=np.float32)
        for slot in range(24):
            k = (anchor_date, slot)
            if k in today_records:
                out[slot * 60 : (slot + 1) * 60] = today_records[k]
        return out

    def _generate_mock_vital(self, today_records) -> np.ndarray:
        rng = np.random.default_rng(2026)
        hr = rng.normal(75, 5, size=1440).astype(np.float32)
        hr_std = np.abs(rng.normal(2.0, 0.4, size=1440)).astype(np.float32)
        activity = np.abs(rng.normal(0.5, 0.3, size=1440)).astype(np.float32)
        t = np.arange(1440)
        time_sin = np.sin(2 * np.pi * t / 1440).astype(np.float32)
        time_cos = np.cos(2 * np.pi * t / 1440).astype(np.float32)
        return np.stack([hr, hr_std, activity, time_sin, time_cos], axis=1)

    def _get_ground_truth(self, scenario: str, target_slot: int) -> dict:
        gt = {
            "normal": {"severity": "none", "reasons": [], "slot": None},
            "shift": {"severity": "medium", "reasons": ["routine_time_shift"], "slot": target_slot},
            "missing": {"severity": "medium", "reasons": ["walk_missing"], "slot": target_slot},
            "prolonged_inactivity": {"severity": "high", "reasons": ["prolonged_inactivity"], "slot": target_slot},
            "activity_drop": {"severity": "low", "reasons": ["activity_drop"], "slot": target_slot},
        }
        return gt.get(scenario, {})

    def _choose_target_slot(self, scenario: str) -> int:
        if scenario in ("shift", "missing"):
            return random.choice(range(7, 11))
        if scenario == "prolonged_inactivity":
            return random.choice(range(13, 17))
        if scenario == "activity_drop":
            return random.choice(range(9, 18))
        return 12
