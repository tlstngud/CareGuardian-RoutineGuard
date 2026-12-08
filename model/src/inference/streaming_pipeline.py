"""StreamingEdgePipeline — incremental hourly inference.

Instead of re-running the full 1440-minute day every hour, this processes ONE
hour-slot (60 minutes) as it arrives. Each slot's judgment depends only on that
slot (+ its ±1 minute-neighbors) and the past days at that slot (from the RAG) —
never on today's other slots (see `RAGDatabase.query_history_slots`, which queries
past days only) — so the day can be consumed slot-by-slot with the SAME per-slot
math as `EdgePipeline.process_daily_embeddings` (they share `_process_slot`).

Exactness vs the daily batch:
  * `feature_adapter` is per-minute (row-wise), so encoding 60 min at a time equals
    encoding 1440 min at once — the minute embeds are byte-identical.
  * The one real difference is the FUTURE neighbor: when hour h arrives, hour h+1
    has not happened, so its neighbor is masked — exactly how the daily loop already
    masks slot 23's next-neighbor. `process_day_full` fills the whole day first and
    therefore reproduces the daily batch result exactly (used to verify the refactor).

State: a per-user zero-initialised day buffer that fills as hours stream in; the
previous hour supplies the prev-neighbor. Reset on date rollover.
"""
from __future__ import annotations

from datetime import date as _date

import numpy as np
import torch

from src.inference.alert_aggregator import aggregate_alerts
from src.inference.edge_pipeline import EdgePipeline


class _DayBuffer:
    """Full-day buffers, zero-initialised; slots fill in as hours arrive.
    Un-arrived slots (future hours, gaps) stay zero → masked downstream."""

    def __init__(self, minute_dim: int, device: str):
        self.minute_embeds = torch.zeros(1440, minute_dim, device=device)
        self.minute_mask = torch.zeros(1440, device=device)
        self.minute_features = np.zeros((1440, 12), np.float32)
        self.vital_features = np.zeros((1440, 5), np.float32)
        self.hr_mask = np.zeros(1440, np.float32)
        self.wear_flag = np.zeros(1440, np.float32)
        self.raw_alerts: dict[int, dict | None] = {}
        self.filled: set[int] = set()


class StreamingEdgePipeline(EdgePipeline):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._state: dict[str, tuple[_date, _DayBuffer]] = {}
        self._mdim: int | None = None

    # ── streaming state ──
    def reset_user_day(self, user_id: str) -> None:
        """Drop a user's in-progress day (call at date rollover or eviction)."""
        self._state.pop(user_id, None)

    def _minute_dim(self) -> int:
        if self._mdim is None:
            with torch.no_grad():
                probe = torch.zeros(1, 12, device=self.device)
                self._mdim = int(self.model.feature_adapter(probe).shape[-1])
        return self._mdim

    def _buffer_for(self, user_id: str, date: _date) -> _DayBuffer:
        cur = self._state.get(user_id)
        if cur is None or cur[0] != date:
            buf = _DayBuffer(self._minute_dim(), self.device)
            self._state[user_id] = (date, buf)
            return buf
        return cur[1]

    def _write_hour(self, buf: _DayBuffer, hour: int,
                    minute_features_raw: np.ndarray, vital_features: np.ndarray,
                    hr_mask: np.ndarray, wear_flag: np.ndarray,
                    minute_mask: np.ndarray | None) -> None:
        minute_features_raw, vital_features = self._sanitize_inputs(minute_features_raw, vital_features)
        if minute_mask is None:
            mm = (np.abs(minute_features_raw).sum(axis=-1) > 1e-6).astype(np.float32)
        else:
            mm = minute_mask.astype(np.float32)
        s, e = hour * 60, (hour + 1) * 60
        mf_norm = self.normalizer.transform(minute_features_raw)
        with torch.no_grad():
            emb = self.model.feature_adapter(torch.from_numpy(mf_norm).float().to(self.device))
        buf.minute_embeds[s:e] = emb
        buf.minute_mask[s:e] = torch.from_numpy(mm).float().to(self.device)
        buf.minute_features[s:e] = minute_features_raw
        buf.vital_features[s:e] = vital_features
        buf.hr_mask[s:e] = hr_mask
        buf.wear_flag[s:e] = wear_flag
        buf.filled.add(hour)

    # ── incremental hourly update ──
    def process_hourly_update(
        self,
        minute_features_raw: np.ndarray,   # [60, 12]
        vital_features: np.ndarray,        # [60, 5]
        hr_mask: np.ndarray,               # [60]
        wear_flag: np.ndarray,             # [60]
        user_id: str,
        date: _date,
        hour: int,
        minute_mask: np.ndarray | None = None,
    ) -> dict:
        """Ingest one hour (60 min) at slot `hour`, run THAT slot only, and return
        the updated 'day-so-far' judgment. 24 hourly calls == one daily batch,
        but each call costs ~1/24 of the minute-encode + a single forward_slot.
        """
        assert 0 <= hour <= 23, f"hour must be 0..23, got {hour}"
        assert minute_features_raw.shape == (60, 12), f"minute_features_raw expected (60,12), got {minute_features_raw.shape}"
        assert vital_features.shape == (60, 5), f"vital_features expected (60,5), got {vital_features.shape}"
        if self.normalizer is None:
            raise RuntimeError("StreamingEdgePipeline requires a FeatureNormalizer (pass normalizer_path).")
        self.model.eval()

        buf = self._buffer_for(user_id, date)
        self._write_hour(buf, hour, minute_features_raw, vital_features, hr_mask, wear_flag, minute_mask)

        boundary_str, min_today_minutes, min_history_slots = self._slot_loop_config()
        raw_alert = self._process_slot(
            hour, buf.minute_embeds, buf.minute_mask, buf.minute_features,
            buf.vital_features, buf.hr_mask, buf.wear_flag, user_id, date,
            boundary_str, min_today_minutes, min_history_slots,
        )
        buf.raw_alerts[hour] = raw_alert

        ordered = [buf.raw_alerts.get(h) for h in range(hour + 1)]
        return {
            "hour": hour,
            "slot_alert": raw_alert,
            "day_so_far_alerts": aggregate_alerts(ordered),
        }

    # ── full-day via the streaming buffer (batch-equivalent; for verification) ──
    def process_day_full(
        self,
        minute_features_raw: np.ndarray,   # [1440, 12]
        vital_features: np.ndarray,        # [1440, 5]
        hr_mask: np.ndarray,               # [1440]
        wear_flag: np.ndarray,             # [1440]
        user_id: str,
        date: _date,
        minute_mask: np.ndarray | None = None,
    ) -> list[dict]:
        """Fill the whole day first, THEN process slots 0→23 (full neighbors present).
        Reproduces `EdgePipeline.process_replay_batch` exactly — used to prove the
        streaming refactor is byte-faithful before trusting the realtime path.
        """
        assert minute_features_raw.shape == (1440, 12)
        self.model.eval()
        self.reset_user_day(user_id)
        buf = self._buffer_for(user_id, date)
        for h in range(24):
            mm = None if minute_mask is None else minute_mask[h * 60:(h + 1) * 60]
            self._write_hour(
                buf, h,
                minute_features_raw[h * 60:(h + 1) * 60], vital_features[h * 60:(h + 1) * 60],
                hr_mask[h * 60:(h + 1) * 60], wear_flag[h * 60:(h + 1) * 60], mm,
            )
        boundary_str, min_today_minutes, min_history_slots = self._slot_loop_config()
        raw_alerts = []
        for h in range(24):
            a = self._process_slot(
                h, buf.minute_embeds, buf.minute_mask, buf.minute_features,
                buf.vital_features, buf.hr_mask, buf.wear_flag, user_id, date,
                boundary_str, min_today_minutes, min_history_slots,
            )
            buf.raw_alerts[h] = a
            raw_alerts.append(a)
        routine_alerts = aggregate_alerts(raw_alerts)
        wear_alert = self._check_wear_status(buf.wear_flag, date)
        if wear_alert is not None:
            routine_alerts.append(wear_alert)
        return routine_alerts
