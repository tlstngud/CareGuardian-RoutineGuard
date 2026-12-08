"""RAG schemas (Spec §2)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Optional

import numpy as np

# ★ 5th-pass: canonical model_version constant. All RAG writers/readers
# (build_arwise_replay, run_demo, EdgePipeline) MUST agree on this string —
# the manifest validator refuses mismatched DBs (Spec RAG §11.1).
DEFAULT_MODEL_VERSION = "stage5_v1.0"


# Note: SlotRecord is a documentation-only dataclass describing the canonical
# shape of one hour-slot. RAGDatabase.insert accepts these fields as keyword
# arguments (not a SlotRecord instance); query_history_* methods return
# dicts / CPU tensors rather than SlotRecord instances. Keep this dataclass
# in sync with database.insert() args and EMBEDDING_SCHEMAS below.
@dataclass
class SlotRecord:
    """One hour-slot of a user (documentation-only; not instantiated at runtime)."""

    user_id: str
    date: date
    slot: int                       # 0..23

    slot_embedding: np.ndarray      # [512] FP16 — HourSlotEncoder raw (NOT refined / center_cls)
    minute_embeddings: np.ndarray   # [60, 384] FP16 — MinuteEncoder output
    minute_features: np.ndarray     # [60, 12] FP32 — FeatureIdx order, raw unscaled

    slot_summary: dict
    meta: dict = field(default_factory=dict)

    slot_tokens: Optional[np.ndarray] = None  # [60, 512] FP16 — HourSlotEncoder seq (optional)
    inserted_at: datetime = field(default_factory=datetime.now)
    # ★ 6th-pass: keep dataclass default in sync with RAGDatabase default.
    model_version: str = DEFAULT_MODEL_VERSION
    schema_version: str = "1.0"


EMBEDDING_SCHEMAS = {
    "slot_embedding":    (np.float16, (1024,)),
    "minute_embeddings": (np.float16, (60, 768)),
    "slot_tokens":       (np.float16, (60, 1024)),
    "minute_features":   (np.float32, (60, 12)),
}
