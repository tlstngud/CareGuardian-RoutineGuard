"""RAG tests (RAG doc §12.1 + valid_for_model regressions)."""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from src.inference.rag import RAGDatabase


@pytest.fixture
def tiny_rag(tmp_path):
    return RAGDatabase(tmp_path / "rag_db", max_rows=128, enable_slot_tokens=False)


def make_fake_record() -> dict:
    return {
        "slot_embedding": np.random.randn(1024).astype(np.float16),
        "minute_embeddings": np.random.randn(60, 768).astype(np.float16),
        "minute_features": np.random.randn(60, 12).astype(np.float32),
        "slot_summary": {"walking_minutes": 12, "hr_mean": 75.0},
    }


# ── basic ──────────────────────────────────────────────────────────────
def test_insert_and_query_basic(tiny_rag):
    rec = make_fake_record()
    tiny_rag.insert("user1", date(2026, 1, 15), 9, meta={"weekday": 3}, **rec)

    stats = tiny_rag.get_stats("user1")
    assert stats["exists"]
    assert stats["total_slots"] == 1

    result = tiny_rag.query_history_slots("user1", date(2026, 1, 16), 9, days_back=30)
    assert result["slot_embeds"].shape == (90, 1024)
    assert int(result["history_mask"].sum().item()) == 1


def test_boundary_slot_zero(tiny_rag):
    rec = make_fake_record()
    tiny_rag.insert("u", date(2026, 1, 15), 0, **rec)
    result = tiny_rag.query_history_slots("u", date(2026, 1, 16), 0, days_back=30)
    assert bool(result["history_mask"][29 * 3 + 0].item()) is False
    assert bool(result["history_mask"][29 * 3 + 1].item()) is True


def test_boundary_slot_23(tiny_rag):
    rec = make_fake_record()
    tiny_rag.insert("u", date(2026, 1, 15), 23, **rec)
    result = tiny_rag.query_history_slots("u", date(2026, 1, 16), 23, days_back=30)
    assert bool(result["history_mask"][29 * 3 + 2].item()) is False


# ── validation ──────────────────────────────────────────────────────────
def test_validation_shape_mismatch(tiny_rag):
    with pytest.raises(AssertionError, match="slot_embedding shape"):
        tiny_rag.insert(
            "u",
            date.today(),
            0,
            slot_embedding=np.zeros(256, dtype=np.float16),
            minute_embeddings=np.zeros((60, 768), dtype=np.float16),
            minute_features=np.zeros((60, 12), dtype=np.float32),
            slot_summary={},
        )


def test_validation_nan(tiny_rag):
    bad = np.zeros(1024, dtype=np.float16)
    bad[0] = np.nan
    with pytest.raises(AssertionError, match="NaN"):
        tiny_rag.insert(
            "u",
            date.today(),
            0,
            slot_embedding=bad,
            minute_embeddings=np.zeros((60, 768), dtype=np.float16),
            minute_features=np.zeros((60, 12), dtype=np.float32),
            slot_summary={},
        )


def test_validation_slot_range(tiny_rag):
    rec = make_fake_record()
    with pytest.raises(AssertionError, match="slot must be"):
        tiny_rag.insert("u", date.today(), 24, **rec)


# ── update / duplicate ──
def test_unique_constraint_update(tiny_rag):
    rec1 = make_fake_record()
    rec1["slot_summary"] = {"v": 1, "walking_minutes": 5}
    rec2 = make_fake_record()
    rec2["slot_summary"] = {"v": 2, "walking_minutes": 10}
    tiny_rag.insert("u", date(2026, 1, 15), 0, **rec1)
    tiny_rag.insert("u", date(2026, 1, 15), 0, **rec2)
    summaries = tiny_rag.query_history_summaries("u", date(2026, 1, 16), 0, days_back=2)
    assert summaries[-1]["v"] == 2


def test_day_offset_direction(tiny_rag):
    rec = make_fake_record()
    tiny_rag.insert("u", date(2026, 1, 16) - timedelta(days=30), 9, **rec)
    tiny_rag.insert("u", date(2026, 1, 16) - timedelta(days=1), 9, **rec)
    result = tiny_rag.query_history_slots("u", date(2026, 1, 16), 9, days_back=30)
    assert bool(result["history_mask"][0 * 3 + 1].item()) is True
    assert bool(result["history_mask"][29 * 3 + 1].item()) is True
    assert bool(result["history_mask"][14 * 3 + 1].item()) is False


# ── valid_for_model (v1.0.5 / v1.0.6 / v1.0.7) ──
def test_valid_for_model_false_excluded(tiny_rag):
    rec = make_fake_record()
    tiny_rag.insert("u", date(2026, 1, 15), 9, **rec, meta={"mode": "cold_start", "valid_for_model": False})
    result = tiny_rag.query_history_slots("u", date(2026, 1, 16), 9, days_back=30)
    assert bool(result["history_mask"][29 * 3 + 1].item()) is False
    summaries = tiny_rag.query_history_summaries("u", date(2026, 1, 16), 9, days_back=2)
    assert len(summaries) == 1  # still visible to caregiver view


def test_valid_coldstart_record_counts_as_history(tiny_rag):
    """If we don't honour valid_for_model=True, the first 30 days are unreachable."""
    rec = make_fake_record()
    tiny_rag.insert("u", date(2026, 1, 15), 9, **rec, meta={"mode": "cold_start", "valid_for_model": True})
    result = tiny_rag.query_history_slots("u", date(2026, 1, 16), 9, days_back=30)
    assert bool(result["history_mask"][29 * 3 + 1].item()) is True
    for i in range(1, 30):
        tiny_rag.insert(
            "u",
            date(2026, 1, 15) - timedelta(days=i),
            9,
            **make_fake_record(),
            meta={"mode": "cold_start", "valid_for_model": True},
        )
    result = tiny_rag.query_history_slots("u", date(2026, 1, 16), 9, days_back=30)
    valid_center_count = sum(bool(result["history_mask"][d * 3 + 1].item()) for d in range(30))
    assert valid_center_count == 30


# ── cold-start helper ──
def test_cold_start_detection():
    import torch

    from src.inference.coldstart import is_coldstart

    mask = torch.zeros(90, dtype=torch.bool)
    mask[:20] = True
    assert is_coldstart(mask, min_slots=30) is True
    mask[:35] = True
    assert is_coldstart(mask, min_slots=30) is False


# ── delete ──
def test_delete_user_cascade(tiny_rag):
    rec = make_fake_record()
    tiny_rag.insert("u", date.today(), 0, **rec)
    assert tiny_rag.get_stats("u")["total_slots"] == 1
    tiny_rag.delete_user("u")
    assert tiny_rag.get_stats("u")["exists"] is False


def test_real_replay_separation(tmp_path):
    rag_real = RAGDatabase(tmp_path / "rag_real", max_rows=64, enable_slot_tokens=False)
    rag_replay = RAGDatabase(tmp_path / "rag_replay", max_rows=64, enable_slot_tokens=False)
    rec = make_fake_record()
    rag_real.insert("user1", date.today(), 0, **rec)
    rag_replay.insert("replay_user", date.today(), 0, **rec)
    assert rag_real.get_stats("user1")["exists"]
    assert rag_real.get_stats("replay_user")["exists"] is False
    assert rag_replay.get_stats("replay_user")["exists"]


def test_query_returns_cpu_tensor(tiny_rag):
    rec = make_fake_record()
    tiny_rag.insert("u", date(2026, 1, 15), 9, **rec)
    result = tiny_rag.query_history_slots("u", date(2026, 1, 16), 9, days_back=30)
    assert result["slot_embeds"].device.type == "cpu"
    assert result["history_mask"].device.type == "cpu"


def test_rag_context_manager_closes_resources(tmp_path):
    """★ 6th-pass: RAGDatabase supports with-statement and releases memmap FDs."""
    import os
    before = len(os.listdir(f"/proc/{os.getpid()}/fd"))
    for _ in range(5):
        with RAGDatabase(tmp_path / f"rag_{_}", max_rows=32, enable_slot_tokens=False) as rag:
            rag.insert("u", date.today(), 0, **make_fake_record())
    after = len(os.listdir(f"/proc/{os.getpid()}/fd"))
    # Allow a small per-DB residual but no proportional growth.
    assert after - before < 10, f"FD leak: before={before}, after={after}"


def test_manifest_version_mismatch_refuses(tmp_path):
    """★ RAG §11.1: model_version change requires explicit rebuild."""
    rag = RAGDatabase(tmp_path / "rag_ver", max_rows=32, enable_slot_tokens=False, model_version="v1.0")
    rag.insert("u", date.today(), 0, **make_fake_record())
    rag.close()
    with pytest.raises(RuntimeError, match="model_version mismatch"):
        RAGDatabase(tmp_path / "rag_ver", max_rows=32, enable_slot_tokens=False, model_version="v2.0")
    rag2 = RAGDatabase(
        tmp_path / "rag_ver", max_rows=32, enable_slot_tokens=False,
        model_version="v2.0", force_version_mismatch=True,
    )
    assert rag2.get_stats("u")["exists"]


def test_storage_sidecar_atomic_corruption_refuses(tmp_path):
    """★ Sidecar must use atomic write + refuse corrupt sidecar (not silently reset)."""
    from src.inference.rag.storage import MemmapStorage

    path = tmp_path / "test.memmap"
    store = MemmapStorage(path, np.float32, (4,), max_rows=8)
    store.append(np.arange(4, dtype=np.float32))
    store.append(np.arange(4, 8, dtype=np.float32))
    sf = path.with_suffix(path.suffix + ".size")
    assert int(sf.read_text()) == 2
    sf.write_text("")
    with pytest.raises(RuntimeError, match="empty"):
        MemmapStorage(path, np.float32, (4,), max_rows=8)
