"""RAGDatabase main class (Spec §4-5)."""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import torch

from src.inference.rag.schema import DEFAULT_MODEL_VERSION, EMBEDDING_SCHEMAS
from src.inference.rag.storage import MemmapStorageMultiArray


class RAGDatabase:
    """Single SQLite (rag.sqlite) + memmap-backed embeddings."""

    SCHEMA_VERSION = "1.0"

    def __init__(
        self,
        db_path: str | Path,
        max_rows: int = 100_000,
        enable_slot_tokens: bool = True,
        model_version: str = DEFAULT_MODEL_VERSION,
        force_version_mismatch: bool = False,
    ):
        self.db_path = Path(db_path)
        self.model_version = model_version

        self.db_path.mkdir(parents=True, exist_ok=True)
        (self.db_path / "embeddings").mkdir(exist_ok=True)

        # ★ Validate existing manifest BEFORE overwriting (RAG doc §11.1):
        # model_version change requires explicit rebuild. Silently overwriting
        # would let v2-trained inferences read v1 embeddings.
        self._validate_existing_manifest(force=force_version_mismatch)

        self.conn = sqlite3.connect(
            self.db_path / "rag.sqlite",
            check_same_thread=False,
            isolation_level=None,
        )
        self._setup_sqlite()
        self._init_schema()

        self.storage = MemmapStorageMultiArray(
            self.db_path / "embeddings",
            EMBEDDING_SCHEMAS,
            max_rows=max_rows,
            enable_slot_tokens=enable_slot_tokens,
        )

        self._insert_lock = threading.Lock()
        self._save_manifest()

    def _validate_existing_manifest(self, force: bool = False) -> None:
        manifest_path = self.db_path / "manifest.json"
        if not manifest_path.exists():
            return
        try:
            existing = json.loads(manifest_path.read_text())
        except Exception:
            return
        existing_model = existing.get("model_version")
        existing_schema = existing.get("schema_version")
        if existing_model and existing_model != self.model_version and not force:
            raise RuntimeError(
                f"RAG model_version mismatch at {self.db_path}: stored={existing_model!r}, "
                f"requested={self.model_version!r}. Spec RAG §11.1 requires rebuild on model_version change. "
                f"Pass force_version_mismatch=True to override (NOT recommended)."
            )
        if existing_schema and existing_schema != self.SCHEMA_VERSION and not force:
            raise RuntimeError(
                f"RAG schema_version mismatch at {self.db_path}: stored={existing_schema!r}, "
                f"code={self.SCHEMA_VERSION!r}."
            )

    # ── setup ──
    def _setup_sqlite(self) -> None:
        cur = self.conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON")
        cur.execute("PRAGMA journal_mode = WAL")
        cur.execute("PRAGMA synchronous = NORMAL")
        cur.execute("PRAGMA cache_size = -64000")

    def _init_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                created_at TIMESTAMP NOT NULL,
                last_active_date DATE,
                total_slots INTEGER DEFAULT 0,
                cohort_label INTEGER,
                metadata TEXT
            );

            CREATE TABLE IF NOT EXISTS slots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                date DATE NOT NULL,
                slot INTEGER NOT NULL CHECK (slot >= 0 AND slot <= 23),
                weekday INTEGER NOT NULL,
                is_holiday INTEGER NOT NULL DEFAULT 0,
                slot_embedding_offset INTEGER NOT NULL,
                minute_embeddings_offset INTEGER NOT NULL,
                slot_tokens_offset INTEGER,
                minute_features_offset INTEGER NOT NULL,
                slot_summary TEXT NOT NULL,
                meta TEXT,
                inserted_at TIMESTAMP NOT NULL,
                model_version TEXT NOT NULL,
                schema_version TEXT NOT NULL DEFAULT '1.0',
                UNIQUE(user_id, date, slot),
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_user_date ON slots(user_id, date);
            CREATE INDEX IF NOT EXISTS idx_user_date_slot ON slots(user_id, date, slot);
            CREATE INDEX IF NOT EXISTS idx_user_weekday_slot ON slots(user_id, weekday, slot);
            CREATE INDEX IF NOT EXISTS idx_user_holiday_slot ON slots(user_id, is_holiday, slot);

            CREATE TABLE IF NOT EXISTS replay_scenarios (
                scenario_id TEXT PRIMARY KEY,
                scenario_type TEXT NOT NULL,
                user_id TEXT NOT NULL,
                anchor_date DATE NOT NULL,
                target_slot INTEGER NOT NULL,
                description TEXT,
                metadata TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_scenario_type ON replay_scenarios(scenario_type);
            """
        )

    def _save_manifest(self) -> None:
        manifest = {
            "schema_version": self.SCHEMA_VERSION,
            "model_version": self.model_version,
            "created_at": datetime.now().isoformat(),
            "db_path": str(self.db_path),
        }
        (self.db_path / "manifest.json").write_text(json.dumps(manifest, indent=2))

    # ── user upsert ──
    def _upsert_user(
        self,
        user_id: str,
        current_date: date,
        cohort_label: int | None = None,
        metadata: dict | None = None,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO users (user_id, created_at, last_active_date, total_slots, cohort_label, metadata)
            VALUES (?, ?, ?, 0, ?, ?)
            ON CONFLICT(user_id) DO UPDATE SET
                last_active_date = MAX(last_active_date, excluded.last_active_date)
            """,
            (
                user_id,
                datetime.now().isoformat(),
                current_date.isoformat(),
                cohort_label,
                json.dumps(metadata or {}),
            ),
        )

    # ── insert ──
    def insert(
        self,
        user_id: str,
        date: date,
        slot: int,
        slot_embedding: np.ndarray,
        minute_embeddings: np.ndarray,
        minute_features: np.ndarray,
        slot_summary: dict,
        slot_tokens: np.ndarray | None = None,
        meta: dict | None = None,
        cohort_label: int | None = None,
    ) -> None:
        # validation
        assert isinstance(user_id, str) and user_id, "user_id must be non-empty string"
        assert 0 <= slot <= 23, f"slot must be in [0, 23], got {slot}"
        assert slot_embedding.shape == (1024,), f"slot_embedding shape mismatch: {slot_embedding.shape}"
        assert minute_embeddings.shape == (60, 768), f"minute_embeddings shape mismatch: {minute_embeddings.shape}"
        assert minute_features.shape == (60, 12), f"minute_features shape mismatch: {minute_features.shape}"
        if slot_tokens is not None:
            assert slot_tokens.shape == (60, 1024), f"slot_tokens shape mismatch: {slot_tokens.shape}"
        assert not np.isnan(slot_embedding).any(), "NaN in slot_embedding"
        assert not np.isnan(minute_embeddings).any(), "NaN in minute_embeddings"
        assert not np.isnan(minute_features).any(), "NaN in minute_features"
        if slot_tokens is not None:
            assert not np.isnan(slot_tokens).any(), "NaN in slot_tokens"

        meta = meta or {}
        weekday = date.weekday()
        is_holiday = int(meta.get("holiday_flag", False))

        with self._insert_lock:
            self._upsert_user(user_id, date, cohort_label=cohort_label)
            offsets = self.storage.append_record(
                {
                    "slot_embedding": slot_embedding,
                    "minute_embeddings": minute_embeddings,
                    "slot_tokens": slot_tokens,
                    "minute_features": minute_features,
                }
            )
            try:
                self.conn.execute(
                    """
                    INSERT INTO slots (
                        user_id, date, slot, weekday, is_holiday,
                        slot_embedding_offset, minute_embeddings_offset,
                        slot_tokens_offset, minute_features_offset,
                        slot_summary, meta, inserted_at, model_version, schema_version
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        user_id,
                        date.isoformat(),
                        slot,
                        weekday,
                        is_holiday,
                        offsets["slot_embedding"],
                        offsets["minute_embeddings"],
                        offsets.get("slot_tokens"),
                        offsets["minute_features"],
                        json.dumps(slot_summary),
                        json.dumps(meta),
                        datetime.now().isoformat(),
                        self.model_version,
                        self.SCHEMA_VERSION,
                    ),
                )
                self.conn.execute(
                    "UPDATE users SET total_slots = total_slots + 1 WHERE user_id = ?",
                    (user_id,),
                )
            except sqlite3.IntegrityError as e:
                if "UNIQUE constraint" in str(e):
                    self._update_existing(user_id, date, slot, offsets, slot_summary, meta)
                else:
                    raise

    def _update_existing(self, user_id, date, slot, offsets, slot_summary, meta) -> None:
        self.conn.execute(
            """
            UPDATE slots SET
              slot_embedding_offset=?,
              minute_embeddings_offset=?,
              slot_tokens_offset=?,
              minute_features_offset=?,
              slot_summary=?,
              meta=?,
              inserted_at=?
            WHERE user_id=? AND date=? AND slot=?
            """,
            (
                offsets["slot_embedding"],
                offsets["minute_embeddings"],
                offsets.get("slot_tokens"),
                offsets["minute_features"],
                json.dumps(slot_summary),
                json.dumps(meta),
                datetime.now().isoformat(),
                user_id,
                date.isoformat(),
                slot,
            ),
        )

    # ── queries ──
    def query_history_slots(
        self,
        user_id: str,
        anchor_date: date,
        slot: int,
        days_back: int = 30,
    ) -> dict:
        """30-day × {h-1, h, h+1} retrieval (90 rows). Returns CPU tensors."""
        queries = []
        for day_offset_val in range(days_back):
            d = anchor_date - timedelta(days=days_back - day_offset_val)
            for slot_pos_val, h_neighbor in enumerate([slot - 1, slot, slot + 1]):
                queries.append(
                    {
                        "date": d,
                        "slot": h_neighbor,
                        "day_offset": day_offset_val,
                        "slot_pos": slot_pos_val,
                        "day_type": d.weekday(),
                        "boundary_invalid": h_neighbor < 0 or h_neighbor > 23,
                    }
                )

        valid_queries = [q for q in queries if not q["boundary_invalid"]]
        offset_lookup: dict[tuple[str, int], int] = {}
        if valid_queries:
            placeholders = ",".join(["(?, ?, ?)"] * len(valid_queries))
            params: list = []
            for q in valid_queries:
                params.extend([user_id, q["date"].isoformat(), q["slot"]])
            rows = self.conn.execute(
                f"SELECT date, slot, slot_embedding_offset, meta FROM slots "
                f"WHERE (user_id, date, slot) IN (VALUES {placeholders})",
                params,
            ).fetchall()
            for row in rows:
                meta_dict = json.loads(row[3] or "{}")
                if meta_dict.get("valid_for_model", True) is False:
                    continue
                offset_lookup[(row[0], row[1])] = row[2]

        n = len(queries)
        slot_embeds_np = np.zeros((n, 1024), dtype=np.float32)
        day_offset_np = np.zeros(n, dtype=np.int64)
        slot_pos_np = np.zeros(n, dtype=np.int64)
        day_type_np = np.zeros(n, dtype=np.int64)
        history_mask_np = np.zeros(n, dtype=bool)

        valid_offsets: list[int] = []
        valid_indices: list[int] = []
        for i, q in enumerate(queries):
            day_offset_np[i] = q["day_offset"]
            slot_pos_np[i] = q["slot_pos"]
            day_type_np[i] = q["day_type"]
            if q["boundary_invalid"]:
                continue
            key = (q["date"].isoformat(), q["slot"])
            if key in offset_lookup:
                valid_offsets.append(offset_lookup[key])
                valid_indices.append(i)

        if valid_offsets:
            embeds = self.storage.storages["slot_embedding"].read_batch(valid_offsets)
            for idx, emb in zip(valid_indices, embeds):
                slot_embeds_np[idx] = emb.astype(np.float32)
                history_mask_np[idx] = True

        return {
            "slot_embeds": torch.from_numpy(slot_embeds_np),
            "day_offset": torch.from_numpy(day_offset_np),
            "slot_pos": torch.from_numpy(slot_pos_np),
            "day_type": torch.from_numpy(day_type_np),
            "history_mask": torch.from_numpy(history_mask_np),
        }

    def query_history_summaries(
        self, user_id: str, anchor_date: date, slot: int, days_back: int = 30
    ) -> list[dict]:
        target_dates = [
            (anchor_date - timedelta(days=days_back - i)).isoformat() for i in range(days_back)
        ]
        if not target_dates:
            return []
        placeholders = ",".join(["?"] * len(target_dates))
        rows = self.conn.execute(
            f"SELECT date, slot_summary, meta FROM slots "
            f"WHERE user_id = ? AND slot = ? AND date IN ({placeholders}) "
            f"ORDER BY date ASC",
            [user_id, slot] + target_dates,
        ).fetchall()
        return [
            {"date": row[0], **json.loads(row[1]), "meta": json.loads(row[2]) if row[2] else {}}
            for row in rows
        ]

    def query_history_minutes(
        self, user_id: str, anchor_date: date, slot: int, days_back: int = 30
    ) -> dict:
        queries = []
        for day_offset_val in range(days_back):
            d = anchor_date - timedelta(days=days_back - day_offset_val)
            for slot_pos_val, h_neighbor in enumerate([slot - 1, slot, slot + 1]):
                queries.append(
                    {
                        "date": d,
                        "slot": h_neighbor,
                        "boundary_invalid": h_neighbor < 0 or h_neighbor > 23,
                    }
                )
        valid_queries = [q for q in queries if not q["boundary_invalid"]]
        offset_lookup: dict[tuple[str, int], int] = {}
        if valid_queries:
            placeholders = ",".join(["(?, ?, ?)"] * len(valid_queries))
            params: list = []
            for q in valid_queries:
                params.extend([user_id, q["date"].isoformat(), q["slot"]])
            rows = self.conn.execute(
                f"SELECT date, slot, minute_embeddings_offset, meta FROM slots "
                f"WHERE (user_id, date, slot) IN (VALUES {placeholders})",
                params,
            ).fetchall()
            for row in rows:
                meta_dict = json.loads(row[3] or "{}")
                if meta_dict.get("valid_for_model", True) is False:
                    continue
                offset_lookup[(row[0], row[1])] = row[2]

        n = len(queries)
        minute_embeds_np = np.zeros((n, 60, 768), dtype=np.float32)
        mask_np = np.zeros(n, dtype=bool)
        valid_offsets, valid_indices = [], []
        for i, q in enumerate(queries):
            if q["boundary_invalid"]:
                continue
            key = (q["date"].isoformat(), q["slot"])
            if key in offset_lookup:
                valid_offsets.append(offset_lookup[key])
                valid_indices.append(i)
        if valid_offsets:
            arrs = self.storage.storages["minute_embeddings"].read_batch(valid_offsets)
            for idx, arr in zip(valid_indices, arrs):
                minute_embeds_np[idx] = arr.astype(np.float32)
                mask_np[idx] = True
        return {
            "minute_embeds": torch.from_numpy(minute_embeds_np),
            "history_mask": torch.from_numpy(mask_np),
        }

    def query_arwise_replay(
        self,
        scenario: str,
        user_id: str | None = None,
        scenario_id: str | None = None,
        randomize: bool = False,
    ) -> dict | None:
        cur = self.conn.cursor()
        if scenario_id is not None:
            row = cur.execute(
                "SELECT scenario_id, user_id, anchor_date, target_slot, metadata FROM replay_scenarios "
                "WHERE scenario_id = ?",
                (scenario_id,),
            ).fetchone()
        elif user_id is not None and randomize:
            row = cur.execute(
                "SELECT scenario_id, user_id, anchor_date, target_slot, metadata FROM replay_scenarios "
                "WHERE scenario_type = ? AND user_id = ? ORDER BY RANDOM() LIMIT 1",
                (scenario, user_id),
            ).fetchone()
        elif user_id is not None:
            row = cur.execute(
                "SELECT scenario_id, user_id, anchor_date, target_slot, metadata FROM replay_scenarios "
                "WHERE scenario_type = ? AND user_id = ? ORDER BY scenario_id ASC LIMIT 1",
                (scenario, user_id),
            ).fetchone()
        elif randomize:
            row = cur.execute(
                "SELECT scenario_id, user_id, anchor_date, target_slot, metadata FROM replay_scenarios "
                "WHERE scenario_type = ? ORDER BY RANDOM() LIMIT 1",
                (scenario,),
            ).fetchone()
        else:
            row = cur.execute(
                "SELECT scenario_id, user_id, anchor_date, target_slot, metadata FROM replay_scenarios "
                "WHERE scenario_type = ? ORDER BY scenario_id ASC LIMIT 1",
                (scenario,),
            ).fetchone()
        if row is None:
            return None
        return {
            "scenario_id": row[0],
            "replay_user_id": row[1],
            "anchor_date": date.fromisoformat(row[2]),
            "target_slot": row[3],
            "metadata": json.loads(row[4] or "{}"),
        }

    # ── maintenance ──
    def delete_user(self, user_id: str) -> None:
        """Logical delete (SQLite only). memmap binary is kept; cleanup happens at compaction.

        ★ Lock against concurrent insert: without the same `_insert_lock` an inserter
        thread can recreate the `users` row via `_upsert_user` after this DELETE,
        resurrecting partial state.
        """
        with self._insert_lock:
            self.conn.execute("DELETE FROM users WHERE user_id=?", (user_id,))

    def get_stats(self, user_id: str | None = None) -> dict:
        cur = self.conn.cursor()
        if user_id:
            row = cur.execute(
                "SELECT total_slots, last_active_date, created_at FROM users WHERE user_id=?",
                (user_id,),
            ).fetchone()
            if row is None:
                return {"user_id": user_id, "exists": False}
            date_range = cur.execute(
                "SELECT MIN(date), MAX(date) FROM slots WHERE user_id=?",
                (user_id,),
            ).fetchone()
            return {
                "user_id": user_id,
                "exists": True,
                "total_slots": row[0],
                "last_active_date": row[1],
                "created_at": row[2],
                "first_slot_date": date_range[0],
                "last_slot_date": date_range[1],
            }
        row = cur.execute("SELECT COUNT(*), COUNT(DISTINCT user_id) FROM slots").fetchone()
        return {"total_slots": row[0], "total_users": row[1]}

    def close(self) -> None:
        """★ 6th-pass: close SQLite AND memmap storage to release FDs (was leaking ~3 FDs/instance)."""
        try:
            self.conn.close()
        except Exception:
            pass
        try:
            self.storage.close()
        except Exception:
            pass

    def __enter__(self) -> "RAGDatabase":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
