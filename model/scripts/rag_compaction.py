"""Compact RAG memmap files — reclaim space from deleted users and orphaned rows.

Memmap append-only behavior means `delete_user` and `_update_existing` leave stale
rows in the binary files. Over time max_rows is exhausted even with low live counts.
This script rebuilds each memmap from live SQLite offsets and rewrites those
offsets in a single transaction.

★ 6th-pass: closes the documented-but-missing compaction path. Error messages in
storage.py:61 and database.py:478 reference "compaction" which now exists.

Usage:
    python scripts/rag_compaction.py --rag-path /data/rag_db --model-version stage5_v1.0

Safe to run while the DB is unused (single-process). Do NOT run concurrent inserts.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import numpy as np

from src.inference.rag import RAGDatabase
from src.inference.rag.schema import DEFAULT_MODEL_VERSION, EMBEDDING_SCHEMAS
from src.inference.rag.storage import MemmapStorage


def compact(rag_path: str | Path, model_version: str = DEFAULT_MODEL_VERSION, dry_run: bool = False) -> dict:
    rag_path = Path(rag_path)
    rag = RAGDatabase(rag_path, model_version=model_version)

    # Collect live rows from SQLite (in INSERT order)
    cur = rag.conn.execute(
        "SELECT id, slot_embedding_offset, minute_embeddings_offset, "
        "slot_tokens_offset, minute_features_offset FROM slots ORDER BY id"
    )
    rows = cur.fetchall()
    live_count = len(rows)
    storage = rag.storage

    stats = {"live_slots": live_count, "compacted": {}, "dry_run": dry_run}

    if live_count == 0:
        rag.close()
        return stats

    # For each array, build a new memmap with only live rows
    for name, (dtype, shape) in EMBEDDING_SCHEMAS.items():
        store = storage.storages.get(name)
        if store is None:
            continue
        old_size = store._current_size
        if old_size == live_count:
            continue  # already compact
        stats["compacted"][name] = (old_size, live_count)

        if dry_run:
            continue

        # Read all live rows into memory (typical capstone scale: 100K * shape; OK)
        if name == "slot_tokens":
            offset_col_idx = 3
        elif name == "slot_embedding":
            offset_col_idx = 1
        elif name == "minute_embeddings":
            offset_col_idx = 2
        elif name == "minute_features":
            offset_col_idx = 4
        else:
            continue

        live_data = []
        for row in rows:
            offset = row[offset_col_idx]
            if offset is None:
                live_data.append(None)
            else:
                live_data.append(store.read(offset))

        # Write a new memmap
        new_path = store.path.with_suffix(store.path.suffix + ".compact")
        new_size_file = new_path.with_suffix(new_path.suffix + ".size")
        full_shape = (store.max_rows,) + store.shape_per_row
        new_arr = np.memmap(new_path, dtype=store.dtype, mode="w+", shape=full_shape)
        new_offset_map: dict[int, int] = {}
        new_idx = 0
        for sql_id, row_data in zip([r[0] for r in rows], live_data):
            if row_data is None:
                continue
            new_arr[new_idx] = row_data
            new_offset_map[sql_id] = new_idx
            new_idx += 1
        new_arr.flush()
        del new_arr

        # Atomic swap
        import os
        os.replace(new_path, store.path)
        new_size_file.write_text(str(new_idx))
        os.replace(new_size_file, store.path.with_suffix(store.path.suffix + ".size"))

        # Update SQL offsets
        if not dry_run:
            for sql_id, new_offset in new_offset_map.items():
                rag.conn.execute(
                    f"UPDATE slots SET {name}_offset = ? WHERE id = ?",
                    (new_offset, sql_id),
                )

    rag.close()
    return stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rag-path", required=True)
    p.add_argument("--model-version", default=DEFAULT_MODEL_VERSION)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    stats = compact(args.rag_path, args.model_version, dry_run=args.dry_run)
    print(f"live slots: {stats['live_slots']}")
    print(f"compaction plan:")
    for name, (old, new) in stats["compacted"].items():
        print(f"  {name}: {old} → {new} ({old - new} rows reclaimed)")
    if args.dry_run:
        print("(dry run; no files modified)")


if __name__ == "__main__":
    main()
