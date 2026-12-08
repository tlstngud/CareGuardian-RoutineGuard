"""Memmap-backed storage for RAG embeddings (Spec §3)."""
from __future__ import annotations

import threading
import warnings
from pathlib import Path

import numpy as np


class MemmapStorage:
    """One memmap-backed array storing rows of a fixed shape.

    ★ v1.0.1: DEFAULT_MAX_ROWS reduced to 100K so capstone disk usage stays sane.
    """

    DEFAULT_MAX_ROWS = 100_000

    def __init__(
        self,
        path: Path,
        dtype,
        shape_per_row: tuple[int, ...],
        max_rows: int = DEFAULT_MAX_ROWS,
    ):
        self.path = Path(path)
        self.dtype = dtype
        self.shape_per_row = shape_per_row
        self.max_rows = max_rows
        self.lock = threading.Lock()

        self._row_size = int(np.prod(shape_per_row))

        total_bytes = self._row_size * max_rows * np.dtype(dtype).itemsize
        if total_bytes > 10 * 1024**3:
            warnings.warn(
                f"MemmapStorage at {self.path} will pre-allocate "
                f"{total_bytes / 1024**3:.1f} GB. Consider reducing max_rows."
            )

        if not self.path.exists():
            self._initialize_file()

        full_shape = (max_rows,) + shape_per_row
        self.array = np.memmap(self.path, dtype=dtype, mode="r+", shape=full_shape)
        self._current_size = self._load_size()

    def _initialize_file(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        full_shape = (self.max_rows,) + self.shape_per_row
        arr = np.memmap(self.path, dtype=self.dtype, mode="w+", shape=full_shape)
        arr.flush()
        del arr
        self._save_size(0)

    def append(self, data: np.ndarray) -> int:
        with self.lock:
            if self._current_size >= self.max_rows:
                raise RuntimeError(
                    f"MemmapStorage full at {self.path}: {self._current_size} rows. "
                    "Increase max_rows, or run `python scripts/rag_compaction.py "
                    "--rag-path <db>` to reclaim space from deleted/orphaned rows."
                )
            offset = self._current_size
            self.array[offset] = data.astype(self.dtype)
            self.array.flush()
            self._current_size += 1
            self._save_size(self._current_size)
            return offset

    def read(self, offset: int) -> np.ndarray:
        return self.array[offset].copy()

    def read_batch(self, offsets: list[int]) -> np.ndarray:
        return self.array[offsets].copy()

    def _save_size(self, size: int) -> None:
        """★ Atomic write — temp + os.replace prevents torn writes from mid-process
        crashes. Without this, a partial-write corruption would silently reset
        `_current_size` to 0 on next open, clobbering all stored rows."""
        sf = self.path.with_suffix(self.path.suffix + ".size")
        tmp = sf.with_suffix(sf.suffix + ".tmp")
        tmp.write_text(str(size))
        import os
        os.replace(tmp, sf)

    def _load_size(self) -> int:
        sf = self.path.with_suffix(self.path.suffix + ".size")
        if sf.exists():
            try:
                txt = sf.read_text().strip()
                if not txt:
                    # ★ Empty sidecar is a corruption signal — bail rather than
                    # silently resetting to 0 (which would overwrite live rows).
                    raise RuntimeError(
                        f"MemmapStorage sidecar {sf} is empty (possible torn write). "
                        "Refusing to silently reset. Inspect manually."
                    )
                return int(txt)
            except ValueError as e:
                raise RuntimeError(f"MemmapStorage sidecar {sf} corrupted: {e!r}") from e
        return 0

    def close(self) -> None:
        try:
            del self.array
        except Exception:
            pass


def estimate_disk_usage(schemas: dict, max_rows: int = 100_000) -> dict:
    result: dict[str, int] = {}
    for name, (dtype, shape) in schemas.items():
        row_size = int(np.prod(shape)) * np.dtype(dtype).itemsize
        result[name] = row_size * max_rows
    result["total"] = sum(v for k, v in result.items() if k != "total")
    return result


class MemmapStorageMultiArray:
    """Group MemmapStorage for multiple arrays at one base path."""

    def __init__(
        self,
        base_path: Path,
        schemas: dict,
        max_rows: int = MemmapStorage.DEFAULT_MAX_ROWS,
        enable_slot_tokens: bool = True,
    ):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)

        active = {
            name: s
            for name, s in schemas.items()
            if not (name == "slot_tokens" and not enable_slot_tokens)
        }
        usage = estimate_disk_usage(active, max_rows=max_rows)
        if usage["total"] > 10 * 1024**3:
            warnings.warn(
                f"MemmapStorageMultiArray at {base_path} will pre-allocate "
                f"{usage['total'] / 1024**3:.1f} GB total. Consider reducing max_rows."
            )

        self.storages: dict[str, MemmapStorage | None] = {}
        for name, (dtype, shape) in schemas.items():
            if name == "slot_tokens" and not enable_slot_tokens:
                self.storages[name] = None
                continue
            self.storages[name] = MemmapStorage(
                self.base_path / f"{name}.memmap", dtype, shape, max_rows=max_rows
            )

    def append_record(self, record_data: dict) -> dict:
        offsets: dict[str, int | None] = {}
        for name, data in record_data.items():
            store = self.storages.get(name)
            if data is None or store is None:
                offsets[name] = None
            else:
                offsets[name] = store.append(data)
        return offsets

    def read_record(self, offsets: dict) -> dict:
        result = {}
        for name, offset in offsets.items():
            store = self.storages.get(name)
            if offset is not None and store is not None:
                result[name] = store.read(offset)
        return result

    def close(self) -> None:
        """★ 6th-pass: explicit cleanup. Closes every underlying MemmapStorage."""
        for store in self.storages.values():
            if store is not None:
                try:
                    store.close()
                except Exception:
                    pass
