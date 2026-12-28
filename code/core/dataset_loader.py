"""Pemuat dataset CSV dan Parquet yang aman dan tervalidasi."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from core.config import SUPPORTED_DATASET_EXTENSIONS
from core.dataset_registry import DatasetEntry


@dataclass
class LoadedDataset:
    """Hasil pemuatan dataset beserta metadata ringkas."""

    entry: DatasetEntry
    dataframe: pd.DataFrame
    row_count: int
    column_count: int
    memory_mb: float
    truncated: bool = False


def load_dataset_file(
    file_path: Path,
    max_rows: int | None = None,
) -> pd.DataFrame:
    """Muat berkas CSV atau Parquet dengan penanganan error yang jelas."""
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"Berkas dataset tidak ditemukan: {file_path.name}")

    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_DATASET_EXTENSIONS:
        raise ValueError(
            f"Format berkas '{suffix}' tidak didukung. Gunakan {', '.join(SUPPORTED_DATASET_EXTENSIONS)}."
        )

    try:
        if suffix == ".csv":
            df = pd.read_csv(file_path, nrows=max_rows, low_memory=False)
        else:
            df = pd.read_parquet(file_path)
            if max_rows is not None and len(df) > max_rows:
                df = df.head(max_rows).copy()
    except Exception as exc:
        raise RuntimeError(f"Gagal membaca dataset '{file_path.name}': {exc}") from exc

    return df


def load_dataset_entry(
    entry: DatasetEntry,
    max_rows: int | None = None,
) -> LoadedDataset:
    """Muat DatasetEntry menjadi LoadedDataset lengkap."""
    if not entry.exists or entry.file_path is None:
        reason = entry.error or "Berkas dataset belum tersedia di data/datasets/."
        raise FileNotFoundError(reason)

    raw_df = load_dataset_file(entry.file_path, max_rows=max_rows)
    truncated = max_rows is not None and len(raw_df) == max_rows
    memory_mb = float(raw_df.memory_usage(deep=True).sum() / (1024 * 1024))

    return LoadedDataset(
        entry=entry,
        dataframe=raw_df,
        row_count=int(raw_df.shape[0]),
        column_count=int(raw_df.shape[1]),
        memory_mb=memory_mb,
        truncated=truncated,
    )
