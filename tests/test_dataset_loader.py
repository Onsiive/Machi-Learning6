"""Pengujian unit untuk registri, pemuat dataset, dan inspektor skema dinamis."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.dataset_loader import load_dataset_entry
from core.dataset_registry import discover_datasets
from core.paths import safe_resolve
from core.schema_inspector import inspect_dataset


def test_empty_dataset_registry_does_not_crash(tmp_path: Path) -> None:
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    reg_file = tmp_path / "datasets_registry.json"
    reg_file.write_text('{"datasets": []}', encoding="utf-8")

    entries, warnings = discover_datasets(datasets_dir=ds_dir, registry_file=reg_file)
    assert entries == []
    assert warnings == []


def test_discover_and_load_csv_and_parquet(tmp_path: Path) -> None:
    ds_dir = tmp_path / "datasets"
    ds_dir.mkdir()
    df_sample = pd.DataFrame(
        {
            "umur_pengguna": [21, 35, 29, None, 21],
            "perangkat": ["mobile", "desktop", "mobile", "tablet", "mobile"],
            "click": [0, 1, 0, 1, 0],
        }
    )
    csv_path = ds_dir / "uji_ctr.csv"
    pq_path = ds_dir / "uji_ctr.parquet"
    df_sample.to_csv(csv_path, index=False)
    df_sample.to_parquet(pq_path, index=False)

    reg_file = tmp_path / "datasets_registry.json"
    reg_file.write_text(
        json.dumps(
            {
                "datasets": [
                    {
                        "id": "uji_csv",
                        "name": "Dataset Uji CSV",
                        "file": "uji_ctr.csv",
                        "target_column": "click",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    entries, warnings = discover_datasets(datasets_dir=ds_dir, registry_file=reg_file)
    assert warnings == []
    assert len(entries) == 2

    csv_entry = next(e for e in entries if e.dataset_id == "uji_csv")
    loaded = load_dataset_entry(csv_entry)
    assert loaded.row_count == 5
    assert loaded.column_count == 3

    profile = inspect_dataset(loaded.dataframe, declared_target=csv_entry.target_column)
    assert profile.target_column == "click"
    assert profile.target_is_declared is True
    assert profile.total_missing == 1
    assert "umur_pengguna" in profile.numeric_columns
    assert "perangkat" in profile.categorical_columns
    assert not profile.correlation_matrix.empty


def test_safe_resolve_blocks_path_traversal(tmp_path: Path) -> None:
    base = tmp_path / "safe"
    base.mkdir()
    with pytest.raises(ValueError):
        safe_resolve(base, "../secret.csv")
