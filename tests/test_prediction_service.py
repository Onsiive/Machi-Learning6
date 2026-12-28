"""Pengujian unit untuk layanan prediksi, adapter model, dan riwayat SQLite."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.history_service import (
    delete_history_entry,
    get_history_detail,
    list_prediction_history,
    record_prediction_session,
)
from core.model_registry import load_model_registry
from core.prediction_service import predict_batch, predict_single


def _setup_tiny_model(tmp_path: Path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    X = pd.DataFrame({"fitur_a": [0.1, 0.2, 0.8, 0.9], "fitur_b": [0.0, 0.1, 0.9, 1.0]})
    y = np.array([0, 0, 1, 1])
    model = LogisticRegression().fit(X, y)
    joblib.dump(model, models_dir / "lr_test.joblib")

    reg_file = tmp_path / "models_registry.json"
    reg_file.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "lr_test",
                        "name": "LR Uji",
                        "version": "0.1.0",
                        "artifact_path": "lr_test.joblib",
                        "supports_probability": True,
                        "default_threshold": 0.5,
                        "input_schema": [
                            {"name": "fitur_a", "dtype": "float", "required": True},
                            {"name": "fitur_b", "dtype": "float", "required": True},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    entries, _ = load_model_registry(models_dir=models_dir, registry_file=reg_file)
    return entries[0]


def test_single_batch_prediction_and_history_sqlite(tmp_path: Path) -> None:
    entry = _setup_tiny_model(tmp_path)
    db_file = tmp_path / "history.db"

    single_res = predict_single(entry, {"fitur_a": 0.85, "fitur_b": 0.92}, threshold=0.5)
    assert single_res.record_count == 1
    assert single_res.mean_probability is not None
    assert 0.0 <= single_res.mean_probability <= 1.0

    rec_id = record_prediction_session(single_res, db_path=db_file)
    assert rec_id >= 1

    batch_df = pd.DataFrame({"fitur_a": [0.1, 0.9], "fitur_b": [0.05, 0.95]})
    batch_res = predict_batch(entry, batch_df, source_label="Dataset Sintetik Uji", threshold=0.5)
    assert batch_res.record_count == 2
    assert "Probabilitas_CTR" in batch_res.results_df.columns
    record_prediction_session(batch_res, db_path=db_file)

    hist_df = list_prediction_history(db_path=db_file)
    assert len(hist_df) == 2

    detail = get_history_detail(rec_id, db_path=db_file)
    assert detail is not None
    assert len(detail["sample_records"]) == 1

    assert delete_history_entry(rec_id, db_path=db_file) is True
    assert len(list_prediction_history(db_path=db_file)) == 1


def test_prediction_rejects_missing_required_column(tmp_path: Path) -> None:
    entry = _setup_tiny_model(tmp_path)
    bad_df = pd.DataFrame({"fitur_a": [0.5]})
    with pytest.raises(ValueError):
        predict_batch(entry, bad_df, source_label="Dataset Kurang Kolom")
