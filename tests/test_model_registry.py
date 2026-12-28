"""Pengujian unit untuk registri model dan validasi status kompatibilitas."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

CODE_DIR = Path(__file__).resolve().parents[1] / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from core.evaluation_service import load_evaluation_bundle
from core.model_registry import (
    STATUS_AVAILABLE,
    STATUS_INCOMPLETE,
    STATUS_INCOMPATIBLE,
    STATUS_NOT_INTEGRATED,
    get_available_models,
    load_model_registry,
)


def test_empty_model_registry_graceful(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    reg_file = tmp_path / "models_registry.json"
    reg_file.write_text('{"models": []}', encoding="utf-8")

    entries, warnings = load_model_registry(models_dir=models_dir, registry_file=reg_file)
    assert entries == []
    assert warnings == []
    assert get_available_models(entries) == []


def test_model_statuses_and_evaluation_loading(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    # Buat satu artefak model mini asli untuk pengujian
    X = np.array([[0.1, 1.0], [0.9, 0.0], [0.2, 1.0], [0.8, 0.0]])
    y = np.array([0, 1, 0, 1])
    clf = LogisticRegression().fit(X, y)
    joblib.dump(clf, models_dir / "tiny_lr.joblib")

    eval_path = models_dir / "tiny_lr_eval.json"
    eval_path.write_text(
        json.dumps(
            {
                "evaluation_dataset": "synth_eval",
                "metrics": {"roc_auc": 0.91, "log_loss": 0.32},
                "confusion_matrix": [[2, 0], [0, 2]],
            }
        ),
        encoding="utf-8",
    )

    reg_file = tmp_path / "models_registry.json"
    reg_file.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "id": "ready_model",
                        "name": "LR Ready",
                        "artifact_path": "tiny_lr.joblib",
                        "evaluation_path": "tiny_lr_eval.json",
                        "input_schema": [
                            {"name": "f1", "dtype": "float"},
                            {"name": "f2", "dtype": "float"},
                        ],
                    },
                    {
                        "id": "missing_artifact",
                        "name": "Model Belum Ada",
                        "artifact_path": "tidak_ada.joblib",
                        "input_schema": [{"name": "f1", "dtype": "float"}],
                    },
                    {
                        "id": "unintegrated",
                        "name": "Draft Model",
                    },
                    {
                        "id": "bad_adapter",
                        "name": "Adapter Asing",
                        "adapter": "custom_unknown",
                        "artifact_path": "tiny_lr.joblib",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    entries, warnings = load_model_registry(models_dir=models_dir, registry_file=reg_file)
    assert warnings == []
    by_id = {e.model_id: e for e in entries}
    assert by_id["ready_model"].status == STATUS_AVAILABLE
    assert by_id["missing_artifact"].status == STATUS_INCOMPLETE
    assert by_id["unintegrated"].status == STATUS_NOT_INTEGRATED
    assert by_id["bad_adapter"].status == STATUS_INCOMPATIBLE

    bundle = load_evaluation_bundle(by_id["ready_model"])
    assert bundle.has_artifact is True
    assert bundle.metrics["roc_auc"] == 0.91
    assert "f1_score" not in bundle.metrics
