"""Layanan pemuatan artefak evaluasi model nyata (tanpa metrik rekaan)."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from core.model_registry import ModelEntry

# Kunci metrik klasifikasi standar yang didukung
SUPPORTED_METRICS = [
    ("accuracy", "Accuracy", "Proporsi seluruh prediksi yang tepat."),
    ("precision", "Precision", "Ketepatan prediksi klik agar tidak banyak false positive."),
    ("recall", "Recall", "Kemampuan menangkap klik aktual dari seluruh klik yang terjadi."),
    ("f1_score", "F1-score", "Rata-rata harmonis antara Precision dan Recall."),
    ("roc_auc", "ROC-AUC", "Daya pisah model antara kelas klik dan tidak klik di semua threshold."),
    ("pr_auc", "PR-AUC", "Kualitas presisi-recall, sangat krusial saat rasio klik timpang."),
    ("log_loss", "Log Loss", "Kualitas kalibrasi probabilitas (semakin rendah semakin baik)."),
    ("brier_score", "Brier Score", "Rata-rata kuadrat selisih probabilitas dan label aktual."),
]


@dataclass
class EvaluationBundle:
    """Kumpulan artefak evaluasi yang benar-benar tersedia untuk sebuah model."""

    model_id: str
    model_name: str
    model_version: str
    has_artifact: bool
    metrics: dict[str, float] = field(default_factory=dict)
    confusion_matrix: list[list[int]] | None = None
    roc_curve: dict[str, list[float]] | None = None
    pr_curve: dict[str, list[float]] | None = None
    calibration_curve: dict[str, list[float]] | None = None
    feature_importance: list[dict[str, Any]] | None = None
    probability_distribution: dict[str, Any] | None = None
    evaluation_dataset: str | None = None
    evaluated_at: str | None = None
    sample_count: int | None = None
    notes: str | None = None
    error: str | None = None


def _extract_metrics(raw_metrics: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    if not isinstance(raw_metrics, dict):
        return out
    alias_map = {
        "f1": "f1_score",
        "f1-score": "f1_score",
        "auc": "roc_auc",
        "roc-auc": "roc_auc",
        "pr-auc": "pr_auc",
        "average_precision": "pr_auc",
        "logloss": "log_loss",
        "brier": "brier_score",
    }
    for k, v in raw_metrics.items():
        if v is None:
            continue
        norm_key = str(k).strip().lower().replace(" ", "_")
        norm_key = alias_map.get(norm_key, norm_key)
        try:
            out[norm_key] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def load_evaluation_bundle(entry: ModelEntry) -> EvaluationBundle:
    """Muat JSON evaluasi aktual dari evaluation_path model."""
    if not entry.evaluation_exists or entry.evaluation_path is None:
        return EvaluationBundle(
            model_id=entry.model_id,
            model_name=entry.name,
            model_version=entry.version,
            has_artifact=False,
        )

    try:
        raw = json.loads(entry.evaluation_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return EvaluationBundle(
            model_id=entry.model_id,
            model_name=entry.name,
            model_version=entry.version,
            has_artifact=False,
            error=f"Gagal membaca artefak evaluasi: {exc}",
        )

    if not isinstance(raw, dict):
        return EvaluationBundle(
            model_id=entry.model_id,
            model_name=entry.name,
            model_version=entry.version,
            has_artifact=False,
            error="Format JSON evaluasi tidak valid (harus berupa objek).",
        )

    metrics = _extract_metrics(raw.get("metrics", {}))
    evaluation_dataset = raw.get("evaluation_dataset")
    evaluated_at = raw.get("evaluated_at")
    model_key = entry.raw_metadata.get("evaluation_model_key")
    test_metrics = raw.get("test_metrics")
    if model_key and isinstance(test_metrics, dict):
        metrics = _extract_metrics(test_metrics.get(model_key))
        evaluation_dataset = evaluation_dataset or "Split test (metadata training)"
        evaluated_at = evaluated_at or raw.get("created")
    cm = raw.get("confusion_matrix") if isinstance(raw.get("confusion_matrix"), list) else None
    roc = raw.get("roc_curve") if isinstance(raw.get("roc_curve"), dict) else None
    pr = raw.get("pr_curve") if isinstance(raw.get("pr_curve"), dict) else None
    cal = raw.get("calibration_curve") if isinstance(raw.get("calibration_curve"), dict) else None
    fi = raw.get("feature_importance") if isinstance(raw.get("feature_importance"), list) else None
    pdist = (
        raw.get("probability_distribution")
        if isinstance(raw.get("probability_distribution"), dict)
        else None
    )

    sample_count = None
    if raw.get("sample_count") is not None:
        try:
            sample_count = int(raw["sample_count"])
        except (TypeError, ValueError):
            sample_count = None

    return EvaluationBundle(
        model_id=entry.model_id,
        model_name=entry.name,
        model_version=entry.version,
        has_artifact=True,
        metrics=metrics,
        confusion_matrix=cm,
        roc_curve=roc,
        pr_curve=pr,
        calibration_curve=cal,
        feature_importance=fi,
        probability_distribution=pdist,
        evaluation_dataset=str(evaluation_dataset) if evaluation_dataset else None,
        evaluated_at=str(evaluated_at) if evaluated_at else None,
        sample_count=sample_count,
        notes=str(raw.get("notes")) if raw.get("notes") else None,
    )


def build_comparison_table(bundles: list[EvaluationBundle]) -> pd.DataFrame:
    """Bangun tabel perbandingan lintas model hanya untuk metrik yang benar-benar tersedia."""
    rows = []
    for bundle in bundles:
        if not bundle.has_artifact or not bundle.metrics:
            continue
        row: dict[str, Any] = {
            "Model": bundle.model_name,
            "Versi": bundle.model_version,
            "Dataset Evaluasi": bundle.evaluation_dataset or "-",
        }
        for key, label, _ in SUPPORTED_METRICS:
            row[label] = round(bundle.metrics[key], 4) if key in bundle.metrics else None
        rows.append(row)
    return pd.DataFrame(rows)
