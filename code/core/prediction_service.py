"""Layanan orkestrasi prediksi CTR tunggal dan batch berbasis inferensi model nyata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from core.model_adapter import create_adapter
from core.model_registry import ModelEntry


@dataclass
class PredictionResult:
    """Hasil inferensi model CTR beserta ringkasan statistik aktual."""

    model_id: str
    model_name: str
    model_version: str
    prediction_type: str  # "Tunggal" | "Batch"
    source_label: str
    record_count: int
    threshold_used: float | None
    supports_probability: bool
    results_df: pd.DataFrame
    mean_probability: float | None
    min_probability: float | None
    max_probability: float | None
    positive_count: int | None
    positive_rate: float | None
    warnings: list[str]


def _execute_prediction(
    entry: ModelEntry,
    input_df: pd.DataFrame,
    prediction_type: str,
    source_label: str,
    threshold: float | None = None,
) -> PredictionResult:
    adapter = create_adapter(entry)
    validation = adapter.validate_schema(input_df)
    if not validation.is_valid:
        raise ValueError(
            "Input tidak memenuhi skema model. Kolom yang belum ada: "
            + ", ".join(validation.missing_columns)
        )

    active_threshold = (
        float(threshold) if threshold is not None else float(entry.default_threshold)
    )
    probs = adapter.predict_proba(input_df)
    preds = adapter.predict(input_df, threshold=active_threshold if probs is not None else None)

    out_df = input_df.copy().reset_index(drop=True)
    if probs is not None:
        out_df["Probabilitas_CTR"] = np.round(probs, 6)
        out_df["Probabilitas_CTR_(%)"] = np.round(probs * 100.0, 2)
        mean_p = float(np.mean(probs))
        min_p = float(np.min(probs))
        max_p = float(np.max(probs))
    else:
        mean_p = min_p = max_p = None

    out_df["Prediksi_Kelas"] = preds
    out_df["Interpretasi_Kelas"] = [
        entry.positive_label if int(v) == 1 else entry.negative_label
        if str(v).strip() in ("0", "1")
        else str(v)
        for v in preds
    ]

    try:
        numeric_preds = pd.to_numeric(pd.Series(preds), errors="coerce")
        if numeric_preds.notna().all() and set(numeric_preds.unique()).issubset({0, 1}):
            pos_count = int((numeric_preds == 1).sum())
            pos_rate = float(pos_count / len(preds)) if len(preds) > 0 else 0.0
        else:
            pos_count = None
            pos_rate = None
    except Exception:
        pos_count = None
        pos_rate = None

    return PredictionResult(
        model_id=entry.model_id,
        model_name=entry.name,
        model_version=entry.version,
        prediction_type=prediction_type,
        source_label=source_label,
        record_count=int(len(out_df)),
        threshold_used=active_threshold if probs is not None else None,
        supports_probability=probs is not None,
        results_df=out_df,
        mean_probability=mean_p,
        min_probability=min_p,
        max_probability=max_p,
        positive_count=pos_count,
        positive_rate=pos_rate,
        warnings=validation.warnings,
    )


def predict_single(
    entry: ModelEntry,
    record: dict[str, Any],
    threshold: float | None = None,
    *,
    source_label: str = "Input Manual (1 Baris)",
) -> PredictionResult:
    """Jalankan inferensi CTR untuk satu baris input."""
    single_df = pd.DataFrame([record])
    return _execute_prediction(
        entry=entry,
        input_df=single_df,
        prediction_type="Tunggal",
        source_label=source_label,
        threshold=threshold,
    )


def predict_batch(
    entry: ModelEntry,
    df: pd.DataFrame,
    source_label: str,
    threshold: float | None = None,
    max_rows: int | None = None,
) -> PredictionResult:
    """Jalankan inferensi CTR massal dari dataset internal."""
    if df.empty:
        raise ValueError("Dataset yang dipilih kosong sehingga prediksi tidak dapat dijalankan.")
    target_df = df.head(max_rows).copy() if max_rows is not None and len(df) > max_rows else df
    return _execute_prediction(
        entry=entry,
        input_df=target_df,
        prediction_type="Batch",
        source_label=source_label,
        threshold=threshold,
    )
