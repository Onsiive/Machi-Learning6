"""Adapter model terstandar untuk integrasi Scikit-learn, XGBoost, dan Codex di masa depan."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import sys
from typing import Any

import joblib
import numpy as np
import pandas as pd

from core.model_registry import ModelEntry, STATUS_AVAILABLE
from core.paths import PROJECT_ROOT


@dataclass
class SchemaValidationResult:
    """Hasil validasi kolom input terhadap skema model."""

    is_valid: bool
    missing_columns: list[str]
    extra_columns: list[str]
    warnings: list[str]


class BaseCTRModelAdapter(ABC):
    """Kontrak antarmuka standar agar model baru mudah diintegrasikan oleh Codex."""

    def __init__(self, entry: ModelEntry) -> None:
        self.entry = entry
        self.model: Any = None
        self.preprocessor: Any = None

    @abstractmethod
    def load_model(self) -> Any:
        """Muat artefak model dari lokasi yang terdaftar."""

    @abstractmethod
    def load_preprocessor(self) -> Any:
        """Muat artefak preprocessing terpisah bila tersedia."""

    @abstractmethod
    def validate_schema(self, df: pd.DataFrame) -> SchemaValidationResult:
        """Validasi kesesuaian DataFrame input terhadap skema fitur model."""

    @abstractmethod
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray | None:
        """Hasilkan probabilitas kelas positif (CTR) atau None bila tidak didukung."""

    @abstractmethod
    def predict(self, df: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        """Hasilkan prediksi kelas biner."""

    def get_metadata(self) -> dict[str, Any]:
        """Kembalikan ringkasan metadata model."""
        return {
            "id": self.entry.model_id,
            "name": self.entry.name,
            "model_type": self.entry.model_type,
            "version": self.entry.version,
            "supported_task": self.entry.supported_task,
            "status": self.entry.status,
            "supports_probability": self.entry.supports_probability,
            "default_threshold": self.entry.default_threshold,
            "feature_count": len(self.entry.input_schema),
            "features": [spec.name for spec in self.entry.input_schema],
        }


class SklearnXGBoostAdapter(BaseCTRModelAdapter):
    """Adapter generik yang mendukung Pipeline Scikit-learn, estimator Joblib, dan XGBoost."""

    def load_model(self) -> Any:
        if self.entry.status != STATUS_AVAILABLE:
            raise RuntimeError(f"Model belum siap digunakan: {self.entry.status_detail}")
        if self.entry.artifact_path is None or not self.entry.artifact_path.exists():
            raise FileNotFoundError("Artefak model tidak ditemukan di direktori internal.")
        if self.model is None:
            # Artefak CTRModel menyimpan referensi ke modul ctr_model di root repo.
            project_root = str(PROJECT_ROOT)
            if project_root not in sys.path:
                sys.path.insert(0, project_root)
            self.model = joblib.load(self.entry.artifact_path)
        return self.model

    def load_preprocessor(self) -> Any:
        if self.preprocessor is not None:
            return self.preprocessor
        if self.entry.preprocessor_path and self.entry.preprocessor_path.exists():
            self.preprocessor = joblib.load(self.entry.preprocessor_path)
        elif self.entry.requires_separate_preprocessor:
            raise FileNotFoundError("Artefak preprocessing wajib tidak ditemukan.")
        return self.preprocessor

    def validate_schema(self, df: pd.DataFrame) -> SchemaValidationResult:
        required_cols = [s.name for s in self.entry.input_schema if s.required]
        all_schema_cols = [s.name for s in self.entry.input_schema]
        present_cols = set(df.columns)

        missing = [c for c in required_cols if c not in present_cols]
        extra = [c for c in df.columns if c not in all_schema_cols]
        warnings: list[str] = []

        if extra:
            warnings.append(
                f"{len(extra)} kolom tambahan tidak digunakan oleh model: {', '.join(extra[:6])}"
                + ("..." if len(extra) > 6 else "")
            )
        for spec in self.entry.input_schema:
            if spec.name in present_cols and df[spec.name].isna().any():
                miss_n = int(df[spec.name].isna().sum())
                warnings.append(f"Kolom '{spec.name}' memiliki {miss_n} nilai kosong.")

        return SchemaValidationResult(
            is_valid=len(missing) == 0,
            missing_columns=missing,
            extra_columns=extra,
            warnings=warnings,
        )

    def _prepare_features(self, df: pd.DataFrame) -> Any:
        ordered_cols = [s.name for s in self.entry.input_schema]
        validation = self.validate_schema(df)
        if not validation.is_valid:
            raise ValueError(
                f"Kolom wajib tidak ditemukan pada input: {', '.join(validation.missing_columns)}"
            )
        subset = df[[c for c in ordered_cols if c in df.columns]].copy()

        # Koersi tipe ringan sesuai input_schema tanpa mengarang nilai
        for spec in self.entry.input_schema:
            if spec.name not in subset.columns:
                continue
            if spec.dtype in ("int", "integer"):
                subset[spec.name] = pd.to_numeric(subset[spec.name], errors="coerce")
            elif spec.dtype in ("float", "numeric", "number"):
                subset[spec.name] = pd.to_numeric(subset[spec.name], errors="coerce")
            elif spec.dtype in ("bool", "boolean"):
                subset[spec.name] = subset[spec.name].astype(bool)

        preprocessor = self.load_preprocessor()
        if preprocessor is not None:
            return preprocessor.transform(subset)
        return subset

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray | None:
        model = self.load_model()
        if not self.entry.supports_probability or not hasattr(model, "predict_proba"):
            return None
        features = self._prepare_features(df)
        probs = np.asarray(model.predict_proba(features), dtype=float)
        if probs.ndim == 2 and probs.shape[1] >= 2:
            return probs[:, 1]
        if probs.ndim == 1:
            return probs
        return None

    def predict(self, df: pd.DataFrame, threshold: float | None = None) -> np.ndarray:
        model = self.load_model()
        active_threshold = (
            float(threshold)
            if threshold is not None
            else float(self.entry.default_threshold)
        )
        probs = self.predict_proba(df)
        if probs is not None:
            return (probs >= active_threshold).astype(int)
        features = self._prepare_features(df)
        return np.asarray(model.predict(features))


def create_adapter(entry: ModelEntry) -> BaseCTRModelAdapter:
    """Factory adapter berdasarkan metadata model."""
    return SklearnXGBoostAdapter(entry)
