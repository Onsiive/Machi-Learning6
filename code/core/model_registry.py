"""Registri model CTR untuk mengelola artefak, skema input, dan status kompatibilitas."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.config import DEFAULT_PROBABILITY_THRESHOLD
from core.paths import MODEL_REGISTRY_FILE, MODELS_DIR, safe_resolve

# Status resmi model (sesuai spesifikasi CTR.LAB dalam Bahasa Indonesia)
STATUS_AVAILABLE = "Tersedia"
STATUS_INCOMPLETE = "Tidak Lengkap"
STATUS_NOT_INTEGRATED = "Belum Terintegrasi"
STATUS_INCOMPATIBLE = "Tidak Kompatibel"


@dataclass
class FeatureSpec:
    """Spesifikasi satu fitur input yang dibutuhkan model."""

    name: str
    dtype: str = "float"  # float | int | category | bool | text
    required: bool = True
    description: str = ""
    default: Any = None
    choices: list[Any] | None = None
    min_value: float | None = None
    max_value: float | None = None


@dataclass
class ModelEntry:
    """Representasi lengkap satu entri model pada registri CTR.LAB."""

    model_id: str
    name: str
    model_type: str
    version: str
    description: str
    supported_task: str
    artifact_relative: str | None
    artifact_path: Path | None
    preprocessor_relative: str | None
    preprocessor_path: Path | None
    requires_separate_preprocessor: bool
    evaluation_relative: str | None
    evaluation_path: Path | None
    input_schema: list[FeatureSpec] = field(default_factory=list)
    supports_probability: bool = True
    default_threshold: float = DEFAULT_PROBABILITY_THRESHOLD
    positive_label: str = "Klik (1)"
    negative_label: str = "Tidak Klik (0)"
    adapter_class: str = "sklearn_xgboost"
    notes: str = ""
    # Status komputasi aktual
    artifact_exists: bool = False
    preprocessor_exists: bool = False
    evaluation_exists: bool = False
    status: str = STATUS_NOT_INTEGRATED
    status_detail: str = ""
    raw_metadata: dict[str, Any] = field(default_factory=dict)


def _parse_input_schema(raw_schema: Any) -> list[FeatureSpec]:
    specs: list[FeatureSpec] = []
    if not isinstance(raw_schema, list):
        return specs
    for item in raw_schema:
        if isinstance(item, str) and item.strip():
            specs.append(FeatureSpec(name=item.strip()))
        elif isinstance(item, dict) and item.get("name"):
            choices = item.get("choices")
            specs.append(
                FeatureSpec(
                    name=str(item["name"]).strip(),
                    dtype=str(item.get("dtype") or "float").lower(),
                    required=bool(item.get("required", True)),
                    description=str(item.get("description") or ""),
                    default=item.get("default"),
                    choices=list(choices) if isinstance(choices, list) else None,
                    min_value=float(item["min"]) if item.get("min") is not None else None,
                    max_value=float(item["max"]) if item.get("max") is not None else None,
                )
            )
    return specs


def _resolve_optional_path(base_dir: Path, rel_value: Any) -> tuple[str | None, Path | None, bool, str | None]:
    if not rel_value:
        return None, None, False, None
    rel_str = str(rel_value).strip()
    if not rel_str:
        return None, None, False, None
    try:
        resolved = safe_resolve(base_dir, rel_str)
        return rel_str, resolved, resolved.is_file(), None
    except ValueError as exc:
        return rel_str, None, False, str(exc)


def _compute_status(
    artifact_rel: str | None,
    artifact_exists: bool,
    artifact_err: str | None,
    requires_prep: bool,
    prep_exists: bool,
    prep_err: str | None,
    input_schema: list[FeatureSpec],
    adapter_class: str,
) -> tuple[str, str]:
    supported_adapters = {"sklearn_xgboost", "sklearn", "xgboost", "pipeline", "joblib"}
    if adapter_class.lower() not in supported_adapters:
        return (
            STATUS_INCOMPATIBLE,
            f"Adapter '{adapter_class}' tidak dikenal oleh CTR.LAB.",
        )
    if artifact_err or prep_err:
        return (
            STATUS_INCOMPATIBLE,
            artifact_err or prep_err or "Jalur artefak model tidak valid.",
        )
    if not artifact_rel:
        return (
            STATUS_NOT_INTEGRATED,
            "Lokasi artefak model belum dicantumkan pada models_registry.json.",
        )
    if not artifact_exists:
        return (
            STATUS_INCOMPLETE,
            f"Artefak model '{artifact_rel}' belum ditemukan di data/models/.",
        )
    if requires_prep and not prep_exists:
        return (
            STATUS_INCOMPLETE,
            "Model membutuhkan artefak preprocessing terpisah yang belum tersedia.",
        )
    if not input_schema:
        return (
            STATUS_INCOMPLETE,
            "Skema fitur input (input_schema) belum didefinisikan pada metadata registri.",
        )
    return (
        STATUS_AVAILABLE,
        "Artefak model dan skema input lengkap, siap digunakan untuk inferensi.",
    )


def load_model_registry(
    models_dir: Path | None = None,
    registry_file: Path | None = None,
) -> tuple[list[ModelEntry], list[str]]:
    """Muat seluruh entri model dari models_registry.json dan validasi ketersediaan artefak."""
    target_models_dir = (models_dir or MODELS_DIR).resolve()
    reg_path = (registry_file or MODEL_REGISTRY_FILE).resolve()

    warnings: list[str] = []
    entries: list[ModelEntry] = []

    if not reg_path.exists():
        return entries, warnings

    try:
        raw = json.loads(reg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return entries, [f"Berkas registri model tidak dapat dibaca: {exc}"]

    if isinstance(raw, list):
        raw_items = [x for x in raw if isinstance(x, dict)]
    elif isinstance(raw, dict) and isinstance(raw.get("models"), list):
        raw_items = [x for x in raw["models"] if isinstance(x, dict)]
    else:
        return entries, [
            "Format models_registry.json harus berupa objek dengan kunci 'models' atau daftar."
        ]

    for idx, item in enumerate(raw_items):
        model_id = str(item.get("id") or f"model_{idx + 1}").strip()
        name = str(item.get("name") or model_id).strip()
        adapter_class = str(item.get("adapter") or "sklearn_xgboost").strip()
        requires_prep = bool(item.get("requires_separate_preprocessor", False))

        art_rel, art_path, art_ok, art_err = _resolve_optional_path(
            target_models_dir, item.get("artifact_path")
        )
        prep_rel, prep_path, prep_ok, prep_err = _resolve_optional_path(
            target_models_dir, item.get("preprocessor_path")
        )
        eval_rel, eval_path, eval_ok, _ = _resolve_optional_path(
            target_models_dir, item.get("evaluation_path")
        )

        # Fallback: izinkan path evaluasi relatif terhadap folder registry/models parent
        if eval_rel and not eval_ok and target_models_dir.parent.exists():
            alt_rel, alt_path, alt_ok, _ = _resolve_optional_path(
                target_models_dir.parent, eval_rel
            )
            if alt_ok:
                eval_path, eval_ok = alt_path, alt_ok

        input_schema = _parse_input_schema(item.get("input_schema"))
        status, status_detail = _compute_status(
            artifact_rel=art_rel,
            artifact_exists=art_ok,
            artifact_err=art_err,
            requires_prep=requires_prep,
            prep_exists=prep_ok,
            prep_err=prep_err,
            input_schema=input_schema,
            adapter_class=adapter_class,
        )

        threshold_raw = item.get("default_threshold", DEFAULT_PROBABILITY_THRESHOLD)
        try:
            threshold = float(threshold_raw)
            if not 0.0 < threshold < 1.0:
                threshold = DEFAULT_PROBABILITY_THRESHOLD
        except (TypeError, ValueError):
            threshold = DEFAULT_PROBABILITY_THRESHOLD

        entries.append(
            ModelEntry(
                model_id=model_id,
                name=name,
                model_type=str(item.get("model_type") or "Tidak diketahui"),
                version=str(item.get("version") or "-"),
                description=str(item.get("description") or "Tidak ada deskripsi model."),
                supported_task=str(item.get("supported_task") or "Klasifikasi Biner CTR"),
                artifact_relative=art_rel,
                artifact_path=art_path,
                preprocessor_relative=prep_rel,
                preprocessor_path=prep_path,
                requires_separate_preprocessor=requires_prep,
                evaluation_relative=eval_rel,
                evaluation_path=eval_path,
                input_schema=input_schema,
                supports_probability=bool(item.get("supports_probability", True)),
                default_threshold=threshold,
                positive_label=str(item.get("positive_label") or "Klik (1)"),
                negative_label=str(item.get("negative_label") or "Tidak Klik (0)"),
                adapter_class=adapter_class,
                notes=str(item.get("notes") or ""),
                artifact_exists=art_ok,
                preprocessor_exists=prep_ok,
                evaluation_exists=eval_ok,
                status=status,
                status_detail=status_detail,
                raw_metadata=item,
            )
        )

    return entries, warnings


def get_available_models(entries: list[ModelEntry]) -> list[ModelEntry]:
    """Kembalikan hanya model yang benar-benar siap digunakan untuk prediksi."""
    return [entry for entry in entries if entry.status == STATUS_AVAILABLE]
