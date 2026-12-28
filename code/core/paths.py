"""Manajemen jalur (path) yang portabel, relatif, dan aman terhadap traversal."""

from __future__ import annotations

import os
from pathlib import Path

# Root proyek dihitung secara dinamis dari lokasi file ini: CTR-LAB/code/core/paths.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CODE_DIR = PROJECT_ROOT / "code"
STYLES_DIR = CODE_DIR / "styles"
ASSETS_DIR = CODE_DIR / "assets"
IMAGES_DIR = ASSETS_DIR / "images"
ICONS_DIR = ASSETS_DIR / "icons"

# Dukungan override lewat environment variable untuk Code Ocean / Docker
DATA_DIR = Path(os.environ.get("CTR_LAB_DATA_DIR", PROJECT_ROOT / "data")).resolve()
DATASETS_DIR = DATA_DIR / "datasets"
MODELS_DIR = DATA_DIR / "models"
REGISTRY_DIR = DATA_DIR / "registry"

RESULTS_DIR = Path(os.environ.get("CTR_LAB_RESULTS_DIR", PROJECT_ROOT / "results")).resolve()
FIGURES_DIR = RESULTS_DIR / "figures"
REPORTS_DIR = RESULTS_DIR / "reports"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"

DATASET_REGISTRY_FILE = REGISTRY_DIR / "datasets_registry.json"
MODEL_REGISTRY_FILE = REGISTRY_DIR / "models_registry.json"
HISTORY_DB_FILE = PREDICTIONS_DIR / "prediction_history.db"


def ensure_runtime_dirs() -> None:
    """Pastikan seluruh direktori runtime tersedia tanpa menimpa data yang ada."""
    for folder in (
        DATASETS_DIR,
        MODELS_DIR,
        REGISTRY_DIR,
        FIGURES_DIR,
        REPORTS_DIR,
        PREDICTIONS_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)


def safe_resolve(base_dir: Path, relative_path: str | Path) -> Path:
    """Resolve jalur relatif di dalam base_dir dan tolak upaya path traversal."""
    base_resolved = base_dir.resolve()
    candidate = (base_resolved / Path(relative_path)).resolve()
    if candidate != base_resolved and base_resolved not in candidate.parents:
        raise ValueError(
            f"Akses jalur ditolak karena berada di luar direktori yang diizinkan: {relative_path}"
        )
    return candidate


def display_relative_path(path: Path | None) -> str:
    """Tampilkan jalur relatif terhadap root proyek agar tidak membocorkan path lokal."""
    if path is None:
        return "-"
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return path.name
