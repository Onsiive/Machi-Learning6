"""Registri dataset internal untuk penemuan otomatis dan metadata terstruktur."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from core.config import SUPPORTED_DATASET_EXTENSIONS
from core.paths import DATASET_REGISTRY_FILE, DATASETS_DIR, safe_resolve


@dataclass
class DatasetEntry:
    """Representasi satu entri dataset di dalam registri CTR.LAB."""

    dataset_id: str
    name: str
    file_path: Path | None
    relative_file: str
    file_format: str
    description: str = "Dataset periklanan internal."
    target_column: str | None = None
    source: str = "Penemuan otomatis direktori internal"
    version: str = "-"
    tags: list[str] = field(default_factory=list)
    feature_descriptions: dict[str, str] = field(default_factory=dict)
    registered: bool = False
    exists: bool = False
    size_bytes: int = 0
    error: str | None = None


def _read_registry_json(registry_path: Path) -> tuple[list[dict[str, Any]], str | None]:
    if not registry_path.exists():
        return [], None
    try:
        raw = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [], f"Berkas registri dataset tidak dapat dibaca: {exc}"

    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)], None
    if isinstance(raw, dict):
        items = raw.get("datasets", [])
        if isinstance(items, list):
            return [item for item in items if isinstance(item, dict)], None
    return [], "Format datasets_registry.json harus berupa objek dengan kunci 'datasets' atau daftar."


def discover_datasets(
    datasets_dir: Path | None = None,
    registry_file: Path | None = None,
) -> tuple[list[DatasetEntry], list[str]]:
    """Temukan dataset terdaftar dan dataset CSV/Parquet di data/datasets/."""
    target_dir = (datasets_dir or DATASETS_DIR).resolve()
    reg_path = (registry_file or DATASET_REGISTRY_FILE).resolve()

    warnings: list[str] = []
    entries: list[DatasetEntry] = []
    seen_files: set[Path] = set()

    raw_items, reg_error = _read_registry_json(reg_path)
    if reg_error:
        warnings.append(reg_error)

    # 1. Proses entri terdaftar dari datasets_registry.json
    for idx, item in enumerate(raw_items):
        ds_id = str(item.get("id") or f"dataset_{idx + 1}").strip()
        name = str(item.get("name") or ds_id).strip()
        rel_file = str(item.get("file") or "").strip()
        file_format = Path(rel_file).suffix.lower().lstrip(".") or str(item.get("format") or "-").lower()

        resolved_path: Path | None = None
        exists = False
        size_bytes = 0
        err: str | None = None

        if not rel_file:
            err = "Lokasi berkas dataset belum ditentukan pada registri."
        else:
            try:
                resolved_path = safe_resolve(target_dir, rel_file)
                seen_files.add(resolved_path)
                if resolved_path.suffix.lower() not in SUPPORTED_DATASET_EXTENSIONS:
                    err = f"Format tidak didukung: {resolved_path.suffix or 'tanpa ekstensi'}."
                elif resolved_path.is_file():
                    exists = True
                    size_bytes = resolved_path.stat().st_size
                else:
                    err = "Berkas dataset tidak ditemukan di folder data/datasets/."
            except ValueError as exc:
                err = str(exc)

        raw_tags = item.get("tags", [])
        tags = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else []
        feat_desc = item.get("feature_descriptions", {})
        if not isinstance(feat_desc, dict):
            feat_desc = {}

        entries.append(
            DatasetEntry(
                dataset_id=ds_id,
                name=name,
                file_path=resolved_path,
                relative_file=rel_file or "-",
                file_format=file_format.upper() if file_format else "-",
                description=str(item.get("description") or "Tidak ada deskripsi tambahan."),
                target_column=str(item["target_column"]).strip() if item.get("target_column") else None,
                source=str(item.get("source") or "Registri internal"),
                version=str(item.get("version") or "-"),
                tags=tags,
                feature_descriptions={str(k): str(v) for k, v in feat_desc.items()},
                registered=True,
                exists=exists,
                size_bytes=size_bytes,
                error=err,
            )
        )

    # 2. Pindai otomatis folder data/datasets/ untuk berkas yang belum tercantum di registri
    if target_dir.exists():
        for file_path in sorted(target_dir.rglob("*")):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in SUPPORTED_DATASET_EXTENSIONS:
                continue
            resolved = file_path.resolve()
            if resolved in seen_files:
                continue
            rel = str(resolved.relative_to(target_dir))
            pretty_name = resolved.stem.replace("_", " ").replace("-", " ").title()
            entries.append(
                DatasetEntry(
                    dataset_id=f"auto_{resolved.stem.lower().replace(' ', '_')}",
                    name=pretty_name,
                    file_path=resolved,
                    relative_file=rel,
                    file_format=resolved.suffix.lstrip(".").upper(),
                    description=(
                        "Terdeteksi otomatis dari direktori internal data/datasets/. "
                        "Tambahkan entri pada datasets_registry.json untuk melengkapi metadata target dan deskripsi."
                    ),
                    target_column=None,
                    source="Penemuan otomatis",
                    version="-",
                    tags=["otomatis"],
                    registered=False,
                    exists=True,
                    size_bytes=resolved.stat().st_size,
                    error=None,
                )
            )

    return entries, warnings


def format_file_size(num_bytes: int) -> str:
    """Format ukuran berkas menjadi string yang mudah dibaca."""
    if num_bytes <= 0:
        return "0 B"
    units = ("B", "KB", "MB", "GB")
    size = float(num_bytes)
    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024
    return f"{size:.1f} GB"
