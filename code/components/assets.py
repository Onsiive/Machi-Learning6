"""Helper pemuatan aset visual lokal menjadi data URI agar portabel tanpa broken link."""

from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path

from core.paths import ASSETS_DIR

_MIME_TYPES = {
    ".webp": "image/webp",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
}


@lru_cache(maxsize=32)
def asset_data_uri(relative_path: str) -> str:
    """Ubah berkas aset di code/assets/ menjadi data URI base64."""
    full_path: Path = (ASSETS_DIR / relative_path).resolve()
    if ASSETS_DIR.resolve() not in full_path.parents or not full_path.is_file():
        return ""
    mime = _MIME_TYPES.get(full_path.suffix.lower(), "application/octet-stream")
    encoded = base64.b64encode(full_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


@lru_cache(maxsize=16)
def asset_text(relative_path: str) -> str:
    """Baca konten teks SVG aset lokal."""
    full_path: Path = (ASSETS_DIR / relative_path).resolve()
    if ASSETS_DIR.resolve() not in full_path.parents or not full_path.is_file():
        return ""
    return full_path.read_text(encoding="utf-8")


def wave_divider_html(top_color: str, bottom_color: str, flip: bool = False) -> str:
    """Pemisah gelombang organik lembut antar seksi terang dan Midnight Navy."""
    transform = ' style="transform: scaleX(-1);"' if flip else ""
    return f"""
    <div class="ctr-wave-divider"{transform}>
      <svg viewBox="0 0 1440 72" width="100%" height="52" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
        <rect width="1440" height="72" fill="{top_color}"/>
        <path d="M0,38 C220,74 440,6 720,34 C1000,62 1210,8 1440,42 L1440,72 L0,72 Z" fill="{bottom_color}"/>
      </svg>
    </div>
    """
