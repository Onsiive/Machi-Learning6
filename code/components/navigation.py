"""Inisialisasi halaman, injeksi CSS terpusat, dan navigasi."""

from functools import lru_cache

import streamlit as st

from components.assets import asset_data_uri
from components.sidebar import render_sidebar
from core.config import APP_NAME
from core.paths import STYLES_DIR, ensure_runtime_dirs


@lru_cache(maxsize=1)
def _load_combined_css() -> str:
    return "\n\n".join(
        (STYLES_DIR / name).read_text(encoding="utf-8")
        for name in ("theme.css", "animations.css", "custom.css")
    )


def setup_page(title: str, layout: str = "wide") -> None:
    ensure_runtime_dirs()
    st.set_page_config(
        page_title=f"{title} — {APP_NAME}",
        page_icon=asset_data_uri("icons/ctr_lab_mark.svg") or "◎",
        layout=layout,
        initial_sidebar_state="expanded",
    )
    st.markdown(f"<style>{_load_combined_css()}</style>", unsafe_allow_html=True)
    render_sidebar()
