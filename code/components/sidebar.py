"""Sidebar navigasi CTR.LAB."""

import streamlit as st

from components.assets import asset_data_uri
from core.config import APP_NAME, APP_TAGLINE, APP_WATERMARK, PAGES
from core.dataset_registry import discover_datasets
from core.history_service import list_prediction_history
from core.model_registry import STATUS_AVAILABLE, load_model_registry


def render_sidebar() -> None:
    logo = asset_data_uri("icons/ctr_lab_mark.svg")
    datasets, _ = discover_datasets()
    models, _ = load_model_registry()
    available = sum(m.status == STATUS_AVAILABLE for m in models)
    with st.sidebar:
        st.markdown(
            f'<div class="ctr-sidebar-brand"><img src="{logo}" alt="" width="40">'
            f'<div><div class="ctr-sidebar-wordmark">{APP_NAME}</div>'
            '<div class="ctr-sidebar-tag">Lab Analitik CTR</div></div></div>'
            '<div class="ctr-sidebar-label">Navigasi</div>',
            unsafe_allow_html=True,
        )
        for page in PAGES:
            st.page_link(page["path"], label=f"{page['icon']}  {page['label']}", use_container_width=True)
        status = (
            ("Dataset tersedia", sum(d.exists for d in datasets)),
            ("Model siap pakai", f"{available} / {len(models)}"),
            ("Sesi riwayat", len(list_prediction_history())),
        )
        rows = "".join(
            f'<div class="ctr-sidebar-status-row"><span>{label}</span>'
            f'<span class="ctr-sidebar-status-val">{value}</span></div>'
            for label, value in status
        )
        st.markdown(
            f'<div class="ctr-sidebar-status"><div class="ctr-sidebar-label">Status Registri</div>{rows}</div>'
            f'<div class="ctr-sidebar-tag">{APP_TAGLINE}</div>'
            f'<div class="ctr-sidebar-watermark">{APP_WATERMARK}</div>',
            unsafe_allow_html=True,
        )
