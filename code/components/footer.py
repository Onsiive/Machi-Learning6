"""Footer CTR.LAB."""

import streamlit as st

from core.config import APP_NAME, APP_TAGLINE, APP_VERSION, APP_WATERMARK


def render_footer() -> None:
    st.markdown(
        f"""
        <div class="ctr-footer">
            <div class="ctr-footer-brand">{APP_NAME}</div>
            <div class="ctr-footer-tagline">{APP_TAGLINE}</div>
            <div class="ctr-footer-bottom">
                <span>© 2026 {APP_NAME} • v{APP_VERSION} • Dreamy outside. Analytical inside.</span>
                <span class="ctr-watermark-subtle">{APP_WATERMARK}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
