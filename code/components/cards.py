"""Komponen kartu, header halaman, dan status CTR.LAB."""

import html

import streamlit as st

from components.assets import asset_data_uri
from core.model_registry import STATUS_AVAILABLE, STATUS_INCOMPLETE, STATUS_INCOMPATIBLE


def render_page_header(eyebrow: str, title: str, description: str) -> None:
    texture = asset_data_uri("images/textures/line_art_light.svg")
    st.markdown(
        f"""
        <div class="ctr-page-header ctr-reveal" style="background-image:url('{texture}');">
            <div class="ctr-eyebrow"><span class="ctr-dot-aqua"></span>{html.escape(eyebrow)}</div>
            <h1 class="ctr-page-title">{html.escape(title)}</h1>
            <p class="ctr-page-desc">{html.escape(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(status: str) -> str:
    styles = {
        STATUS_AVAILABLE: ("ctr-badge-available", "#2B8A7E"),
        STATUS_INCOMPLETE: ("ctr-badge-incomplete", "#D66E6A"),
        STATUS_INCOMPATIBLE: ("ctr-badge-incompatible", "#3A5059"),
    }
    cls, dot = styles.get(status, ("ctr-badge-neutral", "#6E66A8"))
    return (
        f'<span class="ctr-badge {cls}"><span style="width:6px;height:6px;border-radius:50%;'
        f'background:{dot};display:inline-block;"></span>{html.escape(status)}</span>'
    )


def render_empty_state(title: str, description: str, hint_lines: list[str] | None = None) -> None:
    orb = asset_data_uri("icons/empty_state_orb.svg")
    hints = "".join(f"<div>• {html.escape(line)}</div>" for line in (hint_lines or []))
    st.markdown(
        f"""
        <div class="ctr-empty-state ctr-reveal">
            <img src="{orb}" alt="" width="136" class="ctr-float">
            <div class="ctr-empty-title">{html.escape(title)}</div>
            <div class="ctr-empty-desc">{html.escape(description)}</div>
            <div class="ctr-empty-hint">{hints}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(eyebrow: str, title: str, subtitle: str = "") -> None:
    st.markdown(
        f"""
        <div style="margin:1.5rem 0 .6rem;">
            <div class="ctr-eyebrow">{html.escape(eyebrow)}</div>
            <h2 style="font-size:1.38rem;margin:0;color:#102638;">{html.escape(title)}</h2>
            <p style="color:#4B636C;">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
