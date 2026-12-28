"""CTR.LAB — Beranda."""

import streamlit as st

from components.assets import asset_data_uri
from components.footer import render_footer
from components.navigation import setup_page


def main() -> None:
    setup_page("Beranda")
    hero = asset_data_uri("images/backgrounds/hero_ethereal_world.webp")
    st.markdown(
        f"""
        <div class="ctr-hero-frame" style="background-image:url('{hero}');">
            <div class="ctr-hero-scrim"></div>
            <div class="ctr-hero-content">
                <div class="ctr-hero-brand">CTR.LAB</div>
                <h1 class="ctr-hero-title">Predict the Click.<br/>Understand the Behavior.</h1>
                <p class="ctr-hero-sub">Platform analitik untuk eksplorasi data periklanan,
                prediksi click-through rate, dan evaluasi model.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    explore, about = st.columns(2)
    with explore:
        st.page_link("pages/02_Dataset_Explorer.py", label="Jelajahi Platform →", use_container_width=True)
    with about:
        st.page_link("pages/01_About.py", label="Pelajari Cara Kerjanya", use_container_width=True)

    st.subheader("Kapabilitas Platform")
    capabilities = (
        ("Eksplorasi Dataset", "Periksa kualitas data dan distribusi fitur.", "02_Dataset_Explorer"),
        ("Manajemen Model", "Tinjau artefak dan skema input model.", "03_Model_Manager"),
        ("Prediksi CTR", "Jalankan prediksi tunggal atau batch.", "04_CTR_Prediction"),
        ("Analitik Model", "Bandingkan metrik dari hasil evaluasi.", "05_Model_Analytics"),
        ("Riwayat Prediksi", "Lihat kembali hasil prediksi yang tersimpan.", "06_Prediction_History"),
    )
    for title, description, path in capabilities:
        with st.container(border=True):
            st.page_link(f"pages/{path}.py", label=title)
            st.caption(description)
    render_footer()


if __name__ == "__main__":
    main()
