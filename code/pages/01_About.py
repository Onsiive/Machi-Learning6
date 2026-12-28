"""Tentang CTR.LAB."""

import sys
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

import streamlit as st

from components.assets import asset_data_uri
from components.cards import render_page_header
from components.footer import render_footer
from components.navigation import setup_page


def main() -> None:
    setup_page("Tentang")
    render_page_header(
        "Tentang Platform",
        "Tentang CTR.LAB",
        "Platform untuk eksplorasi data iklan, prediksi klik, dan evaluasi model.",
    )
    info, art = st.columns([3, 2])
    with info:
        st.subheader("Apa itu Click-Through Rate (CTR)?")
        st.write("CTR adalah persentase tayangan iklan yang menghasilkan klik.")
        st.latex(r"\mathrm{CTR} = \frac{\mathrm{klik}}{\mathrm{tayangan}} \times 100\%")
    with art:
        source = asset_data_uri("images/illustrations/about_editorial_art.webp")
        st.markdown(f'<img src="{source}" alt="" style="width:100%;border-radius:20px">', unsafe_allow_html=True)
    st.subheader("Dari data ke prediksi")
    for label, page in (
        ("Eksplorasi Dataset", "02_Dataset_Explorer"),
        ("Manajemen Model", "03_Model_Manager"),
        ("Prediksi CTR", "04_CTR_Prediction"),
    ):
        st.page_link(f"pages/{page}.py", label=label)
    render_footer()


if __name__ == "__main__":
    main()
