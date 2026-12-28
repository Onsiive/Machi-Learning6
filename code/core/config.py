"""Konfigurasi terpusat dan sistem desain CTR.LAB."""

from __future__ import annotations

APP_NAME = "CTR.LAB"
APP_TAGLINE = "Predict the Click. Understand the Behavior."
APP_WATERMARK = "Marcellio Cholik"
APP_VERSION = "1.0.0"

# Palet warna resmi CTR.LAB
COLORS = {
    "mist_aqua": "#D8F0ED",
    "pale_cyan": "#C7E7E8",
    "soft_turquoise": "#91CCC7",
    "ocean_blue": "#3C7F8B",
    "deep_ocean": "#163A4A",
    "midnight_navy": "#102638",
    "pearl_white": "#F8FBFA",
    "muted_lavender": "#C9C5E8",
    "soft_coral": "#E88C88",
    "cool_grey": "#AAB8BE",
    "dark_charcoal": "#26343B",
}

# Definisi navigasi halaman (urutan kanonik)
PAGES = [
    {"id": "home", "label": "Beranda", "path": "streamlit_app.py", "icon": "✧"},
    {"id": "about", "label": "Tentang", "path": "pages/01_About.py", "icon": "◌"},
    {"id": "dataset", "label": "Eksplorasi Dataset", "path": "pages/02_Dataset_Explorer.py", "icon": "◈"},
    {"id": "models", "label": "Manajemen Model", "path": "pages/03_Model_Manager.py", "icon": "⬡"},
    {"id": "predict", "label": "Prediksi CTR", "path": "pages/04_CTR_Prediction.py", "icon": "◎"},
    {"id": "analytics", "label": "Analitik Model", "path": "pages/05_Model_Analytics.py", "icon": "∿"},
    {"id": "history", "label": "Riwayat Prediksi", "path": "pages/06_Prediction_History.py", "icon": "◷"},
]

# Format dataset yang didukung
SUPPORTED_DATASET_EXTENSIONS = (".csv", ".parquet")

# Ambang batas & pengaturan aman
MAX_PREVIEW_ROWS = 200
MAX_CORRELATION_COLS = 18
DEFAULT_PROBABILITY_THRESHOLD = 0.5
