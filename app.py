"""TITANIC ANALYTICS - Survival Prediction & Data Intelligence (entry point Streamlit)."""
import streamlit as st

from utils.data_loader import ASSETS_DIR
from utils.ui import apply_theme

st.set_page_config(page_title="Titanic Analytics", page_icon=str(ASSETS_DIR / "logo.png"), layout="wide",
                   initial_sidebar_state="expanded")
apply_theme()

with st.sidebar:
    st.image(str(ASSETS_DIR / "logo.png"), width=64)
    st.markdown('<div class="ta-brand">TITANIC ANALYTICS</div><div class="ta-brand-sub">Survival Prediction &amp; Data Intelligence</div>',
                unsafe_allow_html=True)

pages = [
    st.Page("pages/01_Overview.py", title="Overview Dashboard", default=True),
    st.Page("pages/02_EDA.py", title="Exploratory Data Analysis"),
    st.Page("pages/03_EDA_Critical_Analysis.py", title="EDA Critical Analysis"),
    st.Page("pages/04_Data_Quality.py", title="Data Quality & Preprocessing"),
    st.Page("pages/05_Model_Comparison.py", title="Model Comparison"),
    st.Page("pages/06_Model_Evaluation.py", title="Model Evaluation"),
    st.Page("pages/07_Survival_Prediction.py", title="Survival Prediction"),
    st.Page("pages/08_Batch_Prediction.py", title="Batch Prediction"),
]
st.navigation(pages).run()

with st.sidebar:
    st.caption("Proyek UAS Machine Learning. Dataset: Titanic (Kaggle). Seluruh metrik berasal dari eksperimen yang dijalankan pada train.csv.")
