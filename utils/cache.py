"""Pembungkus cache Streamlit untuk data, hasil model, model, dan eksperimen kritis."""
import streamlit as st
from utils import critical, data_loader, model_training, prediction


@st.cache_data(show_spinner=False)
def train_df():
    return data_loader.load_train()


@st.cache_data(show_spinner=False)
def test_df():
    return data_loader.load_test()


@st.cache_data(show_spinner=False)
def results():
    return model_training.load_results()


@st.cache_resource(show_spinner="Memuat model...")
def model():
    return prediction.load_model()


@st.cache_data(show_spinner="Menjalankan ulang eksperimen notebook...")
def critical_results():
    return critical.run_all(data_loader.load_train())
