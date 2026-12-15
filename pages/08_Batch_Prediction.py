import pandas as pd
import streamlit as st
from utils import cache, ui
from utils.data_loader import DATA_DIR
from utils.preprocessing import FEATURES
from utils.prediction import predict_batch, validate_batch

model, res = cache.model(), cache.results()
ui.page_header("Batch Prediction", "Prediksi banyak penumpang dari berkas CSV")
st.markdown(f"Kolom wajib: **{', '.join(FEATURES)}**. Kolom lain (mis. PassengerId) dipertahankan pada hasil. "
            "Age, Fare, dan Embarked boleh kosong (diimputasi pipeline); Pclass dan Sex wajib terisi.")
c = st.columns([2, 1])
up = c[0].file_uploader("Unggah berkas CSV", type=["csv"])
use_ex = c[1].button("Gunakan contoh test.csv")
if use_ex:
    st.session_state["use_example"] = True
if up is not None:
    st.session_state["use_example"] = False

data = None
try:
    if up is not None:
        data = pd.read_csv(up)
        src = f"berkas unggahan: {up.name}"
    elif st.session_state.get("use_example"):
        data = pd.read_csv(DATA_DIR / "test.csv")
        src = "contoh data/test.csv"
except Exception as e:
    st.error(f"Berkas tidak dapat dibaca sebagai CSV: {e}")

if data is not None:
    st.success(f"Dimuat dari {src}: {data.shape[0]} baris, {data.shape[1]} kolom.")
    valid, errors, warns = validate_batch(data)
    for w in warns:
        st.warning(w)
    if errors:
        for e in errors:
            st.error(e)
    else:
        try:
            out = predict_batch(model, valid)
        except Exception as e:
            st.error(f"Prediksi gagal: {e}")
            st.stop()
        n1 = int(out["Predicted_Survived"].sum())
        k = st.columns(3)
        k[0].metric("Total Penumpang", len(out)); k[1].metric("Diprediksi Survived", n1); k[2].metric("Diprediksi Not Survived", len(out) - n1)
        ui.section("Hasil Prediksi")
        cols = [c for c in ["PassengerId"] if c in out.columns] + FEATURES + ["Prob_Survived", "Predicted_Survived", "Prediction_Label"]
        st.dataframe(out[cols])
        st.download_button("Unduh hasil prediksi (CSV)", out[cols].to_csv(index=False).encode("utf-8"), "hasil_prediksi_titanic.csv", "text/csv")
        ui.callout("test.csv tidak memiliki label Survived, sehingga halaman ini hanya menghasilkan prediksi dan <b>tidak menghitung metrik evaluasi</b>. "
                   f"Model: {res['meta']['best_model']}.", "note")
else:
    st.info("Unggah CSV atau gunakan contoh test.csv untuk memulai.")
