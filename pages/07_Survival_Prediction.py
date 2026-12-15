import numpy as np
import plotly.graph_objects as go
import streamlit as st
from utils import cache, ui
from utils.prediction import predict_single
from utils.visualization import style

df, model, res = cache.train_df(), cache.model(), cache.results()
ui.page_header("Survival Prediction", f"Prediksi kelangsungan hidup penumpang memakai model terpilih: {res['meta']['best_model']}")
EMB = {"S": "S - Southampton", "C": "C - Cherbourg", "Q": "Q - Queenstown"}
with st.form("form_pred"):
    c = st.columns(3)
    pclass = c[0].selectbox("Pclass (kelas tiket)", [1, 2, 3], index=2)
    sex = c[0].selectbox("Sex", ["male", "female"])
    embarked = c[0].selectbox("Embarked (pelabuhan)", list(EMB.keys()), format_func=lambda k: EMB[k])
    age_unknown = c[1].checkbox("Usia tidak diketahui (diimputasi median pipeline)")
    age = c[1].number_input("Age (tahun)", min_value=0.0, max_value=100.0, value=28.0, step=1.0)
    fare = c[1].number_input("Fare (tarif tiket)", min_value=0.0, max_value=600.0, value=14.45, step=0.5)
    sibsp = c[2].number_input("SibSp (saudara/pasangan)", min_value=0, max_value=10, value=0, step=1)
    parch = c[2].number_input("Parch (orang tua/anak)", min_value=0, max_value=10, value=0, step=1)
    go_btn = st.form_submit_button("Prediksi")

if go_btn:
    vals = {"Pclass": pclass, "Sex": sex, "Age": np.nan if age_unknown else age, "SibSp": sibsp, "Parch": parch, "Fare": fare, "Embarked": embarked}
    try:
        out = predict_single(model, vals)
    except Exception as e:
        st.error(f"Prediksi gagal: {e}")
        st.stop()
    c = st.columns([1, 1])
    with c[0]:
        if out["prediction"] == 1:
            ui.callout(f"<h3 style='margin:0'>Survived</h3>Model memprediksi penumpang ini <b>selamat</b>.", "ok")
        else:
            ui.callout(f"<h3 style='margin:0'>Not Survived</h3>Model memprediksi penumpang ini <b>tidak selamat</b>.", "warn")
        st.metric("Probabilitas Selamat", f"{out['p_survived']*100:.1f}%")
        st.metric("Probabilitas Tidak Selamat", f"{out['p_not']*100:.1f}%")
        if not out["consistent"]:
            st.caption("Catatan: probabilitas SVM dikalibrasi terpisah dari keputusan kelas, sehingga pada kasus mendekati batas label dapat berbeda dari ambang 50%.")
    with c[1]:
        g = go.Figure(go.Indicator(mode="gauge+number", value=out["p_survived"] * 100, number={"suffix": "%"},
                                   title={"text": "Probabilitas Selamat"},
                                   gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#38BDF8"},
                                          "threshold": {"line": {"color": "#F2A541", "width": 3}, "value": 50}}))
        st.plotly_chart(style(g, 300, False), key="pred_gauge")
    ui.section("Penjelasan Hasil")
    grp = df[(df["Sex"] == sex) & (df["Pclass"] == pclass)]
    st.markdown(f"- Pada data historis train.csv, kelompok **{sex}, kelas {pclass}** berjumlah {len(grp)} penumpang dengan survival rate **{grp['Survived'].mean()*100:.1f}%** (konteks deskriptif, bukan input model).\n"
                f"- Model memakai 7 fitur (Pclass, Sex, Age, SibSp, Parch, Fare, Embarked) melalui pipeline yang sama dengan training: imputasi, one-hot encoding, dan scaling di-fit pada data latih.\n"
                f"- {'Age dikosongkan sehingga diisi median data latih.' if age_unknown else 'Age diisi sesuai input.'}")
    ui.callout("Prediksi ini bersifat probabilistik dan dilatih pada data historis Titanic; bukan kepastian untuk individu mana pun. "
               "Akurasi model pada data evaluasi hanya sedikit di atas aturan berbasis jenis kelamin (lihat Model Comparison).", "note")
else:
    st.info("Isi formulir lalu tekan **Prediksi**.")
