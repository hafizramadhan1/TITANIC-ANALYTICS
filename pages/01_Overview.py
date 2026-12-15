import streamlit as st
from utils import cache, ui, visualization as V
from utils.model_evaluation import pf

df, res = cache.train_df(), cache.results()
ui.page_header("TITANIC ANALYTICS", "Survival Prediction & Data Intelligence")
st.write("Aplikasi ini mengembangkan penelitian **Mitigasi Masalah Kritis EDA pada Dataset Titanic** menjadi dashboard interaktif: "
         "EDA standar, audit 10 masalah kritis EDA (hasil notebook), pembandingan enam algoritma klasifikasi, evaluasi metrik, dan prediksi kelangsungan hidup penumpang.")

tot, sv = len(df), int(df["Survived"].sum())
c = st.columns(4)
c[0].metric("Total Penumpang", f"{tot:,}")
c[1].metric("Selamat", f"{sv:,}")
c[2].metric("Tidak Selamat", f"{tot - sv:,}")
c[3].metric("Survival Rate", f"{sv / tot * 100:.2f}%")

ui.section("Ringkasan Karakteristik Dataset")
c1, c2 = st.columns([1, 1])
with c1:
    st.plotly_chart(V.donut(["Tidak Selamat", "Selamat"], [tot - sv, sv], "Distribusi Target (Survived)", [V.C_DEAD, V.C_SURV]), key="ov_donut")
with c2:
    st.plotly_chart(V.survival_rate_bar(df, "Sex", "Survival Rate menurut Jenis Kelamin"), key="ov_sex")
c1, c2 = st.columns([1, 1])
with c1:
    st.plotly_chart(V.survival_rate_bar(df, "Pclass", "Survival Rate menurut Kelas Tiket"), key="ov_pclass")
with c2:
    miss = df.isna().sum()
    st.dataframe({"Ringkasan": ["Baris (train.csv)", "Kolom", "Fitur model", "Fitur numerik / kategorikal", "Kolom dengan missing value", "Data duplikat"],
                  "Nilai": [tot, df.shape[1], "7 (Age, SibSp, Parch, Fare, Pclass, Sex, Embarked)", "4 / 3",
                            ", ".join(f"{k} ({v})" for k, v in miss[miss > 0].items()), int(df.duplicated().sum())]}, hide_index=True)

ui.section("Insight Utama")
sx = df.groupby("Sex")["Survived"].mean(); pc = df.groupby("Pclass")["Survived"].mean()
best = res["meta"]["best_model"]; bm = res["models"][best]; g = res["baselines"]["aturan_gender"]
st.markdown(f"- Tingkat keselamatan perempuan **{sx['female']*100:.2f}%** dibanding laki-laki **{sx['male']*100:.2f}%**.\n"
            f"- Tingkat keselamatan kelas 1 **{pc[1]*100:.2f}%**, kelas 2 **{pc[2]*100:.2f}%**, kelas 3 **{pc[3]*100:.2f}%**.\n"
            f"- Model terpilih (CV F1 tertinggi): **{best}**, akurasi data evaluasi {pf(bm['accuracy'])}, F1 {pf(bm['f1'])}, ROC-AUC {pf(bm['roc_auc'])}.\n"
            f"- Aturan sederhana 'perempuan selamat' berakurasi {pf(g['accuracy'])} pada data evaluasi yang sama, sehingga sebagian besar sinyal prediktif berada pada Sex dan Pclass.")
ui.callout("Keunggulan proyek: seluruh eksperimen mitigasi 10 masalah kritis EDA dari notebook penelitian dijalankan ulang dan ditampilkan pada halaman <b>EDA Critical Analysis</b>.", "note")

ui.section("Peta Halaman")
st.markdown("**EDA** untuk eksplorasi standar; **EDA Critical Analysis** untuk 10 eksperimen mitigasi; **Data Quality & Preprocessing** untuk kualitas dan alur preprocessing; "
            "**Model Comparison** dan **Model Evaluation** untuk enam algoritma; **Survival Prediction** dan **Batch Prediction** untuk inferensi.")
