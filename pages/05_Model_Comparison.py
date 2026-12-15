import pandas as pd
import plotly.express as px
import streamlit as st
from utils import cache, ui, visualization as V
from utils.model_evaluation import comparison_notes, pf, results_frame

res = cache.results()
ui.page_header("Model Comparison", "Enam algoritma klasifikasi dibandingkan dengan pipeline, split, dan tuning yang sama")
m = res["meta"]
ui.section("Metodologi Perbandingan yang Adil")
st.markdown(f"- Split stratified {m['n_train']} latih / {m['n_test']} evaluasi (random_state = {m['random_state']}), sama untuk semua model.\n"
            f"- Preprocessing identik di dalam Pipeline (imputasi, one-hot, scaling) sehingga tidak ada data leakage.\n"
            f"- Tuning hyperparameter dengan GridSearchCV (StratifiedKFold {m['cv_folds']} lipatan, skor F1) **hanya pada data latih**.\n"
            f"- Model dipilih dari **rata-rata F1 cross-validation** (bukan dari data evaluasi); data evaluasi hanya untuk pelaporan akhir.\n"
            f"- Kelas Selamat adalah kelas positif; F1, Precision, dan Recall dihitung untuk kelas tersebut.")
df = results_frame(res)
best = m["best_model"]
c = st.columns(4)
b = res["models"][best]
c[0].metric("Model Terpilih", best); c[1].metric("CV F1", pf(b["cv_f1_mean"])); c[2].metric("F1 data evaluasi", pf(b["f1"])); c[3].metric("ROC-AUC", pf(b["roc_auc"]))

ui.section("Tabel Perbandingan")
show = df.drop(columns=["Parameter Terbaik"]).copy()
st.dataframe(show.round(4), hide_index=True)
with st.expander("Parameter terbaik hasil tuning"):
    st.dataframe(df[["Model", "Parameter Terbaik"]], hide_index=True)

ui.section("Grafik Performa")
opts = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
sel = st.multiselect("Metrik yang ditampilkan", opts, default=["Accuracy", "Recall", "F1-Score", "ROC-AUC"])
if sel:
    st.plotly_chart(V.metric_bars(df, sel), key="mc_bars")
c = st.columns(2)
with c[0]:
    f = px.bar(df, x="Model", y="CV F1 (rata-rata)", error_y="CV F1 (std)", title="CV F1 pada data latih (dasar pemilihan model)", color_discrete_sequence=[V.C_BLUE])
    st.plotly_chart(V.style(f, 380, False), key="mc_cv")
with c[1]:
    t = df.melt(id_vars="Model", value_vars=["Waktu Latih (s)", "Waktu Prediksi (s)"], var_name="Jenis", value_name="Detik")
    f = px.bar(t, x="Model", y="Detik", color="Jenis", barmode="group", title="Waktu latih dan prediksi (satu kali pengukuran)")
    st.plotly_chart(V.style(f, 380), key="mc_time")

ui.section("Interpretasi")
for n in comparison_notes(res):
    st.markdown("- " + n)
g, mj = res["baselines"]["aturan_gender"], res["baselines"]["mayoritas"]
ui.callout(f"<b>Pembanding sederhana (analisis tambahan)</b> pada data evaluasi yang sama: memprediksi semua 'Tidak Selamat' berakurasi {pf(mj['accuracy'])}; "
           f"aturan 'perempuan selamat' berakurasi {pf(g['accuracy'])}, F1 {pf(g['f1'])}, recall {pf(g['recall'])}. Model terbaik hanya sedikit di atas aturan jenis kelamin.", "warn")
ui.callout("Satu kali split dengan 223 sampel evaluasi menyebabkan selisih kecil antar model tidak signifikan. Waktu komputasi hanya satu kali pengukuran sehingga bersifat indikatif.", "note")

ui.section("Replikasi Eksperimen Laporan (tanpa tuning)")
rep = pd.DataFrame(res["replication"]).rename(columns={"model": "Model", "accuracy": "Accuracy", "f1_weighted": "F1 Weighted"})
st.dataframe(rep.round(4), hide_index=True)
st.caption("Pipeline laporan sebelumnya (scaler pada seluruh 12 kolom hasil encoding), data evaluasi yang sama. Hasil ini identik dengan tabel laporan: KNN 0,7937 / 0,7903 dan SVM 0,7982 / 0,7914.")
