import numpy as np
import pandas as pd
import streamlit as st
from utils import cache, ui, visualization as V
from utils.data_loader import load_test
from utils.model_training import get_split
from utils.preprocessing import CATEGORICAL, NUMERIC, build_preprocessor, feature_names, iqr_outlier_table, missing_table, prepare_features

df, te, res = cache.train_df(), cache.test_df(), cache.results()
ui.page_header("Data Quality & Preprocessing", "Audit kualitas data dan alur preprocessing bebas data leakage")
t = st.tabs(["Kualitas Data", "Outlier", "Alur Preprocessing", "Sebelum vs Sesudah"])

with t[0]:
    ui.section("Missing Values, Tipe Data, dan Duplikasi")
    c = st.columns(2)
    c[0].markdown("**train.csv**"); c[0].dataframe(missing_table(df), hide_index=True)
    c[1].markdown("**test.csv** (tanpa kolom Survived)"); c[1].dataframe(missing_table(te), hide_index=True)
    c = st.columns(3)
    c[0].metric("Duplikat train.csv", int(df.duplicated().sum())); c[1].metric("Duplikat test.csv", int(te.duplicated().sum()))
    c[2].metric("Kolom identitas unik", "PassengerId, Name")
    ui.section("Keputusan Penanganan dan Alasannya")
    st.dataframe(pd.DataFrame([
        ["Age (177 kosong)", "Imputasi median di dalam Pipeline", "Mempertahankan 891 baris; dropna menggeser rasio target (EDA Critical Analysis no. 3). Median dihitung hanya dari data latih."],
        ["Embarked (2 kosong)", "Imputasi modus di dalam Pipeline", "Hanya 2 baris; kategori terbanyak dipakai."],
        ["Cabin (687 kosong)", "Tidak dipakai sebagai fitur", "77,10% kosong sehingga informasinya terlalu sedikit."],
        ["PassengerId, Name, Ticket", "Tidak dipakai", "Identitas/teks bernilai unik; PassengerId terbukti mencemari feature importance (no. 7)."],
        ["Pclass, Sex, Embarked", "One-Hot Encoding (handle_unknown='ignore')", "Model numerik membutuhkan representasi biner; kategori baru saat prediksi tidak menyebabkan error."],
        ["Age, SibSp, Parch, Fare", "StandardScaler", "KNN, SVM, dan Logistic Regression sensitif terhadap skala fitur."],
        ["Outlier Fare", "Dipertahankan", "Outlier Fare membawa sinyal (68,1% selamat); tidak dihapus (no. 10)."],
        ["Feature engineering", "Tidak diterapkan pada model", "Notebook tidak memuat rekayasa fitur dan formulir prediksi hanya memakai 7 fitur dasar."]],
        columns=["Aspek", "Keputusan", "Alasan"]), hide_index=True)

with t[1]:
    ui.section("Outlier (aturan IQR Tukey)")
    st.dataframe(iqr_outlier_table(df, ["Age", "SibSp", "Parch", "Fare"]), hide_index=True)
    c = st.columns(2)
    with c[0]: st.plotly_chart(V.box_by(df, "Fare", "Boxplot Fare menurut Survived"), key="dq_box1")
    with c[1]: st.plotly_chart(V.box_by(df, "Age", "Boxplot Age menurut Survived"), key="dq_box2")
    ui.callout("Jumlah outlier IQR bukan perintah untuk menghapus data: lihat EDA Critical Analysis no. 8 dan 10 untuk alasan mempertahankan outlier Fare.", "warn")

with t[2]:
    ui.section("Pipeline yang Dipakai Model")
    st.code("""Pipeline([
  ('prep', ColumnTransformer([
      ('num', Pipeline([SimpleImputer(median), StandardScaler()]), ['Age','SibSp','Parch','Fare']),
      ('cat', Pipeline([SimpleImputer(most_frequent), OneHotEncoder(handle_unknown='ignore')]), ['Pclass','Sex','Embarked'])])),
  ('model', <estimator>)])""", language="python")
    m = res["meta"]
    st.markdown(f"**Pembagian data:** stratified {int((1-m['test_size'])*100)}:{int(m['test_size']*100)}, random_state = {m['random_state']} -> {m['n_train']} data latih dan {m['n_test']} data evaluasi. "
                "Seluruh imputasi, encoding, dan scaling di-**fit hanya pada data latih** lalu diterapkan ke data evaluasi (zero data leakage). "
                "Tuning memakai cross-validation internal pada data latih.")
    ui.callout("Perbedaan dengan laporan sebelumnya: laporan menskalakan seluruh 12 kolom hasil encoding; aplikasi ini menskalakan fitur numerik saja (praktik yang lazim). "
               "Replikasi pipeline laporan ditampilkan di halaman Model Comparison.", "note")

with t[3]:
    ui.section("Contoh Data Mentah vs Hasil Transformasi")
    X_tr, X_te, y_tr, y_te = get_split(df)
    prep = build_preprocessor().fit(X_tr)
    names = feature_names(prep)
    raw = X_tr.head(8)
    st.markdown("**Sebelum (fitur mentah, 8 baris data latih)**"); st.dataframe(raw)
    tr = pd.DataFrame(prep.transform(raw), columns=names, index=raw.index).round(3)
    st.markdown(f"**Sesudah** ({len(names)} fitur hasil encoding dan scaling)"); st.dataframe(tr)
    ui.section("Statistik Fitur Numerik Sebelum vs Sesudah (data latih)")
    Z = pd.DataFrame(prep.transform(X_tr), columns=names)
    cmp = pd.DataFrame({"Mean sebelum": X_tr[NUMERIC].mean(), "Std sebelum": X_tr[NUMERIC].std(),
                        "Mean sesudah": Z[NUMERIC].mean(), "Std sesudah": Z[NUMERIC].std()}).round(3)
    st.dataframe(cmp)
    st.caption("Setelah standardisasi, data latih memiliki rata-rata mendekati 0 dan simpangan baku mendekati 1. Age dan Fare yang kosong telah diisi median data latih sebelum penskalaan.")
    st.plotly_chart(V.compare_bars(NUMERIC, list(cmp["Std sebelum"]), list(cmp["Std sesudah"]), "Simpangan baku sebelum vs sesudah scaling", "Std", fmt=".2f"), key="dq_std")
