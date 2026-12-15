"""Konten eksperimen 10 masalah kritis EDA. Angka selalu diambil dari hasil hitung ulang kode notebook (dict R)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from utils import visualization as V


def n(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


def pct(x, d=1):
    return f"{x * 100:.{d}f}".replace(".", ",") + "%"


KODE = {
"leakage": """X = df[['Age','Fare','Pclass','SibSp','Parch']].copy(); y = df['Survived']
X_filled = X.fillna(X.median())
# SEBELUM: scaler di-fit pada seluruh data sebelum split (bocor)
X_bocor = StandardScaler().fit_transform(X_filled)
X_tr, X_ts, y_tr, y_ts = train_test_split(X_bocor, y, test_size=0.2, random_state=42)
acc_sebelum = LogisticRegression().fit(X_tr, y_tr).score(X_ts, y_ts)
# SESUDAH: split dahulu, transformasi di dalam Pipeline
X_tr, X_ts, y_tr, y_ts = train_test_split(X_filled, y, test_size=0.2, random_state=42)
pipe = Pipeline([('scaler', StandardScaler()), ('model', LogisticRegression())]).fit(X_tr, y_tr)
acc_sesudah = pipe.score(X_ts, y_ts)""",
"skew": """fare = df['Fare'].dropna()
skew_sebelum = fare.skew()            # 4.787
skew_sesudah = np.log1p(fare).skew()  # 0.395  (transformasi log1p)""",
"listwise": """df_dropped = df.dropna(subset=['Age'])                       # SEBELUM
df_imp = df.copy(); df_imp['Age_is_missing'] = df_imp['Age'].isna().astype(int)
df_imp['Age'] = KNNImputer(n_neighbors=5).fit_transform(
    df_imp[['Age','Pclass','SibSp','Parch']])[:, 0]           # SESUDAH""",
"vif": """X_vif = df[['Age','SibSp','Parch','Fare']].dropna().copy(); X_vif['Intercept'] = 1
vif_sebelum = [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]
X_scaled = StandardScaler().fit_transform(df[fitur_num].dropna())   # SESUDAH: matriks terstandardisasi
# Aplikasi memakai VIF_j = 1/(1-R_j^2) hasil regresi OLS (setara statsmodels), tanpa dependensi statsmodels.""",
"imbalance": """df_neg = df[df['Survived'] == 0]
df_pos = df[df['Survived'] == 1].sample(20, random_state=42)       # simulasi: hanya 20 kelas minoritas
df_timpang = pd.concat([df_neg, df_pos]).sample(frac=1, random_state=42)
pred_dummy = np.zeros(len(y_imb))                                  # SEBELUM: dummy mayoritas
model = LogisticRegression(class_weight='balanced').fit(X_imb, y_imb)  # SESUDAH""",
"corr": """pearson  = X.apply(lambda c: stats.pearsonr(c, y)[0]).abs()
spearman = X.apply(lambda c: stats.spearmanr(c, y)[0]).abs()
mi       = mutual_info_classif(X, y, random_state=42)""",
"id_leak": """# SEBELUM: PassengerId ikut sebagai fitur
tree = DecisionTreeClassifier(random_state=42).fit(X[['passenger_id_num','Pclass','Age']], y)
rasio_unik = df_id['PassengerId'].nunique() / len(df_id)           # 1.00
# SESUDAH: kolom identitas dibuang
tree2 = DecisionTreeClassifier(random_state=42).fit(X[['Pclass','Age']], y)""",
"masking": """fare_masked = pd.concat([df['Fare'].dropna(), pd.Series([1000.0])]).reset_index(drop=True)  # 1 pencilan sintetis
z = np.abs(stats.zscore(fare_masked));                 n_z  = (z > 3).sum()      # SEBELUM
med = np.median(fare_masked); mad = np.median(np.abs(fare_masked - med))
mz = 0.6745 * np.abs(fare_masked - med) / mad;         n_mz = (mz > 3.5).sum()   # SESUDAH""",
"multimodal": """mean_global = df['Age'].mean()
mean_per_grup = df.groupby('Sex')['Age'].mean()
t, p = stats.ttest_ind(df[df.Sex=='male']['Age'].dropna(), df[df.Sex=='female']['Age'].dropna())""",
"outlier": """q1, q3 = df['Fare'].quantile([.25, .75]); ub = q3 + 1.5 * (q3 - q1)
outliers = df[df['Fare'] > ub]
prop_out, prop_pop = outliers['Survived'].mean(), df['Survived'].mean()
fare_stabil = stats.yeojohnson(df['Fare'].fillna(df['Fare'].median()) + 1)[0]   # tanpa menghapus data""",
}

JELAS, TANPA, TERBATAS = "Perubahan jelas", "Tanpa perubahan terukur", "Terbatas / tidak konsisten"


def experiments(R):
    L, S, W, V_, I, K, ID, M, MM, O = (R["leakage"], R["skew"], R["listwise"], R["vif"], R["imbalance"], R["corr"],
                                      R["id_leak"], R["masking"], R["multimodal"], R["outlier"])
    E = []
    E.append(dict(
        key="leakage", no=1, nama="Data Leakage (Kebocoran Data)", status=TANPA,
        masalah="Statistik transformasi (rata-rata dan simpangan baku StandardScaler) dihitung dari seluruh data sebelum train-test split, sehingga informasi data uji ikut memengaruhi proses pelatihan.",
        penyebab="Urutan preprocessing yang salah: fit_transform dijalankan pada seluruh dataset sebelum pemisahan data.",
        identifikasi="Perbandingan akurasi data uji pada prosedur bocor dan prosedur terisolasi; tinjauan urutan kode (fit sebelum split).",
        mitigasi="Split dilakukan lebih dahulu, lalu StandardScaler dan model dibungkus dalam Pipeline Scikit-Learn sehingga fit hanya memakai data latih.",
        tabel=pd.DataFrame({"Skenario": ["Sebelum (bocor)", "Sesudah (Pipeline)"], "Akurasi data uji": [n(L["acc_before"]), n(L["acc_after"])],
                            "Jumlah benar / uji": [f"{int(round(L['acc_before']*L['n_test']))} / {L['n_test']}", f"{L['n_correct']} / {L['n_test']}"]}),
        interpretasi=f"Akurasi kedua skenario sama, yaitu {n(L['acc_before'])} ({L['n_correct']} dari {L['n_test']} sampel uji). Pada eksperimen ini kebocoran penskalaan tidak menimbulkan selisih terukur, kemungkinan karena StandardScaler hanya transformasi afin dan perbedaan statistik data penuh dengan data latih sangat kecil untuk Logistic Regression sederhana.",
        caveat="Imputasi median (X.fillna(X.median())) pada notebook dilakukan pada seluruh data sebelum split di KEDUA skenario, sehingga skenario 'sesudah' belum sepenuhnya bebas kebocoran. Split tidak stratified dan fitur Sex tidak disertakan sehingga angka ini tidak sebanding dengan hasil Model Comparison.",
        kesimpulan="Dampak empiris kebocoran tidak terbukti pada eksperimen ini, tetapi Pipeline tetap praktik yang benar karena menjamin isolasi secara struktural. Aplikasi ini menempatkan seluruh imputasi, encoding, dan scaling di dalam Pipeline.",
        sebelum=f"Akurasi {n(L['acc_before'])}", sesudah=f"Akurasi {n(L['acc_after'])}",
        identifikasi_ringkas="Bandingkan akurasi bocor vs Pipeline", mitigasi_ringkas="Pipeline (fit hanya di data latih)"))
    E.append(dict(
        key="skew", no=2, nama="Skewness Ekstrem pada Fare", status=JELAS,
        masalah="Distribusi Fare sangat menceng ke kanan; StandardScaler tidak mengubah bentuk distribusi sehingga ekor panjang tetap mendominasi.",
        penyebab="Sebagian kecil penumpang membayar tarif sangat tinggi (maksimum " + n(S["max"], 2) + ") sementara median hanya " + n(S["median"], 2) + ".",
        identifikasi="Koefisien kemencengan (skewness); |skewness| > 1 dianggap sangat menceng.",
        mitigasi="Transformasi log(1 + x) untuk menstabilkan variansi tanpa menghapus data.",
        tabel=pd.DataFrame({"Kondisi": ["Sebelum (Fare asli)", "Sesudah (log1p)"], "Skewness": [n(S["before"], 3), n(S["after"], 3)]}),
        interpretasi=f"Skewness turun dari {n(S['before'],3)} menjadi {n(S['after'],3)}. Distribusi hasil transformasi jauh lebih simetris, namun masih tampak batang kecil di nilai nol yang berasal dari tarif sangat rendah.",
        caveat="Transformasi log1p ini adalah eksperimen EDA; model utama aplikasi tidak memakai log1p pada Fare (hanya imputasi median dan StandardScaler).",
        kesimpulan="Transformasi non-linear efektif meredam kemencengan, sedangkan penskalaan saja tidak mengubah bentuk distribusi.",
        sebelum=f"Skewness {n(S['before'],3)}", sesudah=f"Skewness {n(S['after'],3)}",
        identifikasi_ringkas="Skewness Fisher-Pearson", mitigasi_ringkas="log1p"))
    E.append(dict(
        key="listwise", no=3, nama="Listwise Deletion vs KNN Imputation (Missing Value Age)", status=JELAS,
        masalah="Menghapus semua baris dengan Age kosong memotong sampel dan dapat menggeser distribusi target.",
        penyebab=f"Age kosong pada {W['missing_age']} dari {W['n_asli']} baris ({pct(W['missing_age']/W['n_asli'],2)}), jauh di atas ambang 5% untuk penghapusan yang aman.",
        identifikasi="Perbandingan jumlah baris dan rasio rata-rata Survived sebelum dan sesudah dropna.",
        mitigasi="Membuat indikator Age_is_missing lalu mengimputasi Age dengan KNNImputer (k = 5) memakai Age, Pclass, SibSp, Parch.",
        tabel=pd.DataFrame({"Skenario": ["Asli", "Sebelum (dropna)", "Sesudah (indikator + KNNImputer)"],
                            "Jumlah baris": [W["n_asli"], W["n_drop"], W["n_imputed"]],
                            "Rata-rata Survived": [n(W["rasio_asli"]), n(W["rasio_drop"]), "-"]}),
        interpretasi=f"dropna menyisakan {W['n_drop']} baris dan menggeser rata-rata Survived sebesar {W['shift']:+.4f}. Imputasi mempertahankan {W['n_imputed']} baris (100%). Analisis tambahan dari train.csv: proporsi Age kosong berbeda menurut kelas (kelas 1: {pct(W['age_missing_by_class'][1])}, kelas 2: {pct(W['age_missing_by_class'][2])}, kelas 3: {pct(W['age_missing_by_class'][3])}) dan tingkat keselamatan baris Age kosong ({pct(W['surv_missing'],2)}) berbeda dari baris Age terisi ({pct(W['surv_present'],2)}), sehingga data hilang tidak tampak acak.",
        caveat="KNNImputer pada notebook di-fit pada seluruh data (bukan di dalam Pipeline) dan dampaknya terhadap performa model tidak diuji. Model utama aplikasi memakai imputasi median di dalam Pipeline.",
        kesimpulan="Listwise deletion menghilangkan sampel dan menggeser rasio target; imputasi menjaga ukuran sampel utuh.",
        sebelum=f"{W['n_drop']} baris; rasio {W['shift']:+.4f}".replace(".", ","), sesudah=f"{W['n_imputed']} baris terjaga",
        identifikasi_ringkas="Jumlah baris & pergeseran rasio target", mitigasi_ringkas="Age_is_missing + KNNImputer (k=5)"))
    vb = V_["before"].set_index("Fitur")["VIF"]; va = V_["after"].set_index("Fitur")["VIF"]
    E.append(dict(
        key="vif", no=4, nama="Multikolinearitas (VIF)", status=TANPA,
        masalah="Fitur prediktor yang berkorelasi sangat kuat membuat koefisien model linear tidak stabil.",
        penyebab="Dua atau lebih fitur independen memiliki hubungan linear kuat (R² tinggi antarfitur).",
        identifikasi="Variance Inflation Factor VIF = 1/(1 - R²); ambang parah > 5 atau 10.",
        mitigasi="Matriks fitur distandardisasi (StandardScaler) lalu VIF dihitung ulang.",
        tabel=pd.DataFrame({"Fitur": vb.index, "VIF sebelum": [n(v, 6) for v in vb.values], "VIF sesudah standardisasi": [n(v, 6) for v in va.values]}),
        interpretasi=f"VIF maksimum {n(V_['max'],2)}, jauh di bawah 5. Nilai sebelum dan sesudah standardisasi identik karena VIF bergantung pada R² antarfitur yang tidak berubah oleh penskalaan linear.",
        caveat="Analisis hanya mencakup empat fitur numerik (Age, SibSp, Parch, Fare) dan baris dengan Age terisi; fitur hasil encoding tidak dianalisis.",
        kesimpulan="Tidak ada multikolinearitas yang berarti pada fitur numerik Titanic. Eksperimen ini membuktikan ketiadaan masalah, bukan efektivitas mitigasi.",
        sebelum=f"VIF maks {n(V_['max'],2)}", sesudah=f"VIF maks {n(V_['max'],2)} (tidak berubah)",
        identifikasi_ringkas="VIF (ambang 5)", mitigasi_ringkas="Standardized matrix"))
    a, b = I["v20"], I["v15"]
    E.append(dict(
        key="imbalance", no=5, nama="Class Imbalance dan Paradoks Akurasi", status=TERBATAS,
        masalah="Pada kelas sangat timpang, model yang selalu memprediksi kelas mayoritas memperoleh akurasi tinggi namun tidak berguna.",
        penyebab=f"Rasio kelas asli Titanic hanya {n(I['ratio_asli'],2)} : 1 (ringan), sehingga notebook membuat SIMULASI ketimpangan dengan mengambil seluruh kelas 0 dan hanya sebagian kecil kelas 1.",
        identifikasi="Imbalance ratio, perbandingan Accuracy dengan F1 makro dan ROC-AUC.",
        mitigasi="Logistic Regression dengan class_weight='balanced'.",
        tabel=pd.DataFrame({"Varian simulasi": ["Sel eksperimen (20 kelas 1)", "Skrip ringkasan akhir (15 kelas 1)"],
                            "Rasio": [f"{a['n_neg']} : {a['n_pos']} ({n(a['ratio'],2)} : 1)", f"{b['n_neg']} : {b['n_pos']} ({n(b['ratio'],2)} : 1)"],
                            "Akurasi dummy": [pct(a["acc_dummy"]), pct(b["acc_dummy"])],
                            "F1 makro dummy": [n(a["f1_dummy"]), n(b["f1_dummy"])],
                            "F1 makro balanced": [n(a["f1_balanced"]), n(b["f1_balanced"])],
                            "ROC-AUC balanced": [n(a["roc_balanced"]), n(b["roc_balanced"])]}),
        interpretasi=f"Paradoks akurasi terbukti: dummy mencapai akurasi {pct(a['acc_dummy'])} dan {pct(b['acc_dummy'])} dengan F1 makro < 0,5. Efek class_weight tidak konsisten: F1 makro naik pada varian 20 ({n(a['f1_dummy'])} -> {n(a['f1_balanced'])}) tetapi turun pada varian 15 ({n(b['f1_dummy'])} -> {n(b['f1_balanced'])}). Analisis tambahan dengan kode yang sama: akurasi model balanced turun menjadi {n(a['acc_balanced'])} dan {n(b['acc_balanced'])} karena model tidak lagi memprediksi kelas mayoritas saja.",
        caveat="WAJIB DIBACA: model balanced dilatih DAN dievaluasi pada data yang sama (tanpa data uji terpisah), sehingga F1 dan ROC-AUC bukan estimasi generalisasi yang independen. Ini simulasi, bukan performa model Titanic sebenarnya.",
        kesimpulan="Akurasi menyesatkan pada kelas timpang dan perlu dilengkapi F1/ROC-AUC. Efektivitas class_weight belum dapat disimpulkan dari simulasi ini; evaluasi yang layak memerlukan stratified split dan data uji terpisah (diterapkan pada halaman Model Comparison).",
        sebelum=f"Dummy: akurasi {pct(a['acc_dummy'])}, F1 makro {n(a['f1_dummy'])}", sesudah=f"Balanced: F1 makro {n(a['f1_balanced'])} (20) / {n(b['f1_balanced'])} (15)",
        identifikasi_ringkas="Accuracy vs F1 makro, ROC-AUC", mitigasi_ringkas="class_weight='balanced'"))
    E.append(dict(
        key="corr", no=6, nama="Bias Korelasi Pearson: Pearson vs Spearman vs Mutual Information", status=TERBATAS,
        masalah="Pearson hanya menangkap hubungan linear sehingga hubungan non-linear/monotonik dapat terlewat saat seleksi fitur.",
        penyebab="Seleksi fitur hanya berdasarkan koefisien korelasi Pearson.",
        identifikasi="Perbandingan skor Pearson, Spearman, dan Mutual Information terhadap Survived.",
        mitigasi="Menambahkan korelasi peringkat Spearman dan Mutual Information.",
        tabel=K.round(4).reset_index().rename(columns={"index": "Fitur"}),
        interpretasi=f"Fare konsisten menjadi fitur numerik terkuat pada ketiga metrik (Pearson {n(K.loc['Fare','Pearson (Linear)'])}, Spearman {n(K.loc['Fare','Spearman (Monotonik)'])}, MI {n(K.loc['Fare','Mutual Info (Non-Linear)'])}); Spearman lebih besar daripada Pearson untuk Fare, SibSp, dan Parch.",
        caveat="Hanya empat fitur numerik yang dibandingkan; Sex dan Pclass (yang paling berbeda tingkat keselamatannya) tidak ikut. Klaim notebook bahwa Fare 'memiliki hubungan non-linear yang kuat' lebih tepat dibaca sebagai hubungan monotonik yang lebih kuat daripada yang ditangkap Pearson. MI Age bernilai 0,0000 sehingga perlu dibaca hati-hati (estimator MI pada data kecil dapat meremehkan hubungan).",
        kesimpulan="Spearman dan MI memberi gambaran hubungan Fare yang lebih lengkap; tidak ada bukti kuat adanya hubungan non-linear tersembunyi pada fitur numerik lainnya.",
        sebelum=f"Pearson Fare {n(K.loc['Fare','Pearson (Linear)'])}", sesudah=f"Spearman {n(K.loc['Fare','Spearman (Monotonik)'])}; MI {n(K.loc['Fare','Mutual Info (Non-Linear)'])}",
        identifikasi_ringkas="Pearson vs Spearman vs MI", mitigasi_ringkas="Spearman + Mutual Information"))
    E.append(dict(
        key="id_leak", no=7, nama="Kebocoran ID: Fitur Identitas Unik (PassengerId)", status=JELAS,
        masalah="Kolom identitas unik tampak penting bagi model berbasis pohon padahal hanya merekam urutan data latih.",
        penyebab="PassengerId ikut dimasukkan sebagai fitur.",
        identifikasi=f"Uniqueness ratio = nilai unik / jumlah baris = {n(ID['uniq'],2)} (kandidat kuat kolom identitas); feature importance Decision Tree.",
        mitigasi="Kolom identitas dibuang dari fitur latih.",
        tabel=pd.DataFrame({"Fitur": ["passenger_id_num", "Pclass", "Age"],
                            "Importance sebelum (dengan ID)": [n(ID["before"]["passenger_id_num"], 6), n(ID["before"]["Pclass"], 6), n(ID["before"]["Age"], 6)],
                            "Importance sesudah (ID dibuang)": ["-", n(ID["after"]["Pclass"], 6), n(ID["after"]["Age"], 6)]}),
        interpretasi=f"Dengan ID, Decision Tree memberi importance tertinggi pada PassengerId ({n(ID['before']['passenger_id_num'],6)}). Setelah dibuang, importance terbagi pada Age ({n(ID['after']['Age'],6)}) dan Pclass ({n(ID['after']['Pclass'],6)}).",
        caveat=f"Pohon dilatih tanpa pembatasan kedalaman pada {ID['n']} baris dengan Age terisi dan tidak dievaluasi pada data uji; eksperimen hanya memperlihatkan pencemaran feature importance, bukan penurunan akurasi.",
        kesimpulan="Kolom identitas harus dideteksi (uniqueness ratio mendekati 1,0) dan dibuang. Model aplikasi tidak memakai PassengerId, Name, Ticket, maupun Cabin.",
        sebelum=f"Importance ID {n(ID['before']['passenger_id_num'],3)}", sesudah="ID dibuang",
        identifikasi_ringkas="Uniqueness ratio & feature importance", mitigasi_ringkas="Drop kolom ID"))
    E.append(dict(
        key="masking", no=8, nama="Masking Effect pada Z-Score (Outlier)", status=TERBATAS,
        masalah="Pada Z-score klasik, rata-rata dan simpangan baku ikut terdorong pencilan sehingga pencilan lain 'tertutupi' (masking).",
        penyebab="Rata-rata dan simpangan baku sangat sensitif terhadap nilai ekstrem.",
        identifikasi="Menambahkan satu pencilan sintetis Fare = 1000 lalu membandingkan Z-score klasik (|Z| > 3) dengan Modified Z-score (median dan MAD, ambang 3,5).",
        mitigasi="Modified Z-score berbasis median dan MAD.",
        tabel=pd.DataFrame({"Metode": ["Z-score klasik (|Z| > 3)", "Modified Z-score (> 3,5)"], "Pencilan terdeteksi": [M["z_count"], M["mz_count"]],
                            "Dari total": [M["n"], M["n"]]}),
        interpretasi=f"Z-score klasik mendeteksi {M['z_count']} pencilan, Modified Z-score {M['mz_count']}. Penambahan nilai 1000 menaikkan simpangan baku populasi Fare dari {n(M['std_before'],2)} menjadi {n(M['std_after'],2)} (dihitung dari data), sehingga ambang Z-score melonggar.",
        caveat=f"Nilai {M['mz_count']} ({pct(M['mz_count']/M['n'])} dari data) tidak boleh dibaca sebagai jumlah pencilan 'sebenarnya': MAD yang kecil ({n(M['mad'],2)}) pada sebaran sangat menceng membuat Modified Z-score sangat sensitif dan menandai tarif tinggi yang wajar. Pencilan 1000 adalah data sintetis (simulasi).",
        kesimpulan="Arah efek masking terbukti (Z-score kurang sensitif), tetapi metode berbasis median bersifat sangat sensitif pada Fare sehingga hasil deteksi perlu dipertimbangkan bersama eksperimen 10 sebelum menghapus data.",
        sebelum=f"Z-score: {M['z_count']} pencilan", sesudah=f"Modified Z: {M['mz_count']} pencilan",
        identifikasi_ringkas="Z-score vs Modified Z-score", mitigasi_ringkas="Modified Z-score (median & MAD)"))
    E.append(dict(
        key="multimodal", no=9, nama="Multimodalitas dan Subpopulasi (Age)", status=TERBATAS,
        masalah="Variabel kontinu yang berasal dari beberapa subkelompok bisa memiliki beberapa puncak sehingga rata-rata global menyesatkan.",
        penyebab="Data berasal dari subpopulasi tersembunyi.",
        identifikasi="Rata-rata global dibandingkan rata-rata per subgrup Sex dan uji t dua sampel independen.",
        mitigasi="Dekomposisi subpopulasi berdasarkan Sex.",
        tabel=pd.DataFrame({"Ukuran": ["Rata-rata Age global", "Rata-rata Age perempuan", "Rata-rata Age laki-laki", "p-value uji t"],
                            "Nilai": [n(MM["mean_global"], 2), n(MM["mean_female"], 2), n(MM["mean_male"], 2), n(MM["p"], 5)]}),
        interpretasi=f"Rata-rata Age perempuan ({n(MM['mean_female'],2)}) dan laki-laki ({n(MM['mean_male'],2)}) berbeda signifikan (p = {n(MM['p'],5)}).",
        caveat=f"Selisih hanya {n(MM['mean_male']-MM['mean_female'],2)} tahun, sehingga Sex bukan penjelasan utama struktur multimodal Age. Analisis tambahan dari train.csv: tingkat keselamatan usia 0-10 tahun {pct(MM['surv_child'])} (n = {MM['n_child']}) vs usia 20-30 tahun {pct(MM['surv_20_30'])} (n = {MM['n_20_30']}); puncak kecil pada usia anak terlihat pada histogram. Pengelompokan usia (binning) kemungkinan lebih informatif.",
        kesimpulan="Subpopulasi berdasarkan Sex berbeda secara statistik namun kecil secara praktis; struktur usia anak adalah subpopulasi yang lebih relevan untuk dieksplorasi lebih lanjut.",
        sebelum=f"Mean global {n(MM['mean_global'],2)}", sesudah=f"Female {n(MM['mean_female'],2)} / Male {n(MM['mean_male'],2)}",
        identifikasi_ringkas="Mean per subgrup + uji t", mitigasi_ringkas="Dekomposisi subpopulasi (Sex)"))
    E.append(dict(
        key="outlier", no=10, nama="Outlier Valid: Jangan Menghapus Sinyal", status=JELAS,
        masalah="Menghapus semua titik di luar rentang statistik dapat membuang sinyal diskriminatif yang valid.",
        penyebab="Anggapan bahwa seluruh pencilan adalah noise.",
        identifikasi="Batas atas IQR Tukey (Q3 + 1,5 x IQR) pada Fare lalu proporsi Survived di kelompok pencilan.",
        mitigasi="Mempertahankan seluruh data dan menstabilkan distribusi dengan transformasi Yeo-Johnson.",
        tabel=pd.DataFrame({"Ukuran": ["Batas atas IQR Fare", "Jumlah baris di atas batas", "Proporsi selamat pada outlier Fare", "Proporsi selamat populasi", "Ukuran sampel setelah Yeo-Johnson"],
                            "Nilai": [n(O["ub"], 4), O["n_out"], pct(O["p_out"]), pct(O["p_pop"]), O["n_after"]]}),
        interpretasi=f"Kelompok dengan Fare di atas {n(O['ub'],2)} memiliki tingkat keselamatan {pct(O['p_out'])}, jauh di atas populasi ({pct(O['p_pop'])}). Pencilan Fare berkaitan dengan penumpang kelas tinggi sehingga membawa sinyal valid.",
        caveat="Yeo-Johnson di-fit pada seluruh data dan dampaknya terhadap performa model tidak diuji; transformasi ini tidak dipakai pada model utama. Jumlah baris pencilan dihitung dari train.csv dengan kode notebook.",
        kesimpulan="Outlier Fare adalah data valid yang tidak boleh dihapus; model utama aplikasi mempertahankan seluruh 891 baris.",
        sebelum=f"Outlier: {pct(O['p_out'])} selamat vs {pct(O['p_pop'])} populasi", sesudah=f"{O['n_after']} baris dipertahankan",
        identifikasi_ringkas="IQR + proporsi target pada outlier", mitigasi_ringkas="Yeo-Johnson, tanpa hapus data"))
    for e in E:
        e["kode"] = KODE[e["key"]]
    return E


def figures(key, R):
    """Daftar figure Plotly untuk tiap eksperimen (dihitung dari data, bukan gambar notebook)."""
    if key == "leakage":
        L = R["leakage"]
        return [V.compare_bars(["Akurasi data uji"], [L["acc_before"]], [L["acc_after"]], "Akurasi: bocor vs Pipeline", "Akurasi")]
    if key == "skew":
        S = R["skew"]
        f1 = px.histogram(x=S["fare"], nbins=60, title=f"Fare asli (skewness {n(S['before'],3)})", color_discrete_sequence=[V.C_DEAD])
        f2 = px.histogram(x=S["fare_log"], nbins=40, title=f"Fare setelah log1p (skewness {n(S['after'],3)})", color_discrete_sequence=[V.C_GREEN])
        return [V.style(f1, 320, False), V.style(f2, 320, False)]
    if key == "listwise":
        W = R["listwise"]
        f1 = V.compare_bars(["Jumlah baris"], [W["n_drop"]], [W["n_imputed"]], "Ukuran sampel: dropna vs imputasi", "Baris", fmt=".0f")
        f2 = go.Figure()
        f2.add_histogram(x=W["age_before"], name="Age asli (non-null)", opacity=0.6, marker_color=V.C_DEAD, nbinsx=40)
        f2.add_histogram(x=W["age_after"], name="Age setelah KNNImputer", opacity=0.6, marker_color=V.C_GREEN, nbinsx=40)
        f2.update_layout(barmode="overlay", title="Distribusi Age sebelum dan sesudah imputasi")
        return [f1, V.style(f2, 360)]
    if key == "vif":
        v = R["vif"]
        f1 = V.compare_bars(list(v["before"]["Fitur"]), list(v["before"]["VIF"]), list(v["after"]["VIF"]), "VIF per fitur", "VIF", ("Sebelum", "Sesudah standardisasi"), fmt=".3f")
        f1.add_hline(y=5, line_dash="dash", line_color=V.C_AMBER, annotation_text="Ambang 5")
        return [f1, V.heatmap(v["corr"], "Korelasi antarfitur numerik", 360)]
    if key == "imbalance":
        a, b = R["imbalance"]["v20"], R["imbalance"]["v15"]
        f = V.compare_bars(["F1 makro (20 sampel)", "F1 makro (15 sampel)"], [a["f1_dummy"], b["f1_dummy"]], [a["f1_balanced"], b["f1_balanced"]],
                           "F1 makro: dummy vs balanced (dievaluasi pada data latih)", "F1 makro", ("Dummy (sebelum)", "Balanced (sesudah)"))
        return [f]
    if key == "corr":
        K = R["corr"].reset_index().rename(columns={"index": "Fitur"}).melt(id_vars="Fitur", var_name="Metrik", value_name="Skor")
        f = px.bar(K, x="Fitur", y="Skor", color="Metrik", barmode="group", title="Skor hubungan fitur dengan Survived", text_auto=".3f")
        return [V.style(f, 380)]
    if key == "id_leak":
        i = R["id_leak"]
        cats = ["passenger_id_num", "Pclass", "Age"]
        f = V.compare_bars(cats, [i["before"][c] for c in cats], [0.0, i["after"]["Pclass"], i["after"]["Age"]], "Feature importance Decision Tree", "Importance", ("Dengan PassengerId", "ID dibuang"), fmt=".3f")
        return [f]
    if key == "masking":
        m = R["masking"]
        f = V.compare_bars(["Pencilan terdeteksi"], [m["z_count"]], [m["mz_count"]], "Jumlah pencilan Fare (dengan 1 pencilan sintetis 1000)", "Jumlah", ("Z-score klasik", "Modified Z-score"), fmt=".0f")
        return [f]
    if key == "multimodal":
        d = R["multimodal"]["age_sex"]
        f = px.histogram(d, x="Age", color="Sex", nbins=40, barmode="overlay", opacity=0.65, title="Distribusi Age menurut Sex",
                         color_discrete_map={"female": V.C_AMBER, "male": V.C_BLUE})
        return [V.style(f, 360)]
    if key == "outlier":
        o = R["outlier"]
        f = V.compare_bars(["Proporsi selamat"], [o["p_pop"]], [o["p_out"]], "Proporsi selamat: populasi vs outlier Fare", "Proporsi", ("Seluruh populasi", "Outlier Fare (IQR)"), fmt=".3f")
        return [f]
    return []
