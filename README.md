# TITANIC ANALYTICS — Survival Prediction & Data Intelligence

Aplikasi web Streamlit untuk UAS Machine Learning. Aplikasi mengembangkan penelitian
**Mitigasi Masalah Kritis EDA pada Dataset Titanic** (notebook di `notebooks/`) menjadi dashboard interaktif:
EDA standar, 10 eksperimen mitigasi, pembandingan 6 algoritma, evaluasi metrik, prediksi tunggal, dan prediksi batch.

## Halaman
| Halaman | Isi |
|---|---|
| Overview Dashboard | KPI, distribusi target, insight, ringkasan model |
| Exploratory Data Analysis | Preview, info dataset, univariat, bivariat, korelasi (Plotly) |
| **EDA Critical Analysis** | 10 eksperimen notebook dijalankan ulang + tab verifikasi terhadap output notebook |
| Data Quality & Preprocessing | Missing, duplikasi, outlier, keputusan preprocessing, sebelum vs sesudah |
| Model Comparison | LR, Decision Tree, Random Forest, KNN, SVM, Naive Bayes (tuning CV) |
| Model Evaluation | Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix, classification report, ROC |
| Survival Prediction | Formulir 7 fitur, label, probabilitas, penjelasan |
| Batch Prediction | Upload CSV, validasi kolom, prediksi, unduh hasil (contoh: `data/test.csv`) |

## Metodologi (ringkas)
- Split stratified 75:25, `random_state=42` (668 latih / 223 evaluasi), sama dengan eksperimen laporan sebelumnya.
- Seluruh imputasi (median/modus), One-Hot Encoding, dan StandardScaler berada **di dalam Pipeline** (zero data leakage).
- Tuning `GridSearchCV` (StratifiedKFold 5, skor F1) hanya pada data latih.
- Model terbaik dipilih dari **rata-rata F1 cross-validation**, bukan dari data evaluasi. Data evaluasi dipakai untuk pelaporan.
- `test.csv` (tanpa label) hanya untuk contoh batch prediction; `gender_submission.csv` bukan ground truth.
- Hasil terkini: lihat `models/results.json` atau halaman Model Comparison.

## Menjalankan di Visual Studio Code
```bash
cd TITANIC-ANALYTICS
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Melatih ulang model (opsional, menghasilkan ulang `models/best_model.pkl` dan `models/results.json`, sekitar 20-60 detik):
```bash
python -m utils.model_training
```
Jika `best_model.pkl` tidak kompatibel dengan versi scikit-learn di server, aplikasi otomatis melatih ulang model terbaik (parameter dari `results.json`).

## Deploy ke Streamlit Community Cloud
1. Unggah folder ini ke repository GitHub (file `app.py` di root repository).
2. Streamlit Community Cloud -> New app -> pilih repo, branch, dan *Main file path* `app.py`.
3. Dependensi dibaca dari `requirements.txt`. Semua path bersifat relatif.

## Struktur
```
app.py  requirements.txt  README.md  .streamlit/config.toml
data/ (train, test, gender_submission)   models/ (best_model.pkl, results.json)
pages/ (8 halaman)   utils/ (data_loader, preprocessing, model_training, model_evaluation, critical, critical_content, visualization, prediction, cache, ui)
assets/logo.png   notebooks/ (notebook penelitian asli)
```

## Catatan kejujuran ilmiah
- Eksperimen 5 (class imbalance) dan 8 (masking) adalah **simulasi**; eksperimen 5 dievaluasi pada data latih sehingga bukan estimasi generalisasi.
- Eksperimen 1 menunjukkan akurasi yang sama sebelum/sesudah mitigasi (0,7318); tidak ada klaim peningkatan.
- Selisih antar model kecil pada 223 sampel evaluasi; peringkat bersifat indikatif. Aturan sederhana "perempuan selamat" juga ditampilkan sebagai pembanding.
- VIF dihitung dengan regresi OLS manual (setara statsmodels) agar dependensi ringan.
