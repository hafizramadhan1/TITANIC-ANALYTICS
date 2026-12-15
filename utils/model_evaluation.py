"""Tabel hasil, pemilihan model, dan teks interpretasi metrik (dinamis dari hasil aktual)."""
import pandas as pd

METRIC_INFO = {
    "Accuracy": "Proporsi seluruh prediksi yang benar. Kurang informatif bila kelas tidak seimbang.",
    "Precision": "Dari semua penumpang yang diprediksi Selamat, berapa persen yang benar-benar selamat.",
    "Recall": "Dari semua penumpang yang benar-benar selamat, berapa persen yang berhasil terdeteksi (sensitivitas).",
    "F1-Score": "Rata-rata harmonik Precision dan Recall untuk kelas Selamat; seimbang antara dua jenis kesalahan.",
    "ROC-AUC": "Kemampuan model memisahkan kedua kelas di semua ambang (0,5 = acak, 1,0 = sempurna).",
}


def pf(x, d=4):
    return f"{x:.{d}f}".replace(".", ",")


def results_frame(res: dict) -> pd.DataFrame:
    best = res["meta"]["best_model"]
    rows = []
    for name, m in res["models"].items():
        rows.append({"Model": name, "CV F1 (rata-rata)": m["cv_f1_mean"], "CV F1 (std)": m["cv_f1_std"],
                     "Accuracy": m["accuracy"], "Precision": m["precision"], "Recall": m["recall"], "F1-Score": m["f1"],
                     "F1 Weighted": m["f1_weighted"], "ROC-AUC": m["roc_auc"],
                     "Waktu Latih (s)": m["train_time"], "Waktu Prediksi (s)": m["predict_time"],
                     "Parameter Terbaik": ", ".join(f"{k}={v}" for k, v in m["best_params"].items()),
                     "Dipilih": "Ya" if name == best else ""})
    return pd.DataFrame(rows).sort_values("CV F1 (rata-rata)", ascending=False).reset_index(drop=True)


def comparison_notes(res: dict) -> list:
    df = results_frame(res)
    best = res["meta"]["best_model"]
    notes = []
    top_f1 = df.loc[df["F1-Score"].idxmax()]
    top_acc = df.loc[df["Accuracy"].idxmax()]
    top_rec = df.loc[df["Recall"].idxmax()]
    top_auc = df.loc[df["ROC-AUC"].idxmax()]
    notes.append(f"Model terpilih berdasarkan rata-rata F1 cross-validation pada data latih: **{best}** (CV F1 = {pf(res['models'][best]['cv_f1_mean'])}).")
    notes.append(f"Pada data evaluasi: akurasi tertinggi **{top_acc['Model']}** ({pf(top_acc['Accuracy'])}); F1 tertinggi **{top_f1['Model']}** ({pf(top_f1['F1-Score'])}); recall tertinggi **{top_rec['Model']}** ({pf(top_rec['Recall'])}); ROC-AUC tertinggi **{top_auc['Model']}** ({pf(top_auc['ROC-AUC'])}).")
    spread = df["F1-Score"].max() - df["F1-Score"].min()
    n_te = res["meta"]["n_test"]
    notes.append(f"Selisih F1 antar model hanya {pf(spread)} pada {n_te} sampel evaluasi (satu prediksi setara {pf(1/n_te)} akurasi), sehingga peringkat antar model sebaiknya dibaca sebagai indikatif, bukan pasti.")
    return notes


def interpret_model(name: str, m: dict, res: dict) -> list:
    cm = m["confusion_matrix"]
    tn, fp, fn, tp = cm[0][0], cm[0][1], cm[1][0], cm[1][1]
    base = res["baselines"]["aturan_gender"]
    out = [f"Dari {tn + fp + fn + tp} penumpang evaluasi, {tn + tp} diprediksi benar (TN = {tn}, TP = {tp}). Terdapat {fp} false positive (diprediksi selamat padahal tidak) dan {fn} false negative (diprediksi tidak selamat padahal selamat).",
           f"Recall kelas Selamat = {pf(m['recall'])}: {fn} dari {tp + fn} penumpang yang selamat tidak terdeteksi. Precision = {pf(m['precision'])}: {fp} dari {tp + fp} prediksi 'Selamat' keliru.",
           f"ROC-AUC = {pf(m['roc_auc'])} menunjukkan kemampuan pemisahan kelas di semua ambang. Waktu latih {pf(m['train_time'])} detik dan waktu prediksi {pf(m['predict_time'])} detik (satu kali pengukuran)."]
    diff = m["accuracy"] - base["accuracy"]
    out.append(f"Pembanding: aturan sederhana 'perempuan selamat, laki-laki tidak' pada data evaluasi yang sama berakurasi {pf(base['accuracy'])} dan F1 {pf(base['f1'])}. Selisih akurasi model terhadap aturan ini {diff:+.4f} (analisis tambahan, bukan bagian notebook).".replace("0.", "0,"))
    return out
