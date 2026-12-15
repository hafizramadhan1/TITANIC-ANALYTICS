"""Pemuatan model dan prediksi (tunggal & batch) memakai pipeline yang sama dengan proses training."""
import warnings
import joblib
import numpy as np
import pandas as pd

from utils.data_loader import load_train
from utils.model_training import MODEL_PATH, get_split, model_zoo, make_pipeline, load_results
from utils.preprocessing import FEATURES, prepare_features

LABEL = {0: "Not Survived", 1: "Survived"}


def load_model():
    """Muat best_model.pkl; jika gagal (mis. versi scikit-learn berbeda) latih ulang model terbaik secara otomatis."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # peringatan versi dianggap tidak aman
            return joblib.load(MODEL_PATH)
    except Exception:
        return _retrain_best()


def _retrain_best():
    from sklearn.model_selection import GridSearchCV, StratifiedKFold
    res = load_results()
    best = res["meta"]["best_model"]
    est, _ = model_zoo()[best]
    est.set_params(**res["models"][best]["best_params"])
    X_tr, _, y_tr, _ = get_split(load_train())
    return make_pipeline(est).fit(X_tr, y_tr)


def predict_single(model, values: dict) -> dict:
    X = prepare_features(pd.DataFrame([values]))
    pred = int(model.predict(X)[0])
    proba = float(model.predict_proba(X)[0, 1])
    return {"prediction": pred, "label": LABEL[pred], "p_survived": proba, "p_not": 1 - proba,
            "consistent": (proba >= 0.5) == bool(pred)}


def validate_batch(df: pd.DataFrame):
    """Kembalikan (df_valid, daftar_error, daftar_peringatan)."""
    errors, warns = [], []
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        return None, [f"Kolom wajib tidak ditemukan: {', '.join(missing)}. Kolom yang dibutuhkan: {', '.join(FEATURES)}."], warns
    if df.empty:
        return None, ["File tidak memiliki baris data."], warns
    d = df.copy()
    for c in ["Age", "SibSp", "Parch", "Fare"]:
        coerced = pd.to_numeric(d[c], errors="coerce")
        bad = int((coerced.isna() & d[c].notna()).sum())
        if bad:
            warns.append(f"Kolom {c}: {bad} nilai non-numerik dianggap kosong (akan diimputasi median data latih).")
        d[c] = coerced
        if (d[c] < 0).any():
            errors.append(f"Kolom {c} memuat nilai negatif.")
    pc = pd.to_numeric(d["Pclass"], errors="coerce")
    if pc.isna().any() or not pc.isin([1, 2, 3]).all():
        errors.append("Kolom Pclass harus terisi dan bernilai 1, 2, atau 3.")
    sx = d["Sex"].astype(str).str.strip().str.lower()
    if d["Sex"].isna().any() or not sx.isin(["male", "female"]).all():
        errors.append("Kolom Sex harus terisi dan bernilai male atau female.")
    emb = d["Embarked"].dropna().astype(str).str.strip().str.upper()
    if not emb.isin(["S", "C", "Q"]).all():
        errors.append("Kolom Embarked hanya boleh bernilai S, C, atau Q (atau kosong).")
    for c in ["Age", "Fare", "Embarked"]:
        n = int(d[c].isna().sum())
        if n:
            warns.append(f"Kolom {c}: {n} nilai kosong akan diimputasi oleh pipeline (median/modus data latih).")
    return (None if errors else d), errors, warns


def predict_batch(model, df: pd.DataFrame) -> pd.DataFrame:
    X = prepare_features(df)
    proba = model.predict_proba(X)[:, 1]
    out = df.copy()
    out["Prob_Survived"] = np.round(proba, 4)
    out["Predicted_Survived"] = model.predict(X).astype(int)
    out["Prediction_Label"] = out["Predicted_Survived"].map(LABEL)
    return out
