"""Pelatihan, tuning, dan pembandingan enam algoritma klasifikasi secara adil.

Alur (tanpa kebocoran data):
1. Split stratified 75:25 (random_state=42) -> latih 668, evaluasi 223 (sama dengan eksperimen laporan).
2. Setiap model = Pipeline(preprocessor + estimator); imputasi/encoding/scaling di-fit hanya pada data latih.
3. Tuning GridSearchCV (StratifiedKFold 5, scoring F1) HANYA pada data latih.
4. Model terbaik dipilih berdasarkan rata-rata F1 cross-validation (bukan skor data evaluasi).
5. Data evaluasi (hold-out) dipakai sekali untuk pelaporan metrik akhir.
"""
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from utils.data_loader import MODEL_DIR, load_train
from utils.preprocessing import TARGET, build_preprocessor, prepare_features

RANDOM_STATE = 42
TEST_SIZE = 0.25
MODEL_PATH = MODEL_DIR / "best_model.pkl"
RESULTS_PATH = MODEL_DIR / "results.json"


def model_zoo():
    """nama -> (estimator, grid parameter dengan prefiks 'model__')."""
    return {
        "Logistic Regression": (LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                                {"model__C": [0.1, 1, 10]}),
        "Decision Tree": (DecisionTreeClassifier(random_state=RANDOM_STATE),
                          {"model__max_depth": [3, 4, 5, 6, None], "model__min_samples_leaf": [1, 5, 10]}),
        "Random Forest": (RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
                          {"model__max_depth": [4, 6, None], "model__min_samples_leaf": [1, 3, 5]}),
        "K-Nearest Neighbors": (KNeighborsClassifier(),
                                {"model__n_neighbors": [3, 5, 7, 9, 11], "model__weights": ["uniform", "distance"]}),
        "Support Vector Machine": (SVC(probability=True, random_state=RANDOM_STATE),
                                   {"model__C": [0.5, 1, 5], "model__gamma": ["scale", "auto"]}),
        "Naive Bayes": (GaussianNB(), {"model__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]}),
    }


def make_pipeline(estimator):
    return Pipeline([("prep", build_preprocessor()), ("model", estimator)])


def get_split(df=None):
    df = load_train() if df is None else df
    X, y = prepare_features(df), df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)


def evaluate(pipe, X_te, y_te) -> dict:
    t0 = time.perf_counter()
    pred = pipe.predict(X_te)
    t_pred = time.perf_counter() - t0
    proba = pipe.predict_proba(X_te)[:, 1]
    fpr, tpr, _ = roc_curve(y_te, proba)
    cm = confusion_matrix(y_te, pred, labels=[0, 1])
    return {
        "accuracy": accuracy_score(y_te, pred), "precision": precision_score(y_te, pred, zero_division=0),
        "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred),
        "f1_weighted": f1_score(y_te, pred, average="weighted"), "roc_auc": roc_auc_score(y_te, proba),
        "confusion_matrix": cm.tolist(),
        "report": classification_report(y_te, pred, target_names=["Tidak Selamat", "Selamat"],
                                        output_dict=True, zero_division=0),
        "fpr": fpr.tolist(), "tpr": tpr.tolist(), "predict_time": t_pred,
    }


def replicate_report_experiment(X_tr, X_te, y_tr, y_te) -> list:
    """Replikasi eksperimen laporan: scaler pada seluruh 12 kolom hasil encoding, tanpa tuning."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.preprocessing import OneHotEncoder
    from utils.preprocessing import CATEGORICAL, NUMERIC
    rows = []
    for name, est in [("KNN (K=5)", KNeighborsClassifier(n_neighbors=5)), ("SVM (RBF, C=1,0)", SVC(random_state=RANDOM_STATE))]:
        prep = ColumnTransformer([
            ("n", SimpleImputer(strategy="median"), NUMERIC),
            ("c", Pipeline([("i", SimpleImputer(strategy="most_frequent")),
                            ("e", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CATEGORICAL)])
        pipe = Pipeline([("prep", prep), ("scale", StandardScaler()), ("model", est)]).fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        rows.append({"model": name, "accuracy": accuracy_score(y_te, pred),
                     "f1_weighted": f1_score(y_te, pred, average="weighted")})
    return rows


def train_all(save: bool = True, verbose: bool = False) -> dict:
    warnings.filterwarnings("ignore")
    df = load_train()
    X_tr, X_te, y_tr, y_te = get_split(df)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results, fitted = {}, {}
    for name, (est, grid) in model_zoo().items():
        gs = GridSearchCV(make_pipeline(est), grid, cv=cv, scoring="f1", n_jobs=1, refit=True)
        t0 = time.perf_counter()
        gs.fit(X_tr, y_tr)
        _ = time.perf_counter() - t0
        t0 = time.perf_counter()
        clone(gs.best_estimator_).fit(X_tr, y_tr)
        t_fit = time.perf_counter() - t0
        res = evaluate(gs.best_estimator_, X_te, y_te)
        res.update({"best_params": {k.replace("model__", ""): v for k, v in gs.best_params_.items()},
                    "cv_f1_mean": float(gs.best_score_),
                    "cv_f1_std": float(gs.cv_results_["std_test_score"][gs.best_index_]),
                    "train_time": t_fit})
        results[name], fitted[name] = res, gs.best_estimator_
        if verbose:
            print(f"{name}: CV F1={res['cv_f1_mean']:.4f} | test acc={res['accuracy']:.4f} f1={res['f1']:.4f}")
    best = max(results, key=lambda n: (results[n]["cv_f1_mean"], results[n]["recall"]))
    gender = (X_te["Sex"] == "female").astype(int)
    baselines = {
        "mayoritas": {"accuracy": float((y_te == 0).mean())},
        "aturan_gender": {"accuracy": accuracy_score(y_te, gender), "f1": f1_score(y_te, gender),
                          "recall": recall_score(y_te, gender), "precision": precision_score(y_te, gender)},
    }
    out = {
        "meta": {"n_train": int(len(X_tr)), "n_test": int(len(X_te)), "test_size": TEST_SIZE,
                 "random_state": RANDOM_STATE, "cv_folds": 5, "scoring_tuning": "f1", "best_model": best,
                 "selection_rule": "rata-rata F1 cross-validation pada data latih (tie-break: recall data evaluasi)",
                 "sklearn_version": sklearn.__version__,
                 "test_positive": int(y_te.sum()), "test_negative": int((y_te == 0).sum())},
        "models": results, "baselines": baselines,
        "replication": replicate_report_experiment(X_tr, X_te, y_tr, y_te),
    }
    if save:
        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(fitted[best], MODEL_PATH)
        RESULTS_PATH.write_text(json.dumps(out, indent=1))
    return out


def load_results() -> dict:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text())
    return train_all(save=False)


if __name__ == "__main__":
    r = train_all(save=True, verbose=True)
    print("Model terbaik:", r["meta"]["best_model"])
