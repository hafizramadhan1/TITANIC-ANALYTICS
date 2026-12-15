"""Preprocessing bebas data leakage: semua transformasi stateful berada di dalam Pipeline."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["Age", "SibSp", "Parch", "Fare"]
CATEGORICAL = ["Pclass", "Sex", "Embarked"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Survived"


def _clean_cat(s: pd.Series, fn) -> pd.Series:
    out = s.astype(object).where(s.notna(), None)
    return out.map(lambda v: fn(v) if v is not None else np.nan).astype(object)


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ambil 7 fitur model dan samakan format (Pclass/Sex/Embarked sebagai teks kategori).
    Tidak ada statistik yang dihitung di sini, sehingga aman dari kebocoran data."""
    X = df[FEATURES].copy()
    for c in NUMERIC:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)
    X["Pclass"] = _clean_cat(X["Pclass"], lambda v: str(int(float(v))))
    X["Sex"] = _clean_cat(X["Sex"], lambda v: str(v).strip().lower())
    X["Embarked"] = _clean_cat(X["Embarked"], lambda v: str(v).strip().upper())
    return X


def build_preprocessor() -> ColumnTransformer:
    num = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUMERIC), ("cat", cat, CATEGORICAL)])


def feature_names(preprocessor: ColumnTransformer) -> list:
    return [n.replace("num__", "").replace("cat__onehot__", "").replace("cat__", "")
            for n in preprocessor.get_feature_names_out()]


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame({"Tipe Data": df.dtypes.astype(str), "Jumlah Kosong": df.isna().sum(),
                      "Persen Kosong (%)": (df.isna().mean() * 100).round(2)})
    return t.reset_index().rename(columns={"index": "Kolom"})


def iqr_outlier_table(df: pd.DataFrame, cols) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = df[c].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n = int(((s < lo) | (s > hi)).sum())
        rows.append({"Fitur": c, "Q1": round(q1, 4), "Q3": round(q3, 4), "Batas Bawah": round(lo, 4),
                     "Batas Atas": round(hi, 4), "Jumlah Outlier": n, "Persen (%)": round(n / len(s) * 100, 2)})
    return pd.DataFrame(rows)
