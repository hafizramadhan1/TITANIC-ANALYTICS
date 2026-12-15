"""Eksperimen mitigasi 10 masalah kritis EDA. Seluruh perhitungan MEMAKAI KODE NOTEBOOK ASLI
(Mitigasi_Masalah_Kritis_EDA_pada_Dataset_Titanic.ipynb) dan dijalankan ulang pada train.csv.
Nilai output notebook dicantumkan sebagai pembanding (REPORTED) untuk verifikasi."""
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")


def vif_table(data: pd.DataFrame) -> pd.DataFrame:
    """VIF_j = 1/(1-R_j^2) (setara statsmodels.variance_inflation_factor, tanpa dependensi statsmodels)."""
    A = data.values.astype(float)
    out = []
    for j in range(A.shape[1]):
        yj = A[:, j]
        Z = np.column_stack([np.ones(len(A)), np.delete(A, j, axis=1)])
        beta, *_ = np.linalg.lstsq(Z, yj, rcond=None)
        r2 = 1 - ((yj - Z @ beta) ** 2).sum() / ((yj - yj.mean()) ** 2).sum()
        out.append(1 / (1 - r2))
    return pd.DataFrame({"Fitur": data.columns, "VIF": out})


def _imbalance(df, n_pos, features):
    neg = df[df["Survived"] == 0]
    pos = df[df["Survived"] == 1].sample(n_pos, random_state=42)
    d = pd.concat([neg, pos]).sample(frac=1, random_state=42)
    X, y = d[features].fillna(0), d["Survived"]
    dummy = np.zeros(len(y))
    m = LogisticRegression(class_weight="balanced").fit(X, y)
    pred = m.predict(X)
    return {"n_total": len(y), "n_neg": int((y == 0).sum()), "n_pos": int((y == 1).sum()),
            "ratio": (y == 0).sum() / (y == 1).sum(),
            "acc_dummy": accuracy_score(y, dummy), "f1_dummy": f1_score(y, dummy, average="macro", zero_division=0),
            "f1_balanced": f1_score(y, pred, average="macro"),
            "roc_balanced": roc_auc_score(y, m.predict_proba(X)[:, 1]),
            "acc_balanced": accuracy_score(y, pred)}


def run_all(df: pd.DataFrame) -> dict:
    R = {}
    # 1. Data leakage (cell 6)
    X = df[["Age", "Fare", "Pclass", "SibSp", "Parch"]].copy(); y = df["Survived"]
    Xf = X.fillna(X.median())
    Xb = StandardScaler().fit_transform(Xf)
    a, b, c, d = train_test_split(Xb, y, test_size=0.2, random_state=42)
    acc_b = LogisticRegression().fit(a, c).score(b, d)
    a, b, c, d = train_test_split(Xf, y, test_size=0.2, random_state=42)
    acc_a = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression())]).fit(a, c).score(b, d)
    R["leakage"] = {"acc_before": acc_b, "acc_after": acc_a, "n_test": len(d), "n_correct": int(round(acc_a * len(d)))}
    # 2. Skewness Fare (script akhir notebook)
    fare = df["Fare"].dropna()
    R["skew"] = {"before": float(fare.skew()),
                 "after": float(np.log1p(fare).skew()), "mean": float(fare.mean()), "median": float(fare.median()),
                 "max": float(fare.max()), "fare": fare.values, "fare_log": np.log1p(fare).values}
    # 3. Listwise deletion + KNNImputer (cell 8)
    dd = df.dropna(subset=["Age"])
    imp = df.copy(); imp["Age_is_missing"] = imp["Age"].isna().astype(int)
    imp["Age"] = KNNImputer(n_neighbors=5).fit_transform(imp[["Age", "Pclass", "SibSp", "Parch"]])[:, 0]
    R["listwise"] = {"n_asli": len(df), "n_drop": len(dd), "missing_age": int(df["Age"].isna().sum()),
                     "rasio_asli": float(df["Survived"].mean()), "rasio_drop": float(dd["Survived"].mean()),
                     "shift": float(dd["Survived"].mean() - df["Survived"].mean()), "n_imputed": len(imp),
                     "age_before": df["Age"].dropna().values, "age_after": imp["Age"].values,
                     "age_missing_by_class": df.groupby("Pclass")["Age"].apply(lambda s: s.isna().mean()).to_dict(),
                     "surv_missing": float(df[df["Age"].isna()]["Survived"].mean()),
                     "surv_present": float(df[df["Age"].notna()]["Survived"].mean())}
    # 4. VIF (cell 10)
    fn = ["Age", "SibSp", "Parch", "Fare"]
    Xv = df[fn].dropna()
    vb = vif_table(Xv)
    va = vif_table(pd.DataFrame(StandardScaler().fit_transform(Xv), columns=fn))
    R["vif"] = {"before": vb, "after": va, "max": float(vb["VIF"].max()), "corr": df[fn].corr()}
    # 5. Class imbalance (cell 12 = 20 sampel; script akhir = 15 sampel)
    R["imbalance"] = {"v20": _imbalance(df, 20, ["Pclass", "SibSp", "Parch", "Fare"]),
                      "v15": _imbalance(df, 15, ["Pclass", "SibSp", "Parch", "Fare"]),
                      "ratio_asli": float((df["Survived"] == 0).sum() / (df["Survived"] == 1).sum())}
    # 6. Korelasi (cell 14)
    Xc = df[["Age", "SibSp", "Parch", "Fare"]].fillna(df.median(numeric_only=True)); yc = df["Survived"]
    R["corr"] = pd.DataFrame({
        "Pearson (Linear)": Xc.apply(lambda s: stats.pearsonr(s, yc)[0]).abs(),
        "Spearman (Monotonik)": Xc.apply(lambda s: stats.spearmanr(s, yc)[0]).abs(),
        "Mutual Info (Non-Linear)": pd.Series(mutual_info_classif(Xc, yc, random_state=42), index=Xc.columns)})
    # 7. Kebocoran ID (cell 16)
    di = df.copy().dropna(subset=["Age", "Survived"])
    Xi = pd.DataFrame({"passenger_id_num": di["PassengerId"], "Pclass": di["Pclass"], "Age": di["Age"]})
    ib = pd.Series(DecisionTreeClassifier(random_state=42).fit(Xi, di["Survived"]).feature_importances_, index=Xi.columns)
    ia = pd.Series(DecisionTreeClassifier(random_state=42).fit(Xi[["Pclass", "Age"]], di["Survived"]).feature_importances_,
                   index=["Pclass", "Age"])
    R["id_leak"] = {"uniq": di["PassengerId"].nunique() / len(di), "n": len(di), "before": ib, "after": ia}
    # 8. Masking (cell 18)
    fm = pd.concat([df["Fare"].dropna(), pd.Series([1000.0])]).reset_index(drop=True)
    z = np.abs(stats.zscore(fm))
    med = np.median(fm); mad = np.median(np.abs(fm - med))
    mz = 0.6745 * np.abs(fm - med) / (mad if mad > 0 else 1)
    R["masking"] = {"z_count": int((z > 3).sum()), "mz_count": int((mz > 3.5).sum()), "n": len(fm), "mad": float(mad),
                    "std_before": float(df["Fare"].std(ddof=0)), "std_after": float(fm.std(ddof=0)),
                    "mean_before": float(df["Fare"].mean()), "mean_after": float(fm.mean()), "fare_masked": fm.values,
                    "z": z, "mz": mz.values}
    # 9. Multimodal / subpopulasi (cell 20)
    mg = df["Age"].mean(); mpg = df.groupby("Sex")["Age"].mean()
    t, p = stats.ttest_ind(df[df["Sex"] == "male"]["Age"].dropna(), df[df["Sex"] == "female"]["Age"].dropna())
    ages = df.dropna(subset=["Age"])
    R["multimodal"] = {"mean_global": float(mg), "mean_female": float(mpg["female"]), "mean_male": float(mpg["male"]),
                       "t": float(t), "p": float(p),
                       "surv_child": float(ages[ages["Age"] <= 10]["Survived"].mean()), "n_child": int((ages["Age"] <= 10).sum()),
                       "surv_20_30": float(ages[(ages["Age"] > 20) & (ages["Age"] <= 30)]["Survived"].mean()),
                       "n_20_30": int(((ages["Age"] > 20) & (ages["Age"] <= 30)).sum()),
                       "age_sex": df[["Age", "Sex"]].dropna()}
    # 10. Outlier valid (cell 22)
    q1, q3 = df["Fare"].quantile(0.25), df["Fare"].quantile(0.75)
    ub = q3 + 1.5 * (q3 - q1)
    out = df[df["Fare"] > ub]
    yj = stats.yeojohnson(df["Fare"].fillna(df["Fare"].median()) + 1)[0]
    R["outlier"] = {"ub": float(ub), "n_out": len(out), "p_out": float(out["Survived"].mean()),
                    "p_pop": float(df["Survived"].mean()), "n_after": len(yj), "yj_skew": float(stats.skew(yj)),
                    "class_out": out["Pclass"].value_counts().sort_index().to_dict()}
    return R


# Nilai yang tercetak pada output notebook (untuk verifikasi, bukan untuk ditampilkan sebagai hasil baru)
REPORTED = {
    "leakage": {"acc_before": 0.7318, "acc_after": 0.7318},
    "skew": {"before": 4.787, "after": 0.395},
    "listwise": {"n_drop": 714, "shift": 0.0223, "n_imputed": 891},
    "vif": {"Age": 1.142736, "SibSp": 1.272323, "Parch": 1.220262, "Fare": 1.077250},
    "imbalance_v20": {"acc_dummy": 0.965, "f1_dummy": 0.4911, "f1_balanced": 0.5306, "roc_balanced": 0.7408},
    "imbalance_v15": {"acc_dummy": 0.973, "f1_dummy": 0.4933, "f1_balanced": 0.4863, "roc_balanced": 0.7577},
    "corr": {"Fare": (0.2573, 0.3237, 0.1471), "Age": (0.0649, 0.0370, 0.0000)},
    "id_leak": {"before": 0.546086, "after_age": 0.648634, "after_pclass": 0.351366},
    "masking": {"z_count": 21, "mz_count": 161},
    "multimodal": {"mean_global": 29.70, "mean_female": 27.92, "mean_male": 30.73, "p": 0.01267},
    "outlier": {"ub": 65.63, "p_out": 0.681, "p_pop": 0.384, "n_after": 891},
}


def verify(R: dict) -> pd.DataFrame:
    """Bandingkan hasil hitung ulang dengan output notebook (toleransi pembulatan notebook)."""
    rows = []
    def add(nama, hitung, notebook, tol):
        rows.append({"Eksperimen": nama, "Hitung ulang": round(float(hitung), 4), "Output notebook": notebook,
                     "Cocok": "Ya" if abs(float(hitung) - notebook) <= tol else "Tidak"})
    add("1. Akurasi sebelum (bocor)", R["leakage"]["acc_before"], 0.7318, 5e-5)
    add("1. Akurasi sesudah (Pipeline)", R["leakage"]["acc_after"], 0.7318, 5e-5)
    add("2. Skewness Fare sebelum", R["skew"]["before"], 4.787, 5e-4)
    add("2. Skewness Fare sesudah log1p", R["skew"]["after"], 0.395, 5e-4)
    add("3. Baris setelah dropna", R["listwise"]["n_drop"], 714, 0)
    add("3. Pergeseran rasio target", R["listwise"]["shift"], 0.0223, 5e-5)
    for _, r in R["vif"]["before"].iterrows():
        add(f"4. VIF {r['Fitur']}", r["VIF"], REPORTED["vif"][r["Fitur"]], 5e-6)
    v = R["imbalance"]["v20"]
    add("5. F1 makro dummy (20 sampel)", v["f1_dummy"], 0.4911, 5e-5)
    add("5. F1 makro balanced (20 sampel)", v["f1_balanced"], 0.5306, 5e-5)
    add("5. ROC-AUC balanced (20 sampel)", v["roc_balanced"], 0.7408, 5e-5)
    v = R["imbalance"]["v15"]
    add("5. F1 makro dummy (15 sampel)", v["f1_dummy"], 0.4933, 5e-5)
    add("5. F1 makro balanced (15 sampel)", v["f1_balanced"], 0.4863, 5e-5)
    add("5. ROC-AUC balanced (15 sampel)", v["roc_balanced"], 0.7577, 5e-5)
    add("6. Pearson Fare", R["corr"].loc["Fare", "Pearson (Linear)"], 0.2573, 5e-5)
    add("6. Spearman Fare", R["corr"].loc["Fare", "Spearman (Monotonik)"], 0.3237, 5e-5)
    add("6. Mutual Info Fare", R["corr"].loc["Fare", "Mutual Info (Non-Linear)"], 0.1471, 5e-5)
    add("7. Importance PassengerId", R["id_leak"]["before"]["passenger_id_num"], 0.546086, 5e-7)
    add("8. Pencilan Z-score klasik", R["masking"]["z_count"], 21, 0)
    add("8. Pencilan Modified Z-score", R["masking"]["mz_count"], 161, 0)
    add("9. p-value uji t (Sex)", R["multimodal"]["p"], 0.01267, 5e-6)
    add("10. Batas atas IQR Fare", R["outlier"]["ub"], 65.63, 5e-3)
    add("10. Proporsi selamat pada outlier", R["outlier"]["p_out"], 0.681, 5e-4)
    return pd.DataFrame(rows)
