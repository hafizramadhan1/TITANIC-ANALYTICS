import pandas as pd
import streamlit as st
from utils import cache, ui, visualization as V

df = cache.train_df()
ui.page_header("Exploratory Data Analysis", "Eksplorasi standar dataset Titanic (train.csv)")
t = st.tabs(["Dataset", "Univariat", "Hubungan dengan Survived", "Korelasi", "Fitur Numerik & Kategorikal"])

with t[0]:
    ui.section("Preview Dataset")
    st.dataframe(df.head(20))
    c = st.columns(3)
    c[0].metric("Jumlah Baris", df.shape[0]); c[1].metric("Jumlah Kolom", df.shape[1]); c[2].metric("Data Duplikat", int(df.duplicated().sum()))
    ui.section("Informasi Dataset")
    info = pd.DataFrame({"Kolom": df.columns, "Tipe Data": df.dtypes.astype(str).values, "Non-Null": df.notna().sum().values,
                         "Missing": df.isna().sum().values, "Nilai Unik": df.nunique().values})
    st.dataframe(info, hide_index=True)
    ui.section("Statistik Deskriptif")
    st.dataframe(df.describe().T.round(3))
    st.dataframe(df.describe(include="object").T)
    ui.section("Missing Values")
    st.plotly_chart(V.missing_bar(df), key="eda_missing")
    ui.callout(f"Age kosong {int(df['Age'].isna().sum())} baris ({df['Age'].isna().mean()*100:.2f}%), Cabin {int(df['Cabin'].isna().sum())} baris ({df['Cabin'].isna().mean()*100:.2f}%), "
               f"Embarked {int(df['Embarked'].isna().sum())} baris. Cabin terlalu banyak kosong sehingga tidak dipakai sebagai fitur model.", "note")

with t[1]:
    ui.section("Distribusi Variabel")
    c = st.columns(2)
    with c[0]:
        st.plotly_chart(V.bar_counts(df, "Survived", "Distribusi Survived", by_survived=False), key="u1")
        vc = df["Survived"].value_counts()
        st.caption(f"Kelas 0: {vc[0]} ({vc[0]/len(df)*100:.2f}%) dan kelas 1: {vc[1]} ({vc[1]/len(df)*100:.2f}%); rasio {vc[0]/vc[1]:.2f} : 1 (ketimpangan ringan).")
    with c[1]:
        st.plotly_chart(V.bar_counts(df, "Sex", "Distribusi Sex", by_survived=False), key="u2")
        vc = df["Sex"].value_counts()
        st.caption(f"Laki-laki {vc['male']} ({vc['male']/len(df)*100:.1f}%), perempuan {vc['female']} ({vc['female']/len(df)*100:.1f}%).")
    c = st.columns(2)
    with c[0]:
        st.plotly_chart(V.bar_counts(df, "Pclass", "Distribusi Pclass", by_survived=False), key="u3")
        vc = df["Pclass"].value_counts()
        st.caption(f"Kelas 3 mendominasi ({vc[3]} penumpang, {vc[3]/len(df)*100:.1f}%).")
    with c[1]:
        st.plotly_chart(V.bar_counts(df.dropna(subset=["Embarked"]), "Embarked", "Distribusi Embarked", by_survived=False), key="u4")
        vc = df["Embarked"].value_counts()
        st.caption(f"Pelabuhan S (Southampton) terbanyak: {vc['S']} penumpang ({vc['S']/df['Embarked'].notna().sum()*100:.1f}% dari yang terisi).")
    st.plotly_chart(V.hist_by(df.assign(Survived=0), "Age", "Distribusi Age", 40).update_layout(showlegend=False), key="u5")
    a = df["Age"].dropna()
    st.caption(f"Age: rata-rata {a.mean():.2f}, median {a.median():.1f}, skewness {a.skew():.3f}, rentang {a.min():.2f} sampai {a.max():.0f} tahun ({int(df['Age'].isna().sum())} nilai kosong).")

with t[2]:
    ui.section("Survived menurut Fitur Kategorikal")
    c = st.columns(2)
    for i, (col, ttl) in enumerate([("Sex", "Sex"), ("Pclass", "Pclass")]):
        with c[i]:
            st.plotly_chart(V.bar_counts(df, col, f"Jumlah menurut {ttl} dan Survived"), key=f"b{i}")
            st.plotly_chart(V.survival_rate_bar(df, col, f"Survival Rate menurut {ttl}"), key=f"br{i}")
    sx, pc = df.groupby("Sex")["Survived"].mean(), df.groupby("Pclass")["Survived"].mean()
    ui.callout(f"Perempuan selamat {sx['female']*100:.2f}% vs laki-laki {sx['male']*100:.2f}%. Survival rate turun dari kelas 1 ({pc[1]*100:.2f}%) ke kelas 2 ({pc[2]*100:.2f}%) dan kelas 3 ({pc[3]*100:.2f}%). "
               "Ini hubungan deskriptif, bukan bukti kausal.", "note")
    ui.section("Survived menurut Fitur Numerik")
    c = st.columns(2)
    with c[0]:
        st.plotly_chart(V.hist_by(df, "Age", "Age menurut Survived", 40), key="h1")
        st.plotly_chart(V.box_by(df, "Age", "Boxplot Age menurut Survived"), key="x1")
    with c[1]:
        st.plotly_chart(V.hist_by(df, "Fare", "Fare menurut Survived", 50), key="h2")
        st.plotly_chart(V.box_by(df, "Fare", "Boxplot Fare menurut Survived"), key="x2")
    g = df.groupby("Survived")["Fare"].agg(["mean", "median"])
    ch = df[df["Age"] <= 10]
    ui.callout(f"Rata-rata Fare penumpang selamat {g.loc[1,'mean']:.2f} (median {g.loc[1,'median']:.2f}) vs tidak selamat {g.loc[0,'mean']:.2f} (median {g.loc[0,'median']:.2f}). "
               f"Anak usia 0-10 tahun (n = {len(ch)}) memiliki survival rate {ch['Survived'].mean()*100:.1f}%.", "note")

with t[3]:
    ui.section("Korelasi Fitur Numerik")
    num = df[["Survived", "Pclass", "Age", "SibSp", "Parch", "Fare"]]
    m = st.radio("Metode korelasi", ["pearson", "spearman"], horizontal=True)
    cm = num.corr(method=m)
    st.plotly_chart(V.heatmap(cm, f"Heatmap Korelasi ({m.capitalize()})"), key="corr")
    cols_ = list(cm.columns)
    pairs = {(a, b): abs(cm.loc[a, b]) for i, a in enumerate(cols_) for b in cols_[i + 1:]}
    top = max(pairs, key=pairs.get)
    top_val = pairs[top]
    ts = cm["Survived"].drop("Survived").abs().sort_values(ascending=False)
    ui.callout(f"Korelasi terkuat dengan Survived: {ts.index[0]} (|{m}| = {ts.iloc[0]:.3f}), lalu {ts.index[1]} ({ts.iloc[1]:.3f}). Pasangan fitur dengan korelasi mutlak tertinggi: {top[0]}-{top[1]} ({top_val:.3f}). "
               "Sex tidak ada pada matriks ini karena bertipe kategorikal.", "note")
    st.plotly_chart(V.heatmap(df[["Age", "SibSp", "Parch", "Fare"]].corr(), "Korelasi Antarprediktor Numerik", 360), key="corr2")

with t[4]:
    ui.section("Analisis Fitur Numerik")
    st.dataframe(df[["Age", "SibSp", "Parch", "Fare"]].agg(["count", "mean", "median", "std", "min", "max", "skew"]).T.round(3))
    ui.section("Analisis Fitur Kategorikal")
    c = st.columns(3)
    for i, col in enumerate(["Sex", "Pclass", "Embarked"]):
        tb = df.groupby(col)["Survived"].agg(Jumlah="count", Selamat="sum", Rate="mean").reset_index()
        tb["Rate"] = (tb["Rate"] * 100).round(2).astype(str) + "%"
        c[i].markdown(f"**{col}**"); c[i].dataframe(tb, hide_index=True)
    f = df.assign(FamilySize=df["SibSp"] + df["Parch"] + 1)
    fs = f.groupby("FamilySize")["Survived"].agg(["count", "mean"]).reset_index()
    fs["mean"] = (fs["mean"] * 100).round(2)
    ui.callout("Eksplorasi tambahan (TIDAK dipakai pada model): ukuran keluarga = SibSp + Parch + 1 dan survival rate-nya.", "warn")
    st.dataframe(fs.rename(columns={"count": "Jumlah", "mean": "Survival Rate (%)"}), hide_index=True)
