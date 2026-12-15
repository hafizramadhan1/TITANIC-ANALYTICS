"""Fungsi grafik Plotly dengan tema konsisten."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

C_SURV, C_DEAD, C_BLUE, C_AMBER, C_GREEN, C_RED = "#38BDF8", "#F97316", "#4C7DFF", "#F2A541", "#2DD4A0", "#F0596B"
SURV_MAP = {0: "Tidak Selamat", 1: "Selamat"}
SURV_COLORS = {"Tidak Selamat": C_DEAD, "Selamat": C_SURV}


def style(fig, h=380, legend=True):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      height=h, margin=dict(l=10, r=10, t=50, b=10), showlegend=legend,
                      font=dict(family="Arial, sans-serif", size=13), title=dict(font=dict(size=16)))
    fig.update_xaxes(gridcolor="rgba(255,255,255,.07)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,.07)")
    return fig


def with_label(df):
    d = df.copy()
    d["Status"] = d["Survived"].map(SURV_MAP)
    return d


def bar_counts(df, col, title, by_survived=True):
    d = with_label(df)
    if by_survived:
        t = d.groupby([col, "Status"]).size().reset_index(name="Jumlah")
        fig = px.bar(t, x=col, y="Jumlah", color="Status", barmode="group", color_discrete_map=SURV_COLORS, title=title)
    else:
        t = d[col].value_counts().reset_index()
        t.columns = [col, "Jumlah"]
        fig = px.bar(t, x=col, y="Jumlah", title=title, color_discrete_sequence=[C_BLUE])
    return style(fig)


def survival_rate_bar(df, col, title):
    t = df.groupby(col)["Survived"].agg(["mean", "count"]).reset_index()
    t["Survival Rate (%)"] = (t["mean"] * 100).round(2)
    fig = px.bar(t, x=col, y="Survival Rate (%)", text="Survival Rate (%)", title=title, hover_data=["count"],
                 color_discrete_sequence=[C_SURV])
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_yaxes(range=[0, 100])
    return style(fig, legend=False)


def hist_by(df, col, title, nbins=30):
    fig = px.histogram(with_label(df).dropna(subset=[col]), x=col, color="Status", nbins=nbins, barmode="overlay",
                       opacity=0.65, color_discrete_map=SURV_COLORS, title=title)
    return style(fig)


def box_by(df, col, title):
    fig = px.box(with_label(df).dropna(subset=[col]), x="Status", y=col, color="Status", color_discrete_map=SURV_COLORS, title=title)
    return style(fig, legend=False)


def heatmap(corr, title, h=420):
    fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title=title, aspect="auto")
    return style(fig, h=h, legend=False)


def missing_bar(df, title="Persentase Missing Value"):
    t = (df.isna().mean() * 100).round(2)
    t = t[t > 0].sort_values().reset_index()
    t.columns = ["Kolom", "Persen"]
    fig = px.bar(t, x="Persen", y="Kolom", orientation="h", text="Persen", title=title, color_discrete_sequence=[C_AMBER])
    fig.update_traces(texttemplate="%{text:.2f}%")
    return style(fig, h=280, legend=False)


def compare_bars(cats, before, after, title, yname="Nilai", names=("Sebelum mitigasi", "Sesudah mitigasi"), h=360, fmt=".4f"):
    fig = go.Figure()
    fig.add_bar(x=cats, y=before, name=names[0], marker_color=C_DEAD, text=[format(v, fmt) for v in before], textposition="outside")
    fig.add_bar(x=cats, y=after, name=names[1], marker_color=C_GREEN, text=[format(v, fmt) for v in after], textposition="outside")
    fig.update_layout(barmode="group", title=title, yaxis_title=yname)
    return style(fig, h=h)


def metric_bars(res_df, metrics, title="Perbandingan Metrik Data Evaluasi"):
    long = res_df.melt(id_vars="Model", value_vars=metrics, var_name="Metrik", value_name="Skor")
    fig = px.bar(long, x="Model", y="Skor", color="Metrik", barmode="group", title=title, text_auto=".3f")
    fig.update_yaxes(range=[0, 1])
    return style(fig, h=420)


def roc_fig(models, names, title="Kurva ROC"):
    fig = go.Figure()
    for n in names:
        m = models[n]
        fig.add_scatter(x=m["fpr"], y=m["tpr"], mode="lines", name=f"{n} (AUC {m['roc_auc']:.3f})", line=dict(width=2.5))
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Acak (AUC 0,5)", line=dict(dash="dash", color="#7b8aa6"))
    fig.update_layout(title=title, xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    return style(fig, h=440)


def cm_fig(cm, title="Confusion Matrix"):
    z = np.array(cm)
    labels = ["Tidak Selamat", "Selamat"]
    fig = px.imshow(z, x=[f"Prediksi {l}" for l in labels], y=[f"Aktual {l}" for l in labels], text_auto=True,
                    color_continuous_scale="Blues", title=title, aspect="auto")
    return style(fig, h=380, legend=False)


def donut(labels, values, title, colors=None):
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.55, marker=dict(colors=colors)))
    fig.update_layout(title=title)
    return style(fig, h=340)
