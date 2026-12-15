import pandas as pd
import streamlit as st
from utils import cache, ui, visualization as V
from utils.model_evaluation import METRIC_INFO, interpret_model, pf

res = cache.results()
ui.page_header("Model Evaluation", "Metrik, confusion matrix, classification report, dan kurva ROC pada data evaluasi (hold-out)")
names = list(res["models"].keys())
best = res["meta"]["best_model"]
name = st.selectbox("Pilih model", names, index=names.index(best))
m = res["models"][name]
if name == best:
    st.markdown(ui.chip("Model terpilih (CV F1 tertinggi)", "ok"), unsafe_allow_html=True)

c = st.columns(5)
for col, (lab, key) in zip(c, [("Accuracy", "accuracy"), ("Precision", "precision"), ("Recall", "recall"), ("F1-Score", "f1"), ("ROC-AUC", "roc_auc")]):
    col.metric(lab, pf(m[key]))
c = st.columns(2)
with c[0]:
    st.plotly_chart(V.cm_fig(m["confusion_matrix"], f"Confusion Matrix: {name}"), key="ev_cm")
with c[1]:
    st.plotly_chart(V.roc_fig(res["models"], [name], f"Kurva ROC: {name}"), key="ev_roc")

ui.section("Classification Report")
rep = pd.DataFrame(m["report"]).T
rep = rep.rename(columns={"precision": "Precision", "recall": "Recall", "f1-score": "F1-Score", "support": "Support"})
st.dataframe(rep.round(4))
ui.section("Interpretasi Hasil")
for s in interpret_model(name, m, res):
    st.markdown("- " + s)
with st.expander("Arti setiap metrik"):
    for k, v in METRIC_INFO.items():
        st.markdown(f"**{k}**: {v}")
ui.section("Perbandingan Kurva ROC Seluruh Model")
st.plotly_chart(V.roc_fig(res["models"], names, "Kurva ROC seluruh model"), key="ev_roc_all")
ui.callout(f"Seluruh metrik dihitung pada {res['meta']['n_test']} data evaluasi ({res['meta']['test_positive']} Selamat, {res['meta']['test_negative']} Tidak Selamat) yang tidak dipakai saat training maupun tuning. "
           "test.csv tidak memiliki label Survived sehingga tidak dipakai untuk metrik, dan gender_submission.csv bukan ground truth.", "note")
