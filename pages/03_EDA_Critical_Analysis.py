import pandas as pd
import streamlit as st
from utils import cache, ui, visualization as V
from utils.critical import verify
from utils.critical_content import experiments, figures, JELAS, TANPA, TERBATAS

R = cache.critical_results()
E = experiments(R)
CH = {JELAS: ("chip-ok", "ok"), TANPA: ("chip-no", "no"), TERBATAS: ("chip-lim", "lim")}

ui.page_header("EDA Critical Analysis", "Mitigasi 10 masalah kritis EDA pada dataset Titanic: sebelum vs sesudah")
ui.callout("Seluruh angka pada halaman ini dihitung ulang dari <b>train.csv</b> dengan kode notebook penelitian "
           "(<i>Mitigasi_Masalah_Kritis_EDA_pada_Dataset_Titanic.ipynb</i>) dan diverifikasi terhadap output notebook (tab Verifikasi). "
           "Urutan mengikuti skrip akhir notebook; Skewness (no. 2) hanya ada pada skrip akhir tersebut. Eksperimen 5 dan 8 adalah <b>simulasi</b>, bukan performa model Titanic sebenarnya.", "note")

tabs = st.tabs(["Ringkasan"] + [f"{e['no']}. {e['nama'].split('(')[0].split(':')[0].strip()[:18]}" for e in E] + ["Verifikasi Notebook"])

with tabs[0]:
    ui.section("Ringkasan 10 Eksperimen")
    summ = pd.DataFrame([{"No": e["no"], "Masalah": e["nama"], "Metode Identifikasi": e["identifikasi_ringkas"], "Mitigasi": e["mitigasi_ringkas"],
                          "Sebelum": e["sebelum"], "Sesudah": e["sesudah"], "Status Hasil": e["status"]} for e in E])
    st.dataframe(summ, hide_index=True)
    cnt = summ["Status Hasil"].value_counts()
    c = st.columns([1, 1])
    with c[0]:
        st.plotly_chart(V.donut(list(cnt.index), list(cnt.values), "Status hasil mitigasi (klasifikasi penyusun)", [V.C_GREEN, V.C_AMBER, "#7b8aa6"]), key="crit_donut")
    with c[1]:
        st.markdown("**Cara membaca status**")
        st.markdown(f"- **{JELAS}**: ada selisih terukur sebelum vs sesudah.\n- **{TANPA}**: nilai sebelum dan sesudah sama.\n"
                    f"- **{TERBATAS}**: hasil bergantung pada simulasi/asumsi, evaluasi tidak independen, atau tidak konsisten antar varian.")
        ui.callout("Mitigasi tidak selalu menaikkan skor model. Nilai utamanya adalah mencegah risiko metodologis dan memahami data.", "warn")

for i, e in enumerate(E):
    with tabs[i + 1]:
        cls, _ = CH[e["status"]]
        st.markdown(f"### {e['no']}. {e['nama']}")
        st.markdown(f'<span class="ta-chip {cls}">{e["status"]}</span>', unsafe_allow_html=True)
        c = st.columns(2)
        with c[0]:
            st.markdown(f"**Penjelasan masalah**  \n{e['masalah']}")
            st.markdown(f"**Penyebab / karakteristik**  \n{e['penyebab']}")
        with c[1]:
            st.markdown(f"**Metode identifikasi**  \n{e['identifikasi']}")
            st.markdown(f"**Metode mitigasi**  \n{e['mitigasi']}")
        with st.expander("Kode / proses yang digunakan (dari notebook)"):
            st.code(e["kode"], language="python")
        ui.section("Hasil Sebelum vs Sesudah")
        st.dataframe(e["tabel"], hide_index=True)
        figs = figures(e["key"], R)
        if figs:
            cols = st.columns(len(figs)) if len(figs) > 1 else [st.container()]
            for j, f in enumerate(figs):
                with cols[j]:
                    st.plotly_chart(f, key=f"fig_{e['key']}_{j}")
        ui.section("Interpretasi")
        st.write(e["interpretasi"])
        ui.callout("<b>Catatan metodologis:</b> " + e["caveat"], "warn")
        ui.callout("<b>Kesimpulan eksperimen:</b> " + e["kesimpulan"], "ok")

with tabs[-1]:
    ui.section("Verifikasi: Hitung Ulang vs Output Notebook")
    v = verify(R)
    ok = int((v["Cocok"] == "Ya").sum())
    st.metric("Nilai yang cocok dengan output notebook", f"{ok} / {len(v)}")
    st.dataframe(v, hide_index=True)
    st.caption("Toleransi mengikuti pembulatan yang tercetak pada notebook.")
