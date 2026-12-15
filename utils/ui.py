"""Komponen UI & CSS bersama (konsisten di semua halaman)."""
import streamlit as st

CSS = """
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px;}
h1, h2, h3 {letter-spacing: .2px;}
.ta-hero {background: linear-gradient(120deg,#12306b 0%,#0e4a7a 55%,#0b6e86 100%); border-radius: 18px;
  padding: 26px 30px; margin-bottom: 18px; border: 1px solid rgba(255,255,255,.08);}
.ta-hero h1 {margin: 0; font-size: 2.0rem; color: #fff;}
.ta-hero p {margin: 6px 0 0 0; color: #cfe3f7; font-size: 1.02rem;}
.ta-sec {font-size: 1.15rem; font-weight: 700; margin: 22px 0 8px 0; padding-left: 10px; border-left: 4px solid #38BDF8;}
.ta-card {background: #111D36; border: 1px solid #1f3158; border-radius: 14px; padding: 14px 18px; margin-bottom: 10px;}
.ta-note {background: rgba(56,189,248,.10); border-left: 4px solid #38BDF8; border-radius: 8px; padding: 10px 14px; margin: 8px 0;}
.ta-warn {background: rgba(242,165,65,.12); border-left: 4px solid #F2A541; border-radius: 8px; padding: 10px 14px; margin: 8px 0;}
.ta-ok {background: rgba(45,212,160,.12); border-left: 4px solid #2DD4A0; border-radius: 8px; padding: 10px 14px; margin: 8px 0;}
div[data-testid="stMetric"] {background: #111D36; border: 1px solid #1f3158; border-radius: 14px; padding: 12px 16px;}
div[data-testid="stMetricLabel"] {color: #9fb3d1;}
section[data-testid="stSidebar"] {border-right: 1px solid #1f3158;}
.ta-brand {font-size: 1.25rem; font-weight: 800; color: #fff; margin: 4px 0 0 0;}
.ta-brand-sub {font-size: .8rem; color: #9fb3d1; margin-bottom: 8px;}
.ta-chip {display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem; font-weight: 600; margin-right: 6px;}
.chip-ok {background:#12503d; color:#8ff0cf;} .chip-no {background:#3b4256; color:#c9d3e6;} .chip-lim {background:#5a4313; color:#ffd88a;}
</style>
"""


def apply_theme():
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = ""):
    st.markdown(f'<div class="ta-hero"><h1>{title}</h1><p>{subtitle}</p></div>', unsafe_allow_html=True)


def section(title: str):
    st.markdown(f'<div class="ta-sec">{title}</div>', unsafe_allow_html=True)


def callout(text: str, kind: str = "note"):
    cls = {"note": "ta-note", "warn": "ta-warn", "ok": "ta-ok"}[kind]
    st.markdown(f'<div class="{cls}">{text}</div>', unsafe_allow_html=True)


def chip(text: str, kind: str) -> str:
    return f'<span class="ta-chip chip-{kind}">{text}</span>'
