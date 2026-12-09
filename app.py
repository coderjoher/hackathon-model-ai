"""Iraq FinTech Fraud Shield - interactive Streamlit front-end.

Run:  streamlit run app.py
Uses the trained bundle in models/fraud_model.joblib and the shared cleaning logic in
src/fraud_core.py, so inference applies exactly the same transformations as training.
"""
from __future__ import annotations

import html
import json
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from fraud_core import (  # noqa: E402
    BOUNDS, CITIES, CITY_MAP, DEVICES, ID_COL, MERCHANTS, PAYMENTS, RAW_FEATURES, TARGET, clean,
)

MODEL_PATH = ROOT / "models" / "fraud_model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
TRAIN_PATH = ROOT / "data" / "iraq_fraud_train.csv"
TEST_PATH = ROOT / "data" / "iraq_fraud_test.csv"

ACCENT, GREEN, RED, AMBER = "#5b5bf7", "#22c55e", "#ef4444", "#f59e0b"

CITY_AR = {"Baghdad": "بغداد", "Basra": "البصرة", "Erbil": "أربيل", "Najaf": "النجف",
           "Karbala": "كربلاء", "Nineveh": "نينوى", "Sulaymaniyah": "السليمانية"}
PAYMENT_AR = {"MasterCard_Rafidain": "ماستركارد الرافدين", "QiCard": "كي كارد",
              "ZainCash": "زين كاش", "FIB_Card": "بطاقة FIB", "AsiaHawala": "آسيا حوالة"}
MERCHANT_AR = {"Supermarket": "سوبرماركت", "Telecom_Recharge": "شحن رصيد",
               "Fuel_Station": "محطة وقود", "Online_Shopping": "تسوق إلكتروني",
               "Electronics": "إلكترونيات", "Restaurant": "مطعم", "Travel_Booking": "حجز سفر"}
DEVICE_AR = {"Android": "أندرويد", "iOS": "آيفون", "POS_Terminal": "جهاز نقاط البيع",
             "Web_Browser": "متصفح ويب", "Unknown": "غير معروف"}

st.set_page_config(page_title="Iraq FinTech Fraud Shield", page_icon="🛡️", layout="wide",
                   initial_sidebar_state="collapsed")

# --------------------------------------------------------------------------- theme
st.session_state.setdefault("dark", True)
DARK = bool(st.session_state["dark"])
PALETTE = {
    True: dict(outer="#141415", bg="#1c1c1e", card="#262628", card2="#2c2c2e", hover="#323234",
               border="#3a3a3c", text="#f2f2f3", muted="#9a9aa0", faint="#6e6e73",
               chip="#2f2f32", accent_soft="rgba(91,91,247,.18)", shadow="0 24px 60px rgba(0,0,0,.45)"),
    False: dict(outer="#ececee", bg="#f7f7f8", card="#ffffff", card2="#ffffff", hover="#f0f0f2",
                border="#e5e5e7", text="#1c1c1e", muted="#6b6b72", faint="#9a9aa0",
                chip="#f0f0f2", accent_soft="rgba(91,91,247,.10)", shadow="0 24px 60px rgba(0,0,0,.08)"),
}
P = PALETTE[DARK]
css_vars = ";".join(f"--{k.replace('_', '-')}:{v}" for k, v in P.items())

st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Cairo:wght@400;600&display=swap');
:root {{{css_vars}; --accent:{ACCENT}; --red:{RED}; --green:{GREEN}; --amber:{AMBER};}}
/* ---- chrome */
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"] {{display:none !important;}}
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{background: var(--outer) !important; color: var(--text);}}
.stApp :is(p, li, label, input, textarea, button, h1, h2, h3, h4, h5, h6, td, th, div, summary):not([data-testid="stIconMaterial"]) {{
  font-family: 'Inter', -apple-system, system-ui, sans-serif;}}
.block-container, [data-testid="stMainBlockContainer"] {{
  max-width: 1180px; margin: 28px auto 40px auto; padding: 22px 34px 30px 34px !important;
  background: var(--bg); border: 1px solid var(--border); border-radius: 24px; box-shadow: var(--shadow);}}
/* ---- text */
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6 {{color: var(--text); font-weight: 600; letter-spacing: -.01em;}}
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {{color: var(--text);}}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{color: var(--muted) !important;}}
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] {{color: var(--muted) !important; font-size: .82rem;}}
label[data-baseweb="checkbox"] p, label[data-baseweb="radio"] p, [data-testid="stCheckbox"] p {{color: var(--text) !important;}}
.ar {{font-family: 'Cairo', sans-serif !important; direction: rtl; unicode-bidi: isolate; color: var(--muted);}}
.muted {{color: var(--muted); font-size: .85rem;}}
/* ---- inputs */
div[data-baseweb="input"], div[data-baseweb="base-input"], div[data-baseweb="select"] > div, div[data-baseweb="textarea"] {{
  background: var(--card2) !important; border-color: var(--border) !important; border-radius: 12px !important;}}
div[data-baseweb="input"] input, div[data-baseweb="select"] div, div[data-baseweb="textarea"] textarea, .stApp input, .stApp textarea {{
  color: var(--text) !important; -webkit-text-fill-color: var(--text) !important; background: transparent !important;}}
div[data-baseweb="select"] svg, [data-testid="stNumberInput"] button svg {{fill: var(--muted) !important; color: var(--muted) !important;}}
[data-testid="stNumberInput"] button {{background: var(--card2) !important; border-color: var(--border) !important;}}
[data-testid="stNumberInput"] button:hover {{background: var(--hover) !important;}}
div[data-baseweb="popover"] > div, div[data-baseweb="popover"] ul, ul[role="listbox"] {{background: var(--card) !important; border-radius: 12px;}}
li[role="option"] {{background: var(--card) !important; color: var(--text) !important;}}
li[role="option"]:hover, li[role="option"][aria-selected="true"] {{background: var(--hover) !important;}}
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] {{color: var(--muted) !important;}}
[data-testid="stFileUploaderDropzone"] {{background: var(--card) !important; border: 1px dashed var(--border) !important; border-radius: 16px;}}
[data-testid="stFileUploaderDropzone"] span, [data-testid="stFileUploaderDropzone"] small {{color: var(--muted) !important;}}
/* ---- tabs */
[data-testid="stTabs"] [role="tablist"] {{gap: 4px; background: transparent; border-bottom: 1px solid var(--border);}}
[data-testid="stTab"] {{background: transparent; border-radius: 10px 10px 0 0; padding: 8px 14px;}}
[data-testid="stTab"] p {{color: var(--muted) !important; font-size: .9rem; font-weight: 500;}}
[data-testid="stTab"][aria-selected="true"] p {{color: var(--text) !important; font-weight: 600;}}
[data-testid="stTab"]:hover {{background: var(--hover);}}
[data-testid="stTab"] .react-aria-SelectionIndicator {{background: var(--accent) !important;}}
/* ---- buttons */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
  border-radius: 999px !important; border: 1px solid var(--border) !important; background: var(--card) !important;
  color: var(--text) !important; font-weight: 500; transition: all .15s ease;}}
.stButton > button:hover, .stDownloadButton > button:hover {{background: var(--hover) !important; border-color: var(--accent) !important;}}
.stApp button[kind^="primary"], [data-testid^="stBaseButton-primary"] {{
  background: var(--accent) !important; border-color: var(--accent) !important; color: #fff !important;}}
.stApp button[kind^="primary"] p, [data-testid^="stBaseButton-primary"] p {{color: #fff !important;}}
.stApp button[kind^="primary"]:hover {{filter: brightness(1.08);}}
.stButton > button p, .stDownloadButton > button p {{color: inherit;}}
/* ---- containers */
[data-testid="stForm"] {{background: var(--card); border: 1px solid var(--border) !important; border-radius: 20px; padding: 18px 20px;}}
[data-testid="stExpander"] details {{background: var(--card); border: 1px solid var(--border) !important; border-radius: 16px;}}
[data-testid="stExpander"] summary p {{color: var(--text) !important;}}
[data-testid="stMetric"] {{background: var(--card); border: 1px solid var(--border); border-radius: 16px; padding: 12px 16px;}}
[data-testid="stMetricLabel"] p {{color: var(--muted) !important;}}
[data-testid="stMetricValue"] {{color: var(--text) !important;}}
[data-testid="stAlertContainer"] p, [data-testid="stAlert"] p {{color: var(--text) !important;}}
[data-testid="stAlertContainer"] {{border-radius: 14px;}}
[data-testid="stToast"] {{background: var(--card) !important; color: var(--text) !important; border: 1px solid var(--border); border-radius: 14px;}}
[data-testid="stToast"] p {{color: var(--text) !important;}}
[data-testid="stPlotlyChart"] {{background: var(--card); border: 1px solid var(--border); border-radius: 18px; padding: 6px;}}
[data-testid="stDataFrame"] {{border: 1px solid var(--border); border-radius: 14px; overflow: hidden;
  {'' if DARK else 'filter: invert(.94) hue-rotate(180deg);'}}}
[data-testid="stProgress"] > div > div > div {{background: var(--border);}}
[data-testid="stCheckbox"] label:not([data-selected="true"]) > div:first-of-type {{background: var(--border) !important;}}
[data-testid="stTabsScrollRight"], [data-testid="stTabsScrollLeft"] {{background: var(--bg) !important; color: var(--muted) !important;}}
[data-testid="stTooltipIcon"] button {{color: var(--muted) !important;}}
/* ---- chat composer */
[data-testid="stChatInput"] {{background: var(--card) !important; border: 1px solid var(--border) !important;
  border-radius: 20px !important; box-shadow: 0 6px 24px rgba(0,0,0,.12); padding: 6px 6px 6px 10px;}}
[data-testid="stChatInput"] > div {{background: transparent !important; border: none !important;}}
[data-testid="stChatInputTextArea"] {{color: var(--text) !important; -webkit-text-fill-color: var(--text) !important;}}
[data-testid="stChatInputTextArea"]::placeholder {{color: var(--faint) !important; -webkit-text-fill-color: var(--faint) !important;}}
[data-testid="stChatInputSubmitButton"] {{background: var(--accent) !important; border-radius: 999px !important;
  width: 34px; height: 34px; color: #fff !important;}}
[data-testid="stChatInputSubmitButton"] svg {{fill: #fff !important; color: #fff !important;}}
[data-testid="stChatInputSubmitButton"]:disabled {{opacity: .45;}}
/* ---- custom components */
.chip {{display:inline-flex; align-items:center; gap:5px; padding:3px 10px; border-radius:999px; font-size:.76rem;
  background: var(--chip); color: var(--text); border: 1px solid var(--border); margin: 2px 4px 2px 0; white-space: nowrap;}}
.chip.accent {{background: var(--accent-soft); color: var(--accent); border-color: transparent; font-weight: 500;}}
.chip.dim {{color: var(--faint);}}
.chip.red {{background: rgba(239,68,68,.12); color: var(--red); border-color: rgba(239,68,68,.35); font-weight: 600;}}
.chip.green {{background: rgba(34,197,94,.12); color: var(--green); border-color: rgba(34,197,94,.35); font-weight: 600;}}
.topbar {{display:flex; align-items:center; gap:10px; padding-top: 4px;}}
.topbar .title {{font-size:1.15rem; font-weight:600; color: var(--text);}}
.card {{background: var(--card); border: 1px solid var(--border); border-radius: 18px; padding: 14px 18px; height: 100%;}}
.kpi .label {{color: var(--muted); font-size: .75rem;}}
.kpi .value {{color: var(--text); font-size: 1.45rem; font-weight: 600; margin-top: 2px; letter-spacing: -.02em;}}
.kpi .sub {{color: var(--faint); font-size: .75rem;}}
.section-title {{font-size: 1.05rem; font-weight: 600; color: var(--text); margin: 4px 0 2px 0;}}
.terminal-head {{display:flex; justify-content:space-between; align-items:center; color: var(--muted);
  font-size: .78rem; padding: 0 4px 8px 4px;}}
.dots span {{display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:5px; background: var(--border);}}
@keyframes pop {{0% {{transform: translateY(6px) scale(.97); opacity:0;}} 100% {{transform: none; opacity:1;}}}}
@keyframes pulseRed {{0%,100% {{box-shadow: 0 0 0 0 rgba(239,68,68,.0);}} 50% {{box-shadow: 0 0 0 6px rgba(239,68,68,.12);}}}}
.verdict {{border-radius: 20px; padding: 22px; text-align: center; animation: pop .45s ease-out; background: var(--card);
  border: 1px solid var(--border);}}
.verdict.block {{border-color: rgba(239,68,68,.55); background: linear-gradient(0deg, rgba(239,68,68,.08), rgba(239,68,68,.08)), var(--card);
  animation: pop .45s ease-out, pulseRed 2s ease-in-out infinite;}}
.verdict.ok {{border-color: rgba(34,197,94,.5); background: linear-gradient(0deg, rgba(34,197,94,.07), rgba(34,197,94,.07)), var(--card);}}
.verdict .big {{font-size: 1.9rem; font-weight: 700; letter-spacing: .02em;}}
.verdict.block .big {{color: var(--red);}} .verdict.ok .big {{color: var(--green);}}
.verdict .ar-big {{font-family: 'Cairo', sans-serif !important; font-size: 1.1rem; direction: rtl; color: var(--text);}}
.verdict .meta {{color: var(--muted); font-size: .82rem; margin-top: 6px;}}
.verdict.idle {{color: var(--muted); padding: 70px 20px; border-style: dashed;}}
.reason {{border-radius: 12px; padding: 8px 12px; margin: 6px 0; background: var(--card); border: 1px solid var(--border);
  color: var(--text); font-size: .88rem; display:flex; gap:8px; align-items:flex-start;}}
.reason .dot {{width:8px; height:8px; border-radius:50%; margin-top:6px; flex: 0 0 8px;}}
.reason.high .dot {{background: var(--red);}} .reason.med .dot {{background: var(--amber);}}
.reason.info .dot {{background: var(--accent);}} .reason.good .dot {{background: var(--green);}}
.counter {{text-align:left; border-radius: 16px; padding: 12px 16px; border: 1px solid var(--border); background: var(--card);}}
.counter .n {{font-size: 1.7rem; font-weight: 700; letter-spacing: -.02em;}} .counter .l {{color: var(--muted); font-size: .78rem;}}
table.tbl {{width:100%; border-collapse: separate; border-spacing: 0; font-size: .84rem; background: var(--card);
  border: 1px solid var(--border); border-radius: 16px; overflow: hidden;}}
table.tbl th {{text-align:left; color: var(--muted); font-weight: 500; padding: 9px 12px; border-bottom: 1px solid var(--border);
  background: var(--card2);}}
table.tbl td {{padding: 8px 12px; color: var(--text); border-bottom: 1px solid var(--border);}}
table.tbl tr:last-child td {{border-bottom: none;}}
table.tbl tr.hl td {{background: var(--accent-soft);}}
table.tbl tr.bad td {{background: rgba(239,68,68,.08);}}
table.tbl tr.new td {{animation: pop .4s ease-out;}}
.bar {{height: 6px; border-radius: 99px; background: var(--border); overflow: hidden; min-width: 60px;}}
.bar > div {{height: 100%; border-radius: 99px;}}
/* ---- chat */
.msg-user {{display:flex; justify-content:flex-end; align-items:center; gap:10px; margin: 18px 0 8px 0; animation: pop .3s ease-out;}}
.bubble {{background: var(--card2); border: 1px solid var(--border); color: var(--text); padding: 8px 16px;
  border-radius: 999px; max-width: 75%; font-size: .92rem;}}
.avatar {{width: 28px; height: 28px; border-radius: 50%; background: linear-gradient(135deg,#8b8bff,#5b5bf7); color:#fff;
  display:flex; align-items:center; justify-content:center; font-size:.72rem; font-weight:600; flex: 0 0 28px;}}
.msg-ai {{margin: 6px 0 22px 2px; animation: pop .35s ease-out; color: var(--text);}}
.step {{display:flex; align-items:center; gap:10px; color: var(--muted); font-size: .86rem; margin: 6px 0;}}
.step .ic {{width: 18px; text-align: center; opacity: .85;}}
details.thought {{color: var(--muted); font-size: .86rem; margin: 4px 0;}}
details.thought summary {{list-style: none; cursor: pointer; display:flex; gap:10px; align-items:center;}}
details.thought summary::-webkit-details-marker {{display:none;}}
details.thought[open] summary .chev {{transform: rotate(90deg);}}
details.thought .chev {{display:inline-block; transition: transform .15s;}}
details.thought .inner {{margin: 6px 0 6px 28px; padding-left: 12px; border-left: 2px solid var(--border); font-size: .82rem;}}
.spin {{width: 14px; height: 14px; border-radius: 50%; border: 2px dashed var(--muted); animation: rot 1s linear infinite; display:inline-block;}}
@keyframes rot {{to {{transform: rotate(360deg);}}}}
@keyframes shimmer {{0% {{background-position: -200px 0;}} 100% {{background-position: 200px 0;}}}}
.shimmer {{background: linear-gradient(90deg, var(--muted) 0%, var(--text) 50%, var(--muted) 100%); background-size: 200px 100%;
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; animation: shimmer 1.4s linear infinite;}}
.answer h4 {{font-size: 1.02rem; font-weight: 600; margin: 14px 0 6px 0; color: var(--text);}}
.answer ul, .answer ol {{margin: 4px 0 4px 0; padding-left: 22px;}}
.answer li {{margin: 4px 0; color: var(--text); font-size: .9rem; line-height: 1.5;}}
.answer li::marker {{color: var(--faint);}}
.answer code {{background: var(--chip); color: var(--text); padding: 1px 6px; border-radius: 6px; font-size: .82rem;}}
.verdict-line {{display:flex; align-items:center; gap:12px; margin-top: 12px; flex-wrap: wrap;}}
.empty-chat {{text-align:center; padding: 50px 10px 30px 10px; color: var(--muted);}}
.empty-chat .logo {{font-size: 2.2rem;}}
.empty-chat .h {{font-size: 1.25rem; color: var(--text); font-weight: 600; margin: 6px 0 4px 0;}}
.disclaimer {{text-align:center; color: var(--faint); font-size: .72rem; margin-top: 6px;}}
</style>""", unsafe_allow_html=True)


# --------------------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Loading fraud model…")
def load_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metrics():
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_raw(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


@st.cache_data
def load_train_clean() -> pd.DataFrame:
    return clean(load_raw(str(TRAIN_PATH)), drop_duplicates=True)


@st.cache_data
def legit_profile() -> dict:
    """Typical values of legitimate transactions - used for human-readable risk reasons."""
    d = load_train_clean()
    legit = d[d[TARGET] == 0]
    return {
        "amount_median": float(legit["Amount_IQD"].median()),
        "amount_p95": float(legit["Amount_IQD"].quantile(0.95)),
        "amount_by_merchant": legit.groupby("Merchant_Category")["Amount_IQD"].median().to_dict(),
        "dist_p95": float(legit["Distance_From_Home_km"].quantile(0.95)),
        "tx_p95": float(legit["Tx_Count_Last_1H"].quantile(0.95)),
    }


def score(df_raw: pd.DataFrame) -> np.ndarray:
    b = load_bundle()
    return b["pipeline"].predict_proba(clean(df_raw)[b["features"]])[:, 1]


@st.cache_data(show_spinner="Scoring transactions…")
def score_cached(df_raw: pd.DataFrame) -> np.ndarray:
    return score(df_raw)


bundle = load_bundle()
metrics = load_metrics()
THRESHOLD = float(bundle["threshold"])
BEST = metrics["best_model"]
BEST_SHORT = BEST.split(" (")[0].split(" +")[0]
best_hold = metrics["results"][BEST]["holdout"]


def fmt_iqd(v) -> str:
    try:
        v = float(v)
        return "—" if np.isnan(v) else f"{v:,.0f} IQD"
    except (TypeError, ValueError):
        return "—"


def chip(text, cls="") -> str:
    return f'<span class="chip {cls}">{text}</span>'


def plot_layout(fig, h=360, **kw):
    fig.update_layout(template="plotly_dark" if DARK else "plotly_white", height=h,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, sans-serif", color=P["text"], size=12),
                      title_font=dict(size=14, color=P["text"]),
                      margin=dict(l=12, r=12, t=46, b=12), legend=dict(bgcolor="rgba(0,0,0,0)"), **kw)
    fig.update_xaxes(gridcolor=P["border"], zerolinecolor=P["border"], linecolor=P["border"])
    fig.update_yaxes(gridcolor=P["border"], zerolinecolor=P["border"], linecolor=P["border"])
    return fig


def html_table(df: pd.DataFrame, fmt: dict | None = None, row_cls=None) -> str:
    fmt = fmt or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = []
    for i, (_, r) in enumerate(df.iterrows()):
        cells = []
        for c in df.columns:
            v = r[c]
            f = fmt.get(c)
            cells.append(f"<td>{f(v) if f else html.escape(str(v))}</td>")
        cls = row_cls(i, r) if row_cls else ""
        body.append(f'<tr class="{cls}">{"".join(cells)}</tr>')
    return f'<table class="tbl"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'


def prob_bar(p: float) -> str:
    color = RED if p >= THRESHOLD else GREEN
    return (f'<div style="display:flex;align-items:center;gap:8px"><div class="bar" style="flex:1">'
            f'<div style="width:{p * 100:.0f}%;background:{color}"></div></div>'
            f'<span style="min-width:38px">{p:.0%}</span></div>')


def risk_reasons(row: dict) -> list[tuple[str, str]]:
    """Rule-based, human-readable explanation of what looks risky: list of (level, text)."""
    prof = legit_profile()
    out = []
    amt, dist, tx, age, hour = (row["Amount_IQD"], row["Distance_From_Home_km"], row["Tx_Count_Last_1H"],
                                row["Account_Age_Days"], row["Hour_of_Day"])
    lo, hi = BOUNDS["Amount_IQD"]
    if amt < lo or amt > hi:
        out.append(("info", f"Amount {amt:,.0f} is impossible (outside {lo:,}–{hi:,}) → cleaned to missing and "
                            f"median-imputed · مبلغ غير منطقي"))
    else:
        typical = prof["amount_by_merchant"].get(row["Merchant_Category"], prof["amount_median"])
        ratio = amt / max(typical, 1)
        if amt > prof["amount_p95"] or ratio >= 8:
            out.append(("high", f"Amount {amt:,.0f} IQD is {ratio:,.0f}× the typical "
                                f"{row['Merchant_Category'].replace('_', ' ').lower()} purchase "
                                f"({typical:,.0f} IQD) · مبلغ مرتفع جداً"))
        elif ratio >= 3:
            out.append(("med", f"Amount is {ratio:,.1f}× the typical purchase for this merchant · مبلغ أعلى من المعتاد"))
    lo, hi = BOUNDS["Distance_From_Home_km"]
    if dist < lo or dist > hi:
        out.append(("info", f"Distance {dist:,.0f} km is impossible inside Iraq → cleaned to missing · مسافة غير منطقية"))
    elif dist > 100:
        out.append(("high", f"{dist:,.0f} km away from the customer's home (> 100 km) · بعيد عن مكان السكن"))
    elif dist > prof["dist_p95"]:
        out.append(("med", f"Distance {dist:,.0f} km is unusually far for typical customers"))
    if tx >= 5:
        out.append(("high", f"{tx:.0f} transactions in the last hour – velocity pattern · معاملات متكررة خلال ساعة"))
    elif tx > prof["tx_p95"]:
        out.append(("med", f"{tx:.0f} transactions in the last hour is above normal"))
    lo, hi = BOUNDS["Account_Age_Days"]
    if age < lo or age > hi:
        out.append(("info", f"Account age {age:,.0f} days is impossible → cleaned to missing · عمر حساب غير منطقي"))
    elif age < 180:
        out.append(("high" if age < 60 else "med", f"New account – only {age:.0f} days old (< 180) · حساب جديد"))
    if row["Is_Foreign_IP"]:
        out.append(("high", "Connection from a foreign IP address · عنوان IP أجنبي"))
    if 0 <= hour <= 5:
        out.append(("med", f"Night-time transaction at {int(hour):02d}:00 · معاملة في وقت متأخر من الليل"))
    if row["Device_Type"] == "Unknown":
        out.append(("info", "Device type unknown – imputed by the model"))
    return out


def reasons_html(reasons) -> str:
    if not reasons:
        return ('<div class="reason good"><span class="dot"></span><span>Nothing unusual – amount, distance, velocity '
                'and account age all look like a regular customer · لا توجد مؤشرات خطر</span></div>')
    return "".join(f'<div class="reason {lvl}"><span class="dot"></span><span>{html.escape(t)}</span></div>'
                   for lvl, t in reasons)


# --------------------------------------------------------------------------- chat parsing (rule-based, no LLM)
DEFAULT_ROW = {"Hour_of_Day": 14, "City": "Baghdad", "Payment_Method": "ZainCash", "Merchant_Category": "Supermarket",
               "Device_Type": "Android", "Amount_IQD": 128_800.0, "Distance_From_Home_km": 8.0,
               "Tx_Count_Last_1H": 1, "Account_Age_Days": 1_100, "Is_Foreign_IP": 0}
FIELD_LABEL = {"Amount_IQD": "amount", "Hour_of_Day": "hour", "Distance_From_Home_km": "distance",
               "Tx_Count_Last_1H": "tx/1h", "Account_Age_Days": "account age", "Is_Foreign_IP": "foreign IP",
               "City": "city", "Payment_Method": "payment", "Merchant_Category": "merchant", "Device_Type": "device"}
NUM = r"(\d+(?:[.,]\d+)*)"
PAY_KEYS = [(r"zain\s*cash|زين\s*كاش", "ZainCash"), (r"\bqi\s*card|\bqicard|كي\s*كارد", "QiCard"),
            (r"\bfib\b|first iraqi", "FIB_Card"), (r"asia\s*hawala|asiahawala|\bhawala|حوالة|حواله", "AsiaHawala"),
            (r"master\s*card|rafidain|الرافدين|ماستر", "MasterCard_Rafidain"), (r"\bzain\b", "ZainCash")]
MERCH_KEYS = [(r"supermarket|grocer|market|سوبرماركت|ماركت", "Supermarket"),
              (r"telecom|recharge|top[\s-]?up|airtime|رصيد|شحن", "Telecom_Recharge"),
              (r"fuel|petrol|gas station|benzin|وقود|بنزين", "Fuel_Station"),
              (r"online|e-?commerce|shopping|تسوق", "Online_Shopping"),
              (r"electronic|laptop|phone shop|iphone purchase|gadget|إلكترونيات|الكترونيات", "Electronics"),
              (r"restaurant|food|cafe|مطعم", "Restaurant"),
              (r"travel|flight|hotel|booking|ticket|سفر|حجز", "Travel_Booking")]
DEV_KEYS = [(r"android|أندرويد|اندرويد", "Android"), (r"\bios\b|iphone|ipad|آيفون|ايفون", "iOS"),
            (r"\bpos\b|terminal", "POS_Terminal"), (r"web|browser|desktop|متصفح", "Web_Browser")]
AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def _num(s: str) -> float:
    s = s.strip()
    if re.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    return float(s.replace(",", "."))


def parse_free_text(text: str) -> dict:
    low = text.lower().translate(AR_DIGITS)
    found: dict = {}
    spans: list[tuple[int, int]] = []

    def grab(pattern):
        m = re.search(pattern, low)
        if m:
            spans.append(m.span())
        return m

    if m := grab(NUM + r"\s*(?:km|kms|kilomet\w*|كم|كيلو\w*)"):
        found["Distance_From_Home_km"] = _num(m.group(1))
    if m := grab(r"(\d+)\s*(?:tx|txs|txns?|transactions?|payments?|purchases?|attempts?|معاملات|معاملة|عمليات)"):
        found["Tx_Count_Last_1H"] = int(m.group(1))
    m = grab(r"(?:account|acct|حساب)\D{0,25}?(\d+(?:[.,]\d+)?)\s*(days?|d\b|weeks?|months?|years?|yrs?|يوم|أيام|ايام|شهر|أشهر|اشهر|سنة|سنوات)?")
    m = m or grab(r"(\d+(?:[.,]\d+)?)[\s-]*(days?|weeks?|months?|years?|يوم|أيام|ايام|شهر|سنة)[\s-]*old")
    if m:
        unit = (m.group(2) or "day")
        mult = 365 if re.match(r"year|yr|سن", unit) else 30 if re.match(r"month|شهر|أشهر|اشهر", unit) else \
            7 if unit.startswith("week") else 1
        found["Account_Age_Days"] = int(_num(m.group(1)) * mult)
    elif re.search(r"new account|brand new|حساب جديد", low):
        found["Account_Age_Days"] = 20
    if m := grab(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)"):
        h = int(m.group(1)) % 12 + (12 if m.group(3).startswith("p") else 0)
        found["Hour_of_Day"] = h
    elif m := grab(r"(?:\bat|@|\bhour|\btime|الساعة|الساعه)\s*(\d{1,2})(?::\d{2})?(?!\d|[.,]\d|\s*(?:km|tx|days?|iqd|k\b|m\b))"):
        found["Hour_of_Day"] = int(m.group(1)) % 24
    elif m := grab(r"\b(\d{1,2}):(\d{2})\b"):
        found["Hour_of_Day"] = int(m.group(1)) % 24
    else:
        for kw, h in [("midnight", 0), ("late night", 2), ("night", 2), ("ليل", 2), ("morning", 9), ("صباح", 9),
                      ("noon", 12), ("afternoon", 15), ("evening", 19), ("مساء", 19)]:
            if kw in low:
                found["Hour_of_Day"] = h
                break

    masked = list(low)
    for a, b in spans:
        masked[a:b] = " " * (b - a)
    masked = "".join(masked)
    best = None
    for m in re.finditer(r"(-?\d+(?:[.,]\d+)*)\s*(k\b|m\b|mn\b|million|thousand|bn\b|billion|ألف|الف|مليون)?\s*"
                         r"(iqd|dinars?|دينار|د\.ع)?", masked):
        if not m.group(1) or not re.search(r"\d", m.group(1)):
            continue
        val = _num(m.group(1).lstrip("-")) * (-1 if m.group(1).startswith("-") else 1)
        suf = (m.group(2) or "").strip()
        val *= {"k": 1e3, "thousand": 1e3, "ألف": 1e3, "الف": 1e3, "m": 1e6, "mn": 1e6, "million": 1e6,
                "مليون": 1e6, "bn": 1e9, "billion": 1e9}.get(suf, 1)
        strong = bool(suf or m.group(3))
        if not strong and abs(val) < 1000:
            continue
        cand = (strong, abs(val), val)
        if best is None or cand > best:
            best = cand
    if best:
        found["Amount_IQD"] = float(best[2])

    if re.search(r"\b(no|not|without|non|local|domestic)[\s-]+(foreign|vpn|ip)|iraqi ip|local ip", low):
        found["Is_Foreign_IP"] = 0
    elif re.search(r"foreign|vpn|abroad|overseas|proxy|\btor\b|أجنبي|اجنبي|خارج", low):
        found["Is_Foreign_IP"] = 1

    for key in sorted(CITY_MAP, key=len, reverse=True):
        if (re.search(rf"\b{re.escape(key)}\b", low) if key.isascii() else key in text):
            found["City"] = CITY_MAP[key]
            break
    for col, table in (("Payment_Method", PAY_KEYS), ("Merchant_Category", MERCH_KEYS), ("Device_Type", DEV_KEYS)):
        for pat, val in table:
            if re.search(pat, low):
                found[col] = val
                break
    return found


def lookup_txn(tid: str):
    for path, name in ((TEST_PATH, "test set"), (TRAIN_PATH, "training set")):
        df = load_raw(str(path))
        hit = df[df[ID_COL].astype(str).str.upper() == tid]
        if len(hit):
            return hit.head(1).reset_index(drop=True), name
    return None, None


def build_answer(text: str) -> dict:
    t0 = time.perf_counter()
    if m := re.search(r"\btxn[\s_-]?(\d{3,6})\b", text.lower().translate(AR_DIGITS)):
        tid = f"TXN-{m.group(1)}"
        df, src = lookup_txn(tid)
        if df is None:
            return {"kind": "notfound", "id": tid}
        p = float(score(df)[0])
        raw = df.iloc[0].to_dict()
        c = clean(df).iloc[0]
        row = {k: (c[k] if k not in ("Amount_IQD", "Distance_From_Home_km", "Account_Age_Days") else raw[k])
               for k in RAW_FEATURES}
        for k in ("Amount_IQD", "Distance_From_Home_km", "Account_Age_Days", "Tx_Count_Last_1H", "Hour_of_Day"):
            if pd.isna(row[k]):
                row[k] = DEFAULT_ROW[k]
        if pd.isna(row["City"]):
            row["City"] = "Unknown"
        label = int(raw[TARGET]) if TARGET in raw and not pd.isna(raw.get(TARGET)) else None
        return {"kind": "tx", "id": tid, "source": src, "row": row, "p": p, "parsed": list(RAW_FEATURES),
                "label": label, "ms": (time.perf_counter() - t0) * 1000}
    if re.fullmatch(r"\s*(help|\?|hi|hello|hey|مرحبا|مساعدة|ساعدني)\s*[!.?]*\s*", text.lower()):
        return {"kind": "help"}
    found = parse_free_text(text)
    if not found:
        return {"kind": "help", "confused": True}
    row = {**DEFAULT_ROW, **found}
    df = pd.DataFrame([{ID_COL: "CHAT-0001", **row}])
    p = float(score(df)[0])
    return {"kind": "tx", "id": "your transaction", "source": "chat", "row": row, "p": p, "parsed": list(found),
            "label": None, "ms": (time.perf_counter() - t0) * 1000}


def fmt_field(k, v) -> str:
    if k == "Amount_IQD":
        return f"{v:,.0f} IQD"
    if k == "Hour_of_Day":
        return f"{int(v):02d}:00"
    if k == "Distance_From_Home_km":
        return f"{v:,.1f} km"
    if k == "Tx_Count_Last_1H":
        return f"{int(v)} tx/1h"
    if k == "Account_Age_Days":
        return f"{int(v):,} days"
    if k == "Is_Foreign_IP":
        return "foreign IP" if int(v) else "local IP"
    return str(v).replace("_", " ")


HELP_HTML = (
    "<h4>I can check any transaction for fraud · أستطيع فحص أي معاملة</h4>"
    "<ul><li>Look up a real transaction by id: <code>check TXN-5611</code></li>"
    "<li>Describe one in plain words: <code>2,500,000 IQD at 3am, 800 km from home, 9 tx last hour, "
    "account 60 days, foreign IP</code></li>"
    "<li>Mix in city / wallet / merchant / device: <code>1.2M electronics in بغداد via ZainCash on web</code></li>"
    "<li>Anything I can't read is filled with a typical, normal customer's value and shown as a grey chip.</li></ul>")


def render_user(text: str) -> str:
    return f'<div class="msg-user"><div class="bubble">{html.escape(text)}</div><div class="avatar">YOU</div></div>'


def render_steps(msg: dict, pending=False) -> str:
    if msg is None or msg.get("kind") in ("help", None):
        thought = "Message didn't contain a transaction id or recognisable fields – replying with help."
        viewed = chip("help guide", "accent")
    elif msg["kind"] == "notfound":
        thought = f"Searched test & training sets for {msg['id']} – no match."
        viewed = chip(f"🔍 {msg['id']}", "accent")
    elif msg["source"] == "chat":
        thought = ("Extracted " + ", ".join(FIELD_LABEL[k] for k in msg["parsed"]) +
                   " from your text; filled the rest with a typical customer's values; ran clean() and the model.")
        viewed = chip(f"📝 parsed {len(msg['parsed'])} field{'s' * (len(msg['parsed']) != 1)}", "accent")
    else:
        thought = f"Found {msg['id']} in the {msg['source']}; ran clean() → {BEST_SHORT} pipeline."
        viewed = chip(f"💳 transaction {msg['id']}", "accent")
    s = (f'<details class="thought"><summary><span class="ic">💭</span>Thought <span class="chev">›</span></summary>'
         f'<div class="inner">{html.escape(thought)}</div></details>'
         f'<div class="step"><span class="ic">👁</span>Viewed {viewed}</div>')
    if pending:
        s += '<div class="step"><span class="ic"><span class="spin"></span></span><span class="shimmer">Analyzing transaction…</span></div>'
    elif msg and msg.get("kind") == "tx":
        s += f'<div class="step"><span class="ic">✓</span>Analyzed in {msg["ms"]:.0f} ms</div>'
    return s


def render_answer(msg: dict) -> str:
    if msg["kind"] == "help":
        pre = "<p>I couldn't find a transaction in that message.</p>" if msg.get("confused") else ""
        return f'<div class="answer">{pre}{HELP_HTML}</div>'
    if msg["kind"] == "notfound":
        return (f'<div class="answer"><h4>Transaction not found</h4><p>{msg["id"]} isn\'t in the test or training data. '
                f'Try an id between <code>TXN-5000</code> and <code>TXN-5720</code>, or describe the payment.</p></div>')
    row, p = msg["row"], msg["p"]
    fraud = p >= THRESHOLD
    title = (f"{html.escape(msg['id'])} · Blocked – suspected fraud" if fraud
             else f"{html.escape(msg['id'])} · Looks legitimate")
    chips = "".join(chip(fmt_field(k, row[k]), "" if k in msg["parsed"] else "dim") for k in RAW_FEATURES)
    reasons = risk_reasons(row)
    items = "".join(f"<li>{html.escape(t)}</li>" for _, t in reasons) or \
        "<li>No individual red flags – amount, distance, velocity and account age look normal.</li>"
    verdict = chip("⛔ BLOCKED · مرفوضة", "red") if fraud else chip("✅ APPROVED · مقبولة", "green")
    truth = ""
    if msg.get("label") is not None:
        ok = int(fraud) == msg["label"]
        truth = chip(f"ground truth: {'fraud' if msg['label'] else 'legit'} {'✓' if ok else '✗'}", "")
    note = ("" if msg["source"] != "chat" else
            '<p class="muted">Grey chips were not in your message and use typical-customer defaults.</p>')
    return (f'<div class="answer"><h4>{title}</h4><div>{chips}</div>{note}'
            f'<h4>Risk signals · مؤشرات الخطر</h4><ul>{items}</ul>'
            f'<div class="verdict-line">{verdict}{chip(f"fraud probability {p:.1%}", "accent")}'
            f'{chip(f"threshold {THRESHOLD:.2f}")}{truth}</div>'
            f'<div style="max-width:420px;margin-top:10px">{prob_bar(p)}</div></div>')


# --------------------------------------------------------------------------- top bar + KPIs
tb_l, tb_r = st.columns([5, 1.3], vertical_alignment="center")
with tb_l:
    st.markdown(f'<div class="topbar"><span class="title">🛡️ Iraq FinTech Fraud Shield</span>'
                f'{chip("🔒 Private")}{chip(BEST_SHORT, "accent")}'
                f'<span class="ar" style="font-size:.85rem">درع كشف الاحتيال في المدفوعات</span></div>',
                unsafe_allow_html=True)
with tb_r:
    st.toggle("🌙 Dark / ☀️ Light", key="dark", help="On = dark theme, off = light theme")

k = st.columns(4)
kpis = [
    ("Best model · أفضل نموذج", BEST, f"{metrics['n_train_clean']} clean training rows"),
    ("F1 · hold-out", f"{best_hold['f1']:.3f}", f"CV F1 {metrics['results'][BEST]['cv']['f1']:.3f}"),
    ("Recall · الاستدعاء", f"{best_hold['recall']:.1%}",
     f"{best_hold['tp']} of {best_hold['tp'] + best_hold['fn']} frauds caught"),
    ("Precision · الدقة", f"{best_hold['precision']:.1%}", f"{best_hold['fp']} false alarm(s) on hold-out"),
]
for col, (label, value, sub) in zip(k, kpis):
    vsize = "1.05rem" if len(str(value)) > 12 else "1.45rem"
    col.markdown(f'<div class="card kpi"><div class="label">{label}</div>'
                 f'<div class="value" style="font-size:{vsize}">{value}</div><div class="sub">{sub}</div></div>',
                 unsafe_allow_html=True)
st.write("")

tabs = st.tabs([
    "✨ Assistant · المساعد",
    "💳 Gateway · فحص معاملة",
    "📡 Live · مراقبة",
    "📦 Batch · دفعة",
    "📈 Performance · الأداء",
    "🔎 Data · البيانات",
])

# =========================================================================== 0. chat assistant
with tabs[0]:
    st.session_state.setdefault("chat", [])
    _, mid, _ = st.columns([0.6, 5, 0.6])
    with mid:
        history = st.container()
        with history:
            if not st.session_state.chat:
                st.markdown('<div class="empty-chat"><div class="logo">🛡️</div>'
                            '<div class="h">Ask the Fraud Assistant</div>'
                            '<div>Check a transaction id or describe a payment in plain English or Arabic.</div>'
                            '<div class="ar" style="margin-top:4px">اسأل عن أي معاملة أو صفها بكلماتك</div></div>',
                            unsafe_allow_html=True)
            for m_ in st.session_state.chat:
                if m_["role"] == "user":
                    st.markdown(render_user(m_["text"]), unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="msg-ai">{render_steps(m_)}{render_answer(m_)}</div>',
                                unsafe_allow_html=True)
        st.markdown(f'<div style="margin-top:8px">{chip(f"⚡ {BEST_SHORT} · thr {THRESHOLD:.2f}", "accent")}'
                    f'{chip("🇮🇶 IQD")}{chip("rule-based parser · no LLM", "dim")}</div>', unsafe_allow_html=True)
        prompt = st.chat_input("Ask about a transaction… e.g. 'check TXN-5611' or '2,500,000 IQD at 3am, 800 km "
                               "from home, 9 tx last hour, account 60 days, foreign IP'", key="chat_prompt")
        st.markdown('<div class="disclaimer">Model decisions can be wrong – review blocked payments before '
                    'contacting customers.</div>', unsafe_allow_html=True)
        if prompt:
            prompt = str(prompt).strip()
            with history:
                st.markdown(render_user(prompt), unsafe_allow_html=True)
                ph = st.empty()
                ans = build_answer(prompt)
                ph.markdown(f'<div class="msg-ai">{render_steps(ans, pending=True)}</div>', unsafe_allow_html=True)
                time.sleep(0.8)
                ph.markdown(f'<div class="msg-ai">{render_steps(ans)}{render_answer(ans)}</div>',
                            unsafe_allow_html=True)
            st.session_state.chat += [{"role": "user", "text": prompt}, {"role": "assistant", **ans}]
            st.rerun()
        if st.session_state.chat:
            st.button("🧹 Clear chat", on_click=lambda: st.session_state.update(chat=[]))

# =========================================================================== 1. simulator
PRESETS = {
    "normal": dict(sim_city="Baghdad", sim_pay="ZainCash", sim_merchant="Supermarket", sim_device="Android",
                   sim_amount=85_000.0, sim_hour=14, sim_dist=4.5, sim_tx=1, sim_age=1_250, sim_foreign=False),
    "suspicious": dict(sim_city="Basra", sim_pay="FIB_Card", sim_merchant="Electronics", sim_device="Web_Browser",
                       sim_amount=3_400_000.0, sim_hour=3, sim_dist=520.0, sim_tx=9, sim_age=21, sim_foreign=True),
    "dirty": dict(sim_city="Erbil", sim_pay="QiCard", sim_merchant="Online_Shopping", sim_device="Unknown",
                  sim_amount=999_999_999.0, sim_hour=22, sim_dist=25_000.0, sim_tx=2, sim_age=99_999, sim_foreign=False),
}
for key_, val in PRESETS["normal"].items():
    st.session_state.setdefault(key_, val)


def apply_preset(name: str):
    st.session_state.update(PRESETS[name])
    st.session_state.pop("sim_result", None)


with tabs[1]:
    st.markdown('<div class="section-title">Payment gateway simulator <span class="ar">· محاكي بوابة الدفع</span></div>',
                unsafe_allow_html=True)
    st.caption("Fill in a checkout like a merchant terminal would send it – the model scores it in milliseconds.")
    b1, b2, b3, _ = st.columns([1, 1, 1.1, 1.6])
    b1.button("🙂 Normal customer · زبون عادي", on_click=apply_preset, args=("normal",), width="stretch")
    b2.button("🚨 Suspicious example · مثال مشبوه", on_click=apply_preset, args=("suspicious",), width="stretch")
    b3.button("🧹 Dirty data example · بيانات خاطئة", on_click=apply_preset, args=("dirty",), width="stretch")

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        with st.form("checkout", border=False):
            st.markdown('<div class="terminal-head"><div class="dots"><span></span><span></span><span></span></div>'
                        '<div>🔒 Secure checkout · بوابة دفع آمنة</div><div>POS-IQ-0427</div></div>',
                        unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            c1.selectbox("City · المدينة", CITIES, key="sim_city", format_func=lambda c: f"{c} · {CITY_AR[c]}")
            c2.selectbox("Payment method · وسيلة الدفع", PAYMENTS, key="sim_pay",
                         format_func=lambda p: f"{p.replace('_', ' ')} · {PAYMENT_AR.get(p, '')}")
            c1.selectbox("Merchant · نوع التاجر", MERCHANTS, key="sim_merchant",
                         format_func=lambda m: f"{m.replace('_', ' ')} · {MERCHANT_AR[m]}")
            c2.selectbox("Device · الجهاز", DEVICES, key="sim_device",
                         format_func=lambda d: f"{d.replace('_', ' ')} · {DEVICE_AR[d]}")
            st.number_input("Amount (IQD) · المبلغ بالدينار", key="sim_amount", step=5_000.0, format="%.0f",
                            help="Try an impossible value like -5000 or 999999999 to see the cleaning logic.")
            c3, c4 = st.columns(2)
            c3.slider("Hour of day · الساعة", 0, 23, key="sim_hour")
            c4.number_input("Distance from home (km) · المسافة عن السكن", key="sim_dist", step=1.0)
            c5, c6 = st.columns(2)
            c5.number_input("Tx in last hour · معاملات آخر ساعة", min_value=0, max_value=200, key="sim_tx")
            c6.number_input("Account age (days) · عمر الحساب", key="sim_age", step=10)
            st.toggle("Foreign IP address · عنوان IP أجنبي", key="sim_foreign")
            submitted = st.form_submit_button("Authorize payment · تفويض الدفع  →", type="primary", width="stretch")

    if submitted:
        row = {ID_COL: "SIM-0001", "Hour_of_Day": int(st.session_state.sim_hour),
               "City": st.session_state.sim_city, "Payment_Method": st.session_state.sim_pay,
               "Merchant_Category": st.session_state.sim_merchant, "Device_Type": st.session_state.sim_device,
               "Amount_IQD": float(st.session_state.sim_amount),
               "Distance_From_Home_km": float(st.session_state.sim_dist),
               "Tx_Count_Last_1H": int(st.session_state.sim_tx),
               "Account_Age_Days": int(st.session_state.sim_age),
               "Is_Foreign_IP": int(st.session_state.sim_foreign)}
        t0 = time.perf_counter()
        p = float(score(pd.DataFrame([row]))[0])
        st.session_state.sim_result = dict(row=row, p=p, ms=(time.perf_counter() - t0) * 1000)

    with right:
        res = st.session_state.get("sim_result")
        if not res:
            st.markdown('<div class="verdict idle"><div style="font-size:2.4rem">💳</div>Awaiting transaction…<br>'
                        '<span class="ar">بانتظار المعاملة</span></div>', unsafe_allow_html=True)
        else:
            p, row = res["p"], res["row"]
            fraud = p >= THRESHOLD
            if fraud:
                st.markdown(f'<div class="verdict block"><div style="font-size:2rem">⛔</div>'
                            f'<div class="big">BLOCKED</div><div class="ar-big">تم رفض المعاملة – اشتباه احتيال</div>'
                            f'<div class="meta">Suspected fraud · {fmt_iqd(row["Amount_IQD"])} · '
                            f'scored in {res["ms"]:.0f} ms</div></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="verdict ok"><div style="font-size:2rem">✅</div>'
                            f'<div class="big">APPROVED</div><div class="ar-big">تمت الموافقة على المعاملة</div>'
                            f'<div class="meta">{fmt_iqd(row["Amount_IQD"])} · {row["City"]} · '
                            f'scored in {res["ms"]:.0f} ms</div></div>', unsafe_allow_html=True)

            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"size": 40}},
                title={"text": "Fraud probability · احتمال الاحتيال", "font": {"size": 14}},
                gauge={"axis": {"range": [0, 100], "tickcolor": P["muted"]},
                       "bar": {"color": RED if fraud else GREEN, "thickness": 0.28},
                       "bgcolor": P["card2"], "borderwidth": 0,
                       "steps": [{"range": [0, THRESHOLD * 100], "color": "rgba(34,197,94,.12)"},
                                 {"range": [THRESHOLD * 100, 100], "color": "rgba(239,68,68,.12)"}],
                       "threshold": {"line": {"color": ACCENT, "width": 4}, "thickness": 0.9,
                                     "value": THRESHOLD * 100}}))
            plot_layout(gauge, h=250)
            gauge.update_layout(margin=dict(l=30, r=30, t=50, b=0))
            st.plotly_chart(gauge, width="stretch", config={"displayModeBar": False})
            st.caption(f"Indigo marker = decision threshold ({THRESHOLD:.0%}, tuned for best F1).")
            st.markdown('<div class="section-title" style="font-size:.95rem">Risk reasons · أسباب الخطر</div>'
                        + reasons_html(risk_reasons(row)), unsafe_allow_html=True)
            if not fraud and any(lvl == "high" for lvl, _ in risk_reasons(row)):
                st.caption("Some individual signals are elevated, but the combined model score stays below the threshold.")

# =========================================================================== 2. live monitor
with tabs[2]:
    st.markdown('<div class="section-title">Live transaction monitor <span class="ar">· مراقبة المعاملات مباشرة</span></div>',
                unsafe_allow_html=True)
    st.caption("Replays the unseen test set as if transactions were arriving at the gateway in real time.")
    test_raw = load_raw(str(TEST_PATH))
    cc = st.columns([1.2, 1.2, 0.9, 0.9], vertical_alignment="bottom")
    speed = cc[0].slider("Speed (tx / second) · السرعة", 1, 20, 6)
    n_rows = cc[1].slider("Transactions to stream", 10, len(test_raw), min(60, len(test_raw)), step=5)
    shuffle = cc[2].toggle("Shuffle order", value=True)
    start = cc[3].button("▶ Start · ابدأ", type="primary", width="stretch")

    counters_ph = st.empty()
    alert_ph = st.empty()
    feed_ph = st.empty()

    def render_counters(checked, blocked, approved, volume_blocked):
        cells = [(checked, "Checked · تم فحصها", P["text"]), (blocked, "Blocked · مرفوضة", RED),
                 (approved, "Approved · مقبولة", GREEN),
                 (f"{volume_blocked / 1e6:,.1f}M", "IQD protected · دينار محمي", ACCENT)]
        counters_ph.markdown(
            '<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:6px 0 10px 0">' +
            "".join(f'<div class="counter"><div class="n" style="color:{c}">{n}</div><div class="l">{l}</div></div>'
                    for n, l, c in cells) + "</div>", unsafe_allow_html=True)

    def status_chip(v):
        return chip("⛔ BLOCKED", "red") if "BLOCK" in v else chip("✅ APPROVED", "green")

    FEED_FMT = {"Amount (IQD)": lambda v: "—" if pd.isna(v) else f"{v:,.0f}",
                "Distance km": lambda v: "—" if pd.isna(v) else f"{v:,.1f}",
                "Fraud prob.": prob_bar, "Status": status_chip}

    if not start:
        render_counters(0, 0, 0, 0)
        feed_ph.info("Press **Start** to begin streaming transactions into the gateway · اضغط ابدأ لبدء البث")
    else:
        stream = test_raw.sample(frac=1, random_state=int(time.time())) if shuffle else test_raw
        stream = stream.head(n_rows).reset_index(drop=True)
        probs = score(stream)
        cleaned = clean(stream)
        feed: list[dict] = []
        blocked = approved = 0
        vol = 0.0
        progress = st.progress(0.0, text="Streaming…")
        for i in range(len(stream)):
            r, c, p = stream.iloc[i], cleaned.iloc[i], float(probs[i])
            is_fraud = p >= THRESHOLD
            if is_fraud:
                blocked += 1
                vol += 0 if pd.isna(c["Amount_IQD"]) else float(c["Amount_IQD"])
                st.toast(f"{r[ID_COL]} blocked – {p:.0%} fraud risk ({c['City']}, {fmt_iqd(c['Amount_IQD'])})",
                         icon="🚨")
                alert_ph.error(f"🚨 Fraud alert · تنبيه احتيال — {r[ID_COL]} · {c['Payment_Method']} · "
                               f"{c['City']} · {fmt_iqd(c['Amount_IQD'])} · risk {p:.0%}")
            else:
                approved += 1
            feed.insert(0, {"Time": time.strftime("%H:%M:%S"), "Transaction": r[ID_COL],
                            "City": c["City"], "Method": str(c["Payment_Method"]).replace("_", " "),
                            "Merchant": str(c["Merchant_Category"]).replace("_", " "),
                            "Amount (IQD)": c["Amount_IQD"], "Distance km": c["Distance_From_Home_km"],
                            "Fraud prob.": p, "Status": "BLOCKED" if is_fraud else "APPROVED"})
            render_counters(i + 1, blocked, approved, vol)
            feed_ph.markdown(html_table(pd.DataFrame(feed[:12]), FEED_FMT,
                                        lambda j, rr: ("bad " if rr["Status"] == "BLOCKED" else "") +
                                        ("new" if j == 0 else "")), unsafe_allow_html=True)
            progress.progress((i + 1) / len(stream), text=f"Streaming… {i + 1}/{len(stream)}")
            time.sleep(1.0 / speed)
        progress.progress(1.0, text=f"Done – {len(stream)} transactions checked, {blocked} blocked.")
        st.success(f"Stream finished · انتهى البث — {blocked} of {len(stream)} transactions blocked "
                   f"({blocked / len(stream):.1%}).")

# =========================================================================== 3. batch scoring
with tabs[3]:
    st.markdown('<div class="section-title">Batch scoring <span class="ar">· فحص ملف معاملات</span></div>',
                unsafe_allow_html=True)
    up = st.file_uploader("Upload a CSV with the competition columns (defaults to the official test set)",
                          type=["csv"])
    if up is not None:
        batch_raw = pd.read_csv(up)
        src_name = up.name
    else:
        batch_raw = load_raw(str(TEST_PATH))
        src_name = TEST_PATH.name
    missing = [c for c in RAW_FEATURES if c not in batch_raw.columns]
    if missing:
        st.error(f"The file is missing required columns: {', '.join(missing)}")
    else:
        if ID_COL not in batch_raw.columns:
            batch_raw.insert(0, ID_COL, [f"ROW-{i + 1}" for i in range(len(batch_raw))])
        probs = score_cached(batch_raw)
        cleaned = clean(batch_raw)
        thr = st.slider("Decision threshold · عتبة القرار", 0.05, 0.95, THRESHOLD, 0.01,
                        help=f"Default {THRESHOLD:.2f} is the F1-optimal threshold from training.")
        decision = (probs >= thr).astype(int)
        out = pd.DataFrame({ID_COL: batch_raw[ID_COL], "City": cleaned["City"],
                            "Payment_Method": cleaned["Payment_Method"],
                            "Merchant_Category": cleaned["Merchant_Category"],
                            "Amount_IQD": cleaned["Amount_IQD"], "Fraud_Probability": probs,
                            "Is_Fraud": decision})
        st.markdown(f'<div>{chip(f"📄 {html.escape(src_name)}")}{chip(f"threshold {thr:.2f}", "accent")}</div>',
                    unsafe_allow_html=True)
        m = st.columns(4)
        m[0].metric("Rows scored", f"{len(out):,}")
        m[1].metric("Flagged as fraud", f"{decision.sum():,}")
        m[2].metric("Flag rate", f"{decision.mean():.1%}", f"{decision.mean() - metrics['fraud_rate']:+.1%} vs train",
                    delta_color="off")
        m[3].metric("Avg. probability", f"{probs.mean():.1%}")

        g1, g2 = st.columns([1.6, 1])
        with g1:
            only = st.toggle("Show flagged only", value=False)
            view = out[out["Is_Fraud"] == 1] if only else out
            view = view.sort_values("Fraud_Probability", ascending=False)
            st.dataframe(
                view, width="stretch", hide_index=True, height=420,
                column_config={
                    "Fraud_Probability": st.column_config.ProgressColumn(
                        "Fraud probability", min_value=0.0, max_value=1.0, format="percent"),
                    "Amount_IQD": st.column_config.NumberColumn("Amount (IQD)", format="localized"),
                    "Is_Fraud": st.column_config.CheckboxColumn("Fraud?"),
                })
        with g2:
            hist = px.histogram(out, x="Fraud_Probability", nbins=25,
                                color=out["Is_Fraud"].map({0: "Approved", 1: "Blocked"}),
                                color_discrete_map={"Approved": GREEN, "Blocked": RED}, title="Score distribution")
            hist.add_vline(x=thr, line_dash="dash", line_color=ACCENT, annotation_text="threshold")
            st.plotly_chart(plot_layout(hist, h=420, legend_title_text=""), width="stretch")
        st.download_button("⬇ Download submission CSV (Transaction_ID, Is_Fraud)",
                           out[[ID_COL, "Is_Fraud"]].to_csv(index=False).encode("utf-8"),
                           file_name="submission_track2.csv", mime="text/csv", type="primary")

# =========================================================================== 4. performance
with tabs[4]:
    st.markdown('<div class="section-title">Model performance <span class="ar">· أداء النموذج</span></div>',
                unsafe_allow_html=True)
    rows = []
    for name, res in metrics["results"].items():
        for split in ("cv", "holdout"):
            r = res[split]
            rows.append({"Model": name, "Split": "CV (out-of-fold)" if split == "cv" else "Hold-out",
                         "F1": r["f1"], "Precision": r["precision"], "Recall": r["recall"],
                         "ROC-AUC": r["roc_auc"], "PR-AUC": r["pr_auc"], "Threshold": r["threshold"]})
    perf = pd.DataFrame(rows)
    wide = perf.pivot_table(index="Model", columns="Split", values=["F1", "Precision", "Recall", "ROC-AUC"])
    wide.columns = [f"{a} · {b.split(' ')[0]}" for a, b in wide.columns]
    wide = wide.sort_values(["F1 · Hold-out", "F1 · CV"], ascending=False).reset_index()
    num_fmt = {c: (lambda v: f"{v:.3f}") for c in wide.columns if c != "Model"}
    num_fmt["Model"] = lambda v: html.escape(v) + (" " + chip("selected", "accent") if v == BEST else "")
    st.markdown(html_table(wide, num_fmt, lambda i, r: "hl" if r["Model"] == BEST else ""), unsafe_allow_html=True)
    st.caption(f"Selected model **{BEST}** (decision threshold {THRESHOLD:.2f}). CV = 5-fold stratified "
               "out-of-fold on the training split; hold-out = untouched 20 % split.")

    p1, p2 = st.columns([1.6, 1])
    with p1:
        long = perf.melt(id_vars=["Model", "Split"], value_vars=["F1", "Precision", "Recall"],
                         var_name="Metric", value_name="Score")
        bar = px.bar(long, x="Model", y="Score", color="Metric", barmode="group", facet_row="Split",
                     color_discrete_sequence=[ACCENT, "#a5a5ff", GREEN], title="Candidate models")
        bar.update_yaxes(range=[min(0.8, long["Score"].min() - 0.02), 1.0])
        bar.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        st.plotly_chart(plot_layout(bar, h=520), width="stretch")
    with p2:
        cm = np.array([[best_hold["tn"], best_hold["fp"]], [best_hold["fn"], best_hold["tp"]]])
        heat = go.Figure(go.Heatmap(
            z=cm, x=["Pred: Legit", "Pred: Fraud"], y=["Actual: Legit", "Actual: Fraud"],
            text=cm, texttemplate="<b>%{text}</b>", textfont={"size": 26},
            colorscale=[[0, P["card2"]], [1, ACCENT]], showscale=False))
        heat.update_yaxes(autorange="reversed")
        st.plotly_chart(plot_layout(heat, h=520, title=f"Confusion matrix · hold-out ({BEST_SHORT})"),
                        width="stretch")

    fi = pd.DataFrame(bundle["feature_importance"], columns=["Feature", "Importance"])
    fi["Feature"] = fi["Feature"].str.replace(r"^(num|cat)__", "", regex=True)
    fi = fi.sort_values("Importance", ascending=False).head(15).iloc[::-1]
    fbar = px.bar(fi, x="Importance", y="Feature", orientation="h", title="Top 15 features · أهم المتغيرات")
    fbar.update_traces(marker_color=ACCENT)
    st.plotly_chart(plot_layout(fbar, h=480), width="stretch")

    st.markdown('<div class="section-title">How the data was cleaned · كيف تم تنظيف البيانات</div>',
                unsafe_allow_html=True)
    e1, e2 = st.columns(2)
    e1.markdown(f"""
- **Text normalisation** – city names unified across spelling, case and Arabic script
  (e.g. `baghdad`, `BAGHDAD`, `بغداد` → *Baghdad*; `البصرة`/`البصره` → *Basra*; `Mosul` → *Nineveh*).
  Payment methods normalised by stripping spaces/underscores/dashes (`Zain Cash`, `zain_cash` → *ZainCash*).
- **Impossible values → NaN** – negative amounts and sentinel values like `999999999` IQD,
  distances such as `-50` or `25000` km, account ages like `-15` or `99999` days fall outside
  plausibility bounds and are nulled out, with an `*_Was_Invalid` flag kept as a feature.
- **Imputation** – median for numeric, most-frequent for categorical (missing device → *Unknown*),
  fitted on training folds only (no leakage).
- **Duplicates removed** – {metrics['n_train_raw']} raw rows → {metrics['n_train_clean']} unique transactions.
""")
    e2.markdown(f"""
- **Feature engineering** – `Log_Amount`, `Log_Distance`, `Is_Night` (00–05h), `Is_New_Account` (<180 days).
- **Encoding & scaling** – one-hot encoding for City / Payment / Merchant / Device, `StandardScaler` for numerics,
  all inside one sklearn pipeline so the app uses identical preprocessing.
- **Class imbalance** – only {metrics['fraud_rate']:.0%} fraud. We compared `class_weight="balanced"` /
  `scale_pos_weight` against **SMOTE** oversampling (inside the CV folds).
- **Threshold tuning** – instead of the default 0.5, the probability cut-off was tuned on out-of-fold
  predictions to maximise **F1** → **{THRESHOLD:.2f}**.
- **Test set** – {metrics['n_test']} transactions scored, {metrics['n_test_flagged']} flagged as fraud.
""")

# =========================================================================== 5. data explorer
with tabs[5]:
    st.markdown('<div class="section-title">Data explorer <span class="ar">· استكشاف البيانات</span></div>',
                unsafe_allow_html=True)
    d = load_train_clean().copy()
    d["Class"] = d[TARGET].map({0: "Legit · سليمة", 1: "Fraud · احتيال"})
    cmap = {"Legit · سليمة": ACCENT, "Fraud · احتيال": RED}
    st.caption(f"Training data after cleaning: {len(d)} transactions, {d[TARGET].mean():.1%} fraud.")

    dim = st.radio("Fraud rate by · نسبة الاحتيال حسب", ["City", "Payment_Method", "Merchant_Category", "Device_Type"],
                   horizontal=True, format_func=lambda s: s.replace("_", " "))
    rate = (d.groupby(dim)[TARGET].agg(["mean", "size"]).reset_index()
            .rename(columns={"mean": "Fraud rate", "size": "Transactions"})
            .sort_values("Fraud rate", ascending=False))
    rbar = px.bar(rate, x=dim, y="Fraud rate", text="Fraud rate", hover_data=["Transactions"])
    rbar.update_traces(texttemplate="%{text:.0%}", textposition="outside",
                       marker_color=[RED if v > d[TARGET].mean() * 1.3 else ACCENT for v in rate["Fraud rate"]])
    rbar.update_yaxes(tickformat=".0%")
    rbar.add_hline(y=d[TARGET].mean(), line_dash="dot", line_color=P["muted"], annotation_text="overall")
    st.plotly_chart(plot_layout(rbar, h=380, title=f"Fraud rate by {dim.replace('_', ' ')}"), width="stretch")

    x1, x2 = st.columns(2)
    with x1:
        amt = d.dropna(subset=["Amount_IQD"])
        hist = px.histogram(amt, x="Amount_IQD", color="Class", log_x=True, nbins=40, barmode="overlay",
                            opacity=0.75, color_discrete_map=cmap, title="Amount distribution (log scale)")
        st.plotly_chart(plot_layout(hist, h=420, legend_title_text=""), width="stretch")
    with x2:
        sc = d.dropna(subset=["Amount_IQD", "Distance_From_Home_km"])
        scat = px.scatter(sc, x="Distance_From_Home_km", y="Amount_IQD", color="Class", log_x=True, log_y=True,
                          color_discrete_map=cmap, opacity=0.8, title="Distance vs amount",
                          hover_data=[ID_COL, "City", "Payment_Method", "Tx_Count_Last_1H"])
        scat.update_traces(marker=dict(size=7, line=dict(width=0)))
        st.plotly_chart(plot_layout(scat, h=420, legend_title_text=""), width="stretch")

    with st.expander("Peek at raw (uncleaned) training rows · البيانات الخام"):
        st.dataframe(load_raw(str(TRAIN_PATH)).sample(25, random_state=7), width="stretch", hide_index=True)

st.markdown(f"<div class='disclaimer' style='margin-top:26px'>Iraq FinTech Fraud Shield · {BEST} · "
            f"built with Streamlit</div>", unsafe_allow_html=True)
