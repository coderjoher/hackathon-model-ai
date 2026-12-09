"""Iraq FinTech Fraud Shield - interactive Streamlit front-end.

Run:  streamlit run app.py
Uses the trained bundle in models/fraud_model.joblib and the shared cleaning logic in
src/fraud_core.py, so inference applies exactly the same transformations as training.
"""
from __future__ import annotations

import json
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
    BOUNDS, CITIES, DEVICES, ID_COL, MERCHANTS, PAYMENTS, RAW_FEATURES, TARGET, clean,
)

MODEL_PATH = ROOT / "models" / "fraud_model.joblib"
METRICS_PATH = ROOT / "reports" / "metrics.json"
TRAIN_PATH = ROOT / "data" / "iraq_fraud_train.csv"
TEST_PATH = ROOT / "data" / "iraq_fraud_test.csv"

GREEN, RED, CYAN, AMBER, MUTED = "#22c55e", "#ef4444", "#22d3ee", "#f59e0b", "#94a3b8"
PLOT_BG = "rgba(0,0,0,0)"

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

# --------------------------------------------------------------------------- styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;700&display=swap');
.block-container {padding-top: 1.6rem; max-width: 1400px;}
.ar {font-family: 'Cairo', sans-serif; direction: rtl; unicode-bidi: isolate; color: #94a3b8;}
.hero {
  background: radial-gradient(1200px 300px at 0% 0%, rgba(34,211,238,.22), transparent 60%),
              radial-gradient(900px 300px at 100% 100%, rgba(168,85,247,.20), transparent 60%),
              linear-gradient(135deg, #0f172a 0%, #111827 100%);
  border: 1px solid rgba(34,211,238,.25); border-radius: 18px; padding: 22px 28px; margin-bottom: 14px;
  box-shadow: 0 0 40px rgba(34,211,238,.08);
}
.hero h1 {margin: 0; font-size: 2.1rem; background: linear-gradient(90deg,#22d3ee,#a78bfa);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;}
.hero p {margin: 4px 0 0 0; color: #cbd5e1;}
.pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:.75rem;
  border:1px solid rgba(34,211,238,.4); color:#67e8f9; margin-right:6px; margin-top:8px;}
.kpi {background: linear-gradient(160deg,#131c31,#0f172a); border:1px solid #1e293b; border-radius:14px;
  padding:14px 16px; height: 100%;}
.kpi .label {color:#94a3b8; font-size:.78rem; text-transform:uppercase; letter-spacing:.06em;}
.kpi .value {font-size:1.6rem; font-weight:700; color:#f8fafc; margin-top:2px;}
.kpi .sub {color:#64748b; font-size:.78rem;}
.terminal {background: linear-gradient(180deg,#0f172a,#0b1120); border:1px solid #1e293b; border-radius:18px;
  padding: 6px 18px 2px 18px; box-shadow: inset 0 1px 0 rgba(255,255,255,.04);}
.terminal-head {display:flex; justify-content:space-between; align-items:center; color:#94a3b8;
  font-size:.8rem; padding:8px 0 4px 0; border-bottom:1px dashed #1e293b; margin-bottom:6px;}
.dots span {display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px;}
@keyframes pop {0% {transform: scale(.85); opacity:0;} 60% {transform: scale(1.03); opacity:1;} 100% {transform: scale(1);}}
@keyframes pulseRed {0%,100% {box-shadow: 0 0 0 0 rgba(239,68,68,.55);} 50% {box-shadow: 0 0 34px 6px rgba(239,68,68,.35);}}
@keyframes pulseGreen {0%,100% {box-shadow: 0 0 0 0 rgba(34,197,94,.45);} 50% {box-shadow: 0 0 30px 4px rgba(34,197,94,.30);}}
.verdict {border-radius:18px; padding:22px 24px; animation: pop .55s ease-out; text-align:center;}
.verdict.block {background: linear-gradient(135deg, rgba(127,29,29,.85), rgba(69,10,10,.9));
  border:1px solid #ef4444; animation: pop .55s ease-out, pulseRed 1.8s ease-in-out infinite;}
.verdict.ok {background: linear-gradient(135deg, rgba(20,83,45,.85), rgba(5,46,22,.9));
  border:1px solid #22c55e; animation: pop .55s ease-out, pulseGreen 2.4s ease-in-out infinite;}
.verdict .big {font-size:2.2rem; font-weight:800; letter-spacing:.04em;}
.verdict .ar-big {font-family:'Cairo',sans-serif; font-size:1.35rem; direction:rtl;}
.verdict .meta {color:#e2e8f0; opacity:.8; font-size:.85rem; margin-top:6px;}
.reason {border-left:4px solid; border-radius:10px; padding:8px 12px; margin:6px 0; background:#111a2e;}
.reason.high {border-color:#ef4444;} .reason.med {border-color:#f59e0b;} .reason.info {border-color:#22d3ee;}
.reason.good {border-color:#22c55e;}
.counter {text-align:center; border-radius:14px; padding:12px; border:1px solid #1e293b; background:#0f172a;}
.counter .n {font-size:2rem; font-weight:800;} .counter .l {color:#94a3b8; font-size:.8rem;}
div[data-testid="stTabs"] button p {font-size: 1rem; font-weight: 600;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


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
    bundle = load_bundle()
    return bundle["pipeline"].predict_proba(clean(df_raw)[bundle["features"]])[:, 1]


@st.cache_data(show_spinner="Scoring transactions…")
def score_cached(df_raw: pd.DataFrame) -> np.ndarray:
    return score(df_raw)


bundle = load_bundle()
metrics = load_metrics()
THRESHOLD = float(bundle["threshold"])
BEST = metrics["best_model"]
best_hold = metrics["results"][BEST]["holdout"]


def fmt_iqd(v) -> str:
    try:
        return f"{float(v):,.0f} IQD"
    except (TypeError, ValueError):
        return "—"


def plot_layout(fig, h=360, **kw):
    fig.update_layout(height=h, paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
                      font=dict(color="#cbd5e1"), margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(bgcolor="rgba(0,0,0,0)"), **kw)
    fig.update_xaxes(gridcolor="#1e293b", zerolinecolor="#1e293b")
    fig.update_yaxes(gridcolor="#1e293b", zerolinecolor="#1e293b")
    return fig


# --------------------------------------------------------------------------- header
st.markdown(f"""
<div class="hero">
  <h1>Iraq FinTech Fraud Shield 🛡️</h1>
  <p>Real-time payment-fraud detection for Iraqi wallets &amp; cards &nbsp;·&nbsp;
     <span class="ar">درع كشف الاحتيال في المدفوعات الرقمية العراقية</span></p>
  <span class="pill">ZainCash</span><span class="pill">QiCard</span><span class="pill">FIB</span>
  <span class="pill">AsiaHawala</span><span class="pill">MasterCard Rafidain</span>
  <span class="pill">threshold {THRESHOLD:.2f}</span>
</div>
""", unsafe_allow_html=True)

k = st.columns(4)
kpis = [
    ("Best model · أفضل نموذج", BEST, f"{metrics['n_train_clean']} clean training rows"),
    ("F1 (hold-out)", f"{best_hold['f1']:.3f}", f"CV F1 {metrics['results'][BEST]['cv']['f1']:.3f}"),
    ("Recall · الاستدعاء", f"{best_hold['recall']:.1%}", f"{best_hold['tp']} of {best_hold['tp'] + best_hold['fn']} frauds caught"),
    ("Precision · الدقة", f"{best_hold['precision']:.1%}", f"{best_hold['fp']} false alarm(s) on hold-out"),
]
for col, (label, value, sub) in zip(k, kpis):
    vsize = "1.15rem" if len(str(value)) > 12 else "1.6rem"
    col.markdown(f'<div class="kpi"><div class="label">{label}</div>'
                 f'<div class="value" style="font-size:{vsize}">{value}</div><div class="sub">{sub}</div></div>',
                 unsafe_allow_html=True)
st.write("")

tabs = st.tabs([
    "💳 Payment Gateway · فحص معاملة",
    "📡 Live Monitor · مراقبة مباشرة",
    "📦 Batch Scoring · فحص دفعة",
    "📈 Model Performance · أداء النموذج",
    "🔎 Data Explorer · استكشاف البيانات",
])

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


def risk_reasons(row: dict) -> list[tuple[str, str]]:
    """Rule-based, human-readable explanation of what looks risky (level, text)."""
    prof = legit_profile()
    out = []
    amt, dist, tx, age, hour = (row["Amount_IQD"], row["Distance_From_Home_km"], row["Tx_Count_Last_1H"],
                                row["Account_Age_Days"], row["Hour_of_Day"])
    lo, hi = BOUNDS["Amount_IQD"]
    if amt < lo or amt > hi:
        out.append(("info", f"🧹 Amount {amt:,.0f} is impossible (outside {lo:,}–{hi:,}) → treated as missing & "
                            f"median-imputed · مبلغ غير منطقي"))
    else:
        typical = prof["amount_by_merchant"].get(row["Merchant_Category"], prof["amount_median"])
        ratio = amt / max(typical, 1)
        if amt > prof["amount_p95"] or ratio >= 8:
            out.append(("high", f"💰 Amount {amt:,.0f} IQD is {ratio:,.0f}× the typical "
                                f"{row['Merchant_Category'].replace('_', ' ')} purchase ({typical:,.0f} IQD) · مبلغ مرتفع جداً"))
        elif ratio >= 3:
            out.append(("med", f"💰 Amount is {ratio:,.1f}× the typical purchase for this merchant · مبلغ أعلى من المعتاد"))
    lo, hi = BOUNDS["Distance_From_Home_km"]
    if dist < lo or dist > hi:
        out.append(("info", f"🧹 Distance {dist:,.0f} km is impossible inside Iraq → treated as missing · مسافة غير منطقية"))
    elif dist > 100:
        out.append(("high", f"📍 Transaction {dist:,.0f} km away from the customer's home (>100 km) · بعيد عن مكان السكن"))
    elif dist > prof["dist_p95"]:
        out.append(("med", f"📍 Distance {dist:,.0f} km is unusually far for this customer base"))
    if tx >= 5:
        out.append(("high", f"⚡ {tx} transactions in the last hour – velocity attack pattern · معاملات متكررة خلال ساعة"))
    elif tx > prof["tx_p95"]:
        out.append(("med", f"⚡ {tx} transactions in the last hour is above normal"))
    lo, hi = BOUNDS["Account_Age_Days"]
    if age < lo or age > hi:
        out.append(("info", f"🧹 Account age {age:,} days is impossible → treated as missing · عمر حساب غير منطقي"))
    elif age < 180:
        out.append(("high" if age < 60 else "med",
                    f"🆕 New account – only {age} days old (<180) · حساب جديد"))
    if row["Is_Foreign_IP"]:
        out.append(("high", "🌐 Connection from a foreign IP address · عنوان IP أجنبي"))
    if 0 <= hour <= 5:
        out.append(("med", f"🌙 Night-time transaction at {hour:02d}:00 · معاملة في وقت متأخر من الليل"))
    if row["Device_Type"] == "Unknown":
        out.append(("info", "📱 Device type unknown – imputed by the model"))
    return out


with tabs[0]:
    st.markdown("#### Payment gateway simulator <span class='ar'>· محاكي بوابة الدفع</span>", unsafe_allow_html=True)
    st.caption("Fill in a checkout like a merchant terminal would send it – the model scores it in milliseconds.")
    b1, b2, b3, _ = st.columns([1, 1, 1.3, 2])
    b1.button("🙂 Normal customer · زبون عادي", on_click=apply_preset, args=("normal",), width="stretch")
    b2.button("🚨 Suspicious example · مثال مشبوه", on_click=apply_preset, args=("suspicious",), width="stretch")
    b3.button("🧹 Dirty data example · بيانات خاطئة", on_click=apply_preset, args=("dirty",), width="stretch")

    left, right = st.columns([1.05, 1], gap="large")
    with left:
        st.markdown('<div class="terminal-head"><div class="dots"><span style="background:#ef4444"></span>'
                    '<span style="background:#f59e0b"></span><span style="background:#22c55e"></span></div>'
                    '<div>🔒 SECURE CHECKOUT · بوابة دفع آمنة</div><div>POS-IQ-0427</div></div>',
                    unsafe_allow_html=True)
        with st.form("checkout", border=True):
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
            submitted = st.form_submit_button("💳  Authorize payment · تفويض الدفع", type="primary", width="stretch")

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
            st.markdown('<div class="verdict" style="border:1px dashed #334155; color:#94a3b8; padding:60px 20px">'
                        '<div style="font-size:3rem">💳</div>Awaiting transaction…<br>'
                        '<span class="ar">بانتظار المعاملة</span></div>', unsafe_allow_html=True)
        else:
            p, row = res["p"], res["row"]
            fraud = p >= THRESHOLD
            if fraud:
                st.markdown(f'<div class="verdict block"><div style="font-size:2.4rem">⛔</div>'
                            f'<div class="big">BLOCKED</div><div class="ar-big">تم رفض المعاملة – اشتباه احتيال</div>'
                            f'<div class="meta">Suspected fraud · {fmt_iqd(row["Amount_IQD"])} · '
                            f'scored in {res["ms"]:.0f} ms</div></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="verdict ok"><div style="font-size:2.4rem">✅</div>'
                            f'<div class="big">APPROVED</div><div class="ar-big">تمت الموافقة على المعاملة</div>'
                            f'<div class="meta">{fmt_iqd(row["Amount_IQD"])} · {row["City"]} · '
                            f'scored in {res["ms"]:.0f} ms</div></div>', unsafe_allow_html=True)

            gauge = go.Figure(go.Indicator(
                mode="gauge+number", value=p * 100, number={"suffix": "%", "font": {"size": 44}},
                title={"text": "Fraud probability · احتمال الاحتيال", "font": {"size": 15}},
                gauge={"axis": {"range": [0, 100], "tickcolor": MUTED},
                       "bar": {"color": RED if fraud else GREEN, "thickness": 0.3},
                       "bgcolor": "#0f172a", "borderwidth": 0,
                       "steps": [{"range": [0, THRESHOLD * 100], "color": "rgba(34,197,94,.15)"},
                                 {"range": [THRESHOLD * 100, 100], "color": "rgba(239,68,68,.15)"}],
                       "threshold": {"line": {"color": AMBER, "width": 5}, "thickness": 0.9,
                                     "value": THRESHOLD * 100}}))
            plot_layout(gauge, h=270, margin=dict(l=30, r=30, t=50, b=0))
            st.plotly_chart(gauge, width="stretch", config={"displayModeBar": False})
            st.caption(f"Amber marker = decision threshold ({THRESHOLD:.0%}, tuned for best F1).")

            st.markdown("**Risk reasons · أسباب الخطر**")
            reasons = risk_reasons(row)
            if not reasons:
                st.markdown('<div class="reason good">✅ Nothing unusual – amount, distance, velocity and account '
                            'age all look like a regular customer · لا توجد مؤشرات خطر</div>', unsafe_allow_html=True)
            for lvl, txt in reasons:
                st.markdown(f'<div class="reason {lvl}">{txt}</div>', unsafe_allow_html=True)
            if not fraud and any(lvl == "high" for lvl, _ in reasons):
                st.caption("Some individual signals are elevated, but the model's combined score stays below the threshold.")

# =========================================================================== 2. live monitor
with tabs[1]:
    st.markdown("#### Live transaction monitor <span class='ar'>· مراقبة المعاملات مباشرة</span>",
                unsafe_allow_html=True)
    st.caption("Replays the unseen test set as if transactions were arriving at the gateway in real time.")
    test_raw = load_raw(str(TEST_PATH))
    cc = st.columns([1.2, 1.2, 1, 1])
    speed = cc[0].slider("Speed (tx / second) · السرعة", 1, 20, 6)
    n_rows = cc[1].slider("Transactions to stream", 10, len(test_raw), min(60, len(test_raw)), step=5)
    shuffle = cc[2].toggle("Shuffle order", value=True)
    cc[3].write("")
    start = cc[3].button("▶️ Start · ابدأ", type="primary", width="stretch")

    counters_ph = st.empty()
    feed_ph = st.empty()
    alert_ph = st.empty()

    def render_counters(checked, blocked, approved, volume_blocked):
        cols = counters_ph.columns(4)
        for col, (n, label, color) in zip(cols, [
            (checked, "Checked · تم فحصها", CYAN), (blocked, "Blocked · مرفوضة", RED),
            (approved, "Approved · مقبولة", GREEN),
            (f"{volume_blocked / 1e6:,.1f}M", "IQD protected · دينار محمي", AMBER)]):
            col.markdown(f'<div class="counter"><div class="n" style="color:{color}">{n}</div>'
                         f'<div class="l">{label}</div></div>', unsafe_allow_html=True)

    def style_feed(df):
        def color_status(v):
            return (f"color:{RED}; font-weight:700" if "BLOCK" in str(v)
                    else f"color:{GREEN}; font-weight:600")

        def color_row(r):
            bg = "background-color: rgba(239,68,68,.14)" if "BLOCK" in r["Status"] else ""
            return [bg] * len(r)
        return (df.style.apply(color_row, axis=1).map(color_status, subset=["Status"])
                .format({"Amount (IQD)": "{:,.0f}", "Fraud prob.": "{:.1%}", "Distance km": "{:,.1f}"},
                        na_rep="—"))

    if not start:
        render_counters(0, 0, 0, 0)
        feed_ph.info("Press **Start** to begin streaming transactions into the gateway. · اضغط ابدأ لبدء البث")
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
                st.toast(f"🚨 {r[ID_COL]} blocked – {p:.0%} fraud risk ({c['City']}, "
                         f"{fmt_iqd(c['Amount_IQD'])})", icon="🚨")
                alert_ph.error(f"🚨 FRAUD ALERT · تنبيه احتيال — {r[ID_COL]} · {c['Payment_Method']} · "
                               f"{c['City']} · {fmt_iqd(c['Amount_IQD'])} · risk {p:.0%}")
            else:
                approved += 1
            feed.insert(0, {"Time": time.strftime("%H:%M:%S"), "Transaction": r[ID_COL],
                            "City": c["City"], "Method": c["Payment_Method"],
                            "Merchant": c["Merchant_Category"], "Amount (IQD)": c["Amount_IQD"],
                            "Distance km": c["Distance_From_Home_km"], "Fraud prob.": p,
                            "Status": "⛔ BLOCKED" if is_fraud else "✅ APPROVED"})
            render_counters(i + 1, blocked, approved, vol)
            feed_ph.dataframe(style_feed(pd.DataFrame(feed[:15])), width="stretch", hide_index=True,
                              height=420)
            progress.progress((i + 1) / len(stream), text=f"Streaming… {i + 1}/{len(stream)}")
            time.sleep(1.0 / speed)
        progress.progress(1.0, text=f"Done – {len(stream)} transactions checked, {blocked} blocked.")
        st.success(f"Stream finished · انتهى البث — {blocked} of {len(stream)} transactions blocked "
                   f"({blocked / len(stream):.1%}).")

# =========================================================================== 3. batch scoring
with tabs[2]:
    st.markdown("#### Batch scoring <span class='ar'>· فحص ملف معاملات</span>", unsafe_allow_html=True)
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
        m = st.columns(4)
        m[0].metric("Rows scored", f"{len(out):,}", help=src_name)
        m[1].metric("Flagged as fraud", f"{decision.sum():,}")
        m[2].metric("Flag rate", f"{decision.mean():.1%}", f"{decision.mean() - metrics['fraud_rate']:+.1%} vs train")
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
            hist = px.histogram(out, x="Fraud_Probability", nbins=25, color=out["Is_Fraud"].map(
                {0: "Approved", 1: "Blocked"}), color_discrete_map={"Approved": GREEN, "Blocked": RED},
                title="Score distribution")
            hist.add_vline(x=thr, line_dash="dash", line_color=AMBER, annotation_text="threshold")
            st.plotly_chart(plot_layout(hist, h=420, legend_title_text=""), width="stretch")
        sub = out[[ID_COL, "Is_Fraud"]]
        st.download_button("⬇️ Download submission CSV (Transaction_ID, Is_Fraud)",
                           sub.to_csv(index=False).encode("utf-8"), file_name="submission_track2.csv",
                           mime="text/csv", type="primary")

# =========================================================================== 4. performance
with tabs[3]:
    st.markdown("#### Model performance <span class='ar'>· أداء النموذج</span>", unsafe_allow_html=True)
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
    wide = wide.sort_values("F1 · Hold-out", ascending=False)

    def hl_best(s):
        return ["background-color: rgba(34,211,238,.18); font-weight:700" if i == BEST else "" for i in s.index]
    st.dataframe(wide.style.format("{:.3f}").apply(hl_best, axis=0), width="stretch")
    st.caption(f"Highlighted: selected model **{BEST}** (decision threshold {THRESHOLD:.2f}). "
               "CV = 5-fold stratified out-of-fold on the training split; hold-out = untouched 20 % split.")

    p1, p2 = st.columns([1.6, 1])
    with p1:
        long = perf.melt(id_vars=["Model", "Split"], value_vars=["F1", "Precision", "Recall"],
                         var_name="Metric", value_name="Score")
        bar = px.bar(long, x="Model", y="Score", color="Metric", barmode="group", facet_row="Split",
                     color_discrete_sequence=[CYAN, "#a78bfa", GREEN], title="Candidate models")
        bar.update_yaxes(range=[min(0.8, long["Score"].min() - 0.02), 1.0])
        bar.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        st.plotly_chart(plot_layout(bar, h=520), width="stretch")
    with p2:
        cm = np.array([[best_hold["tn"], best_hold["fp"]], [best_hold["fn"], best_hold["tp"]]])
        heat = go.Figure(go.Heatmap(
            z=cm, x=["Pred: Legit", "Pred: Fraud"], y=["Actual: Legit", "Actual: Fraud"],
            text=cm, texttemplate="<b>%{text}</b>", textfont={"size": 26},
            colorscale=[[0, "#0f172a"], [1, "#0891b2"]], showscale=False))
        heat.update_yaxes(autorange="reversed")
        st.plotly_chart(plot_layout(heat, h=520, title=f"Confusion matrix · hold-out ({BEST})"),
                        width="stretch")

    fi = pd.DataFrame(bundle["feature_importance"], columns=["Feature", "Importance"])
    fi["Feature"] = fi["Feature"].str.replace(r"^(num|cat)__", "", regex=True)
    fi = fi.sort_values("Importance", ascending=False).head(15).iloc[::-1]
    fbar = px.bar(fi, x="Importance", y="Feature", orientation="h", color="Importance",
                  color_continuous_scale=["#1e3a8a", CYAN], title="Top 15 features · أهم المتغيرات")
    fbar.update_coloraxes(showscale=False)
    st.plotly_chart(plot_layout(fbar, h=480), width="stretch")

    st.markdown("##### How the data was cleaned · كيف تم تنظيف البيانات")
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
with tabs[4]:
    st.markdown("#### Data explorer <span class='ar'>· استكشاف البيانات</span>", unsafe_allow_html=True)
    d = load_train_clean().copy()
    d["Class"] = d[TARGET].map({0: "Legit · سليمة", 1: "Fraud · احتيال"})
    cmap = {"Legit · سليمة": CYAN, "Fraud · احتيال": RED}
    st.caption(f"Training data after cleaning: {len(d)} transactions, {d[TARGET].mean():.1%} fraud.")

    dim = st.radio("Fraud rate by · نسبة الاحتيال حسب", ["City", "Payment_Method", "Merchant_Category",
                                                         "Device_Type"], horizontal=True,
                   format_func=lambda s: s.replace("_", " "))
    rate = (d.groupby(dim)[TARGET].agg(["mean", "size"]).reset_index()
            .rename(columns={"mean": "Fraud rate", "size": "Transactions"})
            .sort_values("Fraud rate", ascending=False))
    rbar = px.bar(rate, x=dim, y="Fraud rate", text="Fraud rate", color="Fraud rate",
                  hover_data=["Transactions"], color_continuous_scale=["#164e63", AMBER, RED])
    rbar.update_traces(texttemplate="%{text:.0%}", textposition="outside")
    rbar.update_yaxes(tickformat=".0%")
    rbar.update_coloraxes(showscale=False)
    rbar.add_hline(y=d[TARGET].mean(), line_dash="dot", line_color=MUTED, annotation_text="overall")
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
        raw = load_raw(str(TRAIN_PATH))
        st.dataframe(raw.sample(25, random_state=7), width="stretch", hide_index=True)

st.markdown(f"<div style='text-align:center;color:#475569;font-size:.8rem;margin-top:24px'>"
            f"Iraq FinTech Fraud Shield · {BEST} · built with Streamlit</div>", unsafe_allow_html=True)
