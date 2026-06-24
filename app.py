# ============================================================
# AI CUSTOMER CHURN PREDICTION PLATFORM  — v4.0
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pickle, os, warnings
from datetime import datetime
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, log_loss,
                             confusion_matrix, roc_curve, precision_recall_curve)
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# ── PAGE CONFIG ─────────────────────────────────────────────
st.set_page_config(page_title="AI Churn Platform", page_icon="🔮",
                   layout="wide", initial_sidebar_state="expanded")

# ── PREMIUM CHART COLOR PALETTE (no red/green) ───────────────
# Churn YES = vibrant violet-pink  |  Churn NO = electric cyan-blue
CHURN_YES = "#A855F7"   # vivid purple
CHURN_NO  = "#38BDF8"   # sky blue
PT = "plotly_dark"
CC = ["#6C63FF","#38BDF8","#F59E0B","#A855F7","#EC4899",
      "#14B8A6","#F97316","#8B5CF6","#06B6D4","#FB923C"]
C  = {
    "primary":   "#6C63FF",
    "secondary": "#A855F7",
    "accent":    "#38BDF8",
    "warn":      "#F59E0B",
    "danger":    "#EC4899",
    "good":      "#14B8A6",
}
FEATURES = ["Age","Gender","Tenure","MonthlyCharges"]

# ── CSS ─────────────────────────────────────────────────────
def inject_css():
    st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

.stApp{
  background:linear-gradient(135deg,#0A0818 0%,#130F2A 45%,#0A1628 100%);
  font-family:'Inter',sans-serif; color:#E8E8F4;
}
#MainMenu,footer,header{visibility:hidden;}

/* ── Sidebar ── */
[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#160D2E 0%,#0C0A1E 100%) !important;
  border-right:1px solid rgba(108,99,255,.28) !important;
}
[data-testid="stSidebar"] *{color:#E8E8F4 !important;}
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stMultiSelect label,
[data-testid="stSidebar"] .stSlider label{color:#C4C2D8 !important; font-size:.82rem !important;}

/* ── Upload area ── */
.upload-prompt{
  background:linear-gradient(135deg,rgba(108,99,255,.12),rgba(168,85,247,.08));
  border:2px dashed rgba(108,99,255,.50);
  border-radius:20px; padding:48px 32px; text-align:center;
  margin:40px auto; max-width:640px;
}
.upload-prompt h2{
  font-family:'Space Grotesk',sans-serif; font-size:1.8rem; font-weight:700;
  color:#A78BFA; margin:12px 0 8px;
}
.upload-prompt p{color:#9A98B8; font-size:.95rem; margin:0;}

/* ── KPI Cards ── */
.kpi-card{
  background:rgba(30,24,60,.85);
  border:1px solid rgba(108,99,255,.32);
  border-radius:16px; padding:22px 16px; text-align:center;
  transition:transform .22s,box-shadow .22s;
  position:relative; overflow:hidden; margin-bottom:10px;
}
.kpi-card::before{
  content:''; position:absolute; top:0; left:0; right:0; height:3px;
  background:linear-gradient(90deg,#6C63FF,#A855F7,#38BDF8);
  border-radius:16px 16px 0 0;
}
.kpi-card:hover{transform:translateY(-5px);box-shadow:0 14px 36px rgba(108,99,255,.30);}
.kpi-icon{font-size:2rem; margin-bottom:6px; display:block;}
.kpi-value{
  font-family:'Space Grotesk',sans-serif; font-size:2rem; font-weight:800;
  color:#A78BFA;
  line-height:1.1;
}
.kpi-label{
  font-size:.76rem; color:#B0AECF; text-transform:uppercase;
  letter-spacing:.09em; margin-top:5px; font-weight:500;
}
.kpi-delta{font-size:.76rem; margin-top:6px; font-weight:600;}
.kpi-delta.up{color:#34D399;} .kpi-delta.down{color:#F87171;}

/* ── Status KPI special ── */
.kpi-status-value{
  font-family:'Space Grotesk',sans-serif; font-size:1.1rem; font-weight:700;
  color:#E8E8F4; line-height:1.4; padding:4px 0;
}

/* ── Section Headers ── */
.sec-hdr{
  font-family:'Space Grotesk',sans-serif; font-size:1.35rem; font-weight:700;
  color:#E8E8F4; margin:28px 0 16px;
  display:flex; align-items:center; gap:10px;
}
.sec-hdr .dot{
  width:10px; height:10px; border-radius:50%;
  background:linear-gradient(135deg,#6C63FF,#A855F7); display:inline-block;
}

/* ── Insight Cards ── */
.insight-card{
  background:rgba(108,99,255,.11);
  border:1px solid rgba(108,99,255,.28);
  border-left:4px solid #6C63FF;
  border-radius:12px; padding:14px 18px; margin:8px 0;
  font-size:.9rem; line-height:1.65; color:#D0CFEA;
}
.rec-card{
  background:rgba(56,189,248,.09);
  border:1px solid rgba(56,189,248,.28);
  border-left:4px solid #38BDF8;
  border-radius:12px; padding:14px 18px; margin:6px 0;
  font-size:.88rem; color:#CCEEFF;
}

/* ── Risk Badges ── */
.risk-low     {background:#0D3D2E;color:#34D399;border:1.5px solid #34D399;padding:7px 20px;border-radius:50px;font-weight:700;font-size:.85rem;}
.risk-medium  {background:#3D2D00;color:#FBBF24;border:1.5px solid #FBBF24;padding:7px 20px;border-radius:50px;font-weight:700;font-size:.85rem;}
.risk-high    {background:#3D1500;color:#FB923C;border:1.5px solid #FB923C;padding:7px 20px;border-radius:50px;font-weight:700;font-size:.85rem;}
.risk-critical{background:#3D0022;color:#F472B6;border:1.5px solid #F472B6;padding:7px 20px;border-radius:50px;font-weight:700;font-size:.85rem;}

/* ── Prediction Box ── */
.pred-box{
  background:rgba(20,15,45,.92);
  border:1px solid rgba(108,99,255,.38);
  border-radius:20px; padding:32px; text-align:center;
}
.pred-yes{
  font-family:'Space Grotesk',sans-serif; font-size:2.6rem; font-weight:800;
  color:#F472B6;
  text-shadow: 0 0 30px rgba(244,114,182,.4);
}
.pred-no{
  font-family:'Space Grotesk',sans-serif; font-size:2.6rem; font-weight:800;
  color:#34D399;
  text-shadow: 0 0 30px rgba(52,211,153,.4);
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"]{
  background:rgba(255,255,255,.04); border-radius:12px; padding:4px; gap:3px;
  border:1px solid rgba(108,99,255,.22);
}
.stTabs [data-baseweb="tab"]{
  border-radius:8px; padding:8px 16px; color:#9A98B8; font-weight:500; font-size:.82rem;
}
.stTabs [aria-selected="true"]{
  background:linear-gradient(135deg,#6C63FF,#8B5CF6) !important; color:white !important;
}

/* ── Buttons ── */
.stButton>button{
  background:linear-gradient(135deg,#6C63FF,#8B5CF6) !important;
  color:white !important; border:none !important; border-radius:10px !important;
  font-weight:600 !important; font-size:.95rem !important;
  transition:all .22s !important;
}
.stButton>button:hover{
  transform:translateY(-2px) !important;
  box-shadow:0 8px 28px rgba(108,99,255,.45) !important;
}

/* ── Footer ── */
.app-footer{
  text-align:center; padding:28px 0 10px; color:#504E72; font-size:.78rem;
  border-top:1px solid rgba(108,99,255,.14); margin-top:40px;
}

/* ── Scrollbar ── */
::-webkit-scrollbar{width:6px;height:6px;}
::-webkit-scrollbar-thumb{background:#6C63FF44;border-radius:10px;}

/* ── Text Input (Search box) ── */
.stTextInput input {
  background:#1A1535 !important;
  color:#E8E8F4 !important;
  border:1px solid rgba(108,99,255,.45) !important;
  border-radius:8px !important;
  font-size:.9rem !important;
  caret-color:#A78BFA !important;
}
.stTextInput input::placeholder { color:#6864A0 !important; opacity:1 !important; }
.stTextInput input:focus {
  border-color:#6C63FF !important;
  box-shadow:0 0 0 2px rgba(108,99,255,.25) !important;
  outline:none !important;
}
.stTextInput label { color:#C4C2D8 !important; font-size:.82rem !important; font-weight:500 !important; }

/* ── Selectbox ── */
.stSelectbox > div > div {
  background:#1A1535 !important;
  border:1px solid rgba(108,99,255,.45) !important;
  border-radius:8px !important;
  color:#E8E8F4 !important;
}
.stSelectbox > div > div > div { color:#E8E8F4 !important; font-size:.9rem !important; }
.stSelectbox label { color:#C4C2D8 !important; font-size:.82rem !important; font-weight:500 !important; }
/* Dropdown popup */
[data-baseweb="popover"],
[data-baseweb="popover"] *,
[data-baseweb="menu"],
[data-baseweb="menu"] * {
  background:#1E1640 !important;
  color:#E8E8F4 !important;
  opacity:1 !important;
  visibility:visible !important;
}
[data-baseweb="popover"] ul,
[data-baseweb="menu"] {
  border:1px solid rgba(108,99,255,.6) !important;
  border-radius:10px !important;
  box-shadow:0 8px 32px rgba(0,0,0,.8) !important;
  padding:4px !important;
}
[data-baseweb="option"] {
  background:#1E1640 !important;
  color:#E8E8F4 !important;
  font-size:.92rem !important;
  font-weight:500 !important;
  padding:10px 16px !important;
  border-radius:6px !important;
  opacity:1 !important;
  visibility:visible !important;
}
[data-baseweb="option"]:hover {
  background:#6C63FF !important;
  color:#ffffff !important;
}
[aria-selected="true"][data-baseweb="option"] {
  background:rgba(108,99,255,.55) !important;
  color:#ffffff !important;
}
/* Force option text li/span/div visible */
[data-baseweb="option"] li,
[data-baseweb="option"] span,
[data-baseweb="option"] div,
[role="option"],
[role="option"] * {
  color:#E8E8F4 !important;
  opacity:1 !important;
  visibility:visible !important;
  font-size:.92rem !important;
  font-weight:500 !important;
}
[role="option"]:hover,
[role="option"]:hover * {
  background:#6C63FF !important;
  color:#ffffff !important;
}
/* Select box selected value text */
[data-baseweb="select"] span,
[data-baseweb="select"] div,
[data-baseweb="select"] input {
  color:#E8E8F4 !important;
  font-size:.92rem !important;
  opacity:1 !important;
}

/* ── File Uploader Box ── */
[data-testid="stFileUploader"] {
  background:#1A1535 !important;
  border:2px dashed rgba(108,99,255,.55) !important;
  border-radius:12px !important;
  padding:8px !important;
}
[data-testid="stFileUploader"] * { color:#E8E8F4 !important; }
[data-testid="stFileUploader"] section {
  background:transparent !important;
  border:none !important;
}
[data-testid="stFileUploader"] button {
  background:rgba(108,99,255,.25) !important;
  color:#A78BFA !important;
  border:1px solid rgba(108,99,255,.5) !important;
  border-radius:8px !important;
}
[data-testid="stFileDropzoneInstructions"] { color:#C4C2D8 !important; }
[data-testid="stFileDropzoneInstructions"] small { color:#8886AA !important; }
[data-testid="stFileUploaderDropzone"] {
  background:#1A1535 !important;
  border:none !important;
}

/* ── Number Input ── */
.stNumberInput input {
  background:#1A1535 !important;
  color:#E8E8F4 !important;
  border:1px solid rgba(108,99,255,.45) !important;
  border-radius:8px !important;
}

/* ── Radio buttons ── */
.stRadio label { color:#C4C2D8 !important; font-size:.88rem !important; }
.stRadio [data-testid="stMarkdownContainer"] p { color:#C4C2D8 !important; }

/* ── Slider ── */
.stSlider label { color:#C4C2D8 !important; font-size:.82rem !important; }
.stSlider [data-testid="stTickBarMin"],
.stSlider [data-testid="stTickBarMax"] { color:#6864A0 !important; }

/* ── Dataframe ── */
[data-testid="stDataFrame"] { border-radius:10px !important; overflow:hidden !important; }

/* ── General input label fix ── */
label[data-testid="stWidgetLabel"] p { color:#C4C2D8 !important; font-size:.82rem !important; }
</style>
""", unsafe_allow_html=True)


# ── LAYOUT HELPERS ───────────────────────────────────────────
def _layout(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E8E8F4", size=12),
        title_font=dict(color="#E8E8F4", size=15, family="Space Grotesk"),
        legend=dict(font=dict(color="#E8E8F4"), bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor="rgba(255,255,255,.07)", zerolinecolor="rgba(255,255,255,.07)"),
        yaxis=dict(gridcolor="rgba(255,255,255,.07)", zerolinecolor="rgba(255,255,255,.07)"),
    )
    return fig

def kpi(icon, value, label, delta=None, up=True, status=False):
    """status=True renders value as plain bright text (for model/prediction status)."""
    val_html = (f'<div class="kpi-status-value">{value}</div>'
                if status else
                f'<div class="kpi-value">{value}</div>')
    d = ""
    if delta:
        cls = "up" if up else "down"
        arr = "▲" if up else "▼"
        d = f'<div class="kpi-delta {cls}">{arr} {delta}</div>'
    st.markdown(
        f'<div class="kpi-card">'
        f'<span class="kpi-icon">{icon}</span>'
        f'{val_html}'
        f'<div class="kpi-label">{label}</div>{d}</div>',
        unsafe_allow_html=True)

def hdr(icon, text):
    st.markdown(
        f'<div class="sec-hdr"><span class="dot"></span>{icon} {text}</div>',
        unsafe_allow_html=True)

# ── CHART HELPERS ────────────────────────────────────────────
def pie(df, col, title):
    c = df[col].value_counts().reset_index(); c.columns=[col,"Count"]
    fig = px.pie(c, names=col, values="Count", title=title,
                 color_discrete_sequence=CC, hole=0.46, template=PT)
    fig.update_traces(textposition="inside", textinfo="percent+label",
                      marker=dict(line=dict(color="#0A0818", width=2)))
    return _layout(fig)

def hist_chart(df, col, title, color):
    fig = px.histogram(df, x=col, title=title, nbins=32, template=PT,
                       color_discrete_sequence=[color], marginal="box")
    return _layout(fig)

def bar_churn(df, col, title):
    g = df.groupby([col,"Churn"]).size().reset_index(name="Count")
    fig = px.bar(g, x=col, y="Count", color="Churn", barmode="group",
                 title=title, template=PT,
                 color_discrete_map={"Yes": CHURN_YES, "No": CHURN_NO})
    return _layout(fig)

def box_churn(df, col, title):
    fig = px.box(df, x="Churn", y=col, color="Churn", title=title, template=PT,
                 color_discrete_map={"Yes": CHURN_YES, "No": CHURN_NO})
    fig.update_layout(showlegend=False)
    return _layout(fig)


# ── DATA / MODEL LOADERS ─────────────────────────────────────
def parse_upload(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    if "InternetService" in df.columns:
        df["InternetService"] = df["InternetService"].fillna("Unknown")
    return df

@st.cache_resource(show_spinner=False)
def load_model_scaler():
    base = os.path.dirname(os.path.abspath(__file__))
    model = scaler = None
    for n in ["best_model.pkl","customer_churn_model.pkl","model.pkl"]:
        p = os.path.join(base, n)
        if os.path.exists(p):
            with open(p,"rb") as f: model = pickle.load(f)
            break
    for n in ["scaler_.pkl","scaler.pkl","customer_churn_scaler.pkl"]:
        p = os.path.join(base, n)
        if os.path.exists(p):
            with open(p,"rb") as f: scaler = pickle.load(f)
            break
    return model, scaler

def prepare_X(df):
    X = df[FEATURES].copy()
    X["Gender"] = X["Gender"].apply(lambda v: 1 if str(v).strip()=="Female" else 0)
    return X

@st.cache_resource(show_spinner=False)
def train_fallback(_h, df):
    X = prepare_X(df)
    y = df["Churn"].apply(lambda v: 1 if str(v).strip()=="Yes" else 0)
    sc = StandardScaler()
    m  = RandomForestClassifier(n_estimators=100, random_state=42)
    m.fit(sc.fit_transform(X), y)
    return m, sc


# ── UPLOAD GATE SCREEN ───────────────────────────────────────
def show_upload_gate():
    """Shown before any dataset is loaded. Forces upload first."""
    st.markdown("""
<div style="display:flex;align-items:center;justify-content:center;min-height:60vh;">
<div class="upload-prompt">
  <div style="font-size:3.5rem;margin-bottom:8px">🔮</div>
  <h2>AI Churn Prediction Platform</h2>
  <p>Upload your customer dataset to launch the full analytics dashboard.<br>
  Drag &amp; drop a CSV file in the sidebar to get started.</p>
  <div style="margin-top:24px;padding:12px 20px;background:rgba(108,99,255,.15);
              border-radius:10px;font-size:.82rem;color:#9A98B8">
    📋 Required columns: <strong style="color:#A78BFA">Age, Gender, Tenure, MonthlyCharges, Churn</strong><br>
    Optional: ContractType, InternetService, TechSupport, TotalCharges
  </div>
</div>
</div>
""", unsafe_allow_html=True)


# ── SIDEBAR ──────────────────────────────────────────────────
def build_sidebar():
    with st.sidebar:
        st.markdown("""
<div style="text-align:center;padding:18px 0 10px">
  <div style="font-size:2.6rem">🔮</div>
  <div style="font-family:'Space Grotesk',sans-serif;font-size:1.1rem;font-weight:700;color:#A78BFA;">
    ChurnAI Platform
  </div>
  <div style="font-size:.7rem;color:#6864A0;margin-top:3px;">Enterprise Analytics v4.0</div>
</div>
<hr style="border-color:rgba(108,99,255,.22);margin:10px 0">""", unsafe_allow_html=True)

        # ─── CSV Upload ───
        st.markdown("### 📁 Upload Dataset")
        uploaded = st.file_uploader(
            "Drag & drop your CSV here",
            type=["csv"],
            help="Upload customer churn dataset — app detects columns automatically",
            label_visibility="visible"
        )

        if uploaded is not None:
            try:
                new_df = parse_upload(uploaded)
                st.session_state["df"]          = new_df
                st.session_state["upload_name"] = uploaded.name
                st.session_state["data_ready"]  = True
                st.success(f"✅ **{uploaded.name}** loaded  ({len(new_df):,} rows)")
            except Exception as e:
                st.error(f"❌ Error reading file: {e}")

        if st.session_state.get("data_ready"):
            nm = st.session_state.get("upload_name","dataset")
            st.markdown(f'<div style="font-size:.75rem;color:#34D399;margin-bottom:4px">📂 Active: {nm}</div>',
                        unsafe_allow_html=True)

        # ─── Filters (only if data loaded) ───
        if not st.session_state.get("data_ready"):
            st.markdown('<div style="font-size:.8rem;color:#6864A0;text-align:center;margin-top:20px">Upload a CSV to enable filters.</div>',
                        unsafe_allow_html=True)
            st.markdown('<div style="font-size:.7rem;color:#4A4768;text-align:center;margin-top:40px">🔒 Data processed locally<br>⚡ Streamlit · Plotly · Scikit-Learn</div>',
                        unsafe_allow_html=True)
            return None

        df = st.session_state["df"]
        st.markdown("---")
        st.markdown("### 🔧 Filters")

        churn_opts    = sorted(df["Churn"].dropna().unique().tolist())                                            if "Churn" in df.columns else []
        contract_opts = sorted(df["ContractType"].dropna().unique().tolist())                                     if "ContractType" in df.columns else []
        internet_opts = sorted(df["InternetService"].dropna().unique().tolist())                                  if "InternetService" in df.columns else []

        churn_f    = st.multiselect("Churn Status",     churn_opts,    default=churn_opts,    key="f_churn")
        contract_f = st.multiselect("Contract Type",    contract_opts, default=contract_opts, key="f_contract")
        internet_f = st.multiselect("Internet Service", internet_opts, default=internet_opts, key="f_internet")

        t_min = int(df["Tenure"].min())        if "Tenure" in df.columns else 0
        t_max = max(int(df["Tenure"].max()),t_min+1) if "Tenure" in df.columns else 100
        c_min = float(df["MonthlyCharges"].min())     if "MonthlyCharges" in df.columns else 0.0
        c_max = max(float(df["MonthlyCharges"].max()),c_min+1) if "MonthlyCharges" in df.columns else 200.0

        tenure_r = st.slider("Tenure (months)", t_min, t_max, (t_min, t_max), key="f_tenure")
        charge_r = st.slider("Monthly Charges ($)", c_min, c_max, (c_min, c_max), key="f_charge")

        st.markdown("---")
        st.markdown('<div style="font-size:.7rem;color:#4A4768;text-align:center">🔒 Data processed locally<br>⚡ Streamlit · Plotly · Scikit-Learn</div>',
                    unsafe_allow_html=True)

    # Apply filters
    fdf = df.copy()
    if churn_f    and "Churn"          in fdf.columns: fdf = fdf[fdf["Churn"].isin(churn_f)]
    if contract_f and "ContractType"   in fdf.columns: fdf = fdf[fdf["ContractType"].isin(contract_f)]
    if internet_f and "InternetService" in fdf.columns: fdf = fdf[fdf["InternetService"].isin(internet_f)]
    if "Tenure"         in fdf.columns: fdf = fdf[fdf["Tenure"].between(*tenure_r)]
    if "MonthlyCharges" in fdf.columns: fdf = fdf[fdf["MonthlyCharges"].between(*charge_r)]
    return fdf if len(fdf) > 0 else df


# ════════════════════════════════════════════════════════════
# TAB 1 — EXECUTIVE DASHBOARD
# ════════════════════════════════════════════════════════════
def tab_executive(df, model_status):
    st.markdown("""
<div style="padding:22px 0 4px;text-align:center">
  <h1 style="font-family:'Space Grotesk',sans-serif;font-size:2.4rem;font-weight:800;
             color:#A78BFA;margin:0">
    🔮 AI Customer Churn Prediction Platform
  </h1>
  <p style="color:#9A98B8;font-size:.95rem;margin-top:6px">
    Advanced Customer Retention &amp; Churn Analytics Dashboard
  </p>
</div>""", unsafe_allow_html=True)

    churned = df[df["Churn"]=="Yes"] if "Churn" in df.columns else df.iloc[:0]
    active  = df[df["Churn"]=="No"]  if "Churn" in df.columns else df.iloc[:0]
    n = max(len(df),1)
    churn_rate = len(churned)/n*100
    retention  = 100-churn_rate
    avg_charge = df["MonthlyCharges"].mean() if "MonthlyCharges" in df.columns else 0
    avg_tenure = df["Tenure"].mean()         if "Tenure" in df.columns else 0
    avg_ltv    = df["TotalCharges"].mean()   if "TotalCharges"   in df.columns else 0

    hdr("📊","Key Performance Indicators")
    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi("👥", f"{len(df):,}",       "Total Customers")
    with c2: kpi("✅", f"{len(active):,}",   "Active Customers",   delta="Retained", up=True)
    with c3: kpi("⚠️", f"{len(churned):,}",  "Churned Customers",  delta=f"{churn_rate:.1f}%", up=False)
    with c4: kpi("📉", f"{churn_rate:.1f}%", "Churn Rate",         up=False)

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    c5,c6,c7,c8 = st.columns(4)
    with c5: kpi("💚", f"{retention:.1f}%",   "Retention Rate",    up=True)
    with c6: kpi("💰", f"${avg_charge:.0f}",  "Avg Monthly Charges")
    with c7: kpi("📅", f"{avg_tenure:.0f}mo", "Avg Tenure")
    with c8: kpi("💎", f"${avg_ltv:.0f}",     "Avg Customer LTV")

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    c9,c10 = st.columns(2)
    with c9:  kpi("🤖", model_status,    "Model Status",      status=True)
    with c10: kpi("🔮", "✅ Ready",       "Prediction Engine", status=True)

    st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
    hdr("📈","Executive Overview")

    col1,col2 = st.columns(2)
    with col1:
        st.plotly_chart(pie(df,"Churn","Customer Churn Distribution"),
                        use_container_width=True, key="exec_pie_churn")
    with col2:
        if "ContractType" in df.columns:
            st.plotly_chart(bar_churn(df,"ContractType","Churn by Contract Type"),
                            use_container_width=True, key="exec_bar_contract")

    col3,col4 = st.columns(2)
    with col3:
        if "MonthlyCharges" in df.columns:
            fig = px.violin(df, x="Churn", y="MonthlyCharges", color="Churn",
                            title="Monthly Charges by Churn Status", template=PT, box=True,
                            color_discrete_map={"Yes":CHURN_YES,"No":CHURN_NO}, points="outliers")
            fig.update_layout(showlegend=False)
            st.plotly_chart(_layout(fig), use_container_width=True, key="exec_violin")
    with col4:
        if "InternetService" in df.columns:
            st.plotly_chart(bar_churn(df,"InternetService","Churn by Internet Service"),
                            use_container_width=True, key="exec_bar_internet")

    hdr("💡","Executive Insights")
    for ins in [
        "📌 Month-to-Month contract customers drive the majority of churn — annual plan discounts significantly reduce attrition.",
        f"📌 Churn rate of <strong>{churn_rate:.1f}%</strong> indicates {'<span style=\"color:#F472B6\">critical retention risk</span>' if churn_rate>40 else 'moderate risk'} — targeted intervention required.",
        "📌 Fiber Optic customers show elevated churn — service quality or pricing review recommended.",
        f"📌 Average customer LTV is <strong>${avg_ltv:.0f}</strong> — protecting high-LTV segments is the top strategic priority.",
    ]:
        st.markdown(f'<div class="insight-card">{ins}</div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# TAB 2 — DATASET ANALYTICS
# ════════════════════════════════════════════════════════════
def tab_dataset(df):
    hdr("📂","Dataset Analytics")
    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi("📋", f"{df.shape[0]:,}",              "Total Rows")
    with c2: kpi("🗂️", str(df.shape[1]),                "Total Columns")
    with c3: kpi("❓", str(df.isnull().sum().sum()),     "Missing Values")
    with c4: kpi("🔁", str(df.duplicated().sum()),       "Duplicate Rows")

    st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
    col1,col2 = st.columns(2)
    with col1:
        hdr("📊","Column Info")
        info = pd.DataFrame({
            "Column":   df.columns,
            "Type":     df.dtypes.astype(str).values,
            "Non-Null": df.notnull().sum().values,
            "Null":     df.isnull().sum().values,
            "Unique":   df.nunique().values,
        })
        st.dataframe(info, use_container_width=True, hide_index=True)
    with col2:
        hdr("📈","Statistical Summary")
        st.dataframe(df.describe().round(2), use_container_width=True)

    hdr("🔍","Interactive Data Viewer")
    sc,fc,oc = st.columns([2,2,2])
    with sc: srch = st.text_input("🔎 Search rows", placeholder="Type to filter...", key="ds_search")
    with fc:
        c_opts = ["All"] + sorted(df["Churn"].dropna().unique().tolist()) if "Churn" in df.columns else ["All"]
        cf = st.selectbox("Churn Filter", c_opts, key="ds_churnf")
    with oc: sb = st.selectbox("Sort By", df.columns.tolist(), key="ds_sort")

    vdf = df.copy()
    if srch:
        vdf = vdf[vdf.astype(str).apply(lambda col: col.str.contains(srch, case=False)).any(axis=1)]
    if cf != "All" and "Churn" in vdf.columns: vdf = vdf[vdf["Churn"]==cf]
    vdf = vdf.sort_values(sb)
    st.dataframe(vdf, use_container_width=True, height=360)
    st.download_button("⬇️ Download Filtered CSV", vdf.to_csv(index=False).encode(),
                       "filtered_data.csv", "text/csv", key="dl_filtered")


# ════════════════════════════════════════════════════════════
# TAB 3 — VISUALIZATIONS
# ════════════════════════════════════════════════════════════
def tab_visualizations(df):
    hdr("📊","Distribution Charts")
    c1,c2 = st.columns(2)
    with c1:
        if "Gender" in df.columns:
            st.plotly_chart(pie(df,"Gender","Gender Distribution"),
                            use_container_width=True, key="v_pie_gender")
    with c2:
        if "ContractType" in df.columns:
            st.plotly_chart(pie(df,"ContractType","Contract Type Distribution"),
                            use_container_width=True, key="v_pie_contract")

    c3,c4 = st.columns(2)
    with c3:
        if "Age" in df.columns:
            st.plotly_chart(hist_chart(df,"Age","Age Distribution",C["primary"]),
                            use_container_width=True, key="v_hist_age")
    with c4:
        if "Tenure" in df.columns:
            st.plotly_chart(hist_chart(df,"Tenure","Tenure Distribution",C["accent"]),
                            use_container_width=True, key="v_hist_tenure")

    c5,c6 = st.columns(2)
    with c5:
        if "MonthlyCharges" in df.columns:
            st.plotly_chart(hist_chart(df,"MonthlyCharges","Monthly Charges Distribution",C["secondary"]),
                            use_container_width=True, key="v_hist_monthly")
    with c6:
        if "TotalCharges" in df.columns:
            st.plotly_chart(hist_chart(df,"TotalCharges","Total Charges Distribution",C["warn"]),
                            use_container_width=True, key="v_hist_total")

    c7,c8 = st.columns(2)
    with c7:
        if "InternetService" in df.columns:
            st.plotly_chart(pie(df,"InternetService","Internet Service Distribution"),
                            use_container_width=True, key="v_pie_internet")
    with c8:
        if "TechSupport" in df.columns:
            st.plotly_chart(pie(df,"TechSupport","Tech Support Distribution"),
                            use_container_width=True, key="v_pie_tech")

    hdr("⚠️","Churn Analysis Charts")
    c9,c10 = st.columns(2)
    with c9:
        if "Gender" in df.columns:
            st.plotly_chart(bar_churn(df,"Gender","Churn by Gender"),
                            use_container_width=True, key="v_bar_gender")
    with c10:
        if "ContractType" in df.columns:
            st.plotly_chart(bar_churn(df,"ContractType","Churn by Contract Type"),
                            use_container_width=True, key="v_bar_contract")

    c11,c12 = st.columns(2)
    with c11:
        if "InternetService" in df.columns:
            st.plotly_chart(bar_churn(df,"InternetService","Churn by Internet Service"),
                            use_container_width=True, key="v_bar_internet")
    with c12:
        if "TechSupport" in df.columns:
            st.plotly_chart(bar_churn(df,"TechSupport","Churn by Tech Support"),
                            use_container_width=True, key="v_bar_tech")

    hdr("📦","Numeric vs Churn")
    c13,c14,c15 = st.columns(3)
    with c13:
        if "MonthlyCharges" in df.columns:
            st.plotly_chart(box_churn(df,"MonthlyCharges","Monthly Charges vs Churn"),
                            use_container_width=True, key="v_box_monthly")
    with c14:
        if "Tenure" in df.columns:
            st.plotly_chart(box_churn(df,"Tenure","Tenure vs Churn"),
                            use_container_width=True, key="v_box_tenure")
    with c15:
        if "TotalCharges" in df.columns:
            st.plotly_chart(box_churn(df,"TotalCharges","Total Charges vs Churn"),
                            use_container_width=True, key="v_box_total")

    hdr("🔵","Customer Segmentation")
    if all(c in df.columns for c in ["Tenure","MonthlyCharges","TotalCharges","Churn"]):
        fig = px.scatter(df, x="Tenure", y="MonthlyCharges", color="Churn",
                         size="TotalCharges", opacity=0.72, template=PT,
                         color_discrete_map={"Yes":CHURN_YES,"No":CHURN_NO},
                         title="Segmentation — Tenure vs Monthly Charges",
                         hover_data=[c for c in ["Age","ContractType","InternetService"] if c in df.columns])
        st.plotly_chart(_layout(fig), use_container_width=True, key="v_scatter")

    hdr("🌡️","Correlation Heatmap")
    enc = df.copy()
    if "Gender" in enc.columns: enc["Gender_enc"] = (enc["Gender"]=="Female").astype(int)
    if "Churn"  in enc.columns: enc["Churn_enc"]  = (enc["Churn"]=="Yes").astype(int)
    nc = [c for c in ["Age","Tenure","MonthlyCharges","TotalCharges","Churn_enc","Gender_enc"] if c in enc.columns]
    if len(nc)>=2:
        fig = px.imshow(enc[nc].corr().round(3), text_auto=True, template=PT,
                        color_continuous_scale=[[0,"#38BDF8"],[0.5,"#1A1830"],[1,"#A855F7"]],
                        title="Feature Correlation Matrix", aspect="auto")
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#E8E8F4"),
                          title_font=dict(color="#E8E8F4",size=15,family="Space Grotesk"))
        st.plotly_chart(fig, use_container_width=True, key="v_heatmap")


# ════════════════════════════════════════════════════════════
# TAB 4 — BUSINESS INSIGHTS
# ════════════════════════════════════════════════════════════
def tab_business_insights(df):
    hdr("💼","Business Insights")

    if "ContractType" in df.columns and "Churn" in df.columns:
        cr = (df.groupby("ContractType")["Churn"]
                .apply(lambda x:(x=="Yes").sum()/max(len(x),1)*100)
                .reset_index())
        cr.columns=["ContractType","ChurnRate"]
        fig = px.bar(cr, x="ContractType", y="ChurnRate", text_auto=".1f",
                     title="Churn Rate % by Contract Type", template=PT,
                     color="ChurnRate",
                     color_continuous_scale=[[0,"#38BDF8"],[0.5,"#F59E0B"],[1,"#A855F7"]])
        st.plotly_chart(_layout(fig), use_container_width=True, key="bi_contract")

    st.markdown('<div class="insight-card">📌 <strong>Contract Insight:</strong> Month-to-Month customers churn significantly more. Offer 2 free months to switch to annual plans — this single action reduces churn by up to 40%.</div>',
                unsafe_allow_html=True)

    c1,c2 = st.columns(2)
    with c1:
        if "Tenure" in df.columns and "Churn" in df.columns:
            t = df.groupby("Churn")["Tenure"].mean().reset_index()
            fig = px.bar(t, x="Churn", y="Tenure", color="Churn",
                         title="Avg Tenure by Churn Status", template=PT,
                         color_discrete_map={"Yes":CHURN_YES,"No":CHURN_NO})
            st.plotly_chart(_layout(fig), use_container_width=True, key="bi_tenure")
    with c2:
        if "MonthlyCharges" in df.columns and "Churn" in df.columns:
            mc = df.groupby("Churn")["MonthlyCharges"].mean().reset_index()
            fig = px.bar(mc, x="Churn", y="MonthlyCharges", color="Churn",
                         title="Avg Monthly Charges by Churn Status", template=PT,
                         color_discrete_map={"Yes":CHURN_YES,"No":CHURN_NO})
            st.plotly_chart(_layout(fig), use_container_width=True, key="bi_charges")

    if all(c in df.columns for c in ["Tenure","ContractType","Churn"]):
        df2 = df.copy()
        df2["TenureBucket"] = pd.cut(df2["Tenure"],
                                      bins=[0,6,12,24,48,500],
                                      labels=["0-6mo","6-12mo","1-2yr","2-4yr","4yr+"],
                                      include_lowest=True)
        pivot = (df2.groupby(["TenureBucket","ContractType"])["Churn"]
                 .apply(lambda x:(x=="Yes").sum()/max(len(x),1)*100)
                 .unstack(fill_value=0).round(1))
        fig = px.imshow(pivot, text_auto=True, aspect="auto",
                        color_continuous_scale=[[0,"#0A1628"],[0.4,"#6C63FF"],[1,"#F472B6"]],
                        title="Churn Rate Heatmap: Tenure Bucket × Contract Type (%)",
                        template=PT)
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#E8E8F4"),
                          title_font=dict(color="#E8E8F4",size=15,family="Space Grotesk"))
        st.plotly_chart(fig, use_container_width=True, key="bi_heatmap")

    for ins in [
        "📌 <strong>Tenure:</strong> Customers who churn have much shorter average tenure. The first 6 months is the highest-risk window — a structured 90-day onboarding programme reduces early churn by 30–40%.",
        "📌 <strong>Charges:</strong> Churned customers pay higher average monthly bills. Price sensitivity is a key driver — personalised billing reviews and loyalty credits re-anchor perceived value before customers leave.",
    ]:
        st.markdown(f'<div class="insight-card">{ins}</div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# TAB 5 — MODEL PERFORMANCE
# ════════════════════════════════════════════════════════════
def tab_model_performance(df, model, scaler):
    hdr("🤖","Model Performance Evaluation")

    if model is None:
        st.warning("⚠️ No model loaded. Place best_model.pkl in the app folder and restart.")
        return
    miss = [c for c in FEATURES if c not in df.columns]
    if miss or "Churn" not in df.columns:
        st.warning(f"⚠️ Dataset missing columns: {miss + (['Churn'] if 'Churn' not in df.columns else [])}")
        return

    X  = prepare_X(df)
    y  = df["Churn"].apply(lambda v: 1 if str(v).strip()=="Yes" else 0)
    Xtr,Xte,ytr,yte = train_test_split(X, y, test_size=0.2, random_state=42)

    if scaler:
        Xte_sc = scaler.transform(Xte)
    else:
        sc2    = StandardScaler().fit(Xtr)
        Xte_sc = sc2.transform(Xte)

    yp    = model.predict(Xte_sc)
    yprob = model.predict_proba(Xte_sc)[:,1]

    acc  = accuracy_score(yte, yp)
    prec = precision_score(yte, yp, zero_division=0)
    rec  = recall_score(yte, yp, zero_division=0)
    f1   = f1_score(yte, yp, zero_division=0)
    roc  = roc_auc_score(yte, yprob)
    ll   = log_loss(yte, yprob)

    c1,c2,c3,c4,c5,c6 = st.columns(6)
    with c1: kpi("🎯", f"{acc:.1%}",  "Accuracy")
    with c2: kpi("🎖️", f"{prec:.1%}", "Precision")
    with c3: kpi("🔍", f"{rec:.1%}",  "Recall")
    with c4: kpi("⚖️", f"{f1:.1%}",   "F1 Score")
    with c5: kpi("📐", f"{roc:.1%}",  "ROC-AUC")
    with c6: kpi("📉", f"{ll:.3f}",   "Log Loss")

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    # ─── CONFUSION MATRIX — premium styling ───
    c1,c2 = st.columns(2)
    with c1:
        cm = confusion_matrix(yte, yp)
        tn, fp, fn, tp = cm.ravel()
        # Rich annotated heatmap
        z_text = [[f"TN\n{tn}\nTrue Negative", f"FP\n{fp}\nFalse Positive"],
                  [f"FN\n{fn}\nFalse Negative", f"TP\n{tp}\nTrue Positive"]]
        fig = go.Figure(go.Heatmap(
            z=cm,
            x=["Predicted: No Churn","Predicted: Churn"],
            y=["Actual: No Churn","Actual: Churn"],
            text=z_text,
            texttemplate="%{text}",
            textfont=dict(size=13, color="white", family="Space Grotesk"),
            colorscale=[[0,"#0E1A3A"],[0.35,"#2E1B6E"],[0.65,"#6C3DC7"],[1,"#A855F7"]],
            showscale=True,
            colorbar=dict(tickfont=dict(color="#E8E8F4"), title=dict(text="Count",font=dict(color="#E8E8F4")))
        ))
        fig.update_layout(
            title=dict(text="Confusion Matrix", font=dict(size=15,color="#E8E8F4",family="Space Grotesk")),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#E8E8F4", size=12),
            xaxis=dict(side="bottom", tickfont=dict(color="#B0AECF",size=11)),
            yaxis=dict(tickfont=dict(color="#B0AECF",size=11), autorange="reversed"),
            margin=dict(l=20,r=20,t=50,b=20), height=340,
        )
        st.plotly_chart(fig, use_container_width=True, key="mp_cm")

    with c2:
        fpr, tpr, _ = roc_curve(yte, yprob)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fpr, y=tpr, name=f"ROC (AUC={roc:.3f})",
                                  line=dict(color=C["primary"],width=3),
                                  fill="tozeroy", fillcolor="rgba(108,99,255,.12)"))
        fig.add_trace(go.Scatter(x=[0,1],y=[0,1],name="Random",
                                  line=dict(color="#504E72",dash="dash")))
        fig.update_layout(title="ROC Curve", template=PT,
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font=dict(color="#E8E8F4"), title_font=dict(color="#E8E8F4",size=15,family="Space Grotesk"),
                          xaxis=dict(title="False Positive Rate",gridcolor="rgba(255,255,255,.07)"),
                          yaxis=dict(title="True Positive Rate",gridcolor="rgba(255,255,255,.07)"))
        st.plotly_chart(fig, use_container_width=True, key="mp_roc")

    c3,c4 = st.columns(2)
    with c3:
        precs, recs, _ = precision_recall_curve(yte, yprob)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=recs, y=precs, name="PR Curve",
                                  line=dict(color=C["secondary"],width=3),
                                  fill="tozeroy", fillcolor="rgba(168,85,247,.10)"))
        fig.update_layout(title="Precision-Recall Curve", template=PT,
                          paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                          font=dict(color="#E8E8F4"), title_font=dict(color="#E8E8F4",size=15,family="Space Grotesk"),
                          xaxis=dict(title="Recall",gridcolor="rgba(255,255,255,.07)"),
                          yaxis=dict(title="Precision",gridcolor="rgba(255,255,255,.07)"))
        st.plotly_chart(fig, use_container_width=True, key="mp_pr")
    with c4:
        fig = px.histogram(x=yprob, color=yte.astype(str), template=PT, nbins=30,
                           barmode="overlay", title="Probability Distribution",
                           color_discrete_map={"0":CHURN_NO,"1":CHURN_YES},
                           labels={"x":"Churn Probability","color":"Actual"})
        st.plotly_chart(_layout(fig), use_container_width=True, key="mp_prob")

    if hasattr(model,"feature_importances_"):
        hdr("🏆","Feature Importance")
        fi = pd.DataFrame({"Feature":FEATURES,"Importance":model.feature_importances_}
                         ).sort_values("Importance",ascending=True)
        fig = px.bar(fi, x="Importance", y="Feature", orientation="h",
                     title="Feature Importance Ranking", template=PT,
                     color="Importance",
                     color_continuous_scale=[[0,"#38BDF8"],[0.5,"#6C63FF"],[1,"#A855F7"]])
        st.plotly_chart(_layout(fig), use_container_width=True, key="mp_fi")

    hdr("📈","Cumulative Gain Chart")
    idx   = np.argsort(-yprob)
    gains = np.cumsum(yte.values[idx]) / max(yte.sum(),1)
    pcts  = np.arange(1,len(gains)+1)/len(gains)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pcts*100, y=gains*100, name="Model Gain",
                              line=dict(color=C["primary"],width=3),
                              fill="tozeroy", fillcolor="rgba(108,99,255,.12)"))
    fig.add_trace(go.Scatter(x=[0,100],y=[0,100],name="Baseline",
                              line=dict(color="#504E72",dash="dash")))
    fig.update_layout(title="Cumulative Gain Chart", template=PT,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#E8E8F4"), title_font=dict(color="#E8E8F4",size=15,family="Space Grotesk"),
                      xaxis=dict(title="% Customers Contacted",gridcolor="rgba(255,255,255,.07)"),
                      yaxis=dict(title="% Churners Captured",gridcolor="rgba(255,255,255,.07)"))
    st.plotly_chart(fig, use_container_width=True, key="mp_gain")


# ════════════════════════════════════════════════════════════
# TAB 6 — PREDICTION CENTER
# ════════════════════════════════════════════════════════════
def tab_prediction(df, model, scaler):
    hdr("🔮","Prediction Center")
    st.markdown('<div class="insight-card">ℹ️ Enter customer details → AI predicts churn probability → risk category + personalised retention plan.</div>',
                unsafe_allow_html=True)
    if model is None:
        st.error("❌ No model found. Place best_model.pkl in the app folder and restart.")
        return

    c1,c2 = st.columns(2)
    with c1:
        age    = st.slider("🎂 Customer Age",        18,90,40,    key="p_age")
        tenure = st.slider("📅 Tenure (months)",      0,130,12,   key="p_tenure")
    with c2:
        gender  = st.radio("👤 Gender",["Male","Female"],horizontal=True,key="p_gender")
        monthly = st.slider("💰 Monthly Charges ($)",20.0,130.0,65.0,0.5,key="p_monthly")

    st.markdown("---")
    ca,cb,cc = st.columns(3)
    with ca: contract = st.selectbox("📝 Contract Type", ["Month-to-Month","One-Year","Two-Year"],key="p_contract")
    with cb: internet = st.selectbox("🌐 Internet Service",["Fiber Optic","DSL","No"],            key="p_internet")
    with cc: tech     = st.selectbox("🛠️ Tech Support",  ["Yes","No"],                            key="p_tech")

    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    if st.button("🔮  PREDICT CUSTOMER CHURN", use_container_width=True):
        inp = np.array([[age, 1 if gender=="Female" else 0, tenure, monthly]])
        if scaler:
            inp_sc = scaler.transform(inp)
        else:
            sc2 = StandardScaler().fit(prepare_X(df))
            inp_sc = sc2.transform(inp)

        prob       = model.predict_proba(inp_sc)[0][1]
        prediction = "Yes" if prob>=0.5 else "No"

        if prob<0.25:   rl,rc,ri="Low Risk",    "risk-low",     "🟢"
        elif prob<0.50: rl,rc,ri="Medium Risk",  "risk-medium",  "🟡"
        elif prob<0.75: rl,rc,ri="High Risk",    "risk-high",    "🟠"
        else:           rl,rc,ri="Critical Risk","risk-critical","🔴"

        pclass = "pred-yes" if prediction=="Yes" else "pred-no"
        plabel = "⚠️  WILL CHURN" if prediction=="Yes" else "✅  WILL STAY"
        pcolor = "#F472B6" if prob>=0.5 else "#34D399"

        st.markdown(f"""
<div class="pred-box">
  <div style="font-size:.82rem;color:#9A98B8;text-transform:uppercase;letter-spacing:.14em;margin-bottom:8px">Churn Prediction</div>
  <div class="{pclass}">{plabel}</div>
  <div style="font-size:1rem;color:#C0BFE0;margin:14px 0">
    Churn Probability:
    <strong style="color:{pcolor};font-size:1.5rem;font-family:'Space Grotesk',sans-serif;">{prob:.1%}</strong>
  </div>
  <span class="{rc}">{ri} {rl}</span>
</div>""", unsafe_allow_html=True)

        # Gauge
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        bar_color = "#F472B6" if prob>=0.5 else "#34D399"
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob*100,
            number={"suffix":"%","font":{"size":40,"color":"#E8E8F4","family":"Space Grotesk"}},
            gauge={
                "axis":{"range":[0,100],"tickcolor":"#9A98B8","tickfont":{"color":"#9A98B8"}},
                "bar":{"color":bar_color,"thickness":0.28},
                "bgcolor":"rgba(255,255,255,.03)", "borderwidth":0,
                "steps":[
                    {"range":[0,25], "color":"rgba(52,211,153,.12)"},
                    {"range":[25,50],"color":"rgba(251,191,36,.09)"},
                    {"range":[50,75],"color":"rgba(251,146,60,.12)"},
                    {"range":[75,100],"color":"rgba(244,114,182,.15)"},
                ],
                "threshold":{"line":{"color":"white","width":2},"value":50},
            },
            title={"text":"Churn Probability Score","font":{"color":"#9A98B8","size":13}},
        ))
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=270, font=dict(color="#E8E8F4"))
        st.plotly_chart(fig, use_container_width=True, key="p_gauge")

        hdr("🧠","Why this prediction?")
        factors=[]
        if prediction=="Yes":
            if tenure<12:          factors.append(f"Short tenure ({tenure}mo) — highest early-exit risk window")
            if monthly>80:         factors.append(f"High monthly charges (${monthly:.0f}) — price sensitivity elevated")
            if contract=="Month-to-Month": factors.append("Month-to-Month contract — no lock-in, easy to leave")
            if internet=="Fiber Optic":    factors.append("Fiber Optic — high expectations & price sensitivity")
            if tech=="No":         factors.append("No Tech Support — unresolved issues accelerate churn")
        else:
            if tenure>=24:         factors.append(f"Long tenure ({tenure}mo) — deeply embedded in service")
            if monthly<=60:        factors.append(f"Competitive charges (${monthly:.0f}) — good perceived value")
            if contract!="Month-to-Month": factors.append(f"{contract} contract — commitment anchors retention")

        exp = f"Churn probability: <strong>{prob:.1%}</strong>. "
        if factors: exp += "Key drivers: " + "; ".join(factors) + "."
        st.markdown(f'<div class="insight-card">{exp}</div>', unsafe_allow_html=True)

        hdr("💡","Retention Recommendations")
        recs = (["🎁 Personalised 20% loyalty discount for next 3 months.",
                 "📞 Proactive outreach call from retention specialist within 24 hrs.",
                 f"📜 Propose bundled {'annual' if contract=='Month-to-Month' else '2-year'} plan with free perks.",
                 "📱 Enrol in VIP programme — priority support + exclusive benefits.",
                 "💬 Personalised satisfaction survey to identify pain points.",
                 "🏆 Loyalty reward points programme to increase stickiness."]
                if prediction=="Yes" else
                ["✅ Customer satisfied — schedule 6-month value check-in.",
                 "🎖️ Enrol in long-term loyalty tier to deepen engagement.",
                 "📣 Invite to beta features programme — increase product investment.",
                 "💳 Referral bonus — convert loyal customer into brand advocate."])
        for r in recs:
            st.markdown(f'<div class="rec-card">{r}</div>', unsafe_allow_html=True)

        if "pred_history" not in st.session_state: st.session_state["pred_history"]=[]
        st.session_state["pred_history"].append({
            "Timestamp":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Age":age,"Gender":gender,"Tenure":tenure,"MonthlyCharges":monthly,
            "Contract":contract,"Internet":internet,"TechSupport":tech,
            "Prediction":prediction,"Probability":f"{prob:.1%}","Risk":rl,
        })
        st.success("✅ Saved to prediction history (Reports tab).")


# ════════════════════════════════════════════════════════════
# TAB 7 — RETENTION STRATEGIES
# ════════════════════════════════════════════════════════════
def tab_retention():
    hdr("🎯","Retention Strategies & Playbook")
    st.markdown('<div class="insight-card">Enterprise retention strategies ranked by expected churn-reduction impact and implementation ease.</div>',
                unsafe_allow_html=True)
    for icon,title,desc in [
        ("🚀","Early Onboarding Programme","60% of churn happens in first 90 days. Structured welcome calls, weekly value touchpoints and milestone rewards reduce early churn by 30–40%."),
        ("💳","Personalised Loyalty Incentives","Dynamic discounts based on risk score: 10% for medium, 20% for high, free upgrade for critical-risk. Maximum ROI per retention dollar."),
        ("📞","Proactive Retention Outreach","AI-triggered contact when churn score exceeds 0.65. Human touch at the right moment recovers 25–35% of at-risk customers."),
        ("📜","Contract Upgrade Campaigns","Month-to-Month customers churn 3× more. Offer annual plan with 2 free months to shift commitment cycles."),
        ("🌐","Service Quality Improvement","Fiber Optic segment shows elevated churn. Proactive maintenance alerts, SLA guarantees and speed upgrades lift satisfaction 40%."),
        ("🤝","Referral & Community Programmes","Long-tenure customers are the best acquisition channel. Referral bonuses convert them into brand advocates — lowering CAC while improving retention."),
        ("📊","Predictive Churn Monitoring","Deploy this model in production for weekly customer scoring. Focus retention spend on top 20% highest-risk customers for maximum efficiency."),
        ("🎓","Tech Support Enhancement","Customers without tech support churn at higher rates. Bundling support into all plans reduces frustration-driven attrition significantly."),
    ]:
        with st.expander(f"{icon}  {title}"):
            st.markdown(f'<div class="insight-card">{desc}</div>', unsafe_allow_html=True)

    hdr("📊","Strategy Impact Matrix")
    sd = pd.DataFrame({
        "Strategy":["Onboarding","Loyalty","Outreach","Contract","Service","Referral","Monitoring","Tech Support"],
        "Churn Reduction %":[35,25,30,40,20,15,45,18],
        "Cost (1-5)":[3,4,3,2,5,2,4,3],
        "Months to Impact":[3,1,1,2,6,4,2,3],
    })
    fig = px.scatter(sd, x="Cost (1-5)", y="Churn Reduction %",
                     size="Months to Impact", color="Strategy",
                     title="Cost vs Churn Reduction (bubble = Time to Impact)",
                     template=PT, color_discrete_sequence=CC)
    st.plotly_chart(_layout(fig), use_container_width=True, key="ret_scatter")


# ════════════════════════════════════════════════════════════
# TAB 8 — REPORTS
# ════════════════════════════════════════════════════════════
def tab_reports(df):
    hdr("📥","Reports & Downloads")
    churned = df[df["Churn"]=="Yes"] if "Churn" in df.columns else df.iloc[:0]
    active  = df[df["Churn"]=="No"]  if "Churn" in df.columns else df.iloc[:0]
    n=max(len(df),1)

    c1,c2,c3,c4 = st.columns(4)
    with c1: kpi("👥", f"{len(df):,}",   "Total Customers")
    with c2: kpi("📉", f"{len(churned)/n*100:.1f}%", "Churn Rate")
    with c3: kpi("💰", f"${df['MonthlyCharges'].mean():.0f}" if "MonthlyCharges" in df.columns else "N/A","Avg Monthly Charges")
    with c4: kpi("💎", f"${df['TotalCharges'].mean():.0f}"   if "TotalCharges"   in df.columns else "N/A","Avg LTV")

    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    with c1:
        st.download_button("⬇️ Full Dataset CSV", df.to_csv(index=False).encode(),
                           "full_data.csv","text/csv",use_container_width=True,key="dl_full")
    with c2:
        st.download_button("⬇️ Churned Customers", churned.to_csv(index=False).encode(),
                           "churned.csv","text/csv",use_container_width=True,key="dl_churned")
    with c3:
        summary=pd.DataFrame({
            "Metric":["Total Customers","Churned","Active","Churn Rate","Avg Monthly Charges","Avg Tenure","Avg LTV"],
            "Value":[len(df),len(churned),len(active),
                     f"{len(churned)/n*100:.2f}%",
                     f"${df['MonthlyCharges'].mean():.2f}" if "MonthlyCharges" in df.columns else "N/A",
                     f"{df['Tenure'].mean():.1f}mo"        if "Tenure"         in df.columns else "N/A",
                     f"${df['TotalCharges'].mean():.2f}"   if "TotalCharges"   in df.columns else "N/A"],
        })
        st.download_button("⬇️ Summary Report", summary.to_csv(index=False).encode(),
                           "summary.csv","text/csv",use_container_width=True,key="dl_summary")

    hdr("📋","Prediction History")
    hist=st.session_state.get("pred_history",[])
    if hist:
        hdf=pd.DataFrame(hist)
        st.dataframe(hdf,use_container_width=True)
        st.download_button("⬇️ Download Prediction History",hdf.to_csv(index=False).encode(),
                           "pred_history.csv","text/csv",key="dl_hist")
    else:
        st.markdown('<div class="insight-card">ℹ️ No predictions yet. Go to <strong>Prediction Center</strong>, run predictions, then come back here to download.</div>',
                    unsafe_allow_html=True)

    hdr("🔴","High-Risk Segment")
    if all(c in df.columns for c in ["ContractType","Tenure","MonthlyCharges"]):
        hr=df[(df["ContractType"]=="Month-to-Month")&(df["Tenure"]<12)&(df["MonthlyCharges"]>70)]
        st.markdown(f'<div class="insight-card">🔴 <strong>{len(hr):,} customers</strong> match critical risk profile: Month-to-Month + Tenure &lt;12mo + Charges &gt;$70. Prioritise these for immediate retention outreach.</div>',
                    unsafe_allow_html=True)
        if len(hr):
            st.dataframe(hr.head(50),use_container_width=True)
            st.download_button("⬇️ High-Risk Segment CSV",hr.to_csv(index=False).encode(),
                               "high_risk.csv","text/csv",key="dl_highrisk")


# ════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════
def main():
    inject_css()

    # Init session state
    if "data_ready" not in st.session_state:
        st.session_state["data_ready"] = False

    # Load model (independent of data)
    model, scaler = load_model_scaler()

    # Build sidebar (handles upload)
    filtered_df = build_sidebar()

    # ── GATE: if no data uploaded, show landing screen ──
    if not st.session_state.get("data_ready"):
        show_upload_gate()
        return

    raw_df = st.session_state["df"]

    # If no pkl model, train fallback quietly
    if model is None:
        h = hash(tuple(raw_df.columns.tolist()) + (len(raw_df),))
        model, scaler = train_fallback(h, raw_df)
        model_status = "⚠️ Fallback model (add best_model.pkl)"
    else:
        model_status = "✅ Loaded from pkl"

    if filtered_df is None:
        filtered_df = raw_df

    # ── Tabs ──
    tabs = st.tabs([
        "🏠 Executive Dashboard",
        "📂 Dataset Analytics",
        "📊 Visualizations",
        "💼 Business Insights",
        "🤖 Model Performance",
        "🔮 Prediction Center",
        "🎯 Retention Strategies",
        "📥 Reports",
    ])
    with tabs[0]: tab_executive(filtered_df, model_status)
    with tabs[1]: tab_dataset(filtered_df)
    with tabs[2]: tab_visualizations(filtered_df)
    with tabs[3]: tab_business_insights(filtered_df)
    with tabs[4]: tab_model_performance(raw_df, model, scaler)
    with tabs[5]: tab_prediction(raw_df, model, scaler)
    with tabs[6]: tab_retention()
    with tabs[7]: tab_reports(filtered_df)

    st.markdown("""
<div class="app-footer">
  🔮 AI Customer Churn Prediction Platform &nbsp;|&nbsp;
  Streamlit · Plotly · Scikit-Learn &nbsp;|&nbsp; © 2024 Enterprise Analytics Suite
</div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
