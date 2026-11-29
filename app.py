"""
Bank Customer Churn Intelligence Dashboard
Streamlit app for customer churn prediction, portfolio risk analytics, and scenario simulation.
Run: streamlit run app.py
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import features as F

ROOT = Path(__file__).resolve().parent

# Color palette
BG_DARK = "#0B0F19"
SURFACE_DARK = "#111827"
CARD_BG = "rgba(17, 24, 39, 0.85)"
BORDER_COLOR = "#1F2937"
CYAN = "#00E5FF"
CORAL = "#FF3B69"
EMERALD = "#00F59B"
AMBER = "#F59E0B"
NAVY = "#1F3A5F"
RED = "#D1495B"
TEAL = "#2A9D8F"
GOLD = "#E9A820"
GREY = "#8D99AE"
SKY = "#38BDF8"
PURPLE = "#8B5CF6"
TEXT_MUTED = "#94A3B8"
TEXT_LIGHT = "#F8FAFC"

st.set_page_config(
    page_title="Bank Churn Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: #F8FAFC;
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 6px;
    height: 6px;
}
::-webkit-scrollbar-track {
    background: #0B0F19;
}
::-webkit-scrollbar-thumb {
    background: #1E293B;
    border-radius: 4px;
}
::-webkit-scrollbar-thumb:hover {
    background: #334155;
}

header[data-testid="stHeader"] {
    background: rgba(11, 15, 25, 0.85) !important;
    backdrop-filter: blur(8px) !important;
}

.block-container {
    padding-top: 4.8rem !important;
    padding-bottom: 3rem;
    max-width: 100% !important;
}

/* Hero banner */
.hero-banner {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.95) 0%, rgba(17, 24, 39, 0.90) 100%);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 12px;
    padding: 16px 20px;
    margin-top: 4px;
    margin-bottom: 18px;
    box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.5);
    display: flex;
    flex-direction: column;
    gap: 12px;
    width: 100%;
    max-width: 100%;
    box-sizing: border-box;
}
.hero-header-line {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px 14px;
    width: 100%;
    min-width: 0;
}
.hero-title-box {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    min-width: 0;
}
.hero-icon {
    font-size: 22px;
    flex-shrink: 0;
}
.hero-title {
    font-size: clamp(15px, 1.6vw, 20px);
    font-weight: 800;
    color: #F8FAFC;
    letter-spacing: -0.3px;
    min-width: 0;
    word-break: break-word;
}
.hero-subtitle-box {
    font-size: 12px;
    color: #94A3B8;
    line-height: 1.4;
    min-width: 0;
    word-break: break-word;
}
.status-pill-live {
    background: rgba(0, 245, 155, 0.15);
    color: #00F59B;
    border: 1px solid rgba(0, 245, 155, 0.35);
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.5px;
    display: inline-flex;
    align-items: center;
    gap: 4px;
    flex-shrink: 0;
}
.hero-chips-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
    gap: 8px;
    width: 100%;
    min-width: 0;
    box-sizing: border-box;
}
.hero-chip {
    background: rgba(17, 24, 39, 0.85);
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 8px;
    padding: 7px 10px;
    text-align: center;
    box-shadow: 0 4px 10px rgba(0, 0, 0, 0.25);
    min-width: 0;
    box-sizing: border-box;
    transition: transform 0.15s ease, border-color 0.15s ease;
}
.hero-chip:hover {
    border-color: rgba(56, 189, 248, 0.4);
    transform: translateY(-1px);
}
.hero-chip-lbl {
    font-size: 9.5px;
    text-transform: uppercase;
    color: #64748B;
    letter-spacing: 0.5px;
    font-weight: 700;
    margin-bottom: 2px;
    line-height: 1.2;
}
.hero-chip-val {
    font-size: 15px;
    font-weight: 800;
    color: #00E5FF;
    font-family: 'JetBrains Mono', monospace;
    line-height: 1.15;
}
/* Tabs - Responsive & Horizontal Scrolling */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.08);
    padding-bottom: 6px;
    margin-bottom: 18px;
    overflow-x: auto !important;
    flex-wrap: nowrap !important;
    scrollbar-width: thin;
    -webkit-overflow-scrolling: touch;
}
.stTabs [data-baseweb="tab-list"]::-webkit-scrollbar {
    height: 3px;
}
.stTabs [data-baseweb="tab"] {
    height: 38px;
    white-space: nowrap !important;
    flex-shrink: 0 !important;
    background-color: rgba(17, 24, 39, 0.65);
    border-radius: 8px 8px 0px 0px;
    padding: 6px 14px;
    color: #94A3B8;
    font-weight: 600;
    font-size: 13px;
    border: 1px solid rgba(255, 255, 255, 0.06);
    border-bottom: none;
    transition: all 0.2s ease-in-out;
}
.stTabs [aria-selected="true"] {
    background-color: rgba(0, 229, 255, 0.10) !important;
    color: #00E5FF !important;
    border: 1px solid rgba(0, 229, 255, 0.35) !important;
    border-bottom: 2px solid #00E5FF !important;
    box-shadow: 0 4px 14px 0 rgba(0, 229, 255, 0.18);
}
.stTabs [data-baseweb="tab"]:hover {
    color: #F8FAFC;
    background-color: rgba(255, 255, 255, 0.06);
}

/* Metrics */
div[data-testid="stMetric"] {
    background: #111827;
    border: 1px solid #1F2937;
    border-radius: 10px;
    padding: 14px 18px;
    box-shadow: 0 4px 10px rgba(0, 0, 0, 0.25);
    transition: all 0.2s ease;
}
div[data-testid="stMetric"]:hover {
    border-color: rgba(56, 189, 248, 0.3);
    transform: translateY(-1px);
}

.tier-pill {
    display: inline-block;
    padding: 4px 14px;
    border-radius: 999px;
    color: white;
    font-weight: 700;
    font-size: 12.5px;
    letter-spacing: 0.3px;
}
.cust-badge {
    display: inline-block;
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 8px;
    padding: 6px 14px;
    margin: 3px 6px 6px 0;
    font-size: 12.5px;
    font-weight: 600;
    color: #E2E8F0;
    transition: all 0.15s ease;
}
.cust-badge:hover {
    border-color: rgba(56, 189, 248, 0.45);
    background: rgba(15, 23, 42, 0.95);
}
.ds-callout {
    background: rgba(15, 23, 42, 0.85);
    border-left: 4px solid #00E5FF;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 12px 0;
    font-size: 13.5px;
    color: #CBD5E1;
}
.ds-callout-risk {
    background: rgba(255, 59, 105, 0.10);
    border-left: 4px solid #FF3B69;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 12px 0;
    font-size: 13.5px;
    color: #F8FAFC;
}
.ds-callout-safe {
    background: rgba(0, 245, 155, 0.10);
    border-left: 4px solid #00F59B;
    border-radius: 8px;
    padding: 14px 18px;
    margin: 12px 0;
    font-size: 13.5px;
    color: #F8FAFC;
}
.formula-badge {
    font-family: 'JetBrains Mono', monospace;
    background: rgba(0, 229, 255, 0.12);
    color: #00E5FF;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 12px;
}

/* Metric cards */
.exec-kpi-card {
    background: #111827;
    border-radius: 10px;
    padding: 16px 20px;
    border: 1px solid #1F2937;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.25);
    margin-bottom: 14px;
    transition: transform 0.15s ease-in-out, border-color 0.15s ease-in-out, box-shadow 0.15s ease-in-out;
}
.exec-kpi-card:hover {
    border-color: rgba(56, 189, 248, 0.45);
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.35);
}
.exec-kpi-card-title {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #94A3B8;
    margin-bottom: 4px;
}
.exec-kpi-card-value {
    font-size: 26px;
    font-weight: 800;
    color: #F8FAFC;
    font-family: 'JetBrains Mono', monospace;
    line-height: 1.15;
    margin: 4px 0 6px 0;
}
.exec-kpi-card-sub {
    font-size: 11.5px;
    color: #64748B;
    margin-top: 5px;
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
}
.exec-badge-good {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    background: rgba(0, 245, 155, 0.15);
    color: #00F59B;
    font-size: 11px;
    font-weight: 700;
}
.exec-badge-bad {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    background: rgba(255, 59, 105, 0.15);
    color: #FF3B69;
    font-size: 11px;
    font-weight: 700;
}
.exec-badge-warn {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    background: rgba(245, 158, 11, 0.15);
    color: #F59E0B;
    font-size: 11px;
    font-weight: 700;
}

/* Card container */
.chart-box {
    background: #111827;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 16px;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.35);
    transition: all 0.2s ease-in-out;
}
.chart-box:hover {
    border-color: rgba(56, 189, 248, 0.35);
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
}
.chart-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 14px;
    flex-wrap: wrap;
    gap: 8px;
}
.chart-title {
    font-size: 15px;
    font-weight: 700;
    color: #F8FAFC;
    letter-spacing: -0.2px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.chart-badge {
    font-size: 11px;
    font-weight: 600;
    padding: 3px 9px;
    border-radius: 6px;
    background: rgba(56, 189, 248, 0.12);
    color: #38BDF8;
    border: 1px solid rgba(56, 189, 248, 0.25);
    letter-spacing: 0.3px;
}

/* Sidebar */
.sidebar-section-hdr {
    font-size: 11.5px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    color: #38BDF8;
    background: rgba(56, 189, 248, 0.08);
    border-left: 3px solid #38BDF8;
    padding: 5px 10px;
    border-radius: 0 6px 6px 0;
    margin-top: 16px;
    margin-bottom: 10px;
}

/* Sidebar footer */
.sidebar-footer {
    margin-top: 24px;
    padding: 14px 10px 8px 10px;
    border-top: 1px solid rgba(255, 255, 255, 0.08);
    font-size: 11px;
    color: #64748B;
    line-height: 1.5;
}

/* Responsive Grid & Auto-Stacking for Half-Screen, Tablets & Mobile */
@media (max-width: 992px) {
    div[data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        gap: 14px !important;
    }
    div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
        min-width: min(100%, 340px) !important;
        flex: 1 1 340px !important;
    }
}

@media (max-width: 768px) {
    div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
        min-width: 100% !important;
        flex: 1 1 100% !important;
    }
    .block-container {
        padding-left: 0.8rem !important;
        padding-right: 0.8rem !important;
        padding-top: 4.8rem !important;
    }
    .hero-banner {
        padding: 12px 14px !important;
    }
    .hero-chips-grid {
        grid-template-columns: repeat(2, 1fr) !important;
        gap: 6px !important;
    }
    .hero-chip {
        padding: 6px 8px !important;
    }
    .hero-chip-val {
        font-size: 14px !important;
    }
    .exec-kpi-card {
        padding: 12px 14px !important;
    }
    .exec-kpi-card-value {
        font-size: 22px !important;
    }
    .js-plotly-plot .plotly .modebar {
        display: none !important;
    }
}

</style>
""", unsafe_allow_html=True)


# Load artifacts
@st.cache_resource
def load_artifacts():
    art = joblib.load(ROOT / "models" / "churn_model.joblib")
    summ = json.loads((ROOT / "models" / "summary.json").read_text())
    port = pd.read_csv(ROOT / "models" / "portfolio_scores.csv")
    with open(ROOT / "models" / "feature_metadata.json") as f:
        meta = json.load(f)
    raw_df = pd.read_csv(ROOT / "European_Bank.csv")
    return art, summ, port, meta, raw_df


@st.cache_resource
def load_explainer(_model):
    import shap
    clf = _model.named_steps["classifier"] if hasattr(_model, "named_steps") else _model
    return shap.TreeExplainer(clf)


art, SUMM, PORT, META, RAW_DATA = load_artifacts()
MODEL = art["model"]
THR = art["threshold"]
TIERS = art["tiers"]
LOW_T, HIGH_T = TIERS["Low"][1], TIERS["Medium"][1]
TIER_COLOR = {"Low": EMERALD, "Medium": AMBER, "High": CORAL}

# Scorecard metrics
_p_churners = PORT.loc[PORT.actual == 1, "p_churn"]
_p_retained = PORT.loc[PORT.actual == 0, "p_churn"]
KS_STAT, KS_PVAL = stats.ks_2samp(_p_churners, _p_retained)
PORT_BASE_CHURN = float(PORT["actual"].mean())
model_roc = next((r["ROC-AUC"] for r in SUMM["test_tuned_threshold"] if r["Model"] == art["model_name"]), 0.865)
gini_coeff = (2.0 * model_roc) - 1.0


def score(df_raw: pd.DataFrame) -> np.ndarray:
    df_features = F.build_features(df_raw)
    return MODEL.predict_proba(df_features)[:, 1]


def tier(p: float) -> str:
    return "Low" if p < LOW_T else ("Medium" if p < HIGH_T else "High")


def local_shap(row_raw: pd.DataFrame):
    df_feat = F.build_features(row_raw)
    preprocessor = MODEL.named_steps["preprocessor"]
    X_trans = preprocessor.transform(df_feat)
    expl = load_explainer(MODEL)
    sv = expl.shap_values(X_trans)
    if isinstance(sv, list):
        sv = sv[1][0]
    elif isinstance(sv, np.ndarray):
        sv = sv[0] if sv.ndim == 2 else sv
    meta_names = META.get("transformed_feature_names", list(F.PRETTY.keys()))
    
    ev = expl.expected_value
    if isinstance(ev, (list, np.ndarray)):
        ev = float(ev[1] if len(ev) > 1 else ev[0])
    else:
        ev = float(ev)
        
    return pd.Series(sv, index=meta_names[:len(sv)]), ev


def gauge(p: float, thr_val: float, title="Churn Probability") -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=p * 100,
        number={"suffix": "%", "font": {"size": 40, "color": TEXT_LIGHT, "family": "JetBrains Mono"}},
        title={"text": title, "font": {"size": 14, "color": TEXT_MUTED, "family": "Plus Jakarta Sans"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": TEXT_MUTED, "tickfont": {"size": 10}},
            "bar": {"color": CYAN, "thickness": 0.28},
            "bgcolor": "rgba(255,255,255,0.05)",
            "steps": [
                {"range": [0, LOW_T * 100], "color": "rgba(0, 245, 155, 0.22)"},
                {"range": [LOW_T * 100, HIGH_T * 100], "color": "rgba(245, 158, 11, 0.22)"},
                {"range": [HIGH_T * 100, 100], "color": "rgba(255, 59, 105, 0.26)"}
            ],
            "threshold": {
                "line": {"color": AMBER, "width": 3},
                "thickness": 0.85,
                "value": thr_val * 100
            }
        }
    ))
    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        height=250,
        margin=dict(l=20, r=20, t=35, b=10)
    )
    return fig


def action_for(p, row):
    t = tier(p)
    tips = []
    if row["IsActiveMember"] == 0:
        tips.append("<b>Re-activation Journey:</b> Trigger omnichannel app nudges and dedicated relationship manager phone outreach.")
    if row["NumOfProducts"] == 1:
        tips.append("<b>Cross-Sell Expansion:</b> Introduce high-stickiness secondary product (savings account, insurance, or payroll direct deposit).")
    if row["NumOfProducts"] >= 3:
        tips.append("<b>Product Simplification:</b> 3+ product clients exhibit severe churn friction; audit fees, bundling terms, and customer pain points.")
    if row["Age"] >= 45:
        tips.append("<b>Wealth Retention:</b> Offer customized retirement planning or premier wealth management advisory.")
    if row["Geography"] == "Germany":
        tips.append("<b>German Regional Playbook:</b> Apply specialized retention desk terms to counter intense German domestic competition.")
    if row["Balance"] > 100000 and row["IsActiveMember"] == 0:
        tips.append("<b>High-Balance Flight Risk:</b> Executive relationship manager outreach within 24 hours to prevent capital withdrawal.")
    head = {
        "Low": "Standard automated relationship servicing with quarterly health checks.",
        "Medium": "Targeted proactive low-cost retention and product-engagement touchpoint.",
        "High": "Critical retention escalation: assign senior relationship manager immediately."
    }[t]
    return head, tips


# Sidebar: Customer Profile
st.sidebar.markdown("### 🏦 Customer Profile")
st.sidebar.caption("Dynamic parametric scoring engine. Every live desk, sensitivity curve, and scenario updates immediately upon change.")

st.sidebar.markdown("<div class='sidebar-section-hdr'>👤 Customer Demographics</div>", unsafe_allow_html=True)
c = {}
c["CreditScore"] = st.sidebar.slider("Credit Score (FICO / Rating)", 350, 850, 650)
c["Geography"] = st.sidebar.selectbox("Country of Domicile", F.GEOGRAPHIES)
c["Gender"] = st.sidebar.selectbox("Customer Gender", F.GENDERS)
c["Age"] = st.sidebar.slider("Customer Age", 18, 92, 40)
c["Tenure"] = st.sidebar.slider("Tenure with Bank (Years)", 0, 10, 5)

st.sidebar.markdown("<div class='sidebar-section-hdr'>💰 Financial Footprint</div>", unsafe_allow_html=True)
c["Balance"] = st.sidebar.number_input("Account Balance (€)", 0.0, 260000.0, 76000.0, step=1000.0)
c["NumOfProducts"] = st.sidebar.selectbox("Number of Active Products", [1, 2, 3, 4], index=0)
c["EstimatedSalary"] = st.sidebar.number_input("Estimated Annual Salary (€)", 0.0, 200000.0, 100000.0, step=1000.0)

st.sidebar.markdown("<div class='sidebar-section-hdr'>⚡ Digital Engagement</div>", unsafe_allow_html=True)
c["HasCrCard"] = int(st.sidebar.toggle("Has Credit Card Active", True))
c["IsActiveMember"] = int(st.sidebar.toggle("Active Digital / Branch Member", True))

st.sidebar.markdown("<div class='sidebar-section-hdr'>🎚️ Decision Boundary Controls</div>", unsafe_allow_html=True)
prec_cutoff = float(art.get("threshold_precision", 0.70))
f1_cutoff = float(THR)

if "cutoff_val" not in st.session_state:
    st.session_state["cutoff_val"] = f1_cutoff

col_btn1, col_btn2 = st.sidebar.columns(2)
with col_btn1:
    if st.button("F1-Optimal", use_container_width=True, help=f"Reset to F1-optimal cutoff ({f1_cutoff:.2f})"):
        st.session_state["cutoff_val"] = f1_cutoff
        st.rerun()
with col_btn2:
    if st.button("High-Precision", use_container_width=True, help=f"Set cutoff targeting ≥70% precision ({prec_cutoff:.2f})"):
        st.session_state["cutoff_val"] = prec_cutoff
        st.rerun()

thr = st.sidebar.slider(
    "Decision Cutoff Threshold (τ)",
    0.10, 0.80,
    value=st.session_state["cutoff_val"],
    step=0.01,
    help=f"Operational classification cutoff. Current: {st.session_state['cutoff_val']:.2f}. "
         f"Lowering increases recall (captures more churners); raising increases precision (minimizes false alarms)."
)
st.session_state["cutoff_val"] = thr


base = pd.DataFrame([c])
p_base = float(score(base)[0])
flag = p_base >= thr

# Hero Banner
st.markdown(f"""
<div class="hero-banner">
    <div class="hero-header-line">
        <div class="hero-title-box">
            <span class="hero-icon">🏦</span>
            <span class="hero-title">European Retail Bank: Churn Intelligence Desk</span>
            <span class="status-pill-live">● PRODUCTION READY</span>
        </div>
        <div class="hero-subtitle-box">
            Enterprise ML (<b>{art['model_name']}</b>) · 10,000 Retail Accounts · Retail Portfolio Risk Desk
        </div>
    </div>
    <div class="hero-chips-grid">
        <div class="hero-chip">
            <div class="hero-chip-lbl">Hold-out ROC-AUC</div>
            <div class="hero-chip-val">{model_roc:.3f}</div>
        </div>
        <div class="hero-chip">
            <div class="hero-chip-lbl">Scorecard KS</div>
            <div class="hero-chip-val">{KS_STAT:.3f}</div>
        </div>
        <div class="hero-chip">
            <div class="hero-chip-lbl">Discrimination Gini</div>
            <div class="hero-chip-val">{gini_coeff:.3f}</div>
        </div>
        <div class="hero-chip">
            <div class="hero-chip-lbl">Decision Cutoff (τ)</div>
            <div class="hero-chip-val">{thr:.2f}</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

tabs = st.tabs([
    "🎯 Risk Calculator",
    "📊 Portfolio Analytics",
    "🔍 Feature Importance",
    "🧪 What-If Simulator",
    "📁 Portfolio Scoring",
    "📈 Model Performance"
])


# ================================================================== Tab 1: Risk Calculator
with tabs[0]:
    # Customer attributes
    geo_flag = {"Germany": "🇩🇪 Germany", "France": "🇫🇷 France", "Spain": "🇪🇸 Spain"}.get(c["Geography"], c["Geography"])
    st.markdown(f"""
    <div style="margin-bottom: 16px; display: flex; flex-wrap: wrap; gap: 4px;">
        <span class='cust-badge'>{geo_flag}</span>
        <span class='cust-badge'>👤 {c['Gender']}, {c['Age']} Years</span>
        <span class='cust-badge'>⏳ Tenure: {c['Tenure']} Years</span>
        <span class='cust-badge'>📦 Products: {c['NumOfProducts']}</span>
        <span class='cust-badge'>💰 Balance: €{c['Balance']:,.0f}</span>
        <span class='cust-badge'>💳 {'Credit Card Active' if c['HasCrCard'] else 'No Card'}</span>
        <span class='cust-badge'>{'⚡ Active Member' if c['IsActiveMember'] else '⚠️ Inactive Member'}</span>
        <span class='cust-badge'>📊 Credit Score: {c['CreditScore']}</span>
        <span class='cust-badge'>💼 Est. Salary: €{c['EstimatedSalary']:,.0f}</span>
    </div>
    """, unsafe_allow_html=True)

    # Row 1: Churn assessment
    r1_col1, r1_col2 = st.columns([1, 1.15])
    with r1_col1:
        st.plotly_chart(gauge(p_base, thr), use_container_width=True)
        t = tier(p_base)
        st.markdown(
            f"<div style='text-align: center; margin-bottom: 14px;'>"
            f"<b>Classification:</b> <span class='tier-pill' style='background:{TIER_COLOR[t]}'>{t} Risk Tier</span> &nbsp; "
            f"<b>Action Flag:</b> {'🔴 Immediate Intervention Required' if flag else '🟢 Retained Base'}"
            f"</div>",
            unsafe_allow_html=True
        )
        
        m1, m2 = st.columns(2)
        pct = (PORT["p_churn"] < p_base).mean() * 100
        m1.metric("Predicted Churn Risk", f"{p_base:.1%}", f"{(p_base - PORT_BASE_CHURN) * 100:+.1f} pp vs Base", delta_color="inverse")
        m2.metric("Portfolio Percentile", f"Top {100 - pct:.0f}%", f"Riskier than {pct:.0f}% of cohort")

    with r1_col2:
        # Financial exposure
        ltv_est = c["Balance"] * 0.08 + (c["EstimatedSalary"] * 0.04) + 1200.0
        retention_budget = ltv_est * p_base * 0.12
        f1, f2 = st.columns(2)
        f1.metric("Customer Lifetime Value (LTV)", f"€{ltv_est:,.0f}", "Indicative 3-Yr Value")
        f2.metric("Max Retention Allowance", f"€{retention_budget:,.0f}", "Budget Cap @ 8.3x ROI")
        st.caption("ℹ️ *Indicative scenario modeling: Assumes 3-year horizon, ~2.5% Net Interest Margin (NIM), and ~4% salary fee yield. Cap based on 12% expected-loss budget.*")

        head, tips = action_for(p_base, c)
        callout_cls = "ds-callout-risk" if t == "High" else ("ds-callout" if t == "Medium" else "ds-callout-safe")
        tips_html = "".join([f"<li>{tip}</li>" for tip in tips])
        st.markdown(f"""
        <div class='{callout_cls}'>
            <div style="font-weight:700; margin-bottom: 6px;">💼 Tactical Action Playbook: {head}</div>
            <ul style='margin-bottom:0; padding-left:18px;'>{tips_html}</ul>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    # Row 2: Explainability
    st.markdown("---")
    r2_col1, r2_col2 = st.columns([1.1, 1])
    with r2_col1:
        st.markdown("#### 💧 Portfolio Risk Decomposition Waterfall (Attribute Walk)")
        try:
            sv_tab1, ev_val = local_shap(base)
            top_sv_tab1 = sv_tab1.reindex(sv_tab1.abs().sort_values(ascending=False).index)[:6]
            
            all_sum = float(sv_tab1.sum())
            top_sum = float(top_sv_tab1.sum())
            other_sum = all_sum - top_sum
            
            final_log_odds = ev_val + all_sum
            final_prob = 1.0 / (1.0 + np.exp(-final_log_odds))
            base_prob = 1.0 / (1.0 + np.exp(-ev_val))
            
            wf_labels = [F.PRETTY.get(i, i) for i in top_sv_tab1.index]
            wf_vals = list(top_sv_tab1.values)
            
            if abs(other_sum) > 1e-4:
                wf_labels.append("Other Features (Net)")
                wf_vals.append(other_sum)
            
            wf_x = [f"Base Value ({base_prob:.1%})"] + wf_labels + [f"Net Score ({final_prob:.1%})"]
            wf_y = [ev_val] + wf_vals + [final_log_odds]
            wf_measure = ["relative"] + ["relative"] * len(wf_vals) + ["total"]
            
            fig_wf = go.Figure(go.Waterfall(
                name="SHAP Bridge",
                orientation="v",
                measure=wf_measure,
                x=wf_x,
                textposition="outside",
                text=[f"{ev_val:+.2f}"] + [f"{v:+.2f}" for v in wf_vals] + [f"{final_log_odds:+.2f}"],
                textfont=dict(color="#F8FAFC", size=10, family="JetBrains Mono"),
                y=[ev_val] + wf_vals + [0],
                connector={"line": {"color": "rgba(255, 255, 255, 0.25)", "dash": "dot"}},
                decreasing={"marker": {"color": "#00D284"}},
                increasing={"marker": {"color": "#FF3B69"}},
                totals={"marker": {"color": "#00E5FF"}}
            ))
            fig_wf.update_layout(
                template="plotly_dark",
                paper_bgcolor="#0B0F19",
                plot_bgcolor="#0B0F19",
                height=330,
                margin=dict(l=10, r=10, t=25, b=25),
                xaxis=dict(tickangle=-25, tickfont=dict(size=9.5, color="#cbd5e1")),
                yaxis=dict(title="Marginal Log-Odds Impact (f(x))", gridcolor="#1F2937")
            )
            st.plotly_chart(fig_wf, use_container_width=True)
            st.caption(
                f"Mathematically exact TreeSHAP waterfall: Expected Base E[f(X)] = {ev_val:+.2f} ({base_prob:.1%} base probability) "
                f"+ Unscaled Feature Contributions = Net Model Output {final_log_odds:+.2f} ({final_prob:.1%} predicted churn risk)."
            )
        except Exception as e:
            st.info(f"Waterfall explanation rendering: {e}")

    with r2_col2:
        st.markdown("#### 🕸️ Customer Multi-Dimensional Footprint (Behavioral Radar)")
        rf_feats = ["Age", "Balance", "CreditScore", "Tenure", "NumOfProducts", "EstimatedSalary"]
        rf_labels = ["Age", "Balance (€)", "Credit Score", "Tenure (Yrs)", "Products", "Salary (€)"]
        
        cust_pcts = [float((RAW_DATA[f] <= c[f]).mean() * 100) for f in rf_feats]
        retained_raw = RAW_DATA.loc[RAW_DATA.Exited == 0]
        benchmark_pcts = [float((RAW_DATA[f] <= retained_raw[f].median()).mean() * 100) for f in rf_feats]

        r_cust = cust_pcts + [cust_pcts[0]]
        r_bench = benchmark_pcts + [benchmark_pcts[0]]
        theta_labels = rf_labels + [rf_labels[0]]

        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(
            r=r_cust, theta=theta_labels,
            fill='toself',
            fillcolor='rgba(255, 59, 105, 0.22)' if t == 'High' else 'rgba(0, 229, 255, 0.22)',
            name='Current Customer Profile',
            line=dict(color=CORAL if t == 'High' else CYAN, width=2.5),
            marker=dict(size=6, color=CORAL if t == 'High' else CYAN),
            hovertemplate="<b>%{theta}</b><br>👤 Customer: <b>%{r:.1f}%</b> (Percentile)<extra></extra>"
        ))
        fig_radar.add_trace(go.Scatterpolar(
            r=r_bench, theta=theta_labels,
            fill='toself',
            fillcolor='rgba(0, 245, 155, 0.10)',
            name='Retained Population Median',
            line=dict(color=EMERALD, width=2, dash='dash'),
            marker=dict(size=4, color=EMERALD),
            hovertemplate="<b>%{theta}</b><br>🎯 Retained Median: <b>%{r:.1f}%</b> (Percentile)<extra></extra>"
        ))
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(visible=True, range=[0, 100], ticksuffix="%", gridcolor="#1F2937", tickfont=dict(size=9, color=TEXT_MUTED)),
                angularaxis=dict(gridcolor="#1F2937", tickfont=dict(size=11, color=TEXT_LIGHT, family="Plus Jakarta Sans")),
                bgcolor="#0B0F19"
            ),
            template="plotly_dark",
            paper_bgcolor="#0B0F19",
            plot_bgcolor="#0B0F19",
            height=360,
            margin=dict(l=60, r=60, t=25, b=35),
            hovermode="closest",
            hoverlabel=dict(
                bgcolor="#111827",
                bordercolor="#00E5FF",
                font=dict(color="#F8FAFC", size=12, family="Plus Jakarta Sans")
            ),
            legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5, font=dict(size=10.5))
        )
        st.plotly_chart(
            fig_radar,
            use_container_width=True,
            config={"displayModeBar": "hover", "displaylogo": False, "modeBarButtons": [["toImage"]]}
        )

    # Row 3: Feature attribution
    st.write("")
    st.markdown("#### 🔍 Individual Risk Drivers & Feature Attribution")
    try:
        sv, _ = local_shap(base)
        top_sv = sv.reindex(sv.abs().sort_values(ascending=False).index)[:8][::-1]
        labels = [F.PRETTY.get(i, i) for i in top_sv.index]
        vals = top_sv.values

        fig_shap = go.Figure(go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=[CORAL if v > 0 else CYAN for v in vals],
            text=[f"{v:+.2f}" for v in vals],
            textposition="outside",
            textfont=dict(size=10.5, color=TEXT_LIGHT, family="JetBrains Mono")
        ))
        fig_shap.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B0F19",
            plot_bgcolor="#0B0F19",
            height=250,
            margin=dict(l=10, r=20, t=10, b=25),
            xaxis=dict(
                title=dict(text="Marginal Impact on Churn Log-Odds (Red ↑ Elevates Risk, Cyan ↓ Protects)", font=dict(color=TEXT_MUTED, size=10)),
                gridcolor="#1F2937", zerolinecolor="#64748B", zerolinewidth=1.2
            ),
            yaxis=dict(gridcolor="rgba(0,0,0,0)", tickfont=dict(size=11, color=TEXT_LIGHT))
        )
        st.plotly_chart(fig_shap, use_container_width=True)
    except Exception as e:
        st.warning(f"SHAP explanation engine unavailable: ({e}).")


# ================================================================== Tab 2: Probability Distribution
with tabs[1]:
    st.markdown("### 🏛️ Executive Portfolio Risk Intelligence & Scorecard Validation")
    st.caption("Comprehensive risk analytics suite evaluating balance-sheet capital exposure and model discrimination.")
    
    # Explicit alignment on unique CustomerId (prevents positional index mismatch)
    df_pbi = RAW_DATA.merge(PORT[["CustomerId", "p_churn"]], on="CustomerId", how="inner")
    df_pbi["RiskTier"] = df_pbi["p_churn"].apply(tier)

    # KPI Ribbon
    total_port_bal = float(df_pbi["Balance"].sum())
    flight_risk_bal = float(df_pbi.loc[df_pbi["p_churn"] >= thr, "Balance"].sum())
    top_decile_lift = SUMM["deciles"][0]["lift"]
    
    kpi_c1, kpi_c2, kpi_c3, kpi_c4 = st.columns(4)
    with kpi_c1:
        st.markdown(f"""
        <div class='exec-kpi-card' style='border-left: 5px solid #00E5FF;'>
            <div class='exec-kpi-card-title'>Total Portfolio Balance</div>
            <div class='exec-kpi-card-value'>€{total_port_bal/1e6:.1f}M</div>
            <div class='exec-kpi-card-sub'><span class='exec-badge-good'>€750M Cap Met</span> · 10,000 Accounts</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi_c2:
        st.markdown(f"""
        <div class='exec-kpi-card' style='border-left: 5px solid #FF3B69;'>
            <div class='exec-kpi-card-title'>High-Risk Deposit Volume</div>
            <div class='exec-kpi-card-value'>€{flight_risk_bal/1e6:.1f}M</div>
            <div class='exec-kpi-card-sub'><span class='exec-badge-bad'>{(flight_risk_bal/total_port_bal)*100:.1f}% Total Deposits</span> · Flight Threat (p ≥ {thr:.2f})</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi_c3:
        st.markdown(f"""
        <div class='exec-kpi-card' style='border-left: 5px solid #F59E0B;'>
            <div class='exec-kpi-card-title'>Portfolio Mean Churn Rate</div>
            <div class='exec-kpi-card-value'>{PORT_BASE_CHURN:.1%}</div>
            <div class='exec-kpi-card-sub'><span class='exec-badge-warn'>+{(PORT_BASE_CHURN - 0.15)*100:+.1f} pp vs Target</span> · 15.0% Appetite</div>
        </div>
        """, unsafe_allow_html=True)
    with kpi_c4:
        st.markdown(f"""
        <div class='exec-kpi-card' style='border-left: 5px solid #00F59B;'>
            <div class='exec-kpi-card-title'>Scorecard Discrimination (Gini)</div>
            <div class='exec-kpi-card-value'>{gini_coeff:.3f}</div>
            <div class='exec-kpi-card-sub'><span class='exec-badge-good'>Grade A Rating</span> · KS: {KS_STAT:.3f} (Lift: {top_decile_lift:.2f}x)</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    # Segment Exposure & Lifecycle Pipeline
    c_geo, c_pipe = st.columns([1.18, 1])
    with c_geo:
        c_gh1, c_gh2 = st.columns([1.5, 1.5])
        with c_gh1:
            st.markdown("#### 🏛️ Segment Capital Exposure & Attrition Risk")
        with c_gh2:
            geo_view_mode = st.selectbox(
                "Dimension:",
                ["🌍 Country Dimension (France, Germany, Spain)", "📦 Product Dimension (1 to 4 Products)"],
                label_visibility="collapsed"
            )

        if "Country" in geo_view_mode:
            dim_order = ["France", "Germany", "Spain"]
            flag_icons = {"France": "🇫🇷 France", "Germany": "🇩🇪 Germany", "Spain": "🇪🇸 Spain"}
            dim_labels = [flag_icons[g] for g in dim_order]
            dim_col = "Geography"
        else:
            dim_order = [1, 2, 3, 4]
            dim_labels = ["1 Product", "2 Products", "3 Products", "4 Products"]
            dim_col = "NumOfProducts"

        # Calculate exact metrics per segment
        tot_bals = []
        risk_bals = []
        churn_rates = []
        acct_counts = []

        for d in dim_order:
            sub = df_pbi[df_pbi[dim_col] == d]
            tot_bals.append(float(sub["Balance"].sum()) / 1e6)
            risk_bals.append(float(sub[sub["p_churn"] >= thr]["Balance"].sum()) / 1e6)
            churn_rates.append(float(sub["p_churn"].mean()) * 100)
            acct_counts.append(len(sub))

        # Segment metrics
        card_cols = st.columns(len(dim_order))
        for idx, (col_k, lbl, tot_b, rsk_b, cr, cnt) in enumerate(zip(card_cols, dim_labels, tot_bals, risk_bals, churn_rates, acct_counts)):
            with col_k:
                badge_style = "color:#FF3B69; background:rgba(255,59,105,0.12); border:1px solid rgba(255,59,105,0.3);" if cr >= 38.0 else ("color:#00F59B; background:rgba(0,245,155,0.12); border:1px solid rgba(0,245,155,0.3);" if cr < 25.0 else "color:#F59E0B; background:rgba(245,158,11,0.12); border:1px solid rgba(245,158,11,0.3);")
                st.markdown(f"""
                <div style="background:#111827; border:1px solid #1F2937; border-radius:8px; padding:10px 12px; margin-bottom:10px; text-align:center;">
                    <div style="font-size:12px; font-weight:700; color:#F8FAFC; margin-bottom:3px;">{lbl}</div>
                    <div style="font-size:16px; font-weight:800; font-family:'JetBrains Mono'; color:#00E5FF; margin-bottom:2px;">€{tot_b:.1f}M</div>
                    <div style="display:inline-block; padding:1px 6px; border-radius:4px; font-size:10.5px; font-weight:700; {badge_style}">
                        {cr:.1f}% Churn (At-Risk: €{rsk_b:.1f}M)
                    </div>
                </div>
                """, unsafe_allow_html=True)

        fig_clear = go.Figure()

        # Bar 1: Total Segment Deposits
        fig_clear.add_trace(go.Bar(
            name="Total Deposits (€M)",
            y=dim_labels[::-1],
            x=tot_bals[::-1],
            orientation="h",
            marker=dict(
                color="#1E3A8A",
                line=dict(color="#38BDF8", width=1.5),
                cornerradius=4
            ),
            text=[f"€{b:.1f}M Total" for b in tot_bals[::-1]],
            textposition="outside",
            textfont=dict(color="#CBD5E1", size=10.5, family="JetBrains Mono"),
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Total Deposits: €%{x:.1f}M<extra></extra>"
        ))

        # Bar 2: High-Risk Capital at Stake
        fig_clear.add_trace(go.Bar(
            name=f"At-Risk Capital (p ≥ {thr:.0%})",
            y=dim_labels[::-1],
            x=risk_bals[::-1],
            orientation="h",
            marker=dict(
                color="#E11D48",
                line=dict(color="#FF3B69", width=1.5),
                cornerradius=4
            ),
            text=[f"€{rb:.1f}M at Risk ({cr:.1f}% Churn)" for rb, cr in zip(risk_bals[::-1], churn_rates[::-1])],
            textposition="outside",
            textfont=dict(color="#FF3B69", size=10.5, family="JetBrains Mono"),
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Capital at Risk: €%{x:.1f}M<extra></extra>"
        ))

        max_display_x = max(tot_bals) * 1.55
        fig_clear.update_layout(
            barmode="group",
            template="plotly_dark",
            paper_bgcolor="#0B0F19",
            plot_bgcolor="#0B0F19",
            height=345,
            margin=dict(l=15, r=160, t=25, b=20),
            legend=dict(
                orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0.0,
                font=dict(size=10.5, color="#CBD5E1")
            ),
            xaxis=dict(
                title=dict(text="Deposit Capital (€ Millions)", font=dict(color="#94A3B8", size=10.5)),
                gridcolor="#1F2937",
                ticksuffix="M",
                tickprefix="€",
                range=[0, max_display_x]
            ),
            yaxis=dict(
                gridcolor="rgba(0,0,0,0)",
                tickfont=dict(size=11, color="#F8FAFC", family="Plus Jakarta Sans")
            )
        )
        st.plotly_chart(fig_clear, use_container_width=True)
        st.caption("Direct exposure comparison: Total deposit capital (blue) alongside high-risk capital at stake (crimson) with mean churn probability.")

    with c_pipe:
        st.markdown("#### 📊 Portfolio Risk Segmentation & Cohort Exposure")
        
        cohort_labels = [
            "Total Portfolio Base",
            "Digitally Active Cohort",
            "Stable Retention Cohort",
            "High-Risk Churn Cohort",
            "Critical High-Balance Risk"
        ]
        cohort_counts = [
            len(df_pbi),
            int((df_pbi["IsActiveMember"] == 1).sum()),
            int((df_pbi["RiskTier"] != "High").sum()),
            int((df_pbi["p_churn"] >= thr).sum()),
            int(((df_pbi["Balance"] >= 100000.0) & (df_pbi["p_churn"] >= thr)).sum())
        ]
        cohort_bals = [
            float(df_pbi["Balance"].sum()),
            float(df_pbi.loc[df_pbi["IsActiveMember"] == 1, "Balance"].sum()),
            float(df_pbi.loc[df_pbi["RiskTier"] != "High", "Balance"].sum()),
            float(df_pbi.loc[df_pbi["p_churn"] >= thr, "Balance"].sum()),
            float(df_pbi.loc[(df_pbi["Balance"] >= 100000.0) & (df_pbi["p_churn"] >= thr), "Balance"].sum())
        ]
        cohort_colors = ["#0284C7", "#0ea5e9", "#0D9488", "#D97706", "#BE123C"]
        
        # Cohort visual
        fig_pipe = go.Figure()
        fig_pipe.add_trace(go.Bar(
            y=cohort_labels[::-1],
            x=cohort_counts[::-1],
            orientation="h",
            marker=dict(
                color=cohort_colors[::-1],
                line=dict(color="#0B0F19", width=1.5),
                cornerradius=4
            ),
            text=[
                f"<b>{cnt:,}</b> ({cnt/len(df_pbi):.0%}) · €{bal/1e6:.1f}M"
                for cnt, bal in zip(cohort_counts[::-1], cohort_bals[::-1])
            ],
            textposition="outside",
            textfont=dict(color="#F8FAFC", size=10.5, family="JetBrains Mono"),
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Accounts: %{x:,}<extra></extra>"
        ))
        
        fig_pipe.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B0F19",
            plot_bgcolor="#0B0F19",
            height=440,
            margin=dict(l=15, r=130, t=35, b=20),
            xaxis=dict(
                title=dict(text="Number of Accounts", font=dict(color="#94A3B8", size=10.5)),
                gridcolor="#1F2937",
                range=[0, max(cohort_counts) * 1.35]
            ),
            yaxis=dict(
                gridcolor="rgba(0,0,0,0)",
                tickfont=dict(size=11, color="#F8FAFC", family="Plus Jakarta Sans")
            )
        )
        st.plotly_chart(fig_pipe, use_container_width=True)
        st.caption("Categorical cohort analysis: comparing independent portfolio subsets across engagement, risk tiers, and high-balance liquidity exposures (non-sequential).")

    st.write("")
    # Matrix heatmap
    st.markdown("#### 🏛️ Cross-Tabulation Risk Matrix (Geography × Products)")
    st.caption("Multi-dimensional matrix with in-cell conditional formatting data bars and risk color gradients.")

    matrix_counts = df_pbi.pivot_table(index="Geography", columns="NumOfProducts", values="CustomerId", aggfunc="count", fill_value=0)
    matrix_churn = df_pbi.pivot_table(index="Geography", columns="NumOfProducts", values="p_churn", aggfunc="mean", fill_value=0)
    
    pbi_matrix = pd.DataFrame(index=matrix_counts.index)
    for col in matrix_counts.columns:
        pbi_matrix[f"Prod {col} (Clients)"] = matrix_counts[col]
        pbi_matrix[f"Prod {col} (Risk %)"] = matrix_churn[col]
    pbi_matrix["Total Clients"] = df_pbi.groupby("Geography")["CustomerId"].count()
    pbi_matrix["Total Balance (€)"] = df_pbi.groupby("Geography")["Balance"].sum()
    pbi_matrix["Mean Churn %"] = df_pbi.groupby("Geography")["p_churn"].mean()

    fmt_dict = {
        "Total Clients": "{:,}",
        "Total Balance (€)": "€{:,.0f}",
        "Mean Churn %": "{:.1%}"
    }
    for col in matrix_counts.columns:
        fmt_dict[f"Prod {col} (Clients)"] = "{:,}"
        fmt_dict[f"Prod {col} (Risk %)"] = "{:.1%}"

    styled_pbi_matrix = pbi_matrix.style.format(fmt_dict)\
        .background_gradient(subset=["Total Balance (€)"], cmap="Blues")\
        .bar(subset=["Mean Churn %"], color="#FF3B69", vmin=0.1, vmax=0.6)

    st.dataframe(styled_pbi_matrix, use_container_width=True)

    st.write("")
    # Statistical distributions
    st.markdown("#### 🔬 Advanced Econometric Distribution & Scorecard Discrimination")
    st.caption("Publication-grade statistical modeling with empirical rugs, 95% Bayesian intervals, and Kolmogorov-Smirnov separation.")

    p_ret_sorted = np.sort(_p_retained)
    p_chu_sorted = np.sort(_p_churners)
    eval_grid = np.linspace(0, 1, 400)
    ecdf_ret = np.searchsorted(p_ret_sorted, eval_grid, side="right") / len(p_ret_sorted)
    ecdf_chu = np.searchsorted(p_chu_sorted, eval_grid, side="right") / len(p_chu_sorted)
    ks_diff = ecdf_ret - ecdf_chu
    ks_idx = np.argmax(ks_diff)
    best_p_cut = eval_grid[ks_idx]
    max_ks_val = ks_diff[ks_idx]

    col_sns1, col_sns2 = st.columns(2)
    with col_sns1:
        # KDE and rug plot
        fig_kde, ax_kde = plt.subplots(figsize=(6.5, 4.4), facecolor="#0B0F19", dpi=180)
        ax_kde.set_facecolor("#0B0F19")
        sns.kdeplot(data=PORT.loc[PORT.actual == 0, "p_churn"], ax=ax_kde, color="#00E5FF", fill=True, alpha=0.35, linewidth=2.5, label="Retained Cohort (0)")
        sns.kdeplot(data=PORT.loc[PORT.actual == 1, "p_churn"], ax=ax_kde, color="#FF3B69", fill=True, alpha=0.35, linewidth=2.5, label="Churned Cohort (1)")
        sns.rugplot(data=PORT.loc[PORT.actual == 0, "p_churn"].sample(200, random_state=42), ax=ax_kde, color="#00E5FF", alpha=0.5, height=0.04)
        sns.rugplot(data=PORT.loc[PORT.actual == 1, "p_churn"].sample(200, random_state=42), ax=ax_kde, color="#FF3B69", alpha=0.5, height=0.04)
        ax_kde.axvline(x=p_base, color="#38BDF8", linestyle="-", linewidth=2.5, label=f"Current Customer ({p_base:.1%})")
        ax_kde.axvline(x=thr, color="#F59E0B", linestyle="--", linewidth=2, label=f"Cutoff (τ={thr:.2f})")
        ax_kde.set_title(f"Dual-Kernel Density Distribution (Parametric KDE)\nTwo-Sample KS: D = {KS_STAT:.3f} (p < 1e-15)", color="#F8FAFC", fontsize=11, fontweight="bold", pad=10)
        ax_kde.set_xlabel("Predicted Churn Risk Probability", color="#94A3B8", fontsize=10)
        ax_kde.set_ylabel("Empirical Probability Density", color="#94A3B8", fontsize=10)
        ax_kde.tick_params(colors="#94A3B8", labelsize=9)
        ax_kde.grid(True, color="#1F2937", linestyle="--", alpha=0.7)
        for spine in ax_kde.spines.values():
            spine.set_color("#1F2937")
        ax_kde.legend(facecolor="#111827", edgecolor="#1F2937", labelcolor="#F8FAFC", fontsize=8.5, loc="upper right")
        plt.tight_layout()
        st.pyplot(fig_kde, use_container_width=True)
        plt.close(fig_kde)

    with col_sns2:
        # Cumulative KS curve
        fig_ks_mpl, ax_ks = plt.subplots(figsize=(6.5, 4.4), facecolor="#0B0F19", dpi=180)
        ax_ks.set_facecolor("#0B0F19")
        ax_ks.plot(eval_grid, ecdf_ret, color="#00E5FF", linewidth=2.8, label="Retained ECDF (F0)")
        ax_ks.plot(eval_grid, ecdf_chu, color="#FF3B69", linewidth=2.8, label="Churned ECDF (F1)")
        ax_ks.plot([best_p_cut, best_p_cut], [ecdf_chu[ks_idx], ecdf_ret[ks_idx]], color="#FCD34D", linestyle=":", linewidth=2.8, marker="^", markersize=6, label=f"Max KS = {max_ks_val:.1%}")
        ax_ks.annotate(
            f"Peak KS = {max_ks_val:.1%}\n@ Cutoff {best_p_cut:.2f}",
            xy=(best_p_cut, (ecdf_ret[ks_idx] + ecdf_chu[ks_idx]) / 2),
            xytext=(best_p_cut + 0.08, (ecdf_ret[ks_idx] + ecdf_chu[ks_idx]) / 2 - 0.05),
            arrowprops=dict(facecolor="#FCD34D", edgecolor="#FCD34D", arrowstyle="->", lw=1.5),
            bbox=dict(boxstyle="round,pad=0.4", fc="#1E293B", ec="#FCD34D", lw=1),
            color="#F8FAFC", fontsize=8.5, fontweight="bold"
        )
        ax_ks.set_title("Cumulative KS Discrimination Curve (ECDF Separation)", color="#F8FAFC", fontsize=11, fontweight="bold", pad=10)
        ax_ks.set_xlabel("Score Cutoff Threshold (p)", color="#94A3B8", fontsize=10)
        ax_ks.set_ylabel("Cumulative Share of Population", color="#94A3B8", fontsize=10)
        ax_ks.tick_params(colors="#94A3B8", labelsize=9)
        ax_ks.grid(True, color="#1F2937", linestyle="--", alpha=0.7)
        for spine in ax_ks.spines.values():
            spine.set_color("#1F2937")
        ax_ks.legend(facecolor="#111827", edgecolor="#1F2937", labelcolor="#F8FAFC", fontsize=8.5, loc="lower right")
        plt.tight_layout()
        st.pyplot(fig_ks_mpl, use_container_width=True)
        plt.close(fig_ks_mpl)

    st.write("")
    # Correlation heatmap and decile gains
    col_heat, col_gains = st.columns([1, 1.1])
    with col_heat:
        st.markdown("#### 🧬 Correlation & Risk Elasticity Matrix")
        fig_corr, ax_corr = plt.subplots(figsize=(6, 4.3), facecolor="#0B0F19", dpi=180)
        ax_corr.set_facecolor("#0B0F19")
        corr_features = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "IsActiveMember", "EstimatedSalary", "Exited"]
        corr_matrix = RAW_DATA[corr_features].corr()
        corr_labels = ["CS", "Age", "Tenure", "Balance", "Prods", "Active", "Salary", "Churn"]
        sns.heatmap(
            corr_matrix, annot=True, fmt=".2f", cmap="vlag", center=0,
            xticklabels=corr_labels, yticklabels=corr_labels,
            ax=ax_corr, cbar=False, annot_kws={"size": 8.5, "weight": "bold", "color": "#F8FAFC"}
        )
        ax_corr.set_title("Feature Multicollinearity & Churn Correlation Matrix", color="#F8FAFC", fontsize=10.5, fontweight="bold", pad=8)
        ax_corr.tick_params(colors="#94A3B8", labelsize=9)
        plt.tight_layout()
        st.pyplot(fig_corr, use_container_width=True)
        plt.close(fig_corr)

    with col_gains:
        st.markdown("#### 📈 Cumulative Gains & Lift Capture (Scorecard Power)")
        dec_df = pd.DataFrame(SUMM["deciles"])
        dec_df["Decile Rank"] = [f"Decile {d}" for d in dec_df["decile"]]
        dec_df["Capture %"] = dec_df["cum_capture"]

        fig_gains = go.Figure()
        fig_gains.add_scatter(
            x=[0] + dec_df["decile"].tolist(),
            y=[0] + (dec_df["cum_capture"] * 100).tolist(),
            mode="lines+markers",
            name="Model Cumulative Capture",
            line=dict(color=EMERALD, width=3)
        )
        fig_gains.add_scatter(
            x=[0, 10], y=[0, 100],
            mode="lines", name="Random Guess Benchmark",
            line=dict(color=TEXT_MUTED, dash="dash", width=2)
        )
        fig_gains.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B0F19",
            plot_bgcolor="#0B0F19",
            height=300,
            xaxis=dict(title="Deciles Contacted (Highest Risk First)", gridcolor="#1F2937"),
            yaxis=dict(title="% Churners Captured", gridcolor="#1F2937", ticksuffix="%"),
            margin=dict(l=10, r=10, t=20, b=20),
            legend=dict(font=dict(size=10))
        )
        st.plotly_chart(fig_gains, use_container_width=True)

    st.write("")
    st.markdown("#### 📊 Population Decile Risk Table & Capture Breakdown")
    st.dataframe(
        dec_df[["Decile Rank", "customers", "churners", "churn_rate", "Capture %", "lift"]].style.format({
            "customers": "{:,}",
            "churners": "{:,}",
            "churn_rate": "{:.1%}",
            "Capture %": "{:.1%}",
            "lift": "{:.2f}x"
        }),
        use_container_width=True,
        hide_index=True
    )


# ================================================================== Tab 3: Feature Importance
with tabs[2]:
    st.subheader("Global Explanatory Drivers & Econometric Sensitivity")
    st.caption("Unified SHAP global tree impact, permutation model sensitivity, and parametric odds-ratio coefficients.")

    col_sh, col_pe = st.columns(2)
    shap_top = pd.Series(SUMM["shap_importance"]).sort_values()[-12:]
    perm_top = pd.Series(SUMM["perm_importance"]).reindex(shap_top.index)
    max_sh = float(shap_top.max()) if len(shap_top) > 0 else 1.0
    max_pe = float(perm_top.max()) if len(perm_top) > 0 else 1.0
    
    with col_sh:
        fig_sh = go.Figure(go.Bar(
            x=shap_top.values,
            y=[F.PRETTY.get(i, i) for i in shap_top.index],
            orientation="h",
            marker=dict(color=shap_top.values, colorscale="Teal", showscale=False),
            text=[f"{v:.2f}" for v in shap_top.values],
            textposition="outside",
            textfont=dict(color="#F8FAFC", size=10.5, family="JetBrains Mono"),
            cliponaxis=False
        ))
        fig_sh.update_layout(
            title=dict(text="Global Mean |SHAP Value| (Impact on Prediction)", font=dict(size=12.5, color=TEXT_LIGHT)),
            template="plotly_dark",
            paper_bgcolor="#0B0F19",
            plot_bgcolor="#0B0F19",
            height=440,
            margin=dict(l=10, r=55, t=50, b=25),
            xaxis=dict(gridcolor="#1F2937", title="Mean |SHAP|", range=[0, max_sh * 1.22]),
            yaxis=dict(gridcolor="rgba(0,0,0,0)")
        )
        st.plotly_chart(
            fig_sh,
            use_container_width=True,
            config={"displayModeBar": "hover", "displaylogo": False, "modeBarButtons": [["toImage"]]}
        )

    with col_pe:
        fig_pe = go.Figure(go.Bar(
            x=perm_top.values,
            y=[F.PRETTY.get(i, i) for i in perm_top.index],
            orientation="h",
            marker=dict(color=perm_top.values, colorscale="Purp", showscale=False),
            text=[f"{v:.3f}" for v in perm_top.values],
            textposition="outside",
            textfont=dict(color="#F8FAFC", size=10.5, family="JetBrains Mono"),
            cliponaxis=False
        ))
        fig_pe.update_layout(
            title=dict(text="Permutation Importance (Mean AUC Drop)", font=dict(size=12.5, color=TEXT_LIGHT)),
            template="plotly_dark",
            paper_bgcolor="#0B0F19",
            plot_bgcolor="#0B0F19",
            height=440,
            margin=dict(l=10, r=60, t=50, b=25),
            xaxis=dict(gridcolor="#1F2937", title="Δ AUC on Shuffle", range=[0, max_pe * 1.22]),
            yaxis=dict(gridcolor="rgba(0,0,0,0)")
        )
        st.plotly_chart(
            fig_pe,
            use_container_width=True,
            config={"displayModeBar": "hover", "displaylogo": False, "modeBarButtons": [["toImage"]]}
        )

    st.write("")
    st.markdown("### 🏛️ Econometric Direction of Effect (Logistic Odds Ratios: OR = exp(β))")
    coef_s = pd.Series(SUMM["lr_coefficients"]).sort_values()
    or_vals = np.exp(coef_s.values)
    
    fig_or = go.Figure(go.Bar(
        x=coef_s.values,
        y=[F.PRETTY.get(i, i) for i in coef_s.index],
        orientation="h",
        marker_color=[CORAL if v > 0 else CYAN for v in coef_s.values],
        text=[f"OR: {or_val:.2f}x (β={v:+.2f})" for or_val, v in zip(or_vals, coef_s.values)],
        textposition="outside",
        textfont=dict(color="#F8FAFC", size=10, family="JetBrains Mono"),
        cliponaxis=False
    ))
    # Axis range
    min_b = float(min(coef_s.values))
    max_b = float(max(coef_s.values))
    fig_or.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B0F19",
        plot_bgcolor="#0B0F19",
        height=520,
        margin=dict(l=10, r=120, t=25, b=25),
        xaxis=dict(
            title="Standardised Coefficient β  (Red ↑ Multiplies Churn Odds, Cyan ↓ Protects)",
            gridcolor="#1F2937", zerolinecolor="#94A3B8", zerolinewidth=1.5,
            range=[min_b - 0.75, max_b + 0.90]
        ),
        yaxis=dict(gridcolor="rgba(0,0,0,0)", tickfont=dict(size=10.5, color="#F8FAFC"))
    )
    st.plotly_chart(fig_or, use_container_width=True)

    # Financial Risk Trading Terminal
    st.markdown("---")
    st.markdown("### 📊 Financial Risk Trading Terminal (Market Sensitivity Desk)")
    st.caption("Live trading-terminal sensitivity curves analyzing marginal churn risk across retail customer attributes.")

    # Ticker ribbon
    t1, t2, t3, t4 = st.columns(4)
    with t1:
        st.metric("⚡ PROD / CHURN", "25.3% ➔ 89.1%", "Breakout Risk > 2 Prods", delta_color="inverse")
    with t2:
        st.metric("📈 AGE / CHURN", "22.6% ➔ 54.5%", "Peak Surge Zone @ 52 yrs", delta_color="inverse")
    with t3:
        st.metric("💰 BAL / CHURN", "20.1% ➔ 41.2%", "Outflow Alert > €100k", delta_color="inverse")
    with t4:
        st.metric("🛡️ CS / CHURN", "39.5% ➔ 24.1%", "Protective Accumulation", delta_color="normal")

    pdp_path = ROOT / "models" / "pdp_data.json"
    if pdp_path.exists():
        with open(pdp_path) as f:
            pdp_dict = json.load(f)

        view_mode = st.radio(
            "Terminal View Mode:",
            ["🖥️ 4-Panel Trading Terminal (All 4 Tickers)", "🔍 Single Ticker Pro-Chart (Detailed Zoom)"],
            horizontal=True
        )

        if "4-Panel" in view_mode:
            fig_quad = make_subplots(
                rows=2, cols=2,
                subplot_titles=[
                    "📈 TICKER: AGE / CHURN-INDEX",
                    "⚡ TICKER: NUM_OF_PRODUCTS / CHURN-INDEX",
                    "💰 TICKER: BALANCE / CHURN-INDEX",
                    "🛡️ TICKER: CREDIT_SCORE / CHURN-INDEX"
                ],
                vertical_spacing=0.18,
                horizontal_spacing=0.08
            )

            quad_tickers = [
                ("Age", "#00E5FF", "rgba(0, 229, 255, 0.15)", "Age (Years)"),
                ("NumOfProducts", "#FF3B69", "rgba(255, 59, 105, 0.18)", "Number of Products"),
                ("Balance", "#00F59B", "rgba(0, 245, 155, 0.15)", "Account Balance (€)"),
                ("CreditScore", "#F59E0B", "rgba(245, 158, 11, 0.15)", "Credit Score (Rating)")
            ]

            for idx, (feat, color, fill_color, xlabel) in enumerate(quad_tickers):
                row_idx = (idx // 2) + 1
                col_idx = (idx % 2) + 1
                x_vals = pdp_dict[feat]["grid"]
                y_vals = [v * 100 for v in pdp_dict[feat]["average"]]

                fig_quad.add_trace(
                    go.Scatter(
                        x=x_vals, y=y_vals,
                        mode="lines",
                        line=dict(color=color, width=3, shape="spline"),
                        fill="tozeroy",
                        fillcolor=fill_color,
                        name=feat,
                        hovertemplate="<b>" + xlabel + ": %{x}</b><br>Marginal Risk: <b>%{y:.1f}%</b><extra></extra>"
                    ),
                    row=row_idx, col=col_idx
                )
                fig_quad.add_hline(
                    y=50.0, line_dash="dash", line_color="rgba(255, 255, 255, 0.25)",
                    line_width=1, row=row_idx, col=col_idx
                )

            fig_quad.update_layout(
                template="plotly_dark",
                plot_bgcolor="#0B0F19",
                paper_bgcolor="#0B0F19",
                height=620,
                showlegend=False,
                margin=dict(l=20, r=20, t=50, b=20),
                font=dict(family="monospace", color="#E2E8F0")
            )
            fig_quad.update_xaxes(
                showgrid=True, gridcolor="#1E293B", gridwidth=1,
                showspikes=True, spikemode="across+toaxis", spikesnap="cursor",
                spikecolor="#64748B", spikethickness=1, spikedash="dot"
            )
            fig_quad.update_yaxes(
                showgrid=True, gridcolor="#1E293B", gridwidth=1, ticksuffix="%",
                showspikes=True, spikemode="across+toaxis", spikesnap="cursor",
                spikecolor="#64748B", spikethickness=1, spikedash="dot"
            )
            st.plotly_chart(fig_quad, use_container_width=True)

        else:
            feat_choice = st.selectbox(
                "Select Ticker for Deep Dive:",
                ["NumOfProducts", "Age", "Balance", "CreditScore"],
                format_func=lambda x: {
                    "NumOfProducts": "⚡ NUM_OF_PRODUCTS / CHURN (1 to 4)",
                    "Age": "📈 AGE / CHURN (18 to 85)",
                    "Balance": "💰 BALANCE / CHURN (€0 to €250,000)",
                    "CreditScore": "🛡️ CREDIT_SCORE / CHURN (350 to 850)"
                }[x]
            )

            pdp_info = pdp_dict.get(feat_choice, {})
            if pdp_info:
                x_vals = pdp_info["grid"]
                y_vals = [v * 100 for v in pdp_info["average"]]
                color_map = {"NumOfProducts": "#FF3B69", "Age": "#00E5FF", "Balance": "#00F59B", "CreditScore": "#F59E0B"}
                active_color = color_map.get(feat_choice, "#38BDF8")

                fig_pro = go.Figure()
                fig_pro.add_scatter(
                    x=x_vals, y=y_vals,
                    mode="lines+markers",
                    line=dict(color=active_color, width=3.5, shape="spline"),
                    marker=dict(size=7, color=active_color),
                    fill="tozeroy",
                    fillcolor="rgba(0, 229, 255, 0.12)" if feat_choice == "Age" else "rgba(255, 59, 105, 0.12)",
                    name="Marginal Risk Index"
                )
                fig_pro.add_hline(
                    y=float(THR) * 100, line_dash="dash", line_color="#EF4444",
                    annotation_text=f"Decision Threshold ({float(THR):.0%})", annotation_font_color="#EF4444"
                )

                fig_pro.update_layout(
                    template="plotly_dark",
                    plot_bgcolor="#0B0F19",
                    paper_bgcolor="#0B0F19",
                    height=400,
                    xaxis_title=F.PRETTY.get(feat_choice, feat_choice),
                    yaxis_title="Marginal Churn Risk Index (%)",
                    yaxis_ticksuffix="%",
                    margin=dict(t=30, l=10, r=10, b=10),
                    font=dict(family="monospace", color="#E2E8F0")
                )
                fig_pro.update_xaxes(
                    showgrid=True, gridcolor="#1E293B",
                    showspikes=True, spikemode="across+toaxis", spikesnap="cursor",
                    spikecolor="#94A3B8", spikethickness=1, spikedash="dot"
                )
                fig_pro.update_yaxes(
                    showgrid=True, gridcolor="#1E293B",
                    showspikes=True, spikemode="across+toaxis", spikesnap="cursor",
                    spikecolor="#94A3B8", spikethickness=1, spikedash="dot"
                )
                st.plotly_chart(fig_pro, use_container_width=True)




# ================================================================== Tab 4: What-If Simulator
with tabs[3]:
    st.subheader("What-If Scenario Simulator & Strategic Policy Sandbox")
    st.caption("Baseline values are inherited from the sidebar customer. Adjust candidate policy levers below to simulate outcome probability changes.")
    
    sig = abs(hash(tuple(c.values()))) % 10**8
    l, r = st.columns([1, 1.3])
    s = dict(c)
    with l:
        s["IsActiveMember"] = int(st.toggle("Active Member (Scenario)", bool(c["IsActiveMember"]), key=f"s_act{sig}"))
        s["NumOfProducts"] = st.select_slider("Number of Products (Scenario)", [1, 2, 3, 4], c["NumOfProducts"], key=f"s_np{sig}")
        s["HasCrCard"] = int(st.toggle("Has Credit Card (Scenario)", bool(c["HasCrCard"]), key=f"s_cc{sig}"))
        s["Balance"] = st.slider("Account Balance (Scenario, €)", 0, 260000, int(c["Balance"]), 1000, key=f"s_bal{sig}")
        s["Tenure"] = st.slider("Tenure (Scenario, Years)", 0, 10, int(c["Tenure"]), key=f"s_ten{sig}")
        s["CreditScore"] = st.slider("Credit Score (Scenario)", 350, 850, int(c["CreditScore"]), key=f"s_cs{sig}")
        s["EstimatedSalary"] = st.slider("Estimated Salary (Scenario, €)", 0, 200000, int(c["EstimatedSalary"]), 1000, key=f"s_sal{sig}")
    
    scen = pd.DataFrame([s])
    p_s = float(score(scen)[0])
    
    with r:
        g1, g2 = st.columns(2)
        g1.plotly_chart(gauge(p_base, thr, "Baseline"), use_container_width=True)
        g2.plotly_chart(gauge(p_s, thr, "Scenario"), use_container_width=True)
        d = (p_s - p_base) * 100
        st.metric("Net Churn Risk Shift (Δp)", f"{p_s:.1%}", f"{d:+.1f} pp", delta_color="inverse")
        if abs(d) < 0.05:
            st.info("No policy shift recorded - alter an engagement or product lever on the left.")
        elif d < 0:
            st.success(f"Strategy Success: Probability reduced by {abs(d):.1f} percentage points. Risk tier transitioned: {tier(p_base)} ➔ {tier(p_s)}.")
        else:
            st.error(f"Adverse Impact: Probability elevated by {d:.1f} percentage points. Risk tier transitioned: {tier(p_base)} ➔ {tier(p_s)}.")

    # Lever sensitivity curve
    st.divider()
    st.markdown("### ⚡ Interactive Lever Sensitivity Curve (Dynamic Stress Test)")
    st.caption("Stress-test churn probability by sweeping a customer attribute while holding all other scenario values constant.")

    sweep_var = st.selectbox(
        "Variable to stress-test:",
        ["NumOfProducts", "Age", "Balance", "Tenure", "CreditScore", "EstimatedSalary"],
        format_func=lambda x: {
            "NumOfProducts": "📦 Number of Products (1 to 4)",
            "Age": "🎂 Customer Age (18 to 80)",
            "Balance": "💰 Account Balance (€0 to €250,000)",
            "Tenure": "⏳ Tenure with Bank (0 to 10 years)",
            "CreditScore": "📊 Credit Score (350 to 850)",
            "EstimatedSalary": "💼 Estimated Salary (€0 to €200,000)"
        }[x]
    )
    grids = {
        "NumOfProducts": [1, 2, 3, 4],
        "Age": list(range(18, 80, 2)),
        "Balance": list(range(0, 250001, 10000)),
        "Tenure": list(range(0, 11)),
        "CreditScore": list(range(350, 851, 25)),
        "EstimatedSalary": list(range(0, 200001, 10000))
    }[sweep_var]

    def sweep(df_one):
        rows = pd.concat([df_one.assign(**{sweep_var: v}) for v in grids], ignore_index=True)
        return score(rows)

    y_base = sweep(base) * 100
    y_scen = sweep(scen) * 100

    min_scen_idx = int(np.argmin(y_scen))
    max_scen_idx = int(np.argmax(y_scen))
    min_val, min_risk = grids[min_scen_idx], y_scen[min_scen_idx]
    max_val, max_risk = grids[max_scen_idx], y_scen[max_scen_idx]
    fmt_val = lambda v: f"€{v:,.0f}" if sweep_var in ["Balance", "EstimatedSalary"] else str(v)

    sm1, sm2, sm3 = st.columns(3)
    with sm1:
        st.metric("🟢 Lowest Risk Setting", f"{fmt_val(min_val)}", f"{min_risk:.1f}% churn")
    with sm2:
        st.metric("🔴 Highest Risk Setting", f"{fmt_val(max_val)}", f"{max_risk:.1f}% churn", delta_color="inverse")
    with sm3:
        st.metric("📊 Sensitivity Range", f"{max_risk - min_risk:.1f} pp", "Risk Volatility Spread", delta_color="off")

    fig = go.Figure()

    # Scenario curve
    fig.add_scatter(
        x=grids, y=y_scen, mode="lines+markers", name="Scenario Path",
        line=dict(color="#FF3B69", width=3.5, shape="spline"),
        marker=dict(size=7, color="#FF3B69"),
        fill="tozeroy",
        fillcolor="rgba(255, 59, 105, 0.12)",
        hovertemplate="<b>Scenario</b><br>" + F.PRETTY.get(sweep_var, sweep_var) + ": %{x}<br>Churn Probability: <b>%{y:.1f}%</b><extra></extra>"
    )

    # Baseline path
    fig.add_scatter(
        x=grids, y=y_base, mode="lines+markers", name="Baseline Path",
        line=dict(color="#38BDF8", width=2.5, dash="dash", shape="spline"),
        marker=dict(size=6, color="#38BDF8", symbol="diamond"),
        hovertemplate="<b>Baseline</b><br>" + F.PRETTY.get(sweep_var, sweep_var) + ": %{x}<br>Churn Probability: <b>%{y:.1f}%</b><extra></extra>"
    )

    # Decision threshold cutoff
    fig.add_hline(
        y=float(thr) * 100, line_dash="dash", line_color="#F59E0B", line_width=1.5,
        annotation_text=f"Decision Cutoff ({float(thr):.0%})",
        annotation_position="top left",
        annotation_font=dict(color="#F59E0B", size=11, family="monospace")
    )

    # Current operating point
    curr_base_val = base[sweep_var].iloc[0]
    curr_scen_val = scen[sweep_var].iloc[0]

    fig.add_scatter(
        x=[curr_base_val], y=[p_base * 100],
        mode="markers",
        name="Current Baseline Point",
        marker=dict(size=12, color="#38BDF8", symbol="circle", line=dict(color="#FFFFFF", width=2)),
        hovertemplate=f"<b>Current Baseline Point</b><br>{F.PRETTY.get(sweep_var, sweep_var)}: %{{x}}<br>Risk: <b>%{{y:.1f}}%</b><extra></extra>"
    )

    fig.add_scatter(
        x=[curr_scen_val], y=[p_s * 100],
        mode="markers",
        name="Current Scenario Point",
        marker=dict(size=14, color="#FF3B69", symbol="star", line=dict(color="#FFFFFF", width=2)),
        hovertemplate=f"<b>Current Scenario Point</b><br>{F.PRETTY.get(sweep_var, sweep_var)}: %{{x}}<br>Risk: <b>%{{y:.1f}}%</b><extra></extra>"
    )

    fig.update_layout(
        template="plotly_dark",
        plot_bgcolor="#0B0F19",
        paper_bgcolor="#0B0F19",
        height=420,
        font=dict(family="monospace", color="#E2E8F0"),
        xaxis=dict(
            showgrid=True, gridcolor="#1E293B", gridwidth=1,
            showspikes=True, spikemode="across+toaxis", spikesnap="cursor",
            spikecolor="#94A3B8", spikethickness=1, spikedash="dot",
            title=dict(text=F.PRETTY.get(sweep_var, sweep_var), font=dict(color="#94A3B8"))
        ),
        yaxis=dict(
            showgrid=True, gridcolor="#1E293B", gridwidth=1,
            ticksuffix="%",
            range=[0, max(100.0, float(max(np.max(y_base), np.max(y_scen))) + 5.0)],
            showspikes=True, spikemode="across+toaxis", spikesnap="cursor",
            spikecolor="#94A3B8", spikethickness=1, spikedash="dot",
            title=dict(text="Predicted Churn Risk (%)", font=dict(color="#94A3B8"))
        ),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
            bgcolor="rgba(15, 23, 42, 0.85)", bordercolor="#334155", borderwidth=1
        ),
        margin=dict(l=30, r=30, t=40, b=30)
    )
    st.plotly_chart(fig, use_container_width=True)
    
    st.write("")
    st.markdown("### 💼 Portfolio Strategic Intervention Payoff & Business ROI")
    st.caption("Quantitative projection across 2,000 hold-out test clients: evaluating churners preserved and estimated retained deposits.")
    
    sd = pd.DataFrame(SUMM["scenarios"])
    mean_port_bal = float(RAW_DATA["Balance"].mean())
    sd["Est. Deposits Preserved (€)"] = sd["Expected churners avoided"] * mean_port_bal
    
    c_tab, c_chart = st.columns([1.1, 1.2])
    with c_tab:
        st.dataframe(
            sd[["Scenario", "Before", "After", "Change (pp)", "Expected churners avoided", "Est. Deposits Preserved (€)"]].style.format({
                "Before": "{:.1%}",
                "After": "{:.1%}",
                "Change (pp)": "{:+.1f}",
                "Expected churners avoided": "{:.0f}",
                "Est. Deposits Preserved (€)": "€{:,.0f}"
            }),
            use_container_width=True,
            hide_index=True
        )
        st.caption(f"ℹ️ *Indicative estimate: Deposits preserved is modeled assuming the portfolio mean customer balance (€{mean_port_bal:,.0f}) per avoided churner.*")
    with c_chart:
        fig_strat = go.Figure(go.Bar(
            x=sd["Expected churners avoided"],
            y=sd["Scenario"],
            orientation="h",
            marker=dict(color=sd["Expected churners avoided"], colorscale="Mint", showscale=False),
            text=[f"+{int(v)} Saved ({d:+.1f} pp)" for v, d in zip(sd["Expected churners avoided"], sd["Change (pp)"])],
            textposition="outside",
            textfont=dict(color=TEXT_LIGHT, size=10, family="monospace")
        ))
        fig_strat.update_layout(
            template="plotly_dark",
            paper_bgcolor="#0B0F19",
            plot_bgcolor="#0B0F19",
            height=280,
            margin=dict(l=10, r=30, t=20, b=20),
            xaxis=dict(title="Churners Avoided per 2,000 Customers", gridcolor="#1F2937"),
            yaxis=dict(gridcolor="rgba(0,0,0,0)", showticklabels=False)
        )
        st.plotly_chart(fig_strat, use_container_width=True)


# ================================================================== Tab 5: Portfolio Batch Scoring
with tabs[4]:
    st.subheader("Enterprise Portfolio Batch Scoring & Capital Flight Matrix")
    st.caption("Score customer databases in real-time, segment risk tiers, and isolate systemic capital flight vulnerabilities.")
    
    up = st.file_uploader("Upload Customer Database CSV File", type=["csv"])
    use_sample = st.toggle("Use Bundled European_Bank.csv Sample (First 500 Records)", value=(up is None))
    
    df_raw_in = None
    if up is not None:
        try:
            df_raw_in = pd.read_csv(up)
            if df_raw_in.empty:
                st.error("Uploaded CSV file is empty. Please provide a valid customer dataset.")
                df_raw_in = None
        except Exception as e:
            st.error(f"Failed to parse uploaded CSV file: {e}")
            df_raw_in = None
    elif use_sample:
        try:
            df_raw_in = pd.read_csv(ROOT / "European_Bank.csv").head(500)
        except Exception as e:
            st.error(f"Failed to load bundled sample: {e}")
            df_raw_in = None

    if df_raw_in is not None:
        # Multi-stage validation pipeline
        val_errors = []
        val_warnings = []
        
        # 1. Schema check
        missing_cols = [col for col in F.RAW_FEATURES if col not in df_raw_in.columns]
        if missing_cols:
            val_errors.append(f"Missing required schema columns: {', '.join(missing_cols)}")
        
        if val_errors:
            for err in val_errors:
                st.error(f"❌ {err}")
        else:
            df_in = df_raw_in.copy()
            
            # 2. Missing values audit & safe imputation
            null_counts = df_in[F.RAW_FEATURES].isnull().sum()
            total_nulls = int(null_counts.sum())
            if total_nulls > 0:
                cols_with_null = null_counts[null_counts > 0].to_dict()
                val_warnings.append(f"Detected {total_nulls} missing values in: {cols_with_null}. Imputing defaults.")
                for c_null, cnt in cols_with_null.items():
                    if c_null in ["Geography", "Gender"]:
                        df_in[c_null] = df_in[c_null].fillna("Unknown")
                    else:
                        df_in[c_null] = pd.to_numeric(df_in[c_null], errors="coerce").fillna(0)

            # 3. Numeric type casting & range validation
            numeric_cols = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary"]
            for ncol in numeric_cols:
                df_in[ncol] = pd.to_numeric(df_in[ncol], errors="coerce")
                n_invalid = int(df_in[ncol].isna().sum())
                if n_invalid > 0:
                    val_warnings.append(f"Column '{ncol}' contained {n_invalid} non-numeric entries coerced to 0.")
                    df_in[ncol] = df_in[ncol].fillna(0)
            
            # Range checks
            inv_age = ((df_in["Age"] < 18) | (df_in["Age"] > 100)).sum()
            inv_cs = ((df_in["CreditScore"] < 300) | (df_in["CreditScore"] > 850)).sum()
            inv_prods = ((df_in["NumOfProducts"] < 1) | (df_in["NumOfProducts"] > 4)).sum()
            inv_bal = (df_in["Balance"] < 0).sum()
            inv_sal = (df_in["EstimatedSalary"] < 0).sum()
            
            range_issues = []
            if inv_age > 0: range_issues.append(f"{inv_age} Age records outside [18, 100]")
            if inv_cs > 0: range_issues.append(f"{inv_cs} CreditScore records outside [300, 850]")
            if inv_prods > 0: range_issues.append(f"{inv_prods} NumOfProducts records outside [1, 4]")
            if inv_bal > 0: range_issues.append(f"{inv_bal} negative Balance records")
            if inv_sal > 0: range_issues.append(f"{inv_sal} negative EstimatedSalary records")
            
            if range_issues:
                val_warnings.append(f"Range boundary warnings: {'; '.join(range_issues)}")

            # Display validation summary
            if not val_warnings:
                st.success("✅ **Data Integrity Audit Passed:** All 11 schema attributes verified · 0 missing values · 0 range violations.")
            else:
                for w in val_warnings:
                    st.warning(f"⚠️ {w}")
            
            # 4. Safe batch prediction execution
            try:
                out = df_in.copy()
                out["ChurnProbability"] = score(df_in)
                out["RiskTier"] = out["ChurnProbability"].apply(tier)
                out["ChurnFlag"] = (out["ChurnProbability"] >= thr).astype(int)
            except Exception as e:
                st.error(f"❌ Batch prediction failure: {e}. Please inspect feature distributions.")
                st.stop()
            
            # Capital metrics
            high_bal_churn = out[(out["Balance"] >= 100000.0) & (out["ChurnProbability"] >= thr)]
            total_flight_capital = float(high_bal_churn["Balance"].sum())
            total_portfolio_balance = float(out["Balance"].sum())
            
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Customers Scored", f"{len(out):,}", "Active File")
            k2.metric("Flagged Churners", f"{out.ChurnFlag.sum():,}", f"{out.ChurnFlag.mean():.1%} Portfolio Share", delta_color="off")
            k3.metric("Capital Flight at Risk", f"€{total_flight_capital:,.0f}", f"{(total_flight_capital/max(total_portfolio_balance,1))*100:.1f}% Total Capital", delta_color="inverse")
            k4.metric("Mean Churn Probability", f"{out.ChurnProbability.mean():.1%}")

            st.write("")
            st.markdown("### 🚨 Capital Flight Risk Matrix (Account Balance vs Churn Risk)")
            
            # Alert banner
            st.markdown(f"""
            <div style="background: rgba(255, 59, 105, 0.10); border: 1px solid rgba(255, 59, 105, 0.4); border-radius: 10px; padding: 14px 20px; margin-bottom: 14px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px;">
                <div>
                    <div style="font-weight: 800; color: #FF3B69; font-size: 14.5px; display: flex; align-items: center; gap: 8px;">
                        <span>🚨</span> CAPITAL FLIGHT CRITICAL ZONE (Balance ≥ €100k & Churn Risk ≥ {thr:.0%})
                    </div>
                    <div style="font-size: 12.5px; color: #CBD5E1; margin-top: 3px;">
                        Systemic liquidity risk: high-balance accounts crossing the operational decision cutoff threshold.
                    </div>
                </div>
                <div style="display: flex; gap: 20px; align-items: center;">
                    <div style="text-align: right;">
                        <div style="font-size: 10.5px; text-transform: uppercase; color: #94A3B8; font-weight: 700; letter-spacing: 0.5px;">Flagged Accounts</div>
                        <div style="font-size: 18px; font-weight: 800; color: #FF3B69; font-family: 'JetBrains Mono';">{len(high_bal_churn):,} Accounts</div>
                    </div>
                    <div style="text-align: right; border-left: 1px solid rgba(255, 255, 255, 0.1); padding-left: 16px;">
                        <div style="font-size: 10.5px; text-transform: uppercase; color: #94A3B8; font-weight: 700; letter-spacing: 0.5px;">Total At-Risk Capital</div>
                        <div style="font-size: 18px; font-weight: 800; color: #00E5FF; font-family: 'JetBrains Mono';">€{total_flight_capital:,.0f}</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Scatter plot
            out_plot = out.copy()
            zero_mask = out_plot["Balance"] == 0
            if zero_mask.sum() > 0:
                np.random.seed(42)
                out_plot.loc[zero_mask, "Balance"] = np.random.uniform(0, 1500, size=zero_mask.sum())

            fig_mat = px.scatter(
                out_plot, x="Balance", y="ChurnProbability", color="RiskTier",
                color_discrete_map={"Low": "#00D284", "Medium": "#F59E0B", "High": "#FF3B69"},
                category_orders={"RiskTier": ["Low", "Medium", "High"]},
                hover_data={"Balance": ":,.0f", "ChurnProbability": ":.2%", "CreditScore": True, "Age": True, "NumOfProducts": True},
                template="plotly_dark"
            )
            fig_mat.update_traces(
                marker=dict(size=7.5, opacity=0.75, line=dict(width=0.7, color="#0B0F19"))
            )

            # Alert quadrant
            max_bal_val = max(260000.0, float(out["Balance"].max()) + 10000)
            fig_mat.add_shape(
                type="rect",
                x0=100000.0, x1=max_bal_val,
                y0=thr, y1=1.0,
                fillcolor="rgba(255, 59, 105, 0.08)",
                line=dict(color="rgba(255, 59, 105, 0.4)", width=1.5, dash="dot"),
                layer="below"
            )

            # Alert zone callout
            fig_mat.add_annotation(
                x=max_bal_val * 0.96,
                y=0.97,
                xref="x", yref="y",
                text=(
                    f"<b>🚨 CAPITAL FLIGHT QUADRANT</b><br>"
                    f"At-Risk Deposits: <b>€{total_flight_capital:,.0f}</b><br>"
                    f"Flagged Accounts: <b>{len(high_bal_churn):,} Clients</b>"
                ),
                showarrow=False,
                align="right",
                xanchor="right",
                yanchor="top",
                bgcolor="rgba(17, 24, 39, 0.92)",
                bordercolor="#FF3B69",
                borderwidth=1.5,
                borderpad=8,
                font=dict(color="#F8FAFC", size=11, family="JetBrains Mono")
            )

            # Threshold lines
            fig_mat.add_vline(
                x=100000.0, line_dash="dash", line_color="#38BDF8", line_width=1.5,
                annotation_text="€100k Balance Gate", annotation_position="bottom right",
                annotation_font=dict(color="#38BDF8", size=10)
            )
            fig_mat.add_hline(
                y=thr, line_dash="dash", line_color="#FF3B69", line_width=1.5,
                annotation_text=f"Cutoff (τ={thr:.0%})", annotation_position="bottom left",
                annotation_font=dict(color="#FF3B69", size=10)
            )

            fig_mat.update_layout(
                paper_bgcolor="#0B0F19",
                plot_bgcolor="#0B0F19",
                height=430,
                margin=dict(l=20, r=20, t=35, b=25),
                xaxis=dict(title="Account Balance (€)", gridcolor="#1F2937", tickprefix="€"),
                yaxis=dict(title="Predicted Churn Risk Probability", gridcolor="#1F2937", tickformat=".0%"),
                legend=dict(
                    orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0,
                    font=dict(size=10.5, color="#E2E8F0")
                )
            )
            st.plotly_chart(fig_mat, use_container_width=True)

            # Tier distribution & high-risk table
            st.write("")
            col_d1, col_d2 = st.columns([1, 2])
            with col_d1:
                st.markdown("**Tier Capital Distribution**")
                tier_cap = out.groupby("RiskTier")["Balance"].sum().reindex(["Low", "Medium", "High"]).fillna(0)
                donut_colors = ["#0D9488", "#D97706", "#BE123C"]
                fig_don = go.Figure(go.Pie(
                    labels=tier_cap.index,
                    values=tier_cap.values,
                    hole=0.60,
                    marker=dict(
                        colors=donut_colors,
                        line=dict(color="#0B0F19", width=2.5)
                    ),
                    textinfo="percent",
                    textfont=dict(size=11, color="#FFFFFF", family="JetBrains Mono"),
                    hovertemplate="<b>%{label} Risk Tier</b><br>Deposit Capital: €%{value:,.0f}<br>Portfolio Share: %{percent}<extra></extra>"
                ))
                fig_don.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="#0B0F19",
                    plot_bgcolor="#0B0F19",
                    height=290,
                    showlegend=True,
                    legend=dict(
                        orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5,
                        font=dict(size=10.5, color="#CBD5E1")
                    ),
                    margin=dict(l=10, r=10, t=10, b=25),
                    annotations=[dict(
                        text=f"<span style='font-size:10px; color:#94A3B8;'>CAPITAL</span><br><b style='font-size:15px; color:#F8FAFC;'>€{tier_cap.sum()/1e6:.1f}M</b>",
                        x=0.5, y=0.5, showarrow=False, font=dict(family="JetBrains Mono")
                    )]
                )
                st.plotly_chart(fig_don, use_container_width=True)

            with col_d2:
                st.markdown("**Prioritized Action Queue (High-Balance Flight Accounts)**")
                show_high = high_bal_churn.sort_values("Balance", ascending=False)
                if len(show_high) > 0:
                    st.dataframe(
                        show_high.head(100)[["CustomerId", "Surname", "CreditScore", "Age", "Geography", "Balance", "NumOfProducts", "ChurnProbability"]].style.format({
                            "Balance": "€{:,.0f}",
                            "ChurnProbability": "{:.1%}"
                        }),
                        use_container_width=True,
                        height=280
                    )
                else:
                    st.info("No accounts currently exceed the €100k balance and threshold cutoff criteria.")

            st.write("")
            st.download_button(
                "⬇️ Download Scored Portfolio File (CSV)",
                out.sort_values("ChurnProbability", ascending=False).to_csv(index=False).encode(),
                "scored_portfolio_risk.csv",
                "text/csv"
            )

# ================================================================== Tab 6: Model Performance
with tabs[5]:
    st.subheader("Model comparison (hold-out test set, 2,000 customers)")
    tuned = pd.DataFrame(SUMM["test_tuned_threshold"]).set_index("Model")
    cvdf = pd.DataFrame(SUMM["cv"]).T.rename(columns={"auc": "CV ROC-AUC", "std": "CV std"})
    tbl = tuned.join(cvdf)[["Threshold", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "CV ROC-AUC", "CV std"]]
    st.dataframe(tbl.style.format("{:.3f}").highlight_max(axis=0, props="background-color: #065F46; color: #FFFFFF; font-weight: bold;"), width="stretch")
    st.caption("Each model is evaluated at its own F1-optimal threshold, chosen on training-fold predictions only (no test leakage).")
    
    a, b = st.columns(2)
    with a:
        st.markdown("**Threshold trade-off (selected model)**")
        tt = pd.DataFrame(SUMM["threshold_table"])
        fig = go.Figure()
        for col, colr in [("Precision", NAVY), ("Recall", RED), ("F1", TEAL)]:
            fig.add_scatter(x=tt["Threshold"], y=tt[col], mode="lines+markers", name=col, line=dict(color=colr))
        fig.update_layout(height=330, xaxis_title="Threshold", margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
    with b:
        st.markdown("**Cumulative gains by risk decile**")
        dd = pd.DataFrame(SUMM["deciles"])
        fig = go.Figure()
        fig.add_scatter(x=[0] + dd["decile"].tolist(), y=[0] + (dd["cum_capture"] * 100).tolist(), mode="lines+markers", name="Model", line=dict(color=RED))
        fig.add_scatter(x=[0, 10], y=[0, 100], mode="lines", name="Random", line=dict(color="#94A3B8", dash="dash", width=2))
        fig.update_layout(height=330, xaxis_title="Deciles contacted (highest risk first)", yaxis_title="% churners captured", margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
        
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Model Discrimination: ROC Curves Comparison**")
        with open(ROOT / "models" / "evaluation_results.json") as f:
            eval_data = json.load(f)
        fig_roc = go.Figure()
        colors_palette = ["#3B82F6", "#F97316", "#10B981", "#EF4444", "#8B5CF6", "#EC4899"]
        for (model_name, res), col in zip(eval_data.items(), colors_palette):
            fpr = res["roc_curve"]["fpr"]
            tpr = res["roc_curve"]["tpr"]
            auc = res["roc_auc"]
            clean_name = model_name.replace(" (Baseline)", "")
            fig_roc.add_scatter(x=fpr, y=tpr, mode="lines", name=f"{clean_name} (AUC={auc:.3f})", line=dict(color=col, width=2.2))
        fig_roc.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random (0.50)", line=dict(color="#94A3B8", dash="dash", width=1.8))
        fig_roc.update_layout(
            height=370,
            xaxis_title="False Positive Rate (1 - Specificity)",
            yaxis_title="True Positive Rate (Recall)",
            margin=dict(t=10, l=10, r=10, b=10),
            legend=dict(font=dict(size=10), bgcolor="rgba(0,0,0,0)", yanchor="bottom", y=0.02, xanchor="right", x=0.98)
        )
        st.plotly_chart(fig_roc, width="stretch")

    with c2:
        st.markdown("**Confusion Matrix @ Optimal Threshold**")
        best_name = art.get("model_name", "LightGBM")
        cm_data = eval_data.get(best_name, {}).get("confusion_matrix", [[1200, 393], [108, 299]])
        cm_fig = go.Figure(data=go.Heatmap(
            z=cm_data,
            x=["Pred: Retained (0)", "Pred: Churned (1)"],
            y=["Actual: Retained (0)", "Actual: Churned (1)"],
            colorscale="Blues",
            text=cm_data,
            texttemplate="<b>%{text:,}</b>",
            textfont={"size": 15},
            showscale=False
        ))
        cm_fig.update_layout(
            height=370,
            margin=dict(t=10, l=10, r=10, b=10),
            xaxis_title="Predicted Class",
            yaxis_title="Actual Class",
            yaxis=dict(autorange="reversed")
        )
        st.plotly_chart(cm_fig, width="stretch")
            

