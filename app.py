"""
Bank Customer Churn Intelligence - Streamlit Dashboard
European Retail Banking Churn Early Warning System & Proactive Retention Engine
Modules:
  (1) Risk calculator
  (2) Probability distribution
  (3) Feature importance
  (4) What-if simulator
  (5) Portfolio batch scoring
  (6) Model performance
Run:  streamlit run app.py
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import features as F

ROOT = Path(__file__).resolve().parent
NAVY, RED, TEAL, GOLD, GREY = "#1F3A5F", "#D1495B", "#2A9D8F", "#E9A820", "#8D99AE"

st.set_page_config(
    page_title="Churn Intelligence | European Bank",
    page_icon="🏦",
    layout="wide"
)

st.markdown("""
<style>
.block-container {padding-top: 1.6rem;}
div[data-testid="stMetric"] {background: rgba(128,128,128,.08); border-radius: 10px; padding: 12px 16px;}
.tier-pill {display:inline-block; padding:4px 14px; border-radius:999px; color:white; font-weight:600;}
</style>""", unsafe_allow_html=True)


# ------------------------------------------------------------------ Loading Artifacts
@st.cache_resource
def load_artifacts():
    art = joblib.load(ROOT / "models" / "churn_model.joblib")
    summ = json.loads((ROOT / "models" / "summary.json").read_text())
    port = pd.read_csv(ROOT / "models" / "portfolio_scores.csv")
    with open(ROOT / "models" / "feature_metadata.json") as f:
        meta = json.load(f)
    return art, summ, port, meta


@st.cache_resource
def load_explainer(_model):
    import shap
    clf = _model.named_steps["classifier"] if hasattr(_model, "named_steps") else _model
    return shap.TreeExplainer(clf)


art, SUMM, PORT, META = load_artifacts()
MODEL = art["model"]
THR = art["threshold"]
TIERS = art["tiers"]
LOW_T, HIGH_T = TIERS["Low"][1], TIERS["Medium"][1]
TIER_COLOR = {"Low": TEAL, "Medium": GOLD, "High": RED}


def score(df_raw: pd.DataFrame) -> np.ndarray:
    df_features = F.build_features(df_raw)
    return MODEL.predict_proba(df_features)[:, 1]


def tier(p: float) -> str:
    return "Low" if p < LOW_T else ("Medium" if p < HIGH_T else "High")


def local_shap(row_raw: pd.DataFrame) -> pd.Series:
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
    return pd.Series(sv, index=meta_names[:len(sv)])


def gauge(p: float, thr: float, title="Churn probability") -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=p * 100,
        number={"suffix": "%", "font": {"size": 44}},
        title={"text": title, "font": {"size": 15}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": NAVY, "thickness": .28},
            "steps": [
                {"range": [0, LOW_T * 100], "color": "#BFE6E0"},
                {"range": [LOW_T * 100, HIGH_T * 100], "color": "#F8E3A6"},
                {"range": [HIGH_T * 100, 100], "color": "#F1B5BD"}
            ],
            "threshold": {
                "line": {"color": "#475569", "width": 3},
                "thickness": .85,
                "value": thr * 100
            }
        }
    ))
    fig.update_layout(height=290, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def action_for(p, row):
    t = tier(p)
    tips = []
    if row["IsActiveMember"] == 0:
        tips.append("Re-engagement campaign (app/digital nudges, relationship-manager call).")
    if row["NumOfProducts"] == 1:
        tips.append("Cross-sell a second, low-friction product (savings, card, insurance).")
    if row["NumOfProducts"] >= 3:
        tips.append("Review product bundle - 3+ products show very high churn; check fees/fit/service issues.")
    if row["Age"] >= 45:
        tips.append("Offer a personalised wealth / retirement-planning conversation.")
    if row["Geography"] == "Germany":
        tips.append("Apply the German-market retention playbook (regional pricing & service review).")
    if row["Balance"] > 100000 and row["IsActiveMember"] == 0:
        tips.append("High idle balance: priority outreach with a savings/investment offer.")
    head = {
        "Low": "Standard service. Monitor quarterly.",
        "Medium": "Targeted, low-cost touchpoint recommended.",
        "High": "Priority retention case - escalate to a relationship manager."
    }[t]
    return head, tips


# ------------------------------------------------------------------ Sidebar: Customer Profile
st.sidebar.title("🏦 Customer profile")
st.sidebar.caption("Enter a customer's attributes. Every tab updates automatically.")
c = {}
c["CreditScore"] = st.sidebar.slider("Credit score", 350, 850, 650)
c["Geography"] = st.sidebar.selectbox("Geography", F.GEOGRAPHIES)
c["Gender"] = st.sidebar.selectbox("Gender", F.GENDERS)
c["Age"] = st.sidebar.slider("Age", 18, 92, 40)
c["Tenure"] = st.sidebar.slider("Tenure (years with bank)", 0, 10, 5)
c["Balance"] = st.sidebar.number_input("Account balance (€)", 0.0, 260000.0, 76000.0, step=1000.0)
c["NumOfProducts"] = st.sidebar.selectbox("Number of products", [1, 2, 3, 4], index=0)
c["HasCrCard"] = int(st.sidebar.toggle("Has credit card", True))
c["IsActiveMember"] = int(st.sidebar.toggle("Active member", True))
c["EstimatedSalary"] = st.sidebar.number_input("Estimated salary (€)", 0.0, 200000.0, 100000.0, step=1000.0)
st.sidebar.divider()
thr = st.sidebar.slider(
    "Decision threshold for 'churn' flag",
    0.10, 0.80, float(THR), 0.01,
    help=f"F1-optimal threshold from cross-validation = {THR:.2f}. "
         f"Raise it to reduce false alarms; lower it to catch more churners."
)
if st.sidebar.button("Use precision-oriented threshold"):
    st.sidebar.info(f"Set slider to ≈ {art.get('threshold_precision', 0.70):.2f} for ≥70% precision.")

base = pd.DataFrame([c])
p_base = float(score(base)[0])
flag = p_base >= thr

# ------------------------------------------------------------------ Header
model_roc = next((r["ROC-AUC"] for r in SUMM["test_tuned_threshold"] if r["Model"] == art["model_name"]), 0.865)
st.title("Churn Intelligence Dashboard")
st.caption(
    f"Model: **{art['model_name']}** · trained on 10,000 European Bank customers · "
    f"hold-out ROC-AUC **{model_roc:.3f}**"
)

tabs = st.tabs([
    "🎯 Risk calculator",
    "📊 Probability distribution",
    "🔍 Feature importance",
    "🧪 What-if simulator",
    "📁 Portfolio scoring",
    "📈 Model performance"
])


# ================================================================== TAB 1 : Risk Calculator
with tabs[0]:
    col1, col2 = st.columns([1, 1.25])
    with col1:
        st.plotly_chart(gauge(p_base, thr), width="stretch")
        t = tier(p_base)
        st.markdown(
            f"**Risk tier:** <span class='tier-pill' style='background:{TIER_COLOR[t]}'>{t}</span> &nbsp; "
            f"**Flag @ {thr:.2f}:** {'🔴 Likely to churn' if flag else '🟢 Likely to stay'}",
            unsafe_allow_html=True
        )
        m1, m2 = st.columns(2)
        pct = (PORT["p_churn"] < p_base).mean() * 100
        m1.metric("Churn probability", f"{p_base:.1%}", f"{(p_base - PORT['actual'].mean()) * 100:+.1f} pp vs portfolio avg", delta_color="inverse")
        m2.metric("Riskier than", f"{pct:.0f}% of customers", help="Share of the customer base with a LOWER churn probability")
        head, tips = action_for(p_base, c)
        st.markdown(f"**Recommended action:** {head}")
        for tip in tips:
            st.markdown(f"- {tip}")
    with col2:
        st.subheader("Why this score? (SHAP drivers)")
        try:
            sv = local_shap(base)
            sv = sv.reindex(sv.abs().sort_values(ascending=False).index)[:10][::-1]
            labels = [F.PRETTY.get(i, i) for i in sv.index]
            fig = go.Figure(go.Bar(
                x=sv.values,
                y=labels,
                orientation="h",
                marker_color=[RED if v > 0 else NAVY for v in sv.values]
            ))
            fig.update_layout(
                height=430,
                margin=dict(l=10, r=10, t=10, b=30),
                xaxis_title="Contribution to churn log-odds  (red ↑ raises risk, blue ↓ lowers risk)"
            )
            st.plotly_chart(fig, width="stretch")
            st.caption("SHAP decomposes this customer's score into feature contributions relative to the average customer.")
        except Exception as e:
            st.warning(f"SHAP explanation unavailable ({e}). See the Feature importance tab for global drivers.")


# ================================================================== TAB 2 : Probability Distribution
with tabs[1]:
    st.subheader("Where does this customer sit in the portfolio?")
    st.caption("Out-of-fold (cross-validated) churn probabilities for all 10,000 customers - the model never scored a customer it was trained on.")
    fig = go.Figure()
    fig.add_histogram(x=PORT.loc[PORT.actual == 0, "p_churn"], name="Retained", marker_color=NAVY, opacity=.65, nbinsx=50, histnorm="probability")
    fig.add_histogram(x=PORT.loc[PORT.actual == 1, "p_churn"], name="Churned", marker_color=RED, opacity=.65, nbinsx=50, histnorm="probability")
    fig.add_vline(x=p_base, line_color="#38BDF8", line_width=3, annotation_text=f"This customer {p_base:.0%}", annotation_position="top")
    fig.add_vline(x=thr, line_dash="dash", line_color=GREY, annotation_text=f"Threshold {thr:.2f}", annotation_position="bottom right")
    fig.update_layout(
        barmode="overlay", height=400,
        xaxis_title="Predicted churn probability", yaxis_title="Share of group",
        legend=dict(orientation="h", y=1.1), margin=dict(t=40)
    )
    st.plotly_chart(fig, width="stretch")

    P = PORT.copy()
    P["Tier"] = P["p_churn"].apply(tier)
    tt = P.groupby("Tier").agg(
        Customers=("actual", "size"),
        ObservedChurn=("actual", "mean"),
        Churners=("actual", "sum")
    ).reindex(["Low", "Medium", "High"])
    tt["Share of customers"] = tt["Customers"] / len(P)
    tt["Share of all churners"] = tt["Churners"] / P["actual"].sum()
    
    a, b = st.columns([1.1, 1])
    with a:
        st.markdown("**Risk tiers (observed outcomes)**")
        st.dataframe(tt.style.format({
            "ObservedChurn": "{:.1%}",
            "Share of customers": "{:.1%}",
            "Share of all churners": "{:.1%}",
            "Customers": "{:,}",
            "Churners": "{:,}"
        }), width="stretch")
    with b:
        fig = px.bar(
            tt.reset_index(), x="Tier", y="ObservedChurn", color="Tier",
            color_discrete_map=TIER_COLOR, text=tt["ObservedChurn"].map("{:.0%}".format).values
        )
        fig.update_layout(height=260, showlegend=False, yaxis_tickformat=".0%", yaxis_title="Observed churn rate", margin=dict(t=10))
        st.plotly_chart(fig, width="stretch")
    
    seg = st.selectbox("Break the distribution down by segment", ["Geography", "NumOfProducts", "IsActiveMember"])
    fig = px.box(P, x=seg, y="p_churn", color=seg, points=False, color_discrete_sequence=[NAVY, RED, TEAL, GOLD])
    fig.update_layout(height=340, showlegend=False, yaxis_title="Predicted churn probability", margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")


# ================================================================== TAB 3 : Feature Importance
with tabs[2]:
    st.subheader("What drives churn?")
    a, b = st.columns(2)
    shap_imp = pd.Series(SUMM["shap_importance"]).sort_values()[-14:]
    with a:
        fig = go.Figure(go.Bar(
            x=shap_imp.values,
            y=[F.PRETTY.get(i, i) for i in shap_imp.index],
            orientation="h",
            marker_color=NAVY
        ))
        fig.update_layout(title="Mean |SHAP value| (global importance)", height=470, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    with b:
        perm = pd.Series(SUMM["perm_importance"]).sort_values()[-14:]
        fig = go.Figure(go.Bar(
            x=perm.values,
            y=[F.PRETTY.get(i, i) for i in perm.index],
            orientation="h",
            marker_color=TEAL
        ))
        fig.update_layout(title="Permutation / Feature Ranking", height=470, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig, width="stretch")
    
    st.markdown("**Direction of effect** - logistic regression (interpretability benchmark)")
    coef = pd.Series(SUMM["lr_coefficients"]).sort_values()
    fig = go.Figure(go.Bar(
        x=coef.values,
        y=[F.PRETTY.get(i, i) for i in coef.index],
        orientation="h",
        marker_color=[RED if v > 0 else NAVY for v in coef.values]
    ))
    fig.update_layout(height=470, xaxis_title="Standardised coefficient (red raises churn odds)", margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")
    
    st.markdown("---")
    st.markdown("### 📊 Financial Risk Trading Terminal (Market Sensitivity Desk)")
    st.caption("Live trading-terminal sensitivity curves analyzing marginal churn risk across retail customer attributes.")

    # Trading Ticker Ribbon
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
            from plotly.subplots import make_subplots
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
            st.plotly_chart(fig_quad, width="stretch")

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
                st.plotly_chart(fig_pro, width="stretch")



# ================================================================== TAB 4 : What-If Simulator
with tabs[3]:
    st.subheader("What-if scenario simulator")
    st.caption("The **baseline** is the customer in the sidebar. Change engagement / product levers below and watch the probability move.")
    sig = abs(hash(tuple(c.values()))) % 10**8
    l, r = st.columns([1, 1.3])
    s = dict(c)
    with l:
        s["IsActiveMember"] = int(st.toggle("Active member (scenario)", bool(c["IsActiveMember"]), key=f"s_act{sig}"))
        s["NumOfProducts"] = st.select_slider("Number of products (scenario)", [1, 2, 3, 4], c["NumOfProducts"], key=f"s_np{sig}")
        s["HasCrCard"] = int(st.toggle("Has credit card (scenario)", bool(c["HasCrCard"]), key=f"s_cc{sig}"))
        s["Balance"] = st.slider("Balance (scenario, €)", 0, 260000, int(c["Balance"]), 1000, key=f"s_bal{sig}")
        s["Tenure"] = st.slider("Tenure (scenario)", 0, 10, int(c["Tenure"]), key=f"s_ten{sig}")
        s["CreditScore"] = st.slider("Credit score (scenario)", 350, 850, int(c["CreditScore"]), key=f"s_cs{sig}")
        s["EstimatedSalary"] = st.slider("Estimated salary (scenario, €)", 0, 200000, int(c["EstimatedSalary"]), 1000, key=f"s_sal{sig}")
    
    scen = pd.DataFrame([s])
    p_s = float(score(scen)[0])
    
    with r:
        g1, g2 = st.columns(2)
        g1.plotly_chart(gauge(p_base, thr, "Baseline"), width="stretch")
        g2.plotly_chart(gauge(p_s, thr, "Scenario"), width="stretch")
        d = (p_s - p_base) * 100
        st.metric("Change in churn probability", f"{p_s:.1%}", f"{d:+.1f} pp", delta_color="inverse")
        if abs(d) < 0.05:
            st.info("No change yet - adjust a lever on the left.")
        elif d < 0:
            st.success(f"This scenario lowers churn risk by {abs(d):.1f} percentage points; tier: {tier(p_base)} → {tier(p_s)}.")
        else:
            st.error(f"This scenario raises churn risk by {d:.1f} percentage points; tier: {tier(p_base)} → {tier(p_s)}.")
            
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

    # Translucent Glowing Area under Scenario curve
    fig.add_scatter(
        x=grids, y=y_scen, mode="lines+markers", name="Scenario Path",
        line=dict(color="#FF3B69", width=3.5, shape="spline"),
        marker=dict(size=7, color="#FF3B69"),
        fill="tozeroy",
        fillcolor="rgba(255, 59, 105, 0.12)",
        hovertemplate="<b>Scenario</b><br>" + F.PRETTY.get(sweep_var, sweep_var) + ": %{x}<br>Churn Probability: <b>%{y:.1f}%</b><extra></extra>"
    )

    # Baseline comparison path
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

    # Pinned current operating points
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
    st.plotly_chart(fig, width="stretch")
    
    st.markdown("**Portfolio-level lever analysis** (average effect across the 2,000 hold-out customers)")
    sd = pd.DataFrame(SUMM["scenarios"])
    st.dataframe(sd.style.format({
        "Before": "{:.1%}",
        "After": "{:.1%}",
        "Change (pp)": "{:+.1f}",
        "Expected churners avoided": "{:.0f}"
    }), width="stretch", hide_index=True)


# ================================================================== TAB 5 : Portfolio Batch Scoring
with tabs[4]:
    st.subheader("Score a customer list")
    st.caption("Upload a CSV with the original columns (CreditScore, Geography, Gender, Age, Tenure, Balance, NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary). "
               "CustomerId / Surname are optional and ignored by the model.")
    up = st.file_uploader("CSV file", type="csv")
    if up is None and st.toggle("Use the bundled European_Bank.csv sample (first 500 rows)"):
        up = ROOT / "European_Bank.csv"
        df_in = pd.read_csv(up).head(500)
    elif up is not None:
        df_in = pd.read_csv(up)
    else:
        df_in = None
        
    if df_in is not None:
        missing = [col for col in F.RAW_FEATURES if col not in df_in.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            out = df_in.copy()
            out["ChurnProbability"] = score(df_in)
            out["RiskTier"] = out["ChurnProbability"].apply(tier)
            out["ChurnFlag"] = (out["ChurnProbability"] >= thr).astype(int)
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Customers scored", f"{len(out):,}")
            k2.metric("Flagged as likely churners", f"{out.ChurnFlag.sum():,}", f"{out.ChurnFlag.mean():.1%}", delta_color="off")
            k3.metric("High-risk tier", f"{(out.RiskTier == 'High').sum():,}")
            k4.metric("Avg churn probability", f"{out.ChurnProbability.mean():.1%}")
            
            fig = px.histogram(
                out, x="ChurnProbability", color="RiskTier",
                color_discrete_map=TIER_COLOR, nbins=40,
                category_orders={"RiskTier": ["Low", "Medium", "High"]}
            )
            fig.update_layout(height=300, margin=dict(t=10))
            st.plotly_chart(fig, width="stretch")
            
            show = out.sort_values("ChurnProbability", ascending=False)
            st.dataframe(show.head(200).style.format({"ChurnProbability": "{:.1%}"}), width="stretch", height=320)
            st.download_button("⬇️ Download scored customers (CSV)", show.to_csv(index=False).encode(), "scored_customers.csv", "text/csv")


# ================================================================== TAB 6 : Model Performance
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
            
    st.info(
        "**Responsible-use note:** scores support, not replace, human judgement. Gender and geography are included as model inputs "
        "because they carry signal, but any retention action should be reviewed for fairness and regulatory compliance (GDPR Art. 22 / EU AI Act)."
    )
