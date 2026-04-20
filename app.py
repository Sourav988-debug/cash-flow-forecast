import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import os

# ── PAGE CONFIG ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SAP BDC | Cash Flow Intelligence",
    page_icon="💹",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CUSTOM CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

/* Dark background */
.stApp {
    background-color: #0a0e1a;
    color: #e2e8f0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #0f1524;
    border-right: 1px solid #1e2d4a;
}

/* KPI Cards */
.kpi-card {
    background: linear-gradient(135deg, #0f1f3d 0%, #0a1628 100%);
    border: 1px solid #1e3a5f;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    transition: all 0.3s ease;
}
.kpi-card:hover {
    border-color: #3b82f6;
    box-shadow: 0 0 20px rgba(59,130,246,0.15);
    transform: translateY(-2px);
}
.kpi-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #64748b;
    margin-bottom: 8px;
    font-family: 'IBM Plex Mono', monospace;
}
.kpi-value {
    font-size: 28px;
    font-weight: 700;
    font-family: 'IBM Plex Mono', monospace;
    line-height: 1.1;
}
.kpi-value.positive { color: #34d399; }
.kpi-value.negative { color: #f87171; }
.kpi-value.neutral  { color: #60a5fa; }
.kpi-delta {
    font-size: 12px;
    font-family: 'IBM Plex Mono', monospace;
    margin-top: 6px;
    color: #64748b;
}

/* Section headers */
.section-header {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #3b82f6;
    border-bottom: 1px solid #1e3a5f;
    padding-bottom: 8px;
    margin-bottom: 16px;
    margin-top: 8px;
}

/* Badge */
.badge {
    display: inline-block;
    background: #1e3a5f;
    color: #60a5fa;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.1em;
    padding: 3px 10px;
    border-radius: 20px;
    margin-right: 6px;
}
.badge.green { background: #064e3b; color: #34d399; }
.badge.orange { background: #431407; color: #fb923c; }

/* Page title */
.page-title {
    font-family: 'IBM Plex Sans', sans-serif;
    font-size: 26px;
    font-weight: 700;
    color: #f1f5f9;
    letter-spacing: -0.02em;
}
.page-subtitle {
    font-size: 13px;
    color: #64748b;
    font-family: 'IBM Plex Mono', monospace;
    margin-top: 4px;
}

/* Forecast table */
.forecast-row-positive { color: #34d399; }
.forecast-row-negative { color: #f87171; }

div[data-testid="stMetric"] {
    background: #0f1f3d;
    border: 1px solid #1e3a5f;
    border-radius: 10px;
    padding: 12px 16px;
}
</style>
""", unsafe_allow_html=True)


# ── DATA LOADERS ──────────────────────────────────────────────────────────────
@st.cache_data
def load_clean():
    path = "data/cash_flow_clean.csv"
    if not os.path.exists(path):
        st.error("❌ 'data/cash_flow_clean.csv' not found. Run ml/preprocess.py first.")
        st.stop()
    df = pd.read_csv(path, parse_dates=["ds"])
    return df

@st.cache_data
def load_forecast():
    path = "data/forecast_results.csv"
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, parse_dates=["ds"])
    return df

@st.cache_data
def load_raw():
    path = "data/cash_flow_raw.csv"
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, parse_dates=["POSTING_DATE"])
    return df


# ── HELPERS ───────────────────────────────────────────────────────────────────
def fmt_currency(val):
    if abs(val) >= 1_000_000:
        return f"${val/1_000_000:.2f}M"
    elif abs(val) >= 1_000:
        return f"${val/1_000:.1f}K"
    return f"${val:.0f}"

CHART_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="IBM Plex Mono", color="#94a3b8", size=11),
    xaxis=dict(gridcolor="#1e2d4a", linecolor="#1e2d4a", tickcolor="#1e2d4a"),
    yaxis=dict(gridcolor="#1e2d4a", linecolor="#1e2d4a", tickcolor="#1e2d4a"),
    margin=dict(l=20, r=20, t=40, b=20),
    hoverlabel=dict(bgcolor="#0f1f3d", bordercolor="#3b82f6",
                    font=dict(family="IBM Plex Mono", color="#e2e8f0")),
)


# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:16px 0 8px 0'>
        <div style='font-family:IBM Plex Mono;font-size:13px;font-weight:700;
                    color:#3b82f6;letter-spacing:0.1em;'>SAP BDC</div>
        <div style='font-family:IBM Plex Sans;font-size:18px;font-weight:700;
                    color:#f1f5f9;margin-top:2px;'>Cash Flow Intelligence</div>
        <div style='font-size:11px;color:#475569;margin-top:4px;
                    font-family:IBM Plex Mono;'>Powered by AutoTS + MLflow</div>
    </div>
    <hr style='border-color:#1e2d4a;margin:12px 0;'>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["📊 Overview", "🔮 Forecast", "🔍 Data Explorer", "🤖 Model Info"],
        label_visibility="collapsed",
    )

    df_clean   = load_clean()
    df_forecast = load_forecast()
    df_raw     = load_raw()

    st.markdown("<hr style='border-color:#1e2d4a;margin:16px 0;'>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style='font-family:IBM Plex Mono;font-size:10px;color:#475569;line-height:1.8;'>
        <div>DATA SOURCE &nbsp;&nbsp; SAP S/4HANA (simulated)</div>
        <div>RECORDS &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; {len(df_raw) if df_raw is not None else 'N/A'}</div>
        <div>MONTHS &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; {len(df_clean)}</div>
        <div>FORECAST &nbsp;&nbsp;&nbsp;&nbsp;&nbsp; {'✅ Ready' if df_forecast is not None else '⚠️ Run train.py'}</div>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "📊 Overview":

    st.markdown("""
    <div class='page-title'>Cash Flow Overview</div>
    <div class='page-subtitle'>SAP Business Data Cloud · Intelligent Application · Working Capital</div>
    <br>
    """, unsafe_allow_html=True)

    # ── KPI ROW ───────────────────────────────────────────────────────────────
    total_inflow   = df_clean["inflow"].sum()
    total_outflow  = df_clean["outflow"].sum()
    net_total      = df_clean["net_cashflow"].sum()
    avg_monthly    = df_clean["net_cashflow"].mean()
    last_month_net = df_clean["net_cashflow"].iloc[-1]

    c1, c2, c3, c4 = st.columns(4)
    kpis = [
        (c1, "Total Inflow",       fmt_currency(total_inflow),   "positive", "All periods"),
        (c2, "Total Outflow",      fmt_currency(total_outflow),  "negative", "All periods"),
        (c3, "Net Cash Flow",      fmt_currency(net_total),      "positive" if net_total >= 0 else "negative", "Cumulative"),
        (c4, "Avg Monthly Net",    fmt_currency(avg_monthly),    "neutral",  f"{len(df_clean)} months"),
    ]
    for col, label, value, cls, sub in kpis:
        with col:
            st.markdown(f"""
            <div class='kpi-card'>
                <div class='kpi-label'>{label}</div>
                <div class='kpi-value {cls}'>{value}</div>
                <div class='kpi-delta'>{sub}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── MAIN CHART: Inflow vs Outflow ─────────────────────────────────────────
    st.markdown("<div class='section-header'>Monthly Cash Flow · Inflow vs Outflow</div>", unsafe_allow_html=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df_clean["ds"], y=df_clean["inflow"],
        name="Inflow", marker_color="#34d399", opacity=0.85,
    ))
    fig.add_trace(go.Bar(
        x=df_clean["ds"], y=df_clean["outflow"],
        name="Outflow", marker_color="#f87171", opacity=0.85,
    ))
    fig.add_trace(go.Scatter(
        x=df_clean["ds"], y=df_clean["net_cashflow"],
        name="Net Cash Flow", mode="lines+markers",
        line=dict(color="#60a5fa", width=2.5),
        marker=dict(size=5, color="#60a5fa"),
    ))
    fig.update_layout(**CHART_LAYOUT, barmode="group", height=380,
                      legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h",
                                  yanchor="bottom", y=1.02))
    st.plotly_chart(fig, use_container_width=True)

    # ── BOTTOM ROW: Trend + Cumulative ────────────────────────────────────────
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("<div class='section-header'>Net Cash Flow Trend</div>", unsafe_allow_html=True)
        df_clean["cumulative"] = df_clean["net_cashflow"].cumsum()
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=df_clean["ds"], y=df_clean["net_cashflow"],
            fill="tozeroy",
            fillcolor="rgba(59,130,246,0.1)",
            line=dict(color="#3b82f6", width=2),
            name="Net Cash Flow",
        ))
        fig2.update_layout(**CHART_LAYOUT, height=280)
        st.plotly_chart(fig2, use_container_width=True)

    with col_r:
        st.markdown("<div class='section-header'>Cumulative Cash Position</div>", unsafe_allow_html=True)
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=df_clean["ds"], y=df_clean["cumulative"],
            fill="tozeroy",
            fillcolor="rgba(52,211,153,0.1)",
            line=dict(color="#34d399", width=2),
            name="Cumulative",
        ))
        fig3.update_layout(**CHART_LAYOUT, height=280)
        st.plotly_chart(fig3, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — FORECAST
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Forecast":

    st.markdown("""
    <div class='page-title'>6-Month Cash Flow Forecast</div>
    <div class='page-subtitle'>AutoTS · Time Series · MLflow Tracked</div>
    <br>
    """, unsafe_allow_html=True)

    if df_forecast is None:
        st.warning("⚠️ Forecast not found. Please run `python ml/train.py` first.")
        st.stop()

    # ── FORECAST KPIs ─────────────────────────────────────────────────────────
    avg_forecast = df_forecast["forecast"].mean()
    max_forecast = df_forecast["forecast"].max()
    min_forecast = df_forecast["forecast"].min()
    trend        = "📈 Positive" if df_forecast["forecast"].iloc[-1] > df_forecast["forecast"].iloc[0] else "📉 Negative"

    c1, c2, c3, c4 = st.columns(4)
    for col, label, val, cls in [
        (c1, "Avg Forecast",     fmt_currency(avg_forecast), "neutral"),
        (c2, "Peak Month",       fmt_currency(max_forecast), "positive"),
        (c3, "Lowest Month",     fmt_currency(min_forecast), "negative"),
        (c4, "Trend Direction",  trend,                      "neutral"),
    ]:
        with col:
            st.markdown(f"""
            <div class='kpi-card'>
                <div class='kpi-label'>{label}</div>
                <div class='kpi-value {cls}' style='font-size:22px;'>{val}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── FORECAST CHART ────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Historical + Forecast with Confidence Interval</div>",
                unsafe_allow_html=True)

    n_history = 12
    history   = df_clean.tail(n_history)[["ds", "net_cashflow"]]

    fig = go.Figure()

    # Confidence band
    fig.add_trace(go.Scatter(
        x=pd.concat([df_forecast["ds"], df_forecast["ds"][::-1]]),
        y=pd.concat([df_forecast["upper"], df_forecast["lower"][::-1]]),
        fill="toself", fillcolor="rgba(59,130,246,0.08)",
        line=dict(color="rgba(0,0,0,0)"),
        name="95% Confidence", showlegend=True,
    ))
    # Historical
    fig.add_trace(go.Scatter(
        x=history["ds"], y=history["net_cashflow"],
        mode="lines+markers",
        name="Historical (last 12M)",
        line=dict(color="#94a3b8", width=2, dash="dot"),
        marker=dict(size=5),
    ))
    # Forecast
    fig.add_trace(go.Scatter(
        x=df_forecast["ds"], y=df_forecast["forecast"],
        mode="lines+markers",
        name="Forecast",
        line=dict(color="#60a5fa", width=3),
        marker=dict(size=8, symbol="diamond", color="#60a5fa",
                    line=dict(color="#1e3a5f", width=2)),
    ))
    # Divider line
    last_hist = history["ds"].iloc[-1]
    fig.add_vline(x=str(last_hist), line_dash="dash", line_color="#475569",
                  annotation_text="Forecast Start", annotation_font_color="#64748b")

    fig.update_layout(**CHART_LAYOUT, height=420,
                      legend=dict(bgcolor="rgba(0,0,0,0)", orientation="h",
                                  yanchor="bottom", y=1.02))
    st.plotly_chart(fig, use_container_width=True)

    # ── FORECAST TABLE ────────────────────────────────────────────────────────
    st.markdown("<div class='section-header'>Forecast Detail Table</div>", unsafe_allow_html=True)

    display_df = df_forecast.copy()
    display_df["Month"]     = display_df["ds"].dt.strftime("%B %Y")
    display_df["Forecast"]  = display_df["forecast"].apply(fmt_currency)
    display_df["Upper (95%)"] = display_df["upper"].apply(fmt_currency)
    display_df["Lower (95%)"] = display_df["lower"].apply(fmt_currency)
    display_df["Signal"]    = display_df["forecast"].apply(
        lambda x: "🟢 Positive" if x >= 0 else "🔴 Negative"
    )
    st.dataframe(
        display_df[["Month", "Forecast", "Upper (95%)", "Lower (95%)", "Signal"]],
        use_container_width=True, hide_index=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — DATA EXPLORER
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Data Explorer":

    st.markdown("""
    <div class='page-title'>Data Explorer</div>
    <div class='page-subtitle'>Raw SAP S/4HANA Data Product · Foundation Services Layer</div>
    <br>
    """, unsafe_allow_html=True)

    if df_raw is None:
        st.warning("Raw data not found.")
        st.stop()

    df_r = df_raw.dropna(subset=["POSTING_DATE", "AMOUNT"])

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='section-header'>Flow Type Breakdown</div>", unsafe_allow_html=True)
        flow_summary = df_r.groupby("FLOW_TYPE")["AMOUNT"].sum().reset_index()
        fig = px.pie(flow_summary, values="AMOUNT", names="FLOW_TYPE",
                     color_discrete_sequence=["#34d399", "#f87171"],
                     hole=0.55)
        fig.update_layout(**CHART_LAYOUT, height=300,
                          showlegend=True,
                          legend=dict(bgcolor="rgba(0,0,0,0)"))
        fig.update_traces(textfont_color="#e2e8f0")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("<div class='section-header'>Amount by Company Code</div>", unsafe_allow_html=True)
        company_summary = df_r.groupby("COMPANY_CODE")["AMOUNT"].sum().reset_index()
        fig2 = px.bar(company_summary, x="COMPANY_CODE", y="AMOUNT",
                      color_discrete_sequence=["#3b82f6"])
        fig2.update_layout(**CHART_LAYOUT, height=300)
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("<div class='section-header'>Currency Distribution</div>", unsafe_allow_html=True)
    currency_counts = df_r["CURRENCY"].value_counts().reset_index()
    currency_counts.columns = ["Currency", "Count"]
    fig3 = px.bar(currency_counts, x="Currency", y="Count",
                  color="Currency",
                  color_discrete_sequence=["#60a5fa", "#34d399", "#fb923c", "#a78bfa"])
    fig3.update_layout(**CHART_LAYOUT, height=280, showlegend=False)
    st.plotly_chart(fig3, use_container_width=True)

    st.markdown("<div class='section-header'>Raw Data Sample (50 rows)</div>", unsafe_allow_html=True)
    st.dataframe(df_r.head(50), use_container_width=True, hide_index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — MODEL INFO
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 Model Info":

    st.markdown("""
    <div class='page-title'>Model & Pipeline Info</div>
    <div class='page-subtitle'>SAP Databricks · AutoTS · MLflow · Delta Share Simulation</div>
    <br>
    """, unsafe_allow_html=True)

    st.markdown("<div class='section-header'>Architecture Overview</div>", unsafe_allow_html=True)
    st.markdown("""
    <div style='font-family:IBM Plex Mono;font-size:12px;line-height:2.2;
                background:#0f1f3d;border:1px solid #1e3a5f;border-radius:10px;
                padding:20px 24px;color:#94a3b8;'>
        <span style='color:#34d399;'>SAP S/4HANA</span> (simulated)
        &nbsp;──▶&nbsp;
        <span style='color:#60a5fa;'>Foundation Services</span> (data products)
        &nbsp;──▶&nbsp;
        <span style='color:#a78bfa;'>SAP Datasphere</span> (preprocessing)
        &nbsp;──▶&nbsp;
        <span style='color:#fb923c;'>SAP Databricks</span> (AutoTS + MLflow)
        &nbsp;──▶&nbsp;
        <span style='color:#f472b6;'>Delta Share</span> (zero-copy)
        &nbsp;──▶&nbsp;
        <span style='color:#34d399;'>SAP Analytics Cloud</span> (this dashboard)
    </div>
    <br>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='section-header'>ML Pipeline Details</div>", unsafe_allow_html=True)
        details = {
            "Framework"        : "AutoTS",
            "Tracking"         : "MLflow",
            "Forecast Horizon" : "6 months",
            "Frequency"        : "Monthly (MS)",
            "Confidence Level" : "95%",
            "Validation"       : "Backwards walk-forward",
            "Target Variable"  : "net_cashflow",
            "Data Source"      : "SAP S/4HANA (simulated)",
        }
        for k, v in details.items():
            st.markdown(f"""
            <div style='display:flex;justify-content:space-between;
                        border-bottom:1px solid #1e2d4a;padding:8px 0;
                        font-family:IBM Plex Mono;font-size:12px;'>
                <span style='color:#64748b;'>{k}</span>
                <span style='color:#e2e8f0;'>{v}</span>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='section-header'>SAP BDC Simulation Map</div>", unsafe_allow_html=True)
        mapping = {
            "Data Product"      : "cash_flow_raw.csv",
            "Foundation Svc"    : "preprocess.py",
            "Databricks ML"     : "train.py (AutoTS)",
            "MLflow Registry"   : "mlruns/ folder",
            "Delta Share"       : "forecast_results.csv",
            "Analytics Cloud"   : "app.py (this dashboard)",
            "Cockpit"           : "Sidebar Navigation",
        }
        for k, v in mapping.items():
            st.markdown(f"""
            <div style='display:flex;justify-content:space-between;
                        border-bottom:1px solid #1e2d4a;padding:8px 0;
                        font-family:IBM Plex Mono;font-size:12px;'>
                <span style='color:#64748b;'>{k}</span>
                <span style='color:#60a5fa;'>{v}</span>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br><div class='section-header'>MLflow Experiment Tracker</div>",
                unsafe_allow_html=True)
    st.info("💡 To view full MLflow experiment tracking UI, run in terminal:  `mlflow ui`  → open http://127.0.0.1:5000")
