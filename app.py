"""Professional Streamlit dashboard for LazyWave 5G/LTE drive-test analysis."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.labeling import add_labels
from src.ai_chatbot import generate_chatbot_answer
from src.llm_prompt import create_llm_prompt
from src.model import train_all_models, train_quality_model
from src.preprocessing import read_tems_csv
from src.recommendation_engine import add_recommendations, summarize_area
from src.report_generator import build_predictive_insights, generate_pdf_report
from src.sample_data import write_sample_files

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

st.set_page_config(
    page_title="LazyWave Network Intelligence",
    page_icon="📶",
    layout="wide",
    initial_sidebar_state="expanded",
)

OPERATOR_OPTIONS = ["CelcomDigi", "TM Unifi", "Maxis", "U Mobile"]
OPERATOR_META = {
    "CelcomDigi": {"abbr": "CD", "tag": "5G Consumer + Enterprise", "color": "#f6c90e"},
    "TM Unifi": {"abbr": "TM", "tag": "Fixed-Mobile Convergence", "color": "#ff6f00"},
    "Maxis": {"abbr": "MX", "tag": "Mobile Broadband", "color": "#65b32e"},
    "U Mobile": {"abbr": "UM", "tag": "Mobile Challenger", "color": "#e31b8f"},
}

def inject_css() -> None:
    """Apply a telco/NW themed UI layer using Streamlit-safe HTML/CSS."""
    st.markdown(
        """
        <style>
        :root {
            --lw-bg: #f5f8fc;
            --lw-panel: #ffffff;
            --lw-border: #d8e1ec;
            --lw-ink: #0f172a;
            --lw-muted: #64748b;
            --lw-blue: #0b7cff;
            --lw-navy: #06152b;
            --lw-cyan: #00bcd4;
            --lw-green: #22a06b;
            --lw-red: #e5484d;
            --lw-amber: #f59e0b;
        }
        .stApp {
            background:
                radial-gradient(circle at 9% 8%, rgba(11, 124, 255, 0.10), transparent 25%),
                radial-gradient(circle at 94% 8%, rgba(0, 188, 212, 0.10), transparent 23%),
                linear-gradient(180deg, #f8fbff 0%, #eef4fb 100%);
            color: var(--lw-ink);
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #ffffff 0%, #eef4fb 100%);
            border-right: 1px solid var(--lw-border);
        }
        [data-testid="stHeader"] {
            background: rgba(248, 251, 255, 0.82);
            backdrop-filter: blur(12px);
            border-bottom: 1px solid rgba(216, 225, 236, 0.65);
        }
        h1, h2, h3 { color: var(--lw-ink); letter-spacing: -0.02em; }
        p, li, span, div { color: inherit; }
        .block-container { padding-top: 1.15rem; max-width: 1480px; }
        .hero-card {
            position: relative;
            padding: 28px 32px;
            border: 1px solid var(--lw-border);
            border-radius: 22px;
            background:
                linear-gradient(110deg, rgba(255,255,255,0.96), rgba(239,246,255,0.92)),
                repeating-linear-gradient(90deg, rgba(11,124,255,0.055) 0 1px, transparent 1px 56px),
                repeating-linear-gradient(0deg, rgba(11,124,255,0.045) 0 1px, transparent 1px 56px);
            box-shadow: 0 16px 42px rgba(15, 23, 42, 0.08);
            overflow: hidden;
            margin-bottom: 18px;
        }
        .hero-card:after {
            content: "";
            position: absolute;
            width: 340px; height: 340px;
            right: -95px; top: -110px;
            background: radial-gradient(circle, rgba(11,124,255,0.16), rgba(0,188,212,0.06) 58%, transparent 70%);
            border-radius: 999px;
        }
        .hero-kicker {
            display: inline-flex;
            gap: 8px;
            align-items: center;
            padding: 7px 12px;
            border-radius: 999px;
            background: #e7f1ff;
            border: 1px solid #bfd9ff;
            color: #0756b8;
            font-size: 13px;
            font-weight: 800;
            margin-bottom: 12px;
        }
        .hero-title {
            font-size: 39px;
            line-height: 1.05;
            font-weight: 900;
            color: #06152b;
            margin: 0;
            max-width: 1040px;
        }
        .hero-subtitle {
            max-width: 1040px;
            margin-top: 12px;
            color: #475569;
            font-size: 16px;
            line-height: 1.55;
        }
        .pipeline { display: flex; gap: 12px; flex-wrap: wrap; margin-top: 18px; }
        .pipeline-step {
            min-width: 172px;
            padding: 12px 14px;
            border: 1px solid #cfe0f6;
            border-radius: 15px;
            background: #ffffff;
            color: #0f355d;
            font-size: 13px;
            font-weight: 800;
            box-shadow: 0 8px 18px rgba(15, 23, 42, 0.06);
        }
        .section-label {
            display: inline-block;
            padding: 6px 10px;
            border: 1px solid #bed7f8;
            border-radius: 999px;
            background: #e8f2ff;
            color: #0756b8;
            font-size: 12px;
            font-weight: 900;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin: 18px 0 10px 0;
        }
        .operator-card, .network-card, .insight-card, .kpi-tile, .scope-card, .math-card {
            padding: 18px;
            border-radius: 18px;
            border: 1px solid var(--lw-border);
            background: #ffffff;
            box-shadow: 0 10px 26px rgba(15, 23, 42, 0.07);
            height: 100%;
        }
        .operator-top { display: flex; align-items: center; gap: 12px; }
        .operator-icon {
            width: 48px; height: 48px; border-radius: 14px;
            display: grid; place-items: center;
            color: #06152b; font-weight: 900; font-size: 17px;
            box-shadow: inset 0 0 0 1px rgba(255,255,255,0.55);
        }
        .operator-name { color: var(--lw-ink); font-size: 18px; font-weight: 900; }
        .operator-tag, .muted { color: var(--lw-muted); font-size: 12px; margin-top: 2px; }
        .chip-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }
        .chip {
            padding: 5px 9px; border-radius: 999px;
            border: 1px solid #dbe7f4; background: #f8fafc;
            color: #475569; font-size: 11px; font-weight: 800;
        }
        .network-card { text-align: center; min-height: 122px; }
        .network-icon { font-size: 34px; margin-bottom: 6px; }
        .network-title { color: var(--lw-ink); font-size: 15px; font-weight: 900; }
        .network-copy { color: var(--lw-muted); font-size: 12px; line-height: 1.35; margin-top: 5px; }
        .insight-card strong { color: var(--lw-ink); }
        .insight-card p { color: #475569; margin: 7px 0 0 0; font-size: 13px; line-height: 1.45; }
        .kpi-tile { padding: 16px 18px; min-height: 96px; }
        .kpi-title { color: #334155; font-weight: 900; font-size: 12px; margin-bottom: 6px; }
        .kpi-value { color: #020617; font-size: 28px; font-weight: 950; line-height: 1; }
        .kpi-unit { color: #64748b; font-size: 12px; margin-left: 4px; font-weight: 700; }
        .scope-card { min-height: 142px; }
        .scope-card b { color: #06152b; }
        .scope-card p { color: #475569; font-size: 13px; line-height: 1.45; margin-top: 8px; }
        .math-card { font-size: 13px; line-height: 1.5; color: #475569; }
        .math-card b { color: #06152b; }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid var(--lw-border);
            padding: 15px 16px;
            border-radius: 17px;
            box-shadow: 0 10px 22px rgba(15, 23, 42, 0.06);
        }
        div[data-testid="stMetricLabel"] p { color: #315478; font-weight: 900; }
        div[data-testid="stMetricValue"] { color: #06152b; }
        .stTabs [data-baseweb="tab-list"] { gap: 7px; }
        .stTabs [data-baseweb="tab"] {
            border-radius: 12px;
            padding: 8px 14px;
            background: #ffffff;
            border: 1px solid #d8e1ec;
            color: #334155;
            font-weight: 800;
        }
        .stTabs [aria-selected="true"] {
            background: #0b7cff !important;
            color: #ffffff !important;
            border-color: #0b7cff !important;
        }
        .note-box {
            border-left: 4px solid #0b7cff;
            padding: 12px 14px;
            background: #eef6ff;
            border-radius: 13px;
            color: #334155;
            font-size: 13px;
            line-height: 1.45;
        }
        div[data-testid="stDataFrame"] { border: 1px solid #d8e1ec; border-radius: 14px; overflow: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def operator_card(name: str) -> str:
    meta = OPERATOR_META[name]
    return f"""
    <div class="operator-card">
      <div class="operator-top">
        <div class="operator-icon" style="background: linear-gradient(135deg, {meta['color']}, #ffffff);">{meta['abbr']}</div>
        <div>
          <div class="operator-name">{name}</div>
          <div class="operator-tag">{meta['tag']}</div>
        </div>
      </div>
      <div class="chip-row">
        <span class="chip">5G NR</span><span class="chip">LTE Anchor</span><span class="chip">Drive Test</span><span class="chip">Benchmark</span>
      </div>
    </div>
    """


def network_card(icon: str, title: str, copy: str) -> str:
    return f"""
    <div class="network-card">
      <div class="network-icon">{icon}</div>
      <div class="network-title">{title}</div>
      <div class="network-copy">{copy}</div>
    </div>
    """


def kpi_tile(title: str, value: str, unit: str = "") -> str:
    return f"""
    <div class="kpi-tile">
      <div class="kpi-title">{title}</div>
      <span class="kpi-value">{value}</span><span class="kpi-unit">{unit}</span>
    </div>
    """


def scope_card(title: str, copy: str) -> str:
    return f"""
    <div class="scope-card">
      <b>{title}</b>
      <p>{copy}</p>
    </div>
    """


def render_lazywave_kpi_strip(df: pd.DataFrame) -> None:
    """Render a network-overview KPI strip inspired by professional assurance tools."""
    avg_dl = df["DL_Throughput"].mean()
    avg_ul = df["UL_Throughput"].mean()
    avg_latency = df["Latency"].mean()
    avg_jitter = df["Jitter"].mean()
    session_success = 100.0 * (1 - (df["Quality_Class"].eq("Poor").mean() * 0.35))
    affected_samples = int(df["Quality_Class"].isin(["Poor", "Fair"]).sum())
    cols = st.columns(6)
    tiles = [
        ("Throughput DL", f"{avg_dl:.2f}", "Mbps"),
        ("Throughput UL", f"{avg_ul:.2f}", "Mbps"),
        ("Latency", f"{avg_latency:.1f}", "ms"),
        ("Jitter", f"{avg_jitter:.1f}", "ms"),
        ("Session Success", f"{session_success:.2f}", "%"),
        ("Affected Samples", f"{affected_samples}", "count"),
    ]
    for col, (title, value, unit) in zip(cols, tiles):
        with col:
            st.markdown(kpi_tile(title, value, unit), unsafe_allow_html=True)


def render_investigation_scope() -> None:
    st.markdown('<div class="section-label">LazyWave Insight and Way-Forward Coverage</div>', unsafe_allow_html=True)
    items = [
        ("Drive test analysis", "Converts TEMS-style field logs into route-level RF, QoS, and model-driven quality intelligence."),
        ("Field measurement interpretation", "Explains RSRP, RSRQ, SINR, throughput, latency, jitter, PCI, band, and network mode in engineering language."),
        ("KPI / KQI reporting", "Combines raw KPIs with QoE/KQI scoring to produce coverage, quality, and experience reporting."),
        ("Throughput and latency investigation", "Separates low-throughput RF weakness from capacity, scheduler, backhaul, and transport-related symptoms."),
        ("Handover and session-failure analysis", "Flags LTE fallback, poor quality samples, and session-risk areas for mobility and continuity review."),
        ("5G / RAN validation", "Benchmarks operator performance and validates 5G route readiness using RF, QoS, and AI quality classes."),
        ("Root-cause investigation", "Maps Coverage, Interference, Congestion, Mobility, and Latency issues into likely engineering causes."),
        ("Optimization prioritization", "Ranks recommendations by High, Medium, and Low priority for executive and RF-engineering action planning."),
    ]
    cols = st.columns(4)
    for idx, (title, copy) in enumerate(items):
        with cols[idx % 4]:
            st.markdown(scope_card(title, copy), unsafe_allow_html=True)


def render_algorithm_math_notes() -> None:
    st.markdown('<div class="section-label">Mathematical and Technical Interpretation</div>', unsafe_allow_html=True)
    rf, nn, svm = st.columns(3)
    with rf:
        st.markdown(
            """
            <div class="math-card">
            <b>Random Forest</b><br>
            Uses many decision trees and majority voting: each tree learns RF threshold relationships such as weak RSRP, low SINR, low throughput, or high latency. It is strongest for structured KPI tables and rule-like troubleshooting.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.latex(r"\hat{y}=mode(h_1(x),h_2(x),...,h_T(x))")
        st.latex(r"Gini=1-\sum_{k=1}^{K}p_k^2")
    with nn:
        st.markdown(
            """
            <div class="math-card">
            <b>Neural Network / MLP</b><br>
            Learns non-linear KPI interactions through weighted hidden layers. It is useful when poor quality is caused by combinations such as medium RSRP + weak SINR + high latency.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.latex(r"z^{(l)}=W^{(l)}a^{(l-1)}+b^{(l)}")
        st.latex(r"ReLU(z)=max(0,z)")
    with svm:
        st.markdown(
            """
            <div class="math-card">
            <b>Support Vector Machine</b><br>
            Finds a maximum-margin boundary between quality classes. The RBF kernel helps create curved decision regions between Excellent, Good, Fair, and Poor RF states.
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.latex(r"w^Tx+b=0")
        st.latex(r"K(x_i,x_j)=e^{-\gamma||x_i-x_j||^2}")


def render_rf_decision_math() -> None:
    st.markdown('<div class="section-label">RF Troubleshooting Logic</div>', unsafe_allow_html=True)
    cols = st.columns(5)
    rules = [
        ("Coverage", r"RSRP < -110 \Rightarrow Coverage\ Issue", "Check tilt, azimuth, blockage, coverage hole, repeater/small cell."),
        ("Interference", r"RSRP \geq -105,\ SINR < 5 \Rightarrow Interference", "Review PCI, overlapping cells, overshooting, beam configuration."),
        ("Capacity", r"RSRP>-100,\ SINR>10,\ DL<50 \Rightarrow Congestion", "Check PRB utilization, scheduler, CA, load balancing, backhaul."),
        ("Latency", r"Latency>60\ or\ Jitter>15 \Rightarrow Transport\ Risk", "Check backhaul, core path, QoS profile, and test server route."),
        ("Mobility", r"Mode=LTE\ Fallback \Rightarrow Mobility\ Risk", "Check neighbor relation, thresholds, TTT, PCI confusion, 5G continuity."),
    ]
    for col, (title, formula, copy) in zip(cols, rules):
        with col:
            st.markdown(scope_card(title, copy), unsafe_allow_html=True)
            st.latex(formula)


def hero() -> None:
    st.markdown(
        """
        <div class="hero-card">
          <div class="hero-kicker">📶 LazyWave AI-Native Network Intelligence</div>
          <div class="hero-title">AI-Driven 5G/LTE Field Intelligence & Optimization Guide</div>
          <div class="hero-subtitle">
            AI-native dashboard for TEMS Pocket style drive testing, KPI/KQI interpretation,
            RF troubleshooting, model comparison, and prioritized optimization decisions.
          </div>
          <div class="pipeline">
            <div class="pipeline-step">📱 TEMS Pocket Logs</div>
            <div class="pipeline-step">📍 GPS + RF KPIs</div>
            <div class="pipeline-step">🧠 RF + NN + SVM Models</div>
            <div class="pipeline-step">🛠️ Optimization Engine</div>
            <div class="pipeline-step">🤖 AI Chatbot Guide</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_brand_wall() -> None:
    st.markdown('<div class="section-label">Operator Benchmark Icons</div>', unsafe_allow_html=True)
    cols = st.columns(4)
    for col, name in zip(cols, OPERATOR_OPTIONS):
        with col:
            st.markdown(operator_card(name), unsafe_allow_html=True)



def load_sample_data() -> pd.DataFrame:
    sample_a = DATA_DIR / "sample_operator_a_tems.csv"
    sample_b = DATA_DIR / "sample_operator_b_tems.csv"
    if not sample_a.exists() or not sample_b.exists():
        write_sample_files(DATA_DIR)
    a = read_tems_csv(sample_a, default_operator="Operator A")
    b = read_tems_csv(sample_b, default_operator="Operator B")
    return pd.concat([a, b], ignore_index=True)


def load_uploaded_data(files) -> pd.DataFrame:
    frames = []
    for idx, file in enumerate(files):
        default_operator = f"Uploaded Operator {idx + 1}"
        name = file.name.lower()
        if "operator_a" in name or "op_a" in name:
            default_operator = "Operator A"
        elif "operator_b" in name or "op_b" in name:
            default_operator = "Operator B"
        frames.append(read_tems_csv(file, default_operator=default_operator))
    return pd.concat(frames, ignore_index=True)


def apply_operator_aliases(df: pd.DataFrame, op_a_name: str, op_b_name: str) -> pd.DataFrame:
    """Rename generic Operator A/B labels to professional Malaysian operator labels."""
    df = df.copy()
    df["Operator"] = df["Operator"].replace({"Operator A": op_a_name, "Operator B": op_b_name})
    return df


def process_data(df: pd.DataFrame) -> pd.DataFrame:
    df = add_labels(df)
    df = add_recommendations(df)
    return df


def make_bar_chart(series: pd.Series, title: str, ylabel: str):
    fig, ax = plt.subplots(figsize=(7, 4))
    series.plot(kind="bar", ax=ax)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    return fig


def make_confusion_chart(cm, labels):
    fig, ax = plt.subplots(figsize=(6, 4))
    im = ax.imshow(cm)
    ax.set_title("Confusion Matrix")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig


def priority_sort_key(priority: pd.Series) -> pd.Series:
    return priority.map({"High": 0, "Medium": 1, "Low": 2}).fillna(3)


inject_css()
hero()

with st.sidebar:
    st.markdown("### 📡 LazyWave Control")
    use_sample = st.toggle("Use sample two-operator data", value=True)

    st.markdown("#### Operator Display Names")
    op_a_name = st.selectbox("Operator A shown as", OPERATOR_OPTIONS, index=0)
    op_b_candidates = [op for op in OPERATOR_OPTIONS if op != op_a_name]
    op_b_name = st.selectbox("Operator B shown as", op_b_candidates, index=1 if len(op_b_candidates) > 1 else 0)

    uploaded_files = None
    if not use_sample:
        uploaded_files = st.file_uploader(
            "Upload TEMS Pocket CSV files",
            type=["csv"],
            accept_multiple_files=True,
            help="Upload one CSV for Operator A and one CSV for Operator B. Filenames containing operator_a/operator_b are automatically labeled.",
        )

    st.markdown("---")
    st.markdown("#### Expected TEMS-style fields")
    st.code(
        "Operator, Latitude, Longitude, RSRP, RSRQ, SINR, DL_Throughput, UL_Throughput, Latency",
        language="text",
    )
    st.markdown(
        "<div class='note-box'>Brand labels are rendered as clean text badges for academic/demo use. Replace them with approved logo assets if your institution or company permits official logo use.</div>",
        unsafe_allow_html=True,
    )

try:
    if use_sample:
        raw_df = load_sample_data()
    else:
        if not uploaded_files:
            st.info("Upload TEMS Pocket CSV files or enable sample data.")
            st.stop()
        raw_df = load_uploaded_data(uploaded_files)

    raw_df = apply_operator_aliases(raw_df, op_a_name, op_b_name)
    df = process_data(raw_df)
except Exception as exc:
    st.error(f"Could not load/process data: {exc}")
    st.stop()

# Save latest output for external report use.
df.to_csv(OUTPUT_DIR / "dashboard_processed_drive_test_data.csv", index=False)

tab_overview, tab_intelligence, tab_benchmark, tab_map, tab_ml, tab_optimization, tab_report, tab_llm = st.tabs(
    [
        "🏠 Network Overview",
        "📡 KPI/KQI Intelligence",
        "📊 Operator Benchmark",
        "🗺️ Zonal Issue Map",
        "🧠 CI Algorithms",
        "🛠️ Root Cause & Optimization",
        "📄 Executive PDF Report",
        "🤖 LazyWave AI Chatbot",
    ]
)

with tab_overview:
    st.markdown('<div class="section-label">Network Overview</div>', unsafe_allow_html=True)
    render_lazywave_kpi_strip(df)
    render_brand_wall()

    st.markdown('<div class="section-label">Drive Test Assurance Flow</div>', unsafe_allow_html=True)
    flow_cols = st.columns(5)
    flow_items = [
        ("📱", "Field Probe", "TEMS Pocket mobile captures route KPIs."),
        ("📍", "Geo RF Layer", "GPS, PCI, band, serving cell and radio quality."),
        ("⚙️", "KPI Processing", "Clean RSRP, RSRQ, SINR, throughput and latency."),
        ("🧠", "CI Classifier", "Classifies Excellent, Good, Fair or Poor samples."),
        ("🛠️", "Optimization", "Suggests coverage, interference, capacity or mobility actions."),
    ]
    for col, item in zip(flow_cols, flow_items):
        with col:
            st.markdown(network_card(*item), unsafe_allow_html=True)

    st.markdown('<div class="section-label">Live Dataset Snapshot</div>', unsafe_allow_html=True)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Samples", f"{len(df):,}")
    col2.metric("Operators", df["Operator"].nunique())
    col3.metric("Poor Samples", f"{(df['Quality_Class'].eq('Poor').sum()):,}")
    col4.metric("Average QoE Score", f"{df['QoE_Score'].mean():.1f}")

    insight_col1, insight_col2, insight_col3 = st.columns(3)
    top_problem = df["Problem_Type"].value_counts().idxmax()
    best_operator = df.groupby("Operator")["QoE_Score"].mean().idxmax()
    worst_quality_count = int(df["Quality_Class"].eq("Poor").sum())
    with insight_col1:
        st.markdown(
            f"<div class='insight-card'><strong>Dominant NW Issue</strong><p>{top_problem}</p></div>",
            unsafe_allow_html=True,
        )
    with insight_col2:
        st.markdown(
            f"<div class='insight-card'><strong>Best QoE Operator</strong><p>{best_operator}</p></div>",
            unsafe_allow_html=True,
        )
    with insight_col3:
        st.markdown(
            f"<div class='insight-card'><strong>Optimization Work Items</strong><p>{worst_quality_count} poor samples require engineering review.</p></div>",
            unsafe_allow_html=True,
        )

    st.dataframe(df.head(50), use_container_width=True)

with tab_intelligence:
    st.markdown('<div class="section-label">AI-Native Network Intelligence Scope</div>', unsafe_allow_html=True)
    st.markdown(
        "<div class='note-box'>LazyWave is positioned as an engineering intelligence layer above drive-test and field measurement data. The system keeps the existing RF workflow, but adds computational intelligence, KPI/KQI interpretation, root-cause reasoning, optimization prioritization, and executive reporting.</div>",
        unsafe_allow_html=True,
    )
    render_investigation_scope()

    st.markdown('<div class="section-label">KPI, KQI, Coverage and Quality Interpretation</div>', unsafe_allow_html=True)
    kqi_cols = st.columns(4)
    kqi_cols[0].metric("Coverage Health", f"{df['RSRP'].mean():.2f} dBm", "Avg RSRP")
    kqi_cols[1].metric("Quality Health", f"{df['SINR'].mean():.2f} dB", "Avg SINR")
    kqi_cols[2].metric("Experience Score", f"{df['QoE_Score'].mean():.1f}", "QoE/KQI")
    kqi_cols[3].metric("Priority Items", f"{df['Priority'].eq('High').sum()}", "High priority")

    render_rf_decision_math()

    st.markdown('<div class="section-label">System Interpretation Output</div>', unsafe_allow_html=True)
    interpretation = pd.DataFrame([
        {"Investigation Area": "Drive test analysis", "LazyWave Interpretation": "Route samples are converted into RF/KPI feature vectors and classified into Excellent, Good, Fair, or Poor."},
        {"Investigation Area": "Throughput and latency", "LazyWave Interpretation": "Low DL/UL with good RF suggests capacity or scheduler issue; high latency/jitter suggests transport/core path risk."},
        {"Investigation Area": "Handover and session failure", "LazyWave Interpretation": "LTE fallback and poor-quality regions are treated as mobility/session continuity risk indicators."},
        {"Investigation Area": "5G/RAN validation", "LazyWave Interpretation": "Operator benchmark shows which network validates better on RF strength, quality, speed, latency, and QoE."},
        {"Investigation Area": "Root-cause investigation", "LazyWave Interpretation": "Problem labels map KPI symptoms into Coverage, Interference, Congestion, Latency, Mobility, or Normal."},
        {"Investigation Area": "Executive reporting", "LazyWave Interpretation": "Results are summarized into KPI cards, model accuracy, issue distribution, recommendations, and PDF report."},
    ])
    st.dataframe(interpretation, use_container_width=True, hide_index=True)


with tab_benchmark:
    st.markdown('<div class="section-label">Two-Operator KPI Benchmark</div>', unsafe_allow_html=True)
    comparison = df.groupby("Operator").agg(
        Samples=("Operator", "count"),
        Avg_RSRP=("RSRP", "mean"),
        Avg_RSRQ=("RSRQ", "mean"),
        Avg_SINR=("SINR", "mean"),
        Avg_DL_Mbps=("DL_Throughput", "mean"),
        Avg_UL_Mbps=("UL_Throughput", "mean"),
        Avg_Latency_ms=("Latency", "mean"),
        Avg_QoE_Score=("QoE_Score", "mean"),
        Poor_Samples=("Quality_Class", lambda s: int((s == "Poor").sum())),
    ).round(2)
    st.dataframe(comparison, use_container_width=True)

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.pyplot(make_bar_chart(comparison["Avg_QoE_Score"], "Average QoE Score by Operator", "QoE Score"))
    with chart_col2:
        problem_counts = df.groupby(["Operator", "Problem_Type"]).size().unstack(fill_value=0)
        st.dataframe(problem_counts, use_container_width=True)

    st.markdown('<div class="section-label">Quality Distribution</div>', unsafe_allow_html=True)
    quality_counts = df.groupby(["Operator", "Quality_Class"]).size().unstack(fill_value=0)
    st.dataframe(quality_counts, use_container_width=True)

with tab_map:
    st.markdown('<div class="section-label">RF Route Map</div>', unsafe_allow_html=True)
    map_df = df.rename(columns={"Latitude": "lat", "Longitude": "lon"})[
        ["lat", "lon", "Operator", "Quality_Class", "Problem_Type", "QoE_Score"]
    ]
    st.map(map_df, latitude="lat", longitude="lon", size=20)
    st.caption("Map shows sample locations. Use the table below for detailed quality/problem diagnosis.")
    st.dataframe(map_df.head(200), use_container_width=True)

with tab_ml:
    st.markdown('<div class="section-label">Computational Intelligence Models</div>', unsafe_allow_html=True)
    st.markdown(
        "<div class='note-box'>This project implements three AI/CI models: Random Forest, Neural Network / Multi-Layer Perceptron, and Support Vector Machine. All models use the same RF/KPI features and predict the 5G quality class.</div>",
        unsafe_allow_html=True,
    )
    try:
        results = train_all_models(df)

        summary = pd.DataFrame([
            {"Model": r.model_name, "Accuracy": round(r.accuracy, 3)}
            for r in results.values()
        ])
        st.dataframe(summary, use_container_width=True, hide_index=True)

        selected_model_label = st.selectbox(
            "Select model to inspect",
            [r.model_name for r in results.values()],
        )
        selected_result = next(r for r in results.values() if r.model_name == selected_model_label)

        ml_col1, ml_col2 = st.columns([1, 1])
        with ml_col1:
            st.metric(f"{selected_result.model_name} Accuracy", f"{selected_result.accuracy:.3f}")
            st.text("Classification Report")
            st.code(selected_result.report, language="text")
        with ml_col2:
            st.pyplot(make_confusion_chart(selected_result.confusion, selected_result.labels))

        st.markdown('<div class="section-label">Algorithm Results and Interpretation</div>', unsafe_allow_html=True)
        st.markdown(
            "<div class='note-box'>The algorithm comparison is used not only for score reporting, but also for RF troubleshooting confidence. Random Forest captures threshold-driven RF rules, Neural Network learns combined KPI interactions, and SVM validates the separation boundary between quality classes.</div>",
            unsafe_allow_html=True,
        )
        render_algorithm_math_notes()

        st.markdown('<div class="section-label">Implemented AI Algorithms</div>', unsafe_allow_html=True)
        alg_col1, alg_col2, alg_col3 = st.columns(3)
        with alg_col1:
            st.markdown(
                """
                **Random Forest Classifier**

                - Ensemble of decision trees using majority voting.
                - Strong for tabular RF/KPI data and threshold-like rules.
                - Helps identify KPI drivers such as RSRP, SINR, latency and throughput.
                - Useful for engineering explainability and troubleshooting.
                """
            )
        with alg_col2:
            st.markdown(
                """
                **Neural Network / MLP Classifier**

                - Feed-forward artificial neural network.
                - Hidden layers: 64 neurons and 32 neurons.
                - Activation: ReLU. Optimizer: Adam.
                - Learns non-linear KPI interactions for quality prediction.
                """
            )
        with alg_col3:
            st.markdown(
                """
                **Support Vector Machine / SVM**

                - Finds maximum-margin decision boundaries.
                - Uses RBF kernel for non-linear RF quality separation.
                - Effective for separating Good/Fair/Poor classes after scaling.
                - Useful as a robust benchmark against RF and Neural Network.
                """
            )
    except Exception as exc:
        st.warning(f"AI models could not be trained: {exc}")


with tab_optimization:
    st.markdown('<div class="section-label">Optimization Recommendation Engine</div>', unsafe_allow_html=True)
    filter_col1, filter_col2, filter_col3 = st.columns(3)
    with filter_col1:
        selected_operator = st.selectbox("Operator", ["All"] + sorted(df["Operator"].unique().tolist()))
    with filter_col2:
        selected_quality = st.selectbox("Quality", ["All"] + ["Excellent", "Good", "Fair", "Poor"])
    with filter_col3:
        selected_priority = st.selectbox("Priority", ["All"] + ["High", "Medium", "Low"])

    filtered = df.copy()
    if selected_operator != "All":
        filtered = filtered[filtered["Operator"] == selected_operator]
    if selected_quality != "All":
        filtered = filtered[filtered["Quality_Class"] == selected_quality]
    if selected_priority != "All":
        filtered = filtered[filtered["Priority"] == selected_priority]

    rec_cols = [
        "Operator", "Latitude", "Longitude", "Network_Mode", "Band", "PCI",
        "RSRP", "RSRQ", "SINR", "DL_Throughput", "UL_Throughput", "Latency",
        "QoE_Score", "Quality_Class", "Problem_Type", "Priority", "Optimization_Recommendation",
    ]
    if not filtered.empty:
        filtered_display = filtered.assign(_Priority_Order=priority_sort_key(filtered["Priority"]))
        filtered_display = filtered_display.sort_values(["_Priority_Order", "QoE_Score"], ascending=[True, True])
        st.dataframe(filtered_display[rec_cols], use_container_width=True)
    else:
        st.info("No samples match the selected filter.")

    csv_bytes = filtered[rec_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered optimization recommendations as CSV",
        data=csv_bytes,
        file_name="ran_ops_optimization_recommendations.csv",
        mime="text/csv",
    )

    st.markdown('<div class="section-label">Engineering Summary</div>', unsafe_allow_html=True)
    summary_operator = None if selected_operator == "All" else selected_operator
    st.info(summarize_area(df, summary_operator))


with tab_report:
    st.markdown('<div class="section-label">Professional PDF Report Export</div>', unsafe_allow_html=True)
    st.markdown(
        "<div class='note-box'>Generate a complete PDF report from the current dashboard data. The report includes executive summary, operator benchmark, RF quality distribution, AI model results, optimization recommendations, detailed processed data appendix, and a final predictive optimization outlook.</div>",
        unsafe_allow_html=True,
    )

    report_col1, report_col2 = st.columns([1, 1])
    with report_col1:
        report_title = st.text_input(
            "Report title",
            value="LazyWave 5G AI Network Intelligence Report",
        )
        engineer_name = st.text_input("Prepared by", value="RAN Engineering Team")
        route_name = st.text_input("Route / market name", value="Kuala Lumpur 5G Benchmark Route")
    with report_col2:
        include_full_data = st.checkbox("Include detailed processed drive-test data appendix", value=True)
        max_detail_rows = st.number_input(
            "Maximum detailed rows in PDF appendix",
            min_value=25,
            max_value=5000,
            value=min(500, max(25, len(df))),
            step=25,
        )
        report_notes = st.text_area(
            "Executive notes",
            value="Two-operator TEMS Pocket style RF benchmark with computational intelligence classification, neural network model evaluation, optimization recommendations, and predictive way-forward planning.",
            height=112,
        )

    st.markdown('<div class="section-label">Report Preview</div>', unsafe_allow_html=True)
    preview_col1, preview_col2, preview_col3, preview_col4 = st.columns(4)
    preview_col1.metric("Samples in report", f"{len(df):,}")
    preview_col2.metric("Operators", df["Operator"].nunique())
    preview_col3.metric("High Priority", f"{df['Priority'].eq('High').sum():,}")
    preview_col4.metric("Poor Samples", f"{df['Quality_Class'].eq('Poor').sum():,}")

    st.markdown("#### Predictive outlook preview")
    predictive_rows = []
    for item in build_predictive_insights(df, limit=5):
        predictive_rows.append(
            {
                "Candidate Area": item.title,
                "Predicted Risk": item.predicted_risk,
                "Expected Improvement": item.expected_improvement,
                "Verification": item.verification,
            }
        )
    st.dataframe(pd.DataFrame(predictive_rows), use_container_width=True, hide_index=True)

    if "ranops_pdf_report_bytes" not in st.session_state:
        st.session_state.ranops_pdf_report_bytes = None

    generate_report = st.button("Generate professional PDF report", type="primary")
    if generate_report:
        try:
            with st.spinner("Generating PDF report with AI model results and predictive way-forward section..."):
                report_model_results = train_all_models(df)
                pdf_bytes = generate_pdf_report(
                    df=df,
                    model_results=report_model_results,
                    report_title=report_title,
                    engineer_name=engineer_name,
                    route_name=route_name,
                    report_notes=report_notes,
                    include_full_data=include_full_data,
                    max_detail_rows=int(max_detail_rows),
                )
                st.session_state.ranops_pdf_report_bytes = pdf_bytes
            st.success("PDF report generated successfully.")
        except Exception as exc:
            st.error(f"Could not generate PDF report: {exc}")

    if st.session_state.ranops_pdf_report_bytes:
        st.download_button(
            "Download PDF report",
            data=st.session_state.ranops_pdf_report_bytes,
            file_name="LazyWave_5G_AI_Network_Intelligence_Report.pdf",
            mime="application/pdf",
        )

    st.markdown("#### What the exported PDF contains")
    st.markdown(
        """
        - Executive summary and test scope
        - Operator A vs Operator B KPI benchmark
        - Quality class and RF problem distribution
        - Random Forest, Neural Network / MLP, and SVM model results
        - Optimization recommendations sorted by engineering priority
        - Detailed processed drive-test data appendix
        - Predictive optimization outlook and professional way-forward section
        """
    )


with tab_llm:
    st.markdown('<div class="section-label">Automatic AI Chatbot Inside Dashboard</div>', unsafe_allow_html=True)
    st.markdown(
        "<div class='note-box'>This chatbot runs locally inside Streamlit. It uses the loaded TEMS/drive-test data, RF rules, QoE score, model-ready labels, and optimization engine outputs. No external API key is required.</div>",
        unsafe_allow_html=True,
    )

    chat_col1, chat_col2 = st.columns([1, 1.4])

    with chat_col1:
        st.markdown("#### Select a drive-test sample")
        chatbot_operator = st.selectbox("Chatbot operator filter", ["All"] + sorted(df["Operator"].unique().tolist()))
        chatbot_quality = st.selectbox("Chatbot quality filter", ["All"] + ["Excellent", "Good", "Fair", "Poor"], index=4)

        chatbot_filtered = df.copy()
        if chatbot_operator != "All":
            chatbot_filtered = chatbot_filtered[chatbot_filtered["Operator"] == chatbot_operator]
        if chatbot_quality != "All":
            chatbot_filtered = chatbot_filtered[chatbot_filtered["Quality_Class"] == chatbot_quality]

        selected_row = None
        if chatbot_filtered.empty:
            st.info("No row selected after filtering.")
        else:
            row_number = st.number_input(
                "Selected row from filtered data",
                min_value=0,
                max_value=len(chatbot_filtered) - 1,
                value=0,
                step=1,
            )
            selected_row = chatbot_filtered.reset_index(drop=True).iloc[int(row_number)]
            st.dataframe(
                chatbot_filtered[[
                    "Operator", "Latitude", "Longitude", "Network_Mode", "Band", "PCI",
                    "RSRP", "RSRQ", "SINR", "DL_Throughput", "Latency",
                    "Quality_Class", "Problem_Type", "Priority"
                ]].head(30),
                use_container_width=True,
            )

        with st.expander("Optional: generated LLM prompt for external ChatGPT/Ollama use"):
            if selected_row is not None:
                st.text_area("Prompt", create_llm_prompt(selected_row), height=280)
            else:
                st.write("Select a row first to generate an external LLM prompt.")

    with chat_col2:
        st.markdown("#### RAN Optimization Chat")
        st.caption("Ask about coverage, interference/SINR, throughput, latency, mobility, operator comparison, or optimization way forward.")

        if "ranops_chat_messages" not in st.session_state:
            st.session_state.ranops_chat_messages = [
                {
                    "role": "assistant",
                    "content": "Hi mate, I am your LazyWave AI assistant. Ask me: Which operator is better? What is the optimization way forward? Explain the selected poor sample. How to improve throughput?",
                }
            ]

        quick_cols = st.columns(3)
        quick_question = None
        if quick_cols[0].button("Summarize network"):
            quick_question = "Summarize the overall network status"
        if quick_cols[1].button("Compare operators"):
            quick_question = "Compare both operators and tell me which is better"
        if quick_cols[2].button("Explain selected sample"):
            quick_question = "Explain the selected sample and give optimization way forward"

        for msg in st.session_state.ranops_chat_messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        user_question = st.chat_input("Ask the LazyWave AI chatbot...")
        if quick_question:
            user_question = quick_question

        if user_question:
            st.session_state.ranops_chat_messages.append({"role": "user", "content": user_question})
            answer = generate_chatbot_answer(user_question, df, selected_row)
            st.session_state.ranops_chat_messages.append({"role": "assistant", "content": answer})
            st.rerun()

        if st.button("Clear chatbot history"):
            st.session_state.ranops_chat_messages = [
                {
                    "role": "assistant",
                    "content": "Chat cleared. Ask me about the current drive-test data and optimization actions.",
                }
            ]
            st.rerun()
