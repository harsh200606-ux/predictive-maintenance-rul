"""Operator dashboard: fleet overview, engine replay, model performance."""
import json
import math
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import streamlit as st
from plotly.subplots import make_subplots

from src.config import MODELS_DIR, RUL_CAP
from src.data_loader import load_test
from src.explain import global_importance, top_drivers
from src.features import build_features
from src.predict import load_artifacts, predict_rul

st.set_page_config(
    page_title="Engine Health Control Room",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Color System & C-MAPSS Sensor Labels
# Green / Amber / Red are reserved strictly for HEALTHY / WARNING / CRITICAL.
# ---------------------------------------------------------------------------
STATUS_COLORS = {
    "HEALTHY": "#22c55e",
    "WARNING": "#f59e0b",
    "CRITICAL": "#ef4444",
}

STATUS_ICON = {
    "HEALTHY": "●",
    "WARNING": "▲",
    "CRITICAL": "■",
}

UI = {
    "BG": "#060b14",
    "CARD": "#0d1526",
    "SURFACE": "#111c33",
    "BORDER": "rgba(148, 163, 184, 0.16)",
    "CYAN": "#22d3ee",
    "CYAN_SOFT": "#67e8f9",
    "ICE": "#38bdf8",
    "SLATE": "#94a3b8",
    "TEXT": "#e2e8f0",
    "RISK": "#fb7185",  # muted rose for non-status risk cues (late error, SHAP drop)
    "GRID": "rgba(148, 163, 184, 0.12)",
}

ACTIONS = {
    "CRITICAL": "Immediate inspection required; halt non-essential run time.",
    "WARNING": "Schedule maintenance window and stage spare components.",
    "HEALTHY": "Nominal operation; continue routine telemetry monitoring.",
}

# Standard NASA C-MAPSS sensor glossary (Saxena et al., 2008)
CMAPSS_SENSORS = {
    1: "Fan Inlet Temp · T2",
    2: "LPC Outlet Temp · T24",
    3: "HPC Outlet Temp · T30",
    4: "LPT Outlet Temp · T50",
    5: "Fan Inlet Press · P2",
    6: "Bypass Duct Press · P15",
    7: "HPC Outlet Press · P30",
    8: "Fan Speed · Nf",
    9: "Core Speed · Nc",
    10: "Engine Press Ratio · epr",
    11: "HPC Static Press · Ps30",
    12: "Fuel Flow Ratio · phi",
    13: "Corr. Fan Speed · NRf",
    14: "Corr. Core Speed · NRc",
    15: "Bypass Ratio · BPR",
    16: "Fuel-Air Ratio · farB",
    17: "Bleed Enthalpy · htBleed",
    18: "Demanded Fan Speed · Nf_dmd",
    19: "Demanded Corr. Speed · PCNfR_dmd",
    20: "HPT Coolant Bleed · W31",
    21: "LPT Coolant Bleed · W32",
}

_SENSOR_RE = re.compile(r"^(?:sensor_|s_?|S)(\d+)(.*)$")


def format_sensor_label(name: str, short: bool = False) -> str:
    """Return a readable C-MAPSS label with the original sensor number beside it."""
    match = _SENSOR_RE.match(name)
    if not match:
        return name
    num = int(match.group(1))
    suffix = match.group(2).strip("_").replace("_", " ")
    desc = CMAPSS_SENSORS.get(num)
    if not desc:
        return name
    if short:
        # Compact form for tight subplot titles (e.g., "Ps30 (s11) · mean 15")
        abbrev = desc.split("·")[-1].strip()
        base = f"{abbrev} (s{num})"
    else:
        base = f"{desc} (s{num})"
    return f"{base} · {suffix}" if suffix else base


# ---------------------------------------------------------------------------
# Custom Control-Room CSS
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <style>
      html, body, [class*="css"] {{
        font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
      }}
      .block-container {{
        padding-top: 1.25rem;
        padding-bottom: 2.5rem;
        max-width: 1440px;
      }}
      /* Sidebar polish */
      section[data-testid="stSidebar"] {{
        background-color: #09101f;
        border-right: 1px solid {UI["BORDER"]};
      }}
      /* Consistent bordered card containers */
      div[data-testid="stVerticalBlockBorderWrapper"] {{
        background: {UI["CARD"]};
        border: 1px solid {UI["BORDER"]} !important;
        border-radius: 14px !important;
        padding: 0.9rem 1rem 0.65rem 1rem !important;
        transition: border-color 0.18s ease;
      }}
      div[data-testid="stVerticalBlockBorderWrapper"]:hover {{
        border-color: rgba(34, 211, 238, 0.34) !important;
      }}
      /* Command-bar header */
      .cmd-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 1rem;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1.1rem;
        border-radius: 14px;
        background: linear-gradient(135deg, #0d1526 0%, #0b192c 100%);
        border: 1px solid {UI["BORDER"]};
        border-left: 4px solid {UI["CYAN"]};
        color: {UI["TEXT"]};
      }}
      .cmd-eyebrow {{
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.14em;
        text-transform: uppercase;
        color: {UI["CYAN"]};
        margin-bottom: 0.25rem;
      }}
      .cmd-title {{
        font-size: 1.6rem;
        font-weight: 700;
        letter-spacing: -0.025em;
        margin: 0;
        line-height: 1.2;
      }}
      .cmd-sub {{
        font-size: 0.83rem;
        color: {UI["SLATE"]};
        margin: 0.3rem 0 0 0;
      }}
      .sim-tag {{
        display: inline-block;
        font-size: 0.68rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {UI["CYAN"]};
        border: 1px solid rgba(34, 211, 238, 0.35);
        background: rgba(34, 211, 238, 0.08);
        padding: 0.14rem 0.5rem;
        border-radius: 6px;
        margin-left: 0.45rem;
        vertical-align: middle;
      }}
      .meta-pills {{
        display: flex;
        gap: 0.45rem;
        flex-wrap: wrap;
        justify-content: flex-end;
      }}
      .meta-pill {{
        font-size: 0.74rem;
        font-weight: 600;
        font-family: "JetBrains Mono", "Cascadia Code", ui-monospace, monospace;
        padding: 0.3rem 0.65rem;
        border-radius: 8px;
        background: {UI["SURFACE"]};
        border: 1px solid {UI["BORDER"]};
        color: {UI["TEXT"]};
        white-space: nowrap;
      }}
      .meta-pill span {{
        color: {UI["SLATE"]};
        font-weight: 500;
      }}
      /* KPI Cards */
      .kpi-card {{
        background: {UI["CARD"]};
        border: 1px solid {UI["BORDER"]};
        border-top: 3px solid var(--kpi-accent, {UI["CYAN"]});
        border-radius: 12px;
        padding: 0.95rem 1.1rem;
        color: {UI["TEXT"]};
        height: 100%;
        transition: border-color 0.18s ease, transform 0.18s ease;
      }}
      .kpi-card:hover {{
        border-color: rgba(34, 211, 238, 0.42);
        border-top-color: var(--kpi-accent, {UI["CYAN"]});
        transform: translateY(-1px);
      }}
      .kpi-label {{
        font-size: 0.71rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: {UI["SLATE"]};
        margin-bottom: 0.3rem;
      }}
      .kpi-value {{
        font-size: 1.9rem;
        font-weight: 700;
        line-height: 1.1;
        font-family: "JetBrains Mono", "Cascadia Code", ui-monospace, monospace;
        font-variant-numeric: tabular-nums;
      }}
      .kpi-note {{
        font-size: 0.74rem;
        color: {UI["SLATE"]};
        margin-top: 0.35rem;
      }}
      /* Card internal header */
      .card-hdr {{
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        gap: 0.75rem;
        flex-wrap: wrap;
        margin-bottom: 0.35rem;
      }}
      .card-title {{
        font-size: 0.96rem;
        font-weight: 700;
        letter-spacing: -0.01em;
        color: {UI["TEXT"]};
      }}
      .card-sub {{
        font-size: 0.76rem;
        color: {UI["SLATE"]};
      }}
      /* Legend dots inside fleet matrix header */
      .legend-row {{
        display: flex;
        gap: 0.9rem;
        align-items: center;
        font-size: 0.76rem;
        color: {UI["SLATE"]};
        font-variant-numeric: tabular-nums;
      }}
      .legend-dot {{
        display: inline-block;
        width: 9px;
        height: 9px;
        border-radius: 2px;
        margin-right: 0.32rem;
        vertical-align: middle;
      }}
      /* Engine Replay Focal Status Panel */
      .focal-panel {{
        background: {UI["CARD"]};
        border: 1px solid {UI["BORDER"]};
        border-left: 5px solid var(--status-accent, {UI["CYAN"]});
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        color: {UI["TEXT"]};
        height: 100%;
      }}
      .focal-top {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.5rem;
        margin-bottom: 0.7rem;
      }}
      .focal-engine {{
        font-size: 0.84rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {UI["SLATE"]};
        font-family: "JetBrains Mono", "Cascadia Code", ui-monospace, monospace;
      }}
      .status-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        font-size: 0.74rem;
        font-weight: 800;
        letter-spacing: 0.1em;
        padding: 0.28rem 0.72rem;
        border-radius: 999px;
        color: #060b14;
      }}
      .focal-rul-row {{
        display: flex;
        align-items: baseline;
        gap: 0.65rem;
        flex-wrap: wrap;
        margin-bottom: 0.55rem;
      }}
      .focal-rul-num {{
        font-size: 3.1rem;
        font-weight: 800;
        line-height: 1;
        letter-spacing: -0.03em;
        font-family: "JetBrains Mono", "Cascadia Code", ui-monospace, monospace;
        font-variant-numeric: tabular-nums;
      }}
      .focal-rul-unit {{
        font-size: 0.95rem;
        font-weight: 600;
        color: {UI["SLATE"]};
      }}
      .focal-stats {{
        display: flex;
        flex-wrap: wrap;
        gap: 1.25rem;
        padding: 0.6rem 0;
        margin: 0.45rem 0;
        border-top: 1px solid {UI["BORDER"]};
        border-bottom: 1px solid {UI["BORDER"]};
        font-size: 0.82rem;
        font-variant-numeric: tabular-nums;
      }}
      .focal-stat-label {{
        font-size: 0.68rem;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: {UI["SLATE"]};
      }}
      .focal-stat-val {{
        font-family: "JetBrains Mono", "Cascadia Code", ui-monospace, monospace;
        font-weight: 600;
        color: {UI["TEXT"]};
      }}
      .focal-action {{
        font-size: 0.86rem;
        color: {UI["TEXT"]};
        margin-top: 0.5rem;
      }}
      .focal-action b {{
        color: {UI["CYAN"]};
        letter-spacing: 0.04em;
        font-size: 0.75rem;
        text-transform: uppercase;
        margin-right: 0.4rem;
      }}
      /* Tabs styling */
      div[data-testid="stTabs"] button {{
        font-size: 0.9rem;
        font-weight: 600;
        letter-spacing: 0.01em;
        padding: 0.6rem 1.15rem;
        color: {UI["SLATE"]};
      }}
      div[data-testid="stTabs"] button[aria-selected="true"] {{
        color: {UI["CYAN"]};
      }}
      div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {{
        background-color: {UI["CYAN"]};
      }}
      /* Subtle spacing helpers */
      .spacer-sm {{ height: 0.6rem; }}
      .spacer-md {{ height: 0.95rem; }}
      /* Compact radio alignment */
      div[role="radiogroup"] {{
        gap: 0.75rem;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


def style_fig(fig: go.Figure, height: int = 340) -> go.Figure:
    """Apply cohesive dark-navy transparent styling to Plotly figures."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=12, r=14, t=18, b=16),
        font=dict(color=UI["TEXT"], size=12, family="Inter, Segoe UI, system-ui, sans-serif"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11, color=UI["SLATE"]),
        ),
        hoverlabel=dict(
            bgcolor="#0b1526",
            bordercolor=UI["CYAN"],
            font=dict(color=UI["TEXT"], size=12),
        ),
    )
    fig.update_xaxes(showgrid=True, gridcolor=UI["GRID"], zeroline=False, linecolor=UI["BORDER"])
    fig.update_yaxes(showgrid=True, gridcolor=UI["GRID"], zeroline=False, linecolor=UI["BORDER"])
    return fig


def card_header(title: str, subtitle: str = "", right_html: str = "") -> None:
    sub_html = f'<div class="card-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f'<div class="card-hdr">'
        f'<div><div class="card-title">{title}</div>{sub_html}</div>'
        f"{right_html}"
        f"</div>",
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, note: str, accent: str, value_color: str | None = None) -> str:
    vc = f"color: {value_color};" if value_color else ""
    return (
        f'<div class="kpi-card" style="--kpi-accent: {accent};">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value" style="{vc}">{value}</div>'
        f'<div class="kpi-note">{note}</div>'
        f"</div>"
    )


def build_fleet_matrix(fleet_df: pd.DataFrame, sort_mode: str) -> go.Figure:
    """Build a 10x10 status grid for all fleet engines with predicted RUL on hover."""
    df = (
        fleet_df.sort_values(["predicted", "unit_id"])
        if sort_mode == "Most urgent first"
        else fleet_df.sort_values("unit_id")
    ).reset_index(drop=True)

    cols = 10
    n_engines = len(df)
    rows = max(10, math.ceil(n_engines / cols))
    total_slots = rows * cols

    status_to_z = {"CRITICAL": 0.0, "WARNING": 1.0, "HEALTHY": 2.0}

    z = np.full((rows, cols), np.nan)
    labels = [["" for _ in range(cols)] for _ in range(rows)]
    custom = [[["", "", "", ""] for _ in range(cols)] for _ in range(rows)]

    for idx, rec in df.iterrows():
        r, c = divmod(int(idx), cols)
        z[r, c] = status_to_z[rec["status"]]
        labels[r][c] = f"{int(rec['unit_id']):03d}"
        custom[r][c] = [
            f"{int(rec['unit_id']):03d}",
            rec["status"],
            f"{int(rec['cycle'])}",
            f"{rec['predicted']:.1f}",
        ]

    # Hide empty trailing slots cleanly if fleet size != multiple of 10
    for idx in range(n_engines, total_slots):
        r, c = divmod(idx, cols)
        labels[r][c] = ""

    colorscale = [
        [0.0, STATUS_COLORS["CRITICAL"]],
        [0.333, STATUS_COLORS["CRITICAL"]],
        [0.334, STATUS_COLORS["WARNING"]],
        [0.666, STATUS_COLORS["WARNING"]],
        [0.667, STATUS_COLORS["HEALTHY"]],
        [1.0, STATUS_COLORS["HEALTHY"]],
    ]

    fig = go.Figure(
        go.Heatmap(
            z=z,
            zmin=0,
            zmax=2,
            colorscale=colorscale,
            showscale=False,
            xgap=5,
            ygap=5,
            text=labels,
            texttemplate="<b>%{text}</b>",
            textfont=dict(color="#060b14", size=11, family="JetBrains Mono, Cascadia Code, monospace"),
            customdata=custom,
            hovertemplate=(
                "<b>Engine %{customdata[0]}</b><br>"
                "Status: <b>%{customdata[1]}</b><br>"
                "Predicted RUL: <b>%{customdata[3]} cycles</b><br>"
                "Observed Cycle: %{customdata[2]}"
                "<extra></extra>"
            ),
            hoverongaps=False,
        )
    )
    style_fig(fig, height=345)
    fig.update_layout(
        margin=dict(l=6, r=6, t=6, b=6),
        xaxis=dict(showgrid=False, showticklabels=False, zeroline=False, showline=False, fixedrange=True),
        yaxis=dict(
            showgrid=False,
            showticklabels=False,
            zeroline=False,
            showline=False,
            autorange="reversed",
            fixedrange=True,
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Cached Loading (unchanged backend contract)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model():
    model, meta = load_artifacts()
    return model, meta, shap.TreeExplainer(model)


@st.cache_data
def load_data():
    model, meta, _ = load_model()
    test, final_rul = load_test()
    feats = build_features(test, meta["sensors"])
    feats["predicted"] = predict_rul(model, feats, meta["features"])
    last = feats.groupby("unit_id")["cycle"].transform("max")
    actual = feats["unit_id"].map(final_rul) + last - feats["cycle"]
    feats["actual"] = actual.clip(upper=RUL_CAP)
    return feats


@st.cache_data
def load_global_shap():
    _, meta, explainer = load_model()
    df = load_data()
    sample = df.sample(min(1000, len(df)), random_state=42)
    return global_importance(explainer, sample, meta["features"])


if not (MODELS_DIR / "model.joblib").exists():
    st.error("No trained model found. Run `python -m src.train` first.")
    st.stop()

model, meta, explainer = load_model()
data = load_data()
metrics = json.loads((MODELS_DIR / "metrics.json").read_text())


def get_status(rul: float) -> str:
    if rul <= meta["critical"]:
        return "CRITICAL"
    if rul <= meta["warning"]:
        return "WARNING"
    return "HEALTHY"


fleet = data.groupby("unit_id").tail(1)[["unit_id", "cycle", "predicted", "actual"]].copy()
fleet["status"] = fleet["predicted"].apply(get_status)
fleet["action"] = fleet["status"].map(ACTIONS)
fleet = fleet.sort_values("predicted").reset_index(drop=True)

counts = fleet["status"].value_counts()
n_healthy = int(counts.get("HEALTHY", 0))
n_warning = int(counts.get("WARNING", 0))
n_critical = int(counts.get("CRITICAL", 0))
active_model = meta["model"]
precision = metrics[active_model]["test_capped"]["warning"]["precision"]

# ---------------------------------------------------------------------------
# Sidebar Control Center
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"<div class='cmd-eyebrow'>Control Panel</div>", unsafe_allow_html=True)
    st.caption("Adjust scenario assumptions and replay playback.")

    st.markdown("**Cost Scenario (₹ lakh)**")
    failure_cost = st.slider("Unplanned failure cost", 10, 500, 100, step=5)
    planned_cost = st.slider("Planned service cost", 1, 100, 20, step=1)

    st.divider()
    st.markdown("**Replay Playback**")
    step_size = st.select_slider("Cycles per tick", options=[1, 2, 3, 5, 10], value=3)
    tick_delay = st.select_slider("Tick delay (sec)", options=[0.15, 0.3, 0.5, 0.8], value=0.3)

    st.divider()
    st.markdown("**Status Thresholds**")
    st.markdown(
        f"<div style='font-size:0.84rem;line-height:1.75;color:{UI['SLATE']};'>"
        f"<span style='color:{STATUS_COLORS['CRITICAL']};'>■</span> <b style='color:{UI['TEXT']};'>Critical</b> ≤ {meta['critical']} cycles<br>"
        f"<span style='color:{STATUS_COLORS['WARNING']};'>▲</span> <b style='color:{UI['TEXT']};'>Warning</b> ≤ {meta['warning']} cycles<br>"
        f"<span style='color:{STATUS_COLORS['HEALTHY']};'>●</span> <b style='color:{UI['TEXT']};'>Healthy</b> &gt; {meta['warning']} cycles<br>"
        f"<span style='color:{UI['CYAN']};'>◇</span> <b style='color:{UI['TEXT']};'>RUL Cap</b> {RUL_CAP} cycles"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.divider()
    st.caption(f"Model: `{active_model}`  \nFeatures: `{len(meta['features'])}`  \nDataset: `NASA C-MAPSS FD001`")

# ---------------------------------------------------------------------------
# Persistent Command-Bar Header
# ---------------------------------------------------------------------------
st.markdown(
    f"""
    <div class="cmd-header">
      <div>
        <div class="cmd-eyebrow">Turbofan Telemetry · Predictive Maintenance</div>
        <div class="cmd-title">Engine Health Control Room <span class="sim-tag">Simulated Data</span></div>
        <div class="cmd-sub">Remaining Useful Life (RUL) forecasting from NASA C-MAPSS FD001 benchmark data. Not for real maintenance decisions.</div>
      </div>
      <div class="meta-pills">
        <div class="meta-pill"><span>MODEL</span> {active_model}</div>
        <div class="meta-pill"><span>FLEET</span> {len(fleet)} engines</div>
        <div class="meta-pill"><span>WARN</span> ≤ {meta['warning']}c</div>
        <div class="meta-pill"><span>CRIT</span> ≤ {meta['critical']}c</div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

overview_tab, replay_tab, perf_tab = st.tabs(
    ["Fleet Overview", "Engine Replay", "Model Performance"]
)

# ===========================================================================
# TAB 1: FLEET OVERVIEW (Urgent-First Hierarchy)
# ===========================================================================
with overview_tab:
    flagged = n_warning + n_critical
    saved = flagged * (precision * failure_cost - planned_cost)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.markdown(
        kpi_card("Critical", f"{n_critical}", f"≤ {meta['critical']} cycles remaining", STATUS_COLORS["CRITICAL"], STATUS_COLORS["CRITICAL"]),
        unsafe_allow_html=True,
    )
    k2.markdown(
        kpi_card("Warning", f"{n_warning}", f"≤ {meta['warning']} cycles remaining", STATUS_COLORS["WARNING"], STATUS_COLORS["WARNING"]),
        unsafe_allow_html=True,
    )
    k3.markdown(
        kpi_card("Healthy", f"{n_healthy}", f"{n_healthy / len(fleet):.0%} of fleet nominal", STATUS_COLORS["HEALTHY"], STATUS_COLORS["HEALTHY"]),
        unsafe_allow_html=True,
    )
    k4.markdown(
        kpi_card("Active Engines", f"{len(fleet)}", "Latest observed cycle", UI["CYAN"]),
        unsafe_allow_html=True,
    )
    k5.markdown(
        kpi_card("Est. Savings (scenario)", f"₹ {saved:,.0f} L", f"{flagged} flagged · {precision:.0%} precision", UI["CYAN"], UI["CYAN"]),
        unsafe_allow_html=True,
    )

    st.caption(
        f"Scenario estimate only: assumes every flagged engine ({flagged}) is serviced preventively "
        f"and each correct alert prevents one unplanned failure — "
        f"`flagged × (precision × ₹{failure_cost}L − ₹{planned_cost}L)`."
    )

    st.markdown('<div class="spacer-sm"></div>', unsafe_allow_html=True)

    # Signature 10x10 Fleet Matrix + 25 Highest-Risk Engines side-by-side
    grid_col, bar_col = st.columns([1.05, 1.35], gap="medium")

    with grid_col:
        with st.container(border=True):
            legend_html = (
                f'<div class="legend-row">'
                f'<span><span class="legend-dot" style="background:{STATUS_COLORS["CRITICAL"]};"></span>Critical ({n_critical})</span>'
                f'<span><span class="legend-dot" style="background:{STATUS_COLORS["WARNING"]};"></span>Warning ({n_warning})</span>'
                f'<span><span class="legend-dot" style="background:{STATUS_COLORS["HEALTHY"]};"></span>Healthy ({n_healthy})</span>'
                f'</div>'
            )
            card_header(
                f"Fleet Status Grid ({len(fleet)} engines)",
                "Hover any tile for predicted RUL and cycle",
                legend_html,
            )
            sort_mode = st.radio(
                "Tile order",
                ["Most urgent first", "Engine ID"],
                horizontal=True,
                label_visibility="collapsed",
                key="matrix_sort",
            )
            st.plotly_chart(build_fleet_matrix(fleet, sort_mode), width="stretch", config={"displayModeBar": False})

    with bar_col:
        with st.container(border=True):
            card_header(
                "Priority Watchlist — 25 Lowest Predicted RUL",
                "Engines ordered from most urgent (left) to least urgent (right)",
            )
            risk_top = fleet.head(25).copy()
            risk_top["label"] = risk_top["unit_id"].apply(lambda u: f"E{u:03d}")
            risk_bar = go.Figure(
                go.Bar(
                    x=risk_top["label"],
                    y=risk_top["predicted"],
                    marker=dict(
                        color=[STATUS_COLORS[s] for s in risk_top["status"]],
                        line=dict(color="rgba(6, 11, 20, 0.55)", width=1),
                    ),
                    customdata=np.stack([risk_top["status"], risk_top["cycle"]], axis=-1),
                    hovertemplate=(
                        "<b>%{x}</b><br>"
                        "Status: <b>%{customdata[0]}</b><br>"
                        "Predicted RUL: <b>%{y:.1f} cycles</b><br>"
                        "Cycle: %{customdata[1]}"
                        "<extra></extra>"
                    ),
                )
            )
            risk_bar.add_hline(
                y=meta["critical"], line_dash="dash", line_color=STATUS_COLORS["CRITICAL"],
                annotation_text=f"Crit ({meta['critical']}c)", annotation_position="top right",
                annotation_font=dict(color=STATUS_COLORS["CRITICAL"], size=10),
            )
            risk_bar.add_hline(
                y=meta["warning"], line_dash="dash", line_color=STATUS_COLORS["WARNING"],
                annotation_text=f"Warn ({meta['warning']}c)", annotation_position="top right",
                annotation_font=dict(color=STATUS_COLORS["WARNING"], size=10),
            )
            style_fig(risk_bar, height=382)
            risk_bar.update_layout(
                xaxis_tickangle=-45,
                yaxis_title="Predicted RUL (cycles)",
                xaxis_title="",
                bargap=0.22,
            )
            st.plotly_chart(risk_bar, width="stretch")

    st.markdown('<div class="spacer-sm"></div>', unsafe_allow_html=True)

    # Maintenance Queue Table inside a bordered card
    with st.container(border=True):
        card_header("Maintenance Queue", "Sorted by lowest predicted RUL first")
        f_col1, f_col2 = st.columns([2, 1])
        with f_col1:
            selected_statuses = st.multiselect(
                "Filter by status",
                options=["CRITICAL", "WARNING", "HEALTHY"],
                default=["CRITICAL", "WARNING", "HEALTHY"],
                format_func=lambda s: f"{STATUS_ICON[s]} {s}",
            )
        with f_col2:
            search_id = st.text_input("Search engine ID", placeholder="e.g. 42")

        filtered = fleet[fleet["status"].isin(selected_statuses)].copy()
        if search_id.strip():
            filtered = filtered[filtered["unit_id"].astype(str).str.contains(search_id.strip())]

        display_df = filtered[["status", "unit_id", "cycle", "predicted", "action"]].copy()
        display_df["status"] = display_df["status"].apply(lambda s: f"{STATUS_ICON[s]} {s}")

        st.dataframe(
            display_df,
            hide_index=True,
            width="stretch",
            height=360,
            column_config={
                "status": st.column_config.TextColumn("Status", width="small"),
                "unit_id": st.column_config.NumberColumn("Engine ID", format="%03d", width="small"),
                "cycle": st.column_config.NumberColumn("Cycle", format="%d", width="small"),
                "predicted": st.column_config.ProgressColumn(
                    "Predicted RUL (cycles)",
                    min_value=0,
                    max_value=float(RUL_CAP),
                    format="%.1f c",
                ),
                "action": st.column_config.TextColumn("Recommended Action", width="large"),
            },
        )

# ===========================================================================
# TAB 2: ENGINE REPLAY (Status & Remaining Cycles as Focal Point)
# ===========================================================================
with replay_tab:
    unit_status = dict(zip(fleet["unit_id"], fleet["status"]))
    unit_rul = dict(zip(fleet["unit_id"], fleet["predicted"]))
    unit_options = list(fleet["unit_id"])  # most urgent first

    with st.container(border=True):
        c_sel, c_play, c_step, c_reset = st.columns([2.5, 1.05, 0.72, 0.72])
        with c_sel:
            unit = st.selectbox(
                "Engine unit (ordered by risk)",
                options=unit_options,
                format_func=lambda u: f"{STATUS_ICON[unit_status[u]]} Engine {u:03d}  ·  {unit_status[u]}  ({unit_rul[u]:.0f}c)",
            )

        engine = data[data["unit_id"] == unit].sort_values("cycle")
        last_cycle = int(engine["cycle"].max())
        cycle_key = f"cycle_{unit}"
        st.session_state.setdefault(cycle_key, last_cycle)

        if st.session_state.pop("advance", False):
            st.session_state[cycle_key] = min(st.session_state[cycle_key] + step_size, last_cycle)
            if st.session_state[cycle_key] >= last_cycle:
                st.session_state["play"] = False

        def on_play_toggle():
            if st.session_state["play"] and st.session_state[cycle_key] >= last_cycle:
                st.session_state[cycle_key] = 1

        def step_forward():
            st.session_state[cycle_key] = min(st.session_state[cycle_key] + step_size, last_cycle)

        def reset_replay():
            st.session_state["play"] = False
            st.session_state[cycle_key] = 1

        with c_play:
            st.write("")
            st.toggle("Play simulation", key="play", on_change=on_play_toggle)
        with c_step:
            st.write("")
            st.button(f"+{step_size}c", on_click=step_forward, width="stretch")
        with c_reset:
            st.write("")
            st.button("↻ Reset", on_click=reset_replay, width="stretch")

        cycle = st.slider("Operating cycle", 1, last_cycle, key=cycle_key)

    st.markdown('<div class="spacer-sm"></div>', unsafe_allow_html=True)

    history = engine[engine["cycle"] <= cycle]
    row = history.tail(1)
    rul = float(row["predicted"].iloc[0])
    actual_rul = float(row["actual"].iloc[0])
    prev_rul = float(history["predicted"].iloc[-2]) if len(history) > 1 else rul
    delta_rul = rul - prev_rul
    delta_str = f"{'+' if delta_rul >= 0 else ''}{delta_rul:.1f} c"
    state = get_status(rul)
    accent = STATUS_COLORS[state]

    # Focal Status + Remaining Cycles Panel + Gauge
    banner_col, gauge_col = st.columns([1.95, 1], gap="medium")
    with banner_col:
        st.markdown(
            f"""
            <div class="focal-panel" style="--status-accent: {accent};">
              <div class="focal-top">
                <span class="focal-engine">ENGINE {unit:03d} · TELEMETRY REPLAY</span>
                <span class="status-pill" style="background: {accent};">{STATUS_ICON[state]} {state}</span>
              </div>
              <div class="focal-rul-row">
                <span class="focal-rul-num" style="color: {accent};">{rul:.1f}</span>
                <span class="focal-rul-unit">cycles remaining (predicted RUL)</span>
              </div>
              <div class="focal-stats">
                <div>
                  <div class="focal-stat-label">Cycle</div>
                  <div class="focal-stat-val">{cycle} / {last_cycle} ({cycle / last_cycle:.0%})</div>
                </div>
                <div>
                  <div class="focal-stat-label">Step Delta</div>
                  <div class="focal-stat-val">{delta_str}</div>
                </div>
                <div>
                  <div class="focal-stat-label">Actual (capped)</div>
                  <div class="focal-stat-val">{actual_rul:.0f} c</div>
                </div>
                <div>
                  <div class="focal-stat-label">Pred − Actual</div>
                  <div class="focal-stat-val">{rul - actual_rul:+.1f} c</div>
                </div>
              </div>
              <div class="focal-action"><b>Action</b> {ACTIONS[state]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(min(cycle / last_cycle, 1.0))

    with gauge_col:
        with st.container(border=True):
            card_header("RUL Gauge", f"White tick = actual ({actual_rul:.0f}c)")
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=rul,
                    number=dict(suffix=" c", font=dict(size=30, color=UI["TEXT"], family="JetBrains Mono, monospace")),
                    gauge=dict(
                        axis=dict(range=[0, RUL_CAP], tickwidth=1, tickcolor=UI["SLATE"], tickfont=dict(size=10, color=UI["SLATE"])),
                        bar=dict(color=accent, thickness=0.34),
                        bgcolor="rgba(148, 163, 184, 0.08)",
                        borderwidth=0,
                        steps=[
                            dict(range=[0, meta["critical"]], color="rgba(239, 68, 68, 0.24)"),
                            dict(range=[meta["critical"], meta["warning"]], color="rgba(245, 158, 11, 0.20)"),
                            dict(range=[meta["warning"], RUL_CAP], color="rgba(34, 197, 94, 0.16)"),
                        ],
                        threshold=dict(line=dict(color="#e2e8f0", width=2), value=actual_rul),
                    ),
                )
            )
            style_fig(gauge, height=192)
            gauge.update_layout(margin=dict(l=16, r=16, t=10, b=4))
            st.plotly_chart(gauge, width="stretch", config={"displayModeBar": False})

    st.markdown('<div class="spacer-sm"></div>', unsafe_allow_html=True)

    # Fixed-axis RUL Trajectory inside bordered card
    with st.container(border=True):
        card_header("RUL Countdown Trajectory", "Fixed axes prevent scaling jumps during live playback")
        traj = go.Figure()
        traj.add_hrect(y0=0, y1=meta["critical"], fillcolor=STATUS_COLORS["CRITICAL"], opacity=0.09, line_width=0)
        traj.add_hrect(y0=meta["critical"], y1=meta["warning"], fillcolor=STATUS_COLORS["WARNING"], opacity=0.08, line_width=0)
        traj.add_hline(
            y=meta["critical"], line_dash="dot", line_color=STATUS_COLORS["CRITICAL"],
            annotation_text=f"Critical ({meta['critical']}c)", annotation_position="top left",
            annotation_font=dict(color=STATUS_COLORS["CRITICAL"], size=10),
        )
        traj.add_hline(
            y=meta["warning"], line_dash="dot", line_color=STATUS_COLORS["WARNING"],
            annotation_text=f"Warning ({meta['warning']}c)", annotation_position="top left",
            annotation_font=dict(color=STATUS_COLORS["WARNING"], size=10),
        )
        traj.add_scatter(
            x=history["cycle"], y=history["actual"],
            name="Actual RUL (capped)",
            line=dict(color=UI["SLATE"], width=2, dash="dash"),
        )
        traj.add_scatter(
            x=history["cycle"], y=history["predicted"],
            name="Predicted RUL",
            line=dict(color=UI["CYAN"], width=3),
            fill="tozeroy",
            fillcolor="rgba(34, 211, 238, 0.10)",
        )
        traj.add_scatter(
            x=[cycle], y=[rul],
            mode="markers",
            marker=dict(size=12, color=accent, line=dict(color="#ffffff", width=2)),
            showlegend=False,
            hovertemplate=f"Cycle {cycle}<br>Predicted: {rul:.1f} c<extra></extra>",
        )
        style_fig(traj, height=320)
        traj.update_xaxes(range=[1, last_cycle], title="Operating Cycle")
        traj.update_yaxes(range=[0, RUL_CAP + 8], title="RUL (cycles)")
        st.plotly_chart(traj, width="stretch")

    st.markdown('<div class="spacer-sm"></div>', unsafe_allow_html=True)

    # SHAP Root-Cause + Degrading Sensor Signals side-by-side
    drivers = top_drivers(explainer, row, meta["features"])
    d_left, d_right = st.columns([1.05, 1.35], gap="medium")

    with d_left:
        with st.container(border=True):
            card_header("Top Risk Drivers (SHAP)", "Features currently lowering the RUL estimate")
            if drivers.empty:
                st.info("No sensor feature is currently pushing the predicted RUL downward.")
            else:
                shap_df = pd.DataFrame({
                    "raw": drivers.index,
                    "label": [format_sensor_label(f) for f in drivers.index],
                    "impact": -drivers.values,
                }).sort_values("impact")
                shap_fig = go.Figure(
                    go.Bar(
                        x=shap_df["impact"],
                        y=shap_df["label"],
                        orientation="h",
                        marker_color=UI["RISK"],
                        text=[f"-{v:.1f} c" for v in shap_df["impact"]],
                        textposition="outside",
                        customdata=shap_df["raw"],
                        hovertemplate="<b>%{y}</b><br>Feature: %{customdata}<br>Lowered RUL by <b>%{x:.2f} c</b><extra></extra>",
                    )
                )
                style_fig(shap_fig, height=360)
                shap_fig.update_layout(
                    xaxis_title="Cycles subtracted from RUL estimate",
                    margin=dict(l=8, r=52, t=12, b=24),
                )
                st.plotly_chart(shap_fig, width="stretch")

    with d_right:
        with st.container(border=True):
            card_header("Key Signal Trends", "Top 4 driver features through current cycle")
            if drivers.empty:
                st.info("Signal trend charts appear once a sensor begins lowering predicted RUL.")
            else:
                sensors = list(drivers.index[:4])
                n_rows = (len(sensors) + 1) // 2
                n_cols = 2 if len(sensors) > 1 else 1
                subplot_titles = [format_sensor_label(s, short=True) for s in sensors]
                trends = make_subplots(
                    rows=n_rows, cols=n_cols,
                    subplot_titles=subplot_titles,
                    vertical_spacing=0.22,
                    horizontal_spacing=0.10,
                )
                line_palette = [UI["CYAN"], UI["ICE"], UI["CYAN_SOFT"], UI["SLATE"]]
                for idx, sensor in enumerate(sensors):
                    r, c = divmod(idx, 2)
                    full_lbl = format_sensor_label(sensor)
                    trends.add_scatter(
                        x=history["cycle"], y=history[sensor],
                        row=r + 1, col=c + 1,
                        line=dict(color=line_palette[idx % len(line_palette)], width=2.2),
                        showlegend=False,
                        hovertemplate=f"<b>{full_lbl}</b><br>Value: %{{y:.3f}}<br>Cycle: %{{x}}<extra></extra>",
                    )
                    trends.add_vline(
                        x=cycle, row=r + 1, col=c + 1,
                        line_dash="dot", line_color=UI["SLATE"], opacity=0.5,
                    )
                    trends.update_xaxes(range=[1, last_cycle], row=r + 1, col=c + 1)
                style_fig(trends, height=360)
                trends.update_annotations(font=dict(size=11, color=UI["SLATE"]))
                trends.update_layout(margin=dict(l=8, r=8, t=28, b=16))
                st.plotly_chart(trends, width="stretch")

# ===========================================================================
# TAB 3: MODEL PERFORMANCE
# ===========================================================================
with perf_tab:
    active_cv = metrics[active_model]["cv"]
    active_test = metrics[active_model]["test_capped"]

    m1, m2, m3, m4 = st.columns(4)
    m1.markdown(kpi_card("CV RMSE", f"{active_cv['rmse']:.2f}", "Grouped by unit_id", UI["CYAN"]), unsafe_allow_html=True)
    m2.markdown(kpi_card("Test RMSE", f"{active_test['rmse']:.2f}", f"Capped at {RUL_CAP} cycles", UI["CYAN"]), unsafe_allow_html=True)
    m3.markdown(kpi_card("Test MAE", f"{active_test['mae']:.2f}", "Mean absolute error (cycles)", UI["ICE"]), unsafe_allow_html=True)
    m4.markdown(kpi_card("NASA PHM08 Score", f"{active_test['nasa_score']:,.0f}", "Lower is better · penalizes late", UI["ICE"]), unsafe_allow_html=True)

    st.markdown('<div class="spacer-sm"></div>', unsafe_allow_html=True)

    with st.container(border=True):
        card_header("Model Benchmark Comparison", "Lowest (best) value per metric highlighted in cyan")
        table = pd.DataFrame([
            {
                "Model": f"★ {name}" if name == active_model else name,
                "CV RMSE": r["cv"]["rmse"],
                "Test RMSE": r["test_capped"]["rmse"],
                "Test MAE": r["test_capped"]["mae"],
                "Test NASA Score": r["test_capped"]["nasa_score"],
            }
            for name, r in metrics.items()
        ])
        metric_cols = ["CV RMSE", "Test RMSE", "Test MAE", "Test NASA Score"]
        styled_table = (
            table.style
            .format({c: "{:.2f}" for c in metric_cols})
            .highlight_min(subset=metric_cols, color="rgba(34, 211, 238, 0.18)")
        )
        st.dataframe(styled_table, hide_index=True, width="stretch")

    st.markdown('<div class="spacer-sm"></div>', unsafe_allow_html=True)

    results = pd.read_csv(MODELS_DIR / "test_predictions.csv")
    results["actual"] = results["actual"].clip(upper=RUL_CAP)
    results["error"] = results["predicted"] - results["actual"]
    results["Risk Type"] = results["error"].gt(0).map({True: "Late (riskier)", False: "Early (safer)"})

    p_left, p_right = st.columns(2, gap="medium")
    with p_left:
        with st.container(border=True):
            card_header("Predicted vs Actual RUL", "Test set · dashed line = ideal, band = ±15 cycles")
            scatter = px.scatter(
                results,
                x="actual",
                y="predicted",
                color="Risk Type",
                color_discrete_map={"Late (riskier)": UI["RISK"], "Early (safer)": UI["CYAN"]},
                hover_data={"error": ":.1f"},
                labels={"actual": "Actual RUL (cycles)", "predicted": "Predicted RUL (cycles)"},
            )
            line_x = [0, RUL_CAP]
            scatter.add_scatter(x=line_x, y=line_x, mode="lines", name="Ideal", line=dict(color="#e2e8f0", dash="dash", width=1.4))
            scatter.add_scatter(x=line_x, y=[15, RUL_CAP + 15], mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip")
            scatter.add_scatter(
                x=line_x, y=[-15, RUL_CAP - 15], mode="lines", line=dict(width=0),
                fill="tonexty", fillcolor="rgba(148, 163, 184, 0.10)", name="±15c band", hoverinfo="skip",
            )
            style_fig(scatter, height=370)
            scatter.update_xaxes(range=[0, RUL_CAP + 5])
            scatter.update_yaxes(range=[0, RUL_CAP + 5])
            st.plotly_chart(scatter, width="stretch")

    with p_right:
        with st.container(border=True):
            mean_err = float(results["error"].mean())
            card_header("Error Distribution (Early vs Late)", f"Predicted − Actual · mean error {mean_err:+.1f} cycles")
            hist = px.histogram(
                results,
                x="error",
                color="Risk Type",
                nbins=28,
                color_discrete_map={"Late (riskier)": UI["RISK"], "Early (safer)": UI["CYAN"]},
                labels={"error": "Prediction Error (Predicted − Actual cycles)"},
            )
            hist.add_vline(x=0, line_dash="dash", line_color="#e2e8f0")
            hist.add_vline(
                x=mean_err, line_dash="dot", line_color=UI["CYAN_SOFT"],
                annotation_text=f"Mean {mean_err:+.1f}c",
                annotation_font=dict(color=UI["CYAN_SOFT"], size=11),
            )
            style_fig(hist, height=370)
            hist.update_layout(yaxis_title="Engine count", barmode="overlay")
            hist.update_traces(opacity=0.80)
            st.plotly_chart(hist, width="stretch")

    st.markdown('<div class="spacer-sm"></div>', unsafe_allow_html=True)

    with st.container(border=True):
        card_header("Top 15 Global SHAP Importance", "Mean absolute impact across sampled fleet records (readable C-MAPSS sensor labels)")
        importance = load_global_shap().sort_values(ascending=False).head(15).sort_values()
        imp_labels = [format_sensor_label(f) for f in importance.index]
        imp_fig = go.Figure(
            go.Bar(
                x=importance.values,
                y=imp_labels,
                orientation="h",
                marker=dict(
                    color=importance.values,
                    colorscale=[[0.0, "#164e63"], [0.5, "#0891b2"], [1.0, UI["CYAN"]]],
                ),
                text=[f"{v:.2f}" for v in importance.values],
                textposition="outside",
                customdata=list(importance.index),
                hovertemplate="<b>%{y}</b><br>Feature: %{customdata}<br>Mean |SHAP|: <b>%{x:.2f} cycles</b><extra></extra>",
            )
        )
        style_fig(imp_fig, height=460)
        imp_fig.update_layout(xaxis_title="Mean impact (cycles)", margin=dict(l=12, r=52, t=12, b=20))
        st.plotly_chart(imp_fig, width="stretch")

# ---------------------------------------------------------------------------
# Live Replay Loop
# ---------------------------------------------------------------------------
if st.session_state.get("play"):
    time.sleep(tick_delay)
    st.session_state["advance"] = True
    st.rerun()