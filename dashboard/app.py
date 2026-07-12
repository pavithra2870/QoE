"""
Network QoE Prediction & Churn Prevention Dashboard
Premium dark glassmorphism UI — Streamlit.

Run:  streamlit run dashboard/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# ── Make project root importable ─────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

st.set_page_config(
    page_title="QoE Intelligence Platform",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

from dashboard.styles.theme import get_css
st.markdown(get_css(), unsafe_allow_html=True)

import pandas as pd

from src.utils.helpers import load_dataset, summarise_dataset
from dashboard.components import (
    executive_overview,
    network_health,
    user_behavior,
    predictions,
    xai_panel,
    root_cause,
    alerts,
)


# ── Data loader (cached) ──────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def get_data() -> pd.DataFrame:
    return load_dataset()


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar(df: pd.DataFrame) -> str:
    with st.sidebar:
        st.markdown(
            """<div style='padding:20px 0 12px 0;'>
              <div style='font-size:22px;font-weight:800;letter-spacing:-0.5px;
                   background:linear-gradient(135deg,#6366f1,#06b6d4);
                   -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                   background-clip:text;'>
                📡 QoE Intelligence
              </div>
              <div style='font-size:12px;color:#64748b;margin-top:4px;'>
                Network Operations Platform
              </div>
            </div>""",
            unsafe_allow_html=True,
        )

        st.divider()

        nav = st.radio(
            "Navigate",
            options=[
                "Executive Overview",
                "Network Health",
                "User Behavior",
                "QoE & Churn Predictions",
                "XAI Insights",
                "Root Cause Analysis",
                "Proactive Alerts",
            ],
            label_visibility="collapsed",
        )

        st.divider()

        # ── Filters ─────────────────────────────────────────────────────
        st.markdown(
            "<div style='font-size:11px;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;'>Filters</div>",
            unsafe_allow_html=True,
        )

        # Network type filter
        net_types = ["All"] + sorted(df["network_type"].unique().tolist())
        sel_net   = st.selectbox("Network Type", net_types)

        # Profile filter
        profiles = ["All"] + sorted(df["user_profile"].unique().tolist())
        sel_prof  = st.selectbox("User Profile", profiles)

        # Plan filter
        plans    = ["All"] + sorted(df["plan_type"].unique().tolist())
        sel_plan = st.selectbox("Plan Type", plans)

        # Day range
        min_day, max_day = int(df["day"].min()), int(df["day"].max())
        day_range = st.slider("Day Range", min_day, max_day, (min_day, max_day))

        st.divider()

        # ── Dataset stats ────────────────────────────────────────────────
        stats = summarise_dataset(df)
        st.markdown(
            f"""<div style='font-size:11px;color:#64748b;text-transform:uppercase;letter-spacing:1px;margin-bottom:10px;'>Dataset</div>
            <div style='display:flex;flex-direction:column;gap:6px;'>
              <div style='display:flex;justify-content:space-between;font-size:12px;'>
                <span style='color:#94a3b8;'>Sessions</span>
                <span style='font-weight:600;'>{stats["total_sessions"]:,}</span>
              </div>
              <div style='display:flex;justify-content:space-between;font-size:12px;'>
                <span style='color:#94a3b8;'>Users</span>
                <span style='font-weight:600;'>{stats["total_users"]:,}</span>
              </div>
              <div style='display:flex;justify-content:space-between;font-size:12px;'>
                <span style='color:#94a3b8;'>Avg QoE</span>
                <span style='font-weight:600;color:{"#22c55e" if stats["avg_qoe"]>=3.5 else "#f59e0b"};'>{stats["avg_qoe"]:.2f}</span>
              </div>
              <div style='display:flex;justify-content:space-between;font-size:12px;'>
                <span style='color:#94a3b8;'>Churn Rate</span>
                <span style='font-weight:600;color:#ef4444;'>{stats["churn_rate"]:.1f}%</span>
              </div>
            </div>""",
            unsafe_allow_html=True,
        )

    return nav, sel_net, sel_prof, sel_plan, day_range


def apply_filters(
    df: pd.DataFrame,
    sel_net: str, sel_prof: str, sel_plan: str,
    day_range: tuple,
) -> pd.DataFrame:
    mask = (df["day"] >= day_range[0]) & (df["day"] <= day_range[1])
    if sel_net  != "All": mask &= df["network_type"] == sel_net
    if sel_prof != "All": mask &= df["user_profile"]  == sel_prof
    if sel_plan != "All": mask &= df["plan_type"]      == sel_plan
    filtered = df[mask]
    if filtered.empty:
        st.warning("No data matches the current filters. Showing full dataset.")
        return df
    return filtered


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    # Load data
    try:
        df = get_data()
    except FileNotFoundError:
        st.error(
            "Dataset not found. Please run the data generation step first:\n\n"
            "```\npython scripts/generate_data.py\n```"
        )
        st.stop()

    # Sidebar + filters
    result   = render_sidebar(df)
    nav      = result[0]
    filtered = apply_filters(df, result[1], result[2], result[3], result[4])

    # Route to section
    if nav == "Executive Overview":
        executive_overview.render(filtered)
    elif nav == "Network Health":
        network_health.render(filtered)
    elif nav == "User Behavior":
        user_behavior.render(filtered)
    elif nav == "QoE & Churn Predictions":
        predictions.render(filtered)
    elif nav == "XAI Insights":
        xai_panel.render(filtered)
    elif nav == "Root Cause Analysis":
        root_cause.render(filtered)
    elif nav == "Proactive Alerts":
        alerts.render(filtered)


if __name__ == "__main__":
    main()
