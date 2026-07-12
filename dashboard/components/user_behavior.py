"""Section 3 — User Behavior Insights."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.styles.theme import COLORS, PLOTLY_TEMPLATE


def render(df: pd.DataFrame) -> None:
    st.markdown("### User Behavior Insights")
    st.markdown(
        "<p style='color:#94a3b8;margin-top:-12px;margin-bottom:24px;'>Session patterns, usage decay signals, and cohort analysis.</p>",
        unsafe_allow_html=True,
    )

    # ── Session frequency trends ───────────────────────────────────────────
    st.markdown("#### Session Activity Over Time")
    col1, col2 = st.columns(2)

    with col1:
        daily_sessions = df.groupby("day").size().reset_index(name="session_count")
        daily_sessions["rolling_7"] = daily_sessions["session_count"].rolling(7, min_periods=1).mean()

        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=daily_sessions["day"], y=daily_sessions["session_count"],
            name="Daily Sessions", marker_color=COLORS["accent1"], opacity=0.5,
        ))
        fig.add_trace(go.Scatter(
            x=daily_sessions["day"], y=daily_sessions["rolling_7"],
            name="7-day MA", line=dict(color=COLORS["accent3"], width=2.5),
        ))
        fig.update_layout(
            template=PLOTLY_TEMPLATE,
            title="Total Sessions per Day",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(l=0, r=0, t=40, b=0),
            legend=dict(orientation="h", y=-0.20),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        # Abandonment rate per day
        daily_abandon = (
            df.groupby("day")["abandonment_flag"].mean().reset_index()
        )
        daily_abandon["rolling_7"] = daily_abandon["abandonment_flag"].rolling(7, min_periods=1).mean()

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=daily_abandon["day"], y=daily_abandon["abandonment_flag"] * 100,
            name="Daily", line=dict(color=COLORS["danger"], width=1.5, dash="dot"),
            opacity=0.7,
        ))
        fig2.add_trace(go.Scatter(
            x=daily_abandon["day"], y=daily_abandon["rolling_7"] * 100,
            name="7-day MA", line=dict(color=COLORS["warning"], width=2.5),
        ))
        fig2.update_layout(
            template=PLOTLY_TEMPLATE,
            title="Session Abandonment Rate (%)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(l=0, r=0, t=40, b=0),
            legend=dict(orientation="h", y=-0.20),
            yaxis=dict(title="%"),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Usage decay visualization ──────────────────────────────────────────
    st.markdown("#### Usage Decay by User Profile")
    profile_daily = (
        df.groupby(["user_profile", "day"])
          .agg(sessions=("session_id", "count"), avg_duration=("session_duration", "mean"))
          .reset_index()
    )
    # Normalize by first 5 days per profile
    base = (
        profile_daily[profile_daily["day"] < 5]
        .groupby("user_profile")["sessions"]
        .mean()
        .rename("base_sessions")
    )
    profile_daily = profile_daily.merge(base, on="user_profile")
    profile_daily["norm_sessions"] = profile_daily["sessions"] / profile_daily["base_sessions"].clip(lower=0.1)

    fig3 = px.line(
        profile_daily, x="day", y="norm_sessions", color="user_profile",
        title="Normalised Session Volume Over Time (relative to early days)",
        labels={"norm_sessions": "Normalised Volume", "day": "Day"},
        color_discrete_sequence=[
            COLORS["success"], COLORS["accent1"], COLORS["warning"],
            COLORS["danger"], COLORS["accent3"],
        ],
    )
    fig3.add_hline(y=1.0, line_dash="dot", line_color="rgba(255,255,255,0.3)",
                   annotation_text="Baseline")
    fig3.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=320,
        margin=dict(l=0, r=0, t=40, b=0),
    )
    st.plotly_chart(fig3, use_container_width=True)

    # ── Cohort analysis ────────────────────────────────────────────────────
    st.markdown("#### Cohort Analysis — Retention & QoE")
    col3, col4 = st.columns(2)

    with col3:
        # Usage trend breakdown
        trend_profile = (
            df.groupby(["user_profile", "usage_trend"]).size()
              .reset_index(name="count")
        )
        fig4 = px.bar(
            trend_profile, x="user_profile", y="count", color="usage_trend",
            title="Usage Trend by Profile",
            color_discrete_map={
                "increasing": COLORS["success"],
                "stable":     COLORS["accent1"],
                "decreasing": COLORS["danger"],
            },
            barmode="stack",
        )
        fig4.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(l=0, r=0, t=40, b=0),
            xaxis_tickangle=-20,
        )
        st.plotly_chart(fig4, use_container_width=True)

    with col4:
        # Session duration distribution by device type
        fig5 = px.violin(
            df.sample(min(5000, len(df)), random_state=42),
            x="device_type", y="session_duration",
            color="device_type",
            box=True, points=False,
            title="Session Duration Distribution by Device",
            color_discrete_sequence=[COLORS["accent1"], COLORS["accent2"], COLORS["accent3"]],
            labels={"session_duration": "Duration (min)", "device_type": "Device"},
        )
        fig5.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(l=0, r=0, t=40, b=0),
            showlegend=False,
        )
        st.plotly_chart(fig5, use_container_width=True)

    # ── Plan type behaviour ────────────────────────────────────────────────
    st.markdown("#### Plan Type Insights")
    plan_metrics = (
        df.groupby("plan_type")
          .agg(
              avg_qoe=("qoe_score", "mean"),
              avg_duration=("session_duration", "mean"),
              abandon_rate=("abandonment_flag", "mean"),
              churn_rate=("churn_label", "mean"),
          )
          .reset_index()
    )

    fig6 = go.Figure()
    metrics_display = [
        ("avg_qoe", "Avg QoE (×20)", 20, COLORS["success"]),
        ("avg_duration", "Avg Duration (÷5)", 0.2, COLORS["accent1"]),
        ("abandon_rate", "Abandon Rate (×100)", 100, COLORS["warning"]),
        ("churn_rate", "Churn Rate (×100)", 100, COLORS["danger"]),
    ]
    for col, label, scale, color in metrics_display:
        fig6.add_trace(go.Bar(
            name=label,
            x=plan_metrics["plan_type"],
            y=plan_metrics[col] * scale,
            marker_color=color,
        ))
    fig6.update_layout(
        template=PLOTLY_TEMPLATE,
        title="Plan Type Comparison (scaled for visibility)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=300,
        margin=dict(l=0, r=0, t=40, b=0),
        barmode="group",
        legend=dict(orientation="h", y=-0.25),
    )
    st.plotly_chart(fig6, use_container_width=True)
