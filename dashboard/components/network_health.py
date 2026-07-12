"""Section 2 — Network Health Monitor."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.styles.theme import COLORS, PLOTLY_TEMPLATE


def render(df: pd.DataFrame) -> None:
    st.markdown("### Network Health Monitor")
    st.markdown(
        "<p style='color:#94a3b8;margin-top:-12px;margin-bottom:24px;'>Latency, packet loss, and throughput heatmaps across regions and time.</p>",
        unsafe_allow_html=True,
    )

    # ── Region × Metric heatmap ────────────────────────────────────────────
    st.markdown("#### Regional Network Quality")
    metric_sel = st.selectbox(
        "Metric", ["latency", "packet_loss", "throughput", "jitter", "buffering_ratio"],
        index=0,
    )

    region_time = (
        df.groupby(["region_id", "day"])[metric_sel]
          .mean()
          .reset_index()
          .pivot(index="region_id", columns="day", values=metric_sel)
    )

    colorscale = (
        "RdYlGn_r"
        if metric_sel in ("latency", "packet_loss", "jitter", "buffering_ratio")
        else "RdYlGn"
    )

    fig = px.imshow(
        region_time,
        color_continuous_scale=colorscale,
        aspect="auto",
        title=f"Region × Day Heatmap — {metric_sel.replace('_', ' ').title()}",
        labels={"x": "Day", "y": "Region", "color": metric_sel},
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=380,
        margin=dict(l=0, r=0, t=40, b=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Peak-hour analysis ─────────────────────────────────────────────────
    st.markdown("#### Peak Hour Analysis")
    col1, col2 = st.columns(2)

    with col1:
        tod_map = {"morning": 0, "afternoon": 1, "evening": 2, "night": 3}
        tod_qoe = (
            df.groupby("time_of_day")["qoe_score"].mean()
              .reindex(["morning", "afternoon", "evening", "night"])
              .reset_index()
        )
        fig2 = px.bar(
            tod_qoe, x="time_of_day", y="qoe_score",
            title="Avg QoE by Time of Day",
            color="qoe_score",
            color_continuous_scale=["#ef4444", "#f59e0b", "#22c55e"],
            range_color=[1, 5],
            labels={"qoe_score": "Avg QoE", "time_of_day": "Time of Day"},
        )
        fig2.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(l=0, r=0, t=40, b=0),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig2, use_container_width=True)

    with col2:
        tod_lat = (
            df.groupby("time_of_day")["latency"].mean()
              .reindex(["morning", "afternoon", "evening", "night"])
              .reset_index()
        )
        fig3 = px.bar(
            tod_lat, x="time_of_day", y="latency",
            title="Avg Latency by Time of Day",
            color="latency",
            color_continuous_scale=["#22c55e", "#f59e0b", "#ef4444"],
            labels={"latency": "Latency (ms)", "time_of_day": "Time of Day"},
        )
        fig3.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(l=0, r=0, t=40, b=0),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig3, use_container_width=True)

    # ── Congestion distribution ────────────────────────────────────────────
    st.markdown("#### Congestion Level Distribution")
    col3, col4 = st.columns(2)

    with col3:
        cong_day = (
            df.groupby(["day", "congestion_level"]).size()
              .reset_index(name="count")
        )
        fig4 = px.area(
            cong_day, x="day", y="count", color="congestion_level",
            title="Congestion Levels Over Time",
            color_discrete_map={
                "low":    COLORS["success"],
                "medium": COLORS["warning"],
                "high":   COLORS["danger"],
            },
        )
        fig4.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig4, use_container_width=True)

    with col4:
        # Throughput vs Latency scatter
        sample = df.sample(min(2000, len(df)), random_state=42)
        fig5 = px.scatter(
            sample, x="latency", y="throughput",
            color="congestion_level",
            color_discrete_map={
                "low":    COLORS["success"],
                "medium": COLORS["warning"],
                "high":   COLORS["danger"],
            },
            opacity=0.5,
            title="Throughput vs Latency",
            labels={"latency": "Latency (ms)", "throughput": "Throughput (Mbps)"},
        )
        fig5.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig5, use_container_width=True)

    # ── Network type comparison ────────────────────────────────────────────
    st.markdown("#### Network Type Comparison")
    net_metrics = (
        df.groupby("network_type")
          .agg(
              latency=("latency", "mean"),
              throughput=("throughput", "mean"),
              packet_loss=("packet_loss", "mean"),
              qoe_score=("qoe_score", "mean"),
          )
          .reset_index()
    )

    fig6 = go.Figure()
    for col, color in [
        ("latency", COLORS["danger"]),
        ("throughput", COLORS["accent3"]),
        ("qoe_score", COLORS["success"]),
    ]:
        fig6.add_trace(go.Bar(
            name=col.replace("_", " ").title(),
            x=net_metrics["network_type"],
            y=net_metrics[col],
            marker_color=color,
        ))
    fig6.update_layout(
        template=PLOTLY_TEMPLATE,
        title="Avg Metrics by Network Type (latency ms / throughput Mbps / QoE score)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=300,
        margin=dict(l=0, r=0, t=40, b=0),
        barmode="group",
        legend=dict(orientation="h", y=-0.20),
    )
    st.plotly_chart(fig6, use_container_width=True)
