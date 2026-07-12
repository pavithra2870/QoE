"""Section 1 — Executive Overview."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.styles.theme import (
    COLORS, PLOTLY_TEMPLATE, kpi_card,
)


def render(df: pd.DataFrame) -> None:
    st.markdown("### Executive Overview")
    st.markdown(
        "<p style='color:#94a3b8;margin-top:-12px;margin-bottom:24px;'>Real-time intelligence across QoE, churn risk, and network health.</p>",
        unsafe_allow_html=True,
    )

    # ── KPI row ───────────────────────────────────────────────────────────────
    avg_qoe     = df["qoe_score"].mean()
    churn_rate  = df["churn_label"].mean() * 100
    high_risk_pct = (df["churn_probability"] >= 0.65).mean() * 100
    poor_qoe_pct  = (df["qoe_class"] == "poor").mean() * 100
    avg_latency   = df["latency"].mean()
    avg_pkt_loss  = df["packet_loss"].mean()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        variant = "good" if avg_qoe >= 3.5 else ("warn" if avg_qoe >= 2.5 else "danger")
        st.markdown(kpi_card("Avg QoE Score", f"{avg_qoe:.2f}/5.0",
                             f"{'↑' if avg_qoe >= 3.5 else '↓'} vs 3.5 baseline", variant),
                    unsafe_allow_html=True)
    with c2:
        variant = "danger" if churn_rate > 20 else ("warn" if churn_rate > 10 else "good")
        st.markdown(kpi_card("Churn Rate", f"{churn_rate:.1f}%",
                             f"{high_risk_pct:.1f}% high-risk users", variant),
                    unsafe_allow_html=True)
    with c3:
        variant = "danger" if poor_qoe_pct > 30 else ("warn" if poor_qoe_pct > 15 else "good")
        st.markdown(kpi_card("Poor QoE Sessions", f"{poor_qoe_pct:.1f}%",
                             f"{(df['qoe_class']=='good').mean()*100:.1f}% good", variant),
                    unsafe_allow_html=True)
    with c4:
        variant = "danger" if avg_latency > 100 else ("warn" if avg_latency > 60 else "good")
        st.markdown(kpi_card("Avg Network Latency", f"{avg_latency:.0f} ms",
                             f"Packet loss: {avg_pkt_loss:.2f}%", variant),
                    unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── QoE trend over time ───────────────────────────────────────────────────
    col_left, col_right = st.columns([3, 2])

    with col_left:
        daily_qoe = (
            df.groupby("day")
              .agg(avg_qoe=("qoe_score", "mean"),
                   p25_qoe=("qoe_score", lambda x: x.quantile(0.25)),
                   p75_qoe=("qoe_score", lambda x: x.quantile(0.75)))
              .reset_index()
        )
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=daily_qoe["day"], y=daily_qoe["p75_qoe"],
            mode="lines", line=dict(width=0), showlegend=False,
            name="75th pct",
        ))
        fig.add_trace(go.Scatter(
            x=daily_qoe["day"], y=daily_qoe["p25_qoe"],
            mode="lines", fill="tonexty", line=dict(width=0),
            fillcolor="rgba(99,102,241,0.12)", showlegend=False,
            name="IQR",
        ))
        fig.add_trace(go.Scatter(
            x=daily_qoe["day"], y=daily_qoe["avg_qoe"],
            mode="lines+markers",
            line=dict(color=COLORS["accent1"], width=2.5),
            marker=dict(size=4, color=COLORS["accent1"]),
            name="Avg QoE",
        ))
        fig.add_hline(y=3.5, line_dash="dot", line_color=COLORS["success"],
                      annotation_text="Good threshold", annotation_font_size=11)
        fig.add_hline(y=2.5, line_dash="dot", line_color=COLORS["danger"],
                      annotation_text="Poor threshold", annotation_font_size=11)
        fig.update_layout(
            template=PLOTLY_TEMPLATE,
            title="QoE Score Trend (Daily Average ± IQR)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=320,
            margin=dict(l=0, r=0, t=40, b=0),
            legend=dict(orientation="h", y=-0.15),
            xaxis=dict(title="Day", gridcolor=COLORS["chart_grid"]),
            yaxis=dict(title="QoE Score", range=[1, 5], gridcolor=COLORS["chart_grid"]),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_right:
        # QoE distribution donut
        class_counts = df["qoe_class"].value_counts()
        fig2 = go.Figure(go.Pie(
            labels=class_counts.index,
            values=class_counts.values,
            hole=0.62,
            marker_colors=[COLORS["success"], COLORS["warning"], COLORS["danger"]],
            textinfo="percent+label",
            textfont_size=13,
        ))
        fig2.update_layout(
            template=PLOTLY_TEMPLATE,
            title="QoE Distribution",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=320,
            margin=dict(l=0, r=0, t=40, b=0),
            showlegend=False,
        )
        fig2.add_annotation(
            text=f"<b>{avg_qoe:.1f}</b><br>avg QoE",
            x=0.5, y=0.5, font_size=18, showarrow=False,
            font_color=COLORS["text"],
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Churn trend ───────────────────────────────────────────────────────────
    daily_churn = (
        df.groupby("day")
          .agg(churn_rate=("churn_label", "mean"),
               high_risk=("churn_probability", lambda x: (x >= 0.65).mean()))
          .reset_index()
    )
    fig3 = go.Figure()
    fig3.add_trace(go.Bar(
        x=daily_churn["day"], y=daily_churn["churn_rate"] * 100,
        name="Churn %", marker_color=COLORS["danger"],
        opacity=0.6,
    ))
    fig3.add_trace(go.Scatter(
        x=daily_churn["day"], y=daily_churn["high_risk"] * 100,
        mode="lines", name="High Risk %",
        line=dict(color=COLORS["warning"], width=2.5),
        yaxis="y2",
    ))
    fig3.update_layout(
        template=PLOTLY_TEMPLATE,
        title="Churn Rate & High-Risk Users Over Time",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=280,
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(orientation="h", y=-0.20),
        xaxis=dict(title="Day", gridcolor=COLORS["chart_grid"]),
        yaxis=dict(title="Churn %", gridcolor=COLORS["chart_grid"]),
        yaxis2=dict(title="High-Risk %", overlaying="y", side="right",
                    gridcolor=COLORS["chart_grid"]),
        barmode="group",
    )
    st.plotly_chart(fig3, use_container_width=True)

    # ── User profile breakdown ────────────────────────────────────────────────
    profile_qoe = (
        df.groupby("user_profile")["qoe_score"].mean().reset_index()
          .sort_values("qoe_score")
    )
    fig4 = px.bar(
        profile_qoe, x="qoe_score", y="user_profile",
        orientation="h", title="Avg QoE by User Profile",
        color="qoe_score",
        color_continuous_scale=["#ef4444", "#f59e0b", "#22c55e"],
        range_color=[1, 5],
        labels={"qoe_score": "Avg QoE", "user_profile": "Profile"},
    )
    fig4.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=280,
        margin=dict(l=0, r=0, t=40, b=0),
        coloraxis_showscale=False,
    )
    st.plotly_chart(fig4, use_container_width=True)
