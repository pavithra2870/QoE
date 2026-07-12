"""Section 6 — Root Cause Analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.styles.theme import COLORS, PLOTLY_TEMPLATE, alert_html


def render(df: pd.DataFrame) -> None:
    st.markdown("### Root Cause Analysis")
    st.markdown(
        "<p style='color:#94a3b8;margin-top:-12px;margin-bottom:24px;'>"
        "Identify the primary factors causing QoE degradation and churn risk today.</p>",
        unsafe_allow_html=True,
    )

    # ── Day selector ───────────────────────────────────────────────────────
    max_day  = int(df["day"].max())
    sel_day  = st.slider("Analyse day", 0, max_day, max_day, step=1)
    day_df   = df[df["day"] == sel_day]

    if day_df.empty:
        st.warning(f"No data for day {sel_day}.")
        return

    avg_qoe_today  = day_df["qoe_score"].mean()
    avg_qoe_base   = df[df["day"] < 5]["qoe_score"].mean()
    qoe_delta      = avg_qoe_today - avg_qoe_base
    avg_churn_today = day_df["churn_probability"].mean()

    # ── Summary banner ─────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    with col1:
        color = "#22c55e" if avg_qoe_today >= 3.5 else "#f59e0b" if avg_qoe_today >= 2.5 else "#ef4444"
        st.markdown(
            f"""<div style='background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);
                border-radius:12px;padding:18px;text-align:center;'>
              <div style='font-size:11px;color:#94a3b8;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;'>QoE Today</div>
              <div style='font-size:32px;font-weight:700;color:{color};'>{avg_qoe_today:.2f}</div>
              <div style='font-size:12px;color:#94a3b8;margin-top:4px;'>{"↓" if qoe_delta < 0 else "↑"} {abs(qoe_delta):.2f} vs baseline</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with col2:
        color_c = "#ef4444" if avg_churn_today >= 0.65 else "#f59e0b" if avg_churn_today >= 0.35 else "#22c55e"
        st.markdown(
            f"""<div style='background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);
                border-radius:12px;padding:18px;text-align:center;'>
              <div style='font-size:11px;color:#94a3b8;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;'>Avg Churn Risk</div>
              <div style='font-size:32px;font-weight:700;color:{color_c};'>{avg_churn_today:.1%}</div>
            </div>""",
            unsafe_allow_html=True,
        )
    with col3:
        poor_pct = (day_df["qoe_class"] == "poor").mean() * 100
        st.markdown(
            f"""<div style='background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);
                border-radius:12px;padding:18px;text-align:center;'>
              <div style='font-size:11px;color:#94a3b8;text-transform:uppercase;letter-spacing:1px;margin-bottom:8px;'>Poor QoE Sessions</div>
              <div style='font-size:32px;font-weight:700;color:{"#ef4444" if poor_pct>30 else "#f59e0b"};'>{poor_pct:.1f}%</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Correlation-based root cause ───────────────────────────────────────
    st.markdown("#### Feature Correlation with QoE Degradation (Day " + str(sel_day) + ")")
    numeric_cols = [
        "latency", "jitter", "packet_loss", "throughput", "retransmission_rate",
        "buffering_ratio", "rebuffer_count", "video_startup_delay", "bitrate",
        "page_load_time", "ttfb", "session_duration", "retries_count",
    ]
    available = [c for c in numeric_cols if c in day_df.columns]
    corr = day_df[available + ["qoe_score"]].corr()["qoe_score"].drop("qoe_score").sort_values()

    fig = go.Figure(go.Bar(
        x=corr.values,
        y=corr.index,
        orientation="h",
        marker_color=[COLORS["danger"] if v < 0 else COLORS["success"] for v in corr.values],
        text=[f"{v:.3f}" for v in corr.values],
        textposition="outside",
    ))
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title="Pearson Correlation with QoE Score",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=400,
        margin=dict(l=0, r=60, t=40, b=0),
        xaxis=dict(title="Correlation", gridcolor=COLORS["chart_grid"], range=[-1, 1]),
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Ranked impact table ────────────────────────────────────────────────
    st.markdown("#### Ranked Impact — Top QoE Degradation Factors")
    impact_df = pd.DataFrame({
        "Factor":          corr.index,
        "Correlation":     corr.values,
        "Avg Value (Today)": [day_df[c].mean() for c in corr.index],
        "Avg Value (Baseline)": [df[df["day"] < 5][c].mean() for c in corr.index],
    })
    impact_df["Direction"] = impact_df["Correlation"].apply(
        lambda v: "↓ degrades QoE" if v < 0 else "↑ improves QoE"
    )
    impact_df["Impact Rank"] = impact_df["Correlation"].abs().rank(ascending=False).astype(int)
    impact_df = impact_df.sort_values("Impact Rank")

    st.dataframe(
        impact_df.style
                 .background_gradient(subset=["Correlation"], cmap="RdYlGn",
                                       vmin=-1, vmax=1)
                 .format({
                     "Correlation": "{:.3f}",
                     "Avg Value (Today)": "{:.3f}",
                     "Avg Value (Baseline)": "{:.3f}",
                 }),
        use_container_width=True,
        height=350,
    )

    # ── Anomaly detection ──────────────────────────────────────────────────
    st.markdown("#### Anomaly Detection — Metrics Exceeding Normal Range")
    anomaly_rows = []
    for col in available:
        global_mean = df[col].mean()
        global_std  = df[col].std()
        today_mean  = day_df[col].mean()
        z = (today_mean - global_mean) / max(global_std, 1e-6)
        if abs(z) > 1.5:
            anomaly_rows.append({
                "Metric":        col,
                "Today":         round(today_mean, 3),
                "Overall Avg":   round(global_mean, 3),
                "Z-Score":       round(z, 2),
                "Status":        "ELEVATED" if z > 0 else "DEPRESSED",
            })

    if anomaly_rows:
        anom_df = pd.DataFrame(anomaly_rows).sort_values("Z-Score", key=abs, ascending=False)
        for _, row in anom_df.head(5).iterrows():
            level = "high" if abs(row["Z-Score"]) > 2.5 else "medium"
            direction = "above" if row["Z-Score"] > 0 else "below"
            msg = (
                f"<strong>{row['Metric'].replace('_',' ').title()}</strong> is "
                f"{abs(row['Z-Score']):.1f}σ {direction} normal "
                f"(today: {row['Today']}, avg: {row['Overall Avg']})"
            )
            st.markdown(alert_html(msg, level), unsafe_allow_html=True)
    else:
        st.markdown(
            alert_html("All metrics within normal range today.", "low"),
            unsafe_allow_html=True,
        )
