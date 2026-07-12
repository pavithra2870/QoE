"""Section 7 — Proactive Alerts & Recommendations."""

from __future__ import annotations

from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import CHURN_HIGH_RISK, CHURN_MEDIUM_RISK, QOE_MEDIUM_THRESHOLD
from dashboard.styles.theme import COLORS, PLOTLY_TEMPLATE, alert_html


def render(df: pd.DataFrame) -> None:
    st.markdown("### Proactive Alerts & Recommendations")
    st.markdown(
        "<p style='color:#94a3b8;margin-top:-12px;margin-bottom:24px;'>"
        "Predicted degradation warnings and actionable interventions.</p>",
        unsafe_allow_html=True,
    )

    max_day  = int(df["day"].max())
    recent   = df[df["day"] >= max_day - 7]      # last 7 days
    latest   = df[df["day"] == max_day]

    # ── Generate alerts ────────────────────────────────────────────────────
    alerts: list[dict] = []

    # 1. High churn risk cluster
    high_churn_users = (
        df.groupby("user_id")["churn_probability"].last()
    )
    n_high = (high_churn_users >= CHURN_HIGH_RISK).sum()
    if n_high > 0:
        alerts.append({
            "level":   "high",
            "title":   "High Churn Risk Cluster Detected",
            "message": f"{n_high} users have churn probability ≥ {CHURN_HIGH_RISK:.0%}. "
                       f"Avg risk in this cluster: {high_churn_users[high_churn_users >= CHURN_HIGH_RISK].mean():.1%}.",
            "action":  "Initiate retention campaign — personalised offers or proactive support.",
        })

    # 2. QoE decline trend
    if max_day >= 7:
        qoe_recent  = df[df["day"] >= max_day - 3]["qoe_score"].mean()
        qoe_earlier = df[(df["day"] >= max_day - 7) & (df["day"] < max_day - 3)]["qoe_score"].mean()
        delta = qoe_recent - qoe_earlier
        if delta < -0.2:
            alerts.append({
                "level":   "high",
                "title":   "QoE Drop Predicted in Next 24-48 Hours",
                "message": f"QoE declined {abs(delta):.2f} points over the last 4 days "
                           f"(from {qoe_earlier:.2f} → {qoe_recent:.2f}). Trend suggests further degradation.",
                "action":  "Investigate network congestion, packet loss, and CDN performance.",
            })
        elif delta < -0.05:
            alerts.append({
                "level":   "medium",
                "title":   "Gradual QoE Decline Detected",
                "message": f"QoE slipped {abs(delta):.2f} points over 4 days.",
                "action":  "Monitor latency and buffering ratio; consider capacity planning.",
            })

    # 3. Session abandonment spike
    abandon_recent = recent["abandonment_flag"].mean()
    abandon_hist   = df[df["day"] < max_day - 7]["abandonment_flag"].mean() if max_day > 7 else abandon_recent
    if abandon_recent > abandon_hist * 1.5 and abandon_recent > 0.05:
        alerts.append({
            "level":   "medium",
            "title":   "Session Abandonment Rate Elevated",
            "message": f"Abandonment jumped from {abandon_hist:.1%} (baseline) to {abandon_recent:.1%} recently.",
            "action":  "Check for startup delay spikes and buffering issues.",
        })

    # 4. Silent churn pattern
    silent = df[df["user_profile"] == "silent_churn"] if "user_profile" in df.columns else pd.DataFrame()
    if len(silent) > 0:
        n_silent_high = (
            silent.groupby("user_id")["churn_probability"].last() >= CHURN_HIGH_RISK
        ).sum()
        if n_silent_high > 0:
            alerts.append({
                "level":   "high",
                "title":   f"Silent Churn Pattern — {n_silent_high} Users",
                "message": f"{n_silent_high} users show silent churn behaviour: declining usage + poor QoE.",
                "action":  "Reach out before they leave. Offer service upgrade or issue resolution.",
            })

    # 5. Packet loss spike
    pkt_today = latest["packet_loss"].mean() if len(latest) > 0 else 0
    pkt_hist  = df["packet_loss"].mean()
    if pkt_today > pkt_hist * 1.8:
        alerts.append({
            "level":   "high",
            "title":   "Packet Loss Spike Detected",
            "message": f"Packet loss today: {pkt_today:.2f}% vs historical avg {pkt_hist:.2f}%.",
            "action":  "Check network infrastructure, routing, or CDN nodes.",
        })

    # Positive signal
    if not any(a["level"] == "high" for a in alerts):
        alerts.append({
            "level":   "low",
            "title":   "Network Health — Normal",
            "message": f"No critical alerts. Avg QoE today: {latest['qoe_score'].mean():.2f}. "
                       f"Churn risk is within acceptable bounds.",
            "action":  "Continue monitoring. Review weekly trends.",
        })

    # ── Display alerts ─────────────────────────────────────────────────────
    st.markdown("#### Active Alerts")
    high_alerts   = [a for a in alerts if a["level"] == "high"]
    medium_alerts = [a for a in alerts if a["level"] == "medium"]
    low_alerts    = [a for a in alerts if a["level"] == "low"]

    for alert in high_alerts + medium_alerts + low_alerts:
        level_icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}[alert["level"]]
        st.markdown(
            f"""<div style='background:{"rgba(239,68,68,0.08)" if alert["level"]=="high"
                            else "rgba(245,158,11,0.08)" if alert["level"]=="medium"
                            else "rgba(34,197,94,0.08)"};
                border:1px solid {"rgba(239,68,68,0.25)" if alert["level"]=="high"
                                  else "rgba(245,158,11,0.25)" if alert["level"]=="medium"
                                  else "rgba(34,197,94,0.25)"};
                border-left:3px solid {"#ef4444" if alert["level"]=="high"
                                        else "#f59e0b" if alert["level"]=="medium"
                                        else "#22c55e"};
                border-radius:10px;padding:16px 20px;margin-bottom:12px;'>
              <div style='font-size:14px;font-weight:600;margin-bottom:6px;'>{level_icon} {alert["title"]}</div>
              <div style='font-size:13px;color:#cbd5e1;margin-bottom:8px;'>{alert["message"]}</div>
              <div style='font-size:12px;color:#94a3b8;'><strong>Action:</strong> {alert["action"]}</div>
            </div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Predictive churn forecast ──────────────────────────────────────────
    st.markdown("#### Churn Risk Forecast (Next 7 Days)")
    _render_churn_forecast(df, max_day)

    # ── At-risk user table ─────────────────────────────────────────────────
    st.markdown("#### Top At-Risk Users")
    at_risk = (
        df.groupby("user_id")
          .agg(
              last_qoe=("qoe_score", "last"),
              last_churn=("churn_probability", "last"),
              usage_trend=("usage_trend", "last"),
              profile=("user_profile", "last"),
              plan=("plan_type", "last"),
              avg_latency=("latency", "mean"),
          )
          .reset_index()
          .sort_values("last_churn", ascending=False)
          .head(20)
    )
    at_risk["Risk Level"] = at_risk["last_churn"].apply(
        lambda p: "🔴 High" if p >= CHURN_HIGH_RISK else "🟡 Medium" if p >= CHURN_MEDIUM_RISK else "🟢 Low"
    )
    at_risk["QoE"] = at_risk["last_qoe"].apply(lambda v: f"{v:.2f}")
    at_risk["Churn Prob"] = at_risk["last_churn"].apply(lambda v: f"{v:.1%}")
    at_risk["Latency"] = at_risk["avg_latency"].apply(lambda v: f"{v:.0f} ms")

    display_cols = ["user_id", "Risk Level", "QoE", "Churn Prob", "usage_trend", "profile", "plan", "Latency"]
    st.dataframe(
        at_risk[display_cols].rename(columns={
            "user_id": "User ID",
            "usage_trend": "Trend",
            "profile": "Profile",
            "plan": "Plan",
        }),
        use_container_width=True,
        height=420,
    )

    # ── Recommended actions ────────────────────────────────────────────────
    st.markdown("#### Recommended Interventions")
    n_high_tot = (at_risk["last_churn"] >= CHURN_HIGH_RISK).sum()
    actions = [
        ("Retention Outreach",      f"Contact {n_high_tot} high-risk users with personalised retention offers."),
        ("Network Optimisation",    "Prioritise bandwidth for users with packet_loss > 5% or latency > 150ms."),
        ("QoS Policy Update",       "Apply traffic shaping to reduce buffering for premium plan users."),
        ("Customer Success",        "Identify silent churn users and schedule proactive check-ins."),
        ("Infrastructure Review",   "Analyse regions with avg QoE < 2.5 — plan capacity upgrades."),
    ]
    for i, (action, desc) in enumerate(actions):
        st.markdown(
            f"""<div style='display:flex;gap:14px;align-items:flex-start;
                background:rgba(255,255,255,0.03);border-radius:10px;
                padding:14px 18px;margin-bottom:8px;border:1px solid rgba(255,255,255,0.06);'>
              <div style='background:{COLORS["accent1"]};color:white;width:28px;height:28px;
                  border-radius:50%;display:flex;align-items:center;justify-content:center;
                  font-size:12px;font-weight:700;flex-shrink:0;'>{i+1}</div>
              <div>
                <div style='font-size:14px;font-weight:600;margin-bottom:4px;'>{action}</div>
                <div style='font-size:13px;color:#94a3b8;'>{desc}</div>
              </div>
            </div>""",
            unsafe_allow_html=True,
        )


def _render_churn_forecast(df: pd.DataFrame, max_day: int) -> None:
    """Simple trend-extrapolation churn forecast for the next 7 days."""
    last_14 = df[df["day"] >= max_day - 14].groupby("day")["churn_probability"].mean().reset_index()
    if len(last_14) < 3:
        return

    x = last_14["day"].values
    y = last_14["churn_probability"].values
    coef = np.polyfit(x, y, 1)
    future_days = np.arange(max_day + 1, max_day + 8)
    forecast    = np.clip(np.polyval(coef, future_days), 0, 1)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=last_14["day"], y=last_14["churn_probability"],
        mode="lines+markers", name="Historical",
        line=dict(color=COLORS["accent1"], width=2.5),
        marker=dict(size=5),
    ))
    fig.add_trace(go.Scatter(
        x=future_days, y=forecast,
        mode="lines+markers", name="Forecast",
        line=dict(color=COLORS["danger"], width=2.5, dash="dot"),
        marker=dict(size=7, symbol="diamond"),
    ))
    fig.add_hrect(y0=CHURN_HIGH_RISK, y1=1.0,
                  fillcolor="rgba(239,68,68,0.06)", line_width=0,
                  annotation_text="High risk zone")
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title="7-Day Churn Risk Forecast (Linear Trend Extrapolation)",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=300,
        margin=dict(l=0, r=0, t=40, b=0),
        legend=dict(orientation="h", y=-0.20),
        yaxis=dict(title="Avg Churn Probability", range=[0, 1],
                   gridcolor=COLORS["chart_grid"]),
        xaxis=dict(title="Day", gridcolor=COLORS["chart_grid"]),
    )
    st.plotly_chart(fig, use_container_width=True)
