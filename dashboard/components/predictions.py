"""Section 4 — QoE + Churn Predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard.styles.theme import COLORS, PLOTLY_TEMPLATE, badge, kpi_card
from config import CHURN_HIGH_RISK, CHURN_MEDIUM_RISK, QOE_GOOD_THRESHOLD, QOE_MEDIUM_THRESHOLD


def render(df: pd.DataFrame) -> None:
    st.markdown("### QoE & Churn Predictions")
    st.markdown(
        "<p style='color:#94a3b8;margin-top:-12px;margin-bottom:24px;'>Model outputs, risk segmentation, and per-user deep-dive.</p>",
        unsafe_allow_html=True,
    )

    has_xgb_qoe   = "pred_qoe_score_xgb"  in df.columns
    has_xgb_churn = "pred_churn_prob_xgb" in df.columns

    # ── Risk segmentation ──────────────────────────────────────────────────
    st.markdown("#### Churn Risk Segmentation")
    df["risk_segment"] = df["churn_probability"].apply(
        lambda p: "High" if p >= CHURN_HIGH_RISK else ("Medium" if p >= CHURN_MEDIUM_RISK else "Low")
    )
    seg_counts = df.groupby("user_id")["risk_segment"].last().value_counts().reset_index()
    seg_counts.columns = ["risk_segment", "users"]

    col1, col2 = st.columns([2, 3])
    with col1:
        for _, row in seg_counts.iterrows():
            level = row["risk_segment"].lower()
            pct   = row["users"] / seg_counts["users"].sum() * 100
            st.markdown(
                f"""<div style='display:flex;align-items:center;gap:12px;
                    background:rgba(255,255,255,0.03);border-radius:10px;
                    padding:14px 18px;margin-bottom:10px;'>
                    {badge(row['risk_segment'], level)}
                    <span style='font-size:24px;font-weight:700;'>{row['users']}</span>
                    <span style='color:#94a3b8;font-size:13px;'>users ({pct:.1f}%)</span>
                </div>""",
                unsafe_allow_html=True,
            )

    with col2:
        fig = px.pie(
            seg_counts, names="risk_segment", values="users",
            color="risk_segment",
            color_discrete_map={
                "High": COLORS["danger"], "Medium": COLORS["warning"], "Low": COLORS["success"]
            },
            hole=0.55,
            title="User Risk Distribution",
        )
        fig.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            height=280,
            margin=dict(l=0, r=0, t=40, b=0),
            showlegend=True,
            legend=dict(orientation="h", y=-0.1),
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Churn probability distribution ────────────────────────────────────
    st.markdown("#### Churn Probability Distribution")
    col3, col4 = st.columns(2)

    with col3:
        fig2 = px.histogram(
            df, x="churn_probability", nbins=50,
            color_discrete_sequence=[COLORS["accent1"]],
            title="Distribution of Churn Probabilities",
            labels={"churn_probability": "Churn Probability"},
        )
        fig2.add_vline(x=CHURN_HIGH_RISK, line_dash="dot", line_color=COLORS["danger"],
                       annotation_text="High risk")
        fig2.add_vline(x=CHURN_MEDIUM_RISK, line_dash="dot", line_color=COLORS["warning"],
                       annotation_text="Medium risk")
        fig2.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig2, use_container_width=True)

    with col4:
        # QoE score distribution
        fig3 = px.histogram(
            df, x="qoe_score", nbins=50,
            color_discrete_sequence=[COLORS["accent3"]],
            title="QoE Score Distribution",
            labels={"qoe_score": "QoE Score"},
        )
        fig3.add_vline(x=QOE_GOOD_THRESHOLD,   line_dash="dot", line_color=COLORS["success"], annotation_text="Good")
        fig3.add_vline(x=QOE_MEDIUM_THRESHOLD,  line_dash="dot", line_color=COLORS["warning"], annotation_text="Poor")
        fig3.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(l=0, r=0, t=40, b=0),
        )
        st.plotly_chart(fig3, use_container_width=True)

    # ── Model comparison (if predictions available) ────────────────────────
    if has_xgb_qoe:
        st.markdown("#### Model Prediction Comparison")
        sample = df.dropna(subset=["pred_qoe_score_xgb"]).sample(min(500, len(df)), random_state=42)

        col5, col6 = st.columns(2)
        with col5:
            fig4 = px.scatter(
                sample, x="qoe_score", y="pred_qoe_score_xgb",
                color="qoe_class",
                color_discrete_map={
                    "good": COLORS["success"], "medium": COLORS["warning"], "poor": COLORS["danger"]
                },
                opacity=0.6,
                title="QoE: Actual vs XGBoost Predicted",
                labels={"qoe_score": "Actual QoE", "pred_qoe_score_xgb": "XGB Predicted QoE"},
            )
            fig4.add_shape(type="line", x0=1, y0=1, x1=5, y1=5,
                           line=dict(color="rgba(255,255,255,0.3)", dash="dot"))
            fig4.update_layout(
                template=PLOTLY_TEMPLATE,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=300,
                margin=dict(l=0, r=0, t=40, b=0),
            )
            st.plotly_chart(fig4, use_container_width=True)

        with col6:
            if has_xgb_churn:
                fig5 = px.scatter(
                    sample, x="churn_probability", y="pred_churn_prob_xgb",
                    color="risk_segment",
                    color_discrete_map={
                        "High": COLORS["danger"], "Medium": COLORS["warning"], "Low": COLORS["success"]
                    },
                    opacity=0.6,
                    title="Churn: Actual vs XGBoost Predicted",
                    labels={"churn_probability": "Actual Churn Prob", "pred_churn_prob_xgb": "XGB Predicted"},
                )
                fig5.add_shape(type="line", x0=0, y0=0, x1=1, y1=1,
                               line=dict(color="rgba(255,255,255,0.3)", dash="dot"))
                fig5.update_layout(
                    template=PLOTLY_TEMPLATE,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=300,
                    margin=dict(l=0, r=0, t=40, b=0),
                )
                st.plotly_chart(fig5, use_container_width=True)

    # ── Individual user deep-dive ──────────────────────────────────────────
    st.markdown("#### Individual User Deep-Dive")
    users = sorted(df["user_id"].unique().tolist())
    selected_user = st.selectbox("Select User", users, index=0)
    user_df = df[df["user_id"] == selected_user].sort_values("day")

    col7, col8 = st.columns(2)
    with col7:
        fig6 = go.Figure()
        fig6.add_trace(go.Scatter(
            x=user_df["day"], y=user_df["qoe_score"],
            mode="lines+markers", name="QoE Score",
            line=dict(color=COLORS["accent1"], width=2),
            marker=dict(size=5),
        ))
        if "pred_qoe_score_xgb" in user_df.columns:
            fig6.add_trace(go.Scatter(
                x=user_df["day"], y=user_df["pred_qoe_score_xgb"],
                mode="lines", name="XGB Pred",
                line=dict(color=COLORS["accent3"], width=1.5, dash="dot"),
            ))
        fig6.add_hline(y=3.5, line_dash="dot", line_color=COLORS["success"])
        fig6.add_hline(y=2.5, line_dash="dot", line_color=COLORS["danger"])
        fig6.update_layout(
            template=PLOTLY_TEMPLATE,
            title=f"{selected_user} — QoE Timeline",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=280,
            margin=dict(l=0, r=0, t=40, b=0),
            yaxis=dict(range=[1, 5]),
        )
        st.plotly_chart(fig6, use_container_width=True)

    with col8:
        fig7 = go.Figure()
        fig7.add_trace(go.Scatter(
            x=user_df["day"], y=user_df["churn_probability"],
            mode="lines+markers", name="Churn Risk",
            line=dict(color=COLORS["danger"], width=2),
            fill="tozeroy", fillcolor="rgba(239,68,68,0.10)",
        ))
        fig7.add_hline(y=CHURN_HIGH_RISK,   line_dash="dot", line_color=COLORS["danger"],   annotation_text="High")
        fig7.add_hline(y=CHURN_MEDIUM_RISK, line_dash="dot", line_color=COLORS["warning"],  annotation_text="Medium")
        fig7.update_layout(
            template=PLOTLY_TEMPLATE,
            title=f"{selected_user} — Churn Probability",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=280,
            margin=dict(l=0, r=0, t=40, b=0),
            yaxis=dict(range=[0, 1]),
        )
        st.plotly_chart(fig7, use_container_width=True)

    # User stats
    last = user_df.iloc[-1]
    c1, c2, c3, c4 = st.columns(4)
    for col_st, label, val, variant in [
        (c1, "Latest QoE",    f"{last['qoe_score']:.2f}",          "good" if last["qoe_score"] >= 3.5 else "warn"),
        (c2, "Churn Risk",    f"{last['churn_probability']:.1%}",   "danger" if last["churn_probability"] >= CHURN_HIGH_RISK else "warn"),
        (c3, "Profile",       last["user_profile"],                 ""),
        (c4, "Plan",          last["plan_type"],                    ""),
    ]:
        col_st.markdown(kpi_card(label, str(val), variant=variant), unsafe_allow_html=True)
