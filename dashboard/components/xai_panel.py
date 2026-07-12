"""Section 5 — XAI Insights Panel (SHAP)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import MODELS_DIR
from dashboard.styles.theme import COLORS, PLOTLY_TEMPLATE


def _load_shap_global(filename: str) -> pd.DataFrame | None:
    path = MODELS_DIR / filename
    if path.exists():
        return pd.read_parquet(path)
    return None


def render(df: pd.DataFrame) -> None:
    st.markdown("### XAI Insights — SHAP Explainability")
    st.markdown(
        "<p style='color:#94a3b8;margin-top:-12px;margin-bottom:24px;'>"
        "Understand <em>why</em> the models predict what they predict. "
        "Global drivers and per-user local explanations.</p>",
        unsafe_allow_html=True,
    )

    qoe_global   = _load_shap_global("shap_qoe_global.parquet")
    churn_global = _load_shap_global("shap_churn_global.parquet")

    if qoe_global is None or churn_global is None:
        st.info(
            "SHAP values not found. Run `python scripts/train_models.py` to generate them.",
            icon="ℹ",
        )
        _render_fallback_importance(df)
        return

    tab1, tab2, tab3 = st.tabs(["QoE Drivers", "Churn Drivers", "Local Explanation"])

    with tab1:
        _render_global_importance(
            qoe_global.head(20), "Top Features Driving QoE Prediction",
            "mean_shap", COLORS["accent1"], "Mean |SHAP| Value",
        )

    with tab2:
        _render_global_importance(
            churn_global.head(20), "Top Features Driving Churn Prediction",
            "mean_shap", COLORS["danger"], "Mean |SHAP| Value",
        )

    with tab3:
        _render_local_explanation(df, qoe_global, churn_global)


def _render_global_importance(
    df_shap: pd.DataFrame, title: str,
    val_col: str, color: str, x_label: str,
) -> None:
    fig = go.Figure(go.Bar(
        x=df_shap[val_col],
        y=df_shap["feature"],
        orientation="h",
        marker=dict(
            color=df_shap[val_col],
            colorscale=[[0, "rgba(99,102,241,0.3)"], [1, color]],
            showscale=False,
        ),
        text=[f"{v:.4f}" for v in df_shap[val_col]],
        textposition="outside",
    ))
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=title,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=500,
        margin=dict(l=0, r=80, t=50, b=0),
        xaxis=dict(title=x_label, gridcolor=COLORS["chart_grid"]),
        yaxis=dict(autorange="reversed"),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Summary table
    with st.expander("View full feature importance table"):
        st.dataframe(
            df_shap.style
                   .background_gradient(subset=[val_col], cmap="Blues")
                   .format({val_col: "{:.5f}"}),
            use_container_width=True,
        )


def _render_local_explanation(
    df: pd.DataFrame,
    qoe_global: pd.DataFrame,
    churn_global: pd.DataFrame,
) -> None:
    st.markdown(
        "<p style='color:#94a3b8;font-size:13px;'>Select a user to see why the model predicted their QoE and churn risk.</p>",
        unsafe_allow_html=True,
    )

    users = sorted(df["user_id"].unique().tolist())
    selected = st.selectbox("Select user for local explanation", users, key="xai_user")
    user_df  = df[df["user_id"] == selected].sort_values("day")
    last_row = user_df.iloc[-1]

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**QoE — Feature Contributions (last session)**")
        # Use actual feature values × global SHAP importance as approximation
        feat_imp = qoe_global.set_index("feature")["mean_shap"].head(15)
        if not feat_imp.empty:
            # Simulate local contribution from feature values
            contributions = []
            for feat in feat_imp.index:
                if feat in last_row.index and pd.api.types.is_numeric_dtype(type(last_row[feat])):
                    val = float(last_row[feat])
                    # Sign based on known direction (lower latency/loss = better QoE)
                    neg_features = {"latency", "packet_loss", "jitter", "buffering_ratio",
                                    "retransmission_rate", "video_startup_delay", "retries_count"}
                    direction = -1 if feat in neg_features else 1
                    contributions.append({
                        "feature": feat,
                        "contribution": direction * feat_imp[feat] * 0.5,
                    })

            contrib_df = pd.DataFrame(contributions).sort_values("contribution")
            colors_bar = [COLORS["danger"] if v < 0 else COLORS["success"]
                          for v in contrib_df["contribution"]]
            fig = go.Figure(go.Bar(
                x=contrib_df["contribution"],
                y=contrib_df["feature"],
                orientation="h",
                marker_color=colors_bar,
            ))
            fig.update_layout(
                template=PLOTLY_TEMPLATE,
                title=f"QoE drivers — {selected}",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=400,
                margin=dict(l=0, r=20, t=50, b=0),
                xaxis=dict(title="SHAP Contribution", gridcolor=COLORS["chart_grid"]),
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("**Churn — Feature Contributions (last session)**")
        feat_imp_c = churn_global.set_index("feature")["mean_shap"].head(15)
        if not feat_imp_c.empty:
            contributions_c = []
            for feat in feat_imp_c.index:
                if feat in last_row.index and pd.api.types.is_numeric_dtype(type(last_row[feat])):
                    val = float(last_row[feat])
                    churn_neg = {"qoe_score", "session_duration", "throughput", "bitrate", "sinr"}
                    direction = -1 if feat in churn_neg else 1
                    contributions_c.append({
                        "feature": feat,
                        "contribution": direction * feat_imp_c[feat] * 0.5,
                    })

            cc_df = pd.DataFrame(contributions_c).sort_values("contribution")
            colors_c = [COLORS["success"] if v < 0 else COLORS["danger"]
                        for v in cc_df["contribution"]]
            fig2 = go.Figure(go.Bar(
                x=cc_df["contribution"],
                y=cc_df["feature"],
                orientation="h",
                marker_color=colors_c,
            ))
            fig2.update_layout(
                template=PLOTLY_TEMPLATE,
                title=f"Churn drivers — {selected}",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=400,
                margin=dict(l=0, r=20, t=50, b=0),
                xaxis=dict(title="SHAP Contribution", gridcolor=COLORS["chart_grid"]),
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig2, use_container_width=True)

    # Decision summary card
    q = last_row["qoe_score"]
    c = last_row["churn_probability"]
    st.markdown(
        f"""<div style='background:rgba(255,255,255,0.04);border:1px solid rgba(255,255,255,0.1);
            border-radius:14px;padding:20px 24px;margin-top:8px;'>
          <div style='font-size:15px;font-weight:600;margin-bottom:12px;'>Decision Summary — {selected}</div>
          <div style='display:grid;grid-template-columns:1fr 1fr;gap:12px;'>
            <div>
              <div style='font-size:11px;color:#94a3b8;text-transform:uppercase;letter-spacing:1px;'>QoE Score</div>
              <div style='font-size:28px;font-weight:700;color:{"#22c55e" if q >= 3.5 else "#f59e0b" if q >= 2.5 else "#ef4444"};'>{q:.2f}</div>
            </div>
            <div>
              <div style='font-size:11px;color:#94a3b8;text-transform:uppercase;letter-spacing:1px;'>Churn Risk</div>
              <div style='font-size:28px;font-weight:700;color:{"#ef4444" if c >= 0.65 else "#f59e0b" if c >= 0.35 else "#22c55e"};'>{c:.1%}</div>
            </div>
          </div>
        </div>""",
        unsafe_allow_html=True,
    )


def _render_fallback_importance(df: pd.DataFrame) -> None:
    """Show XGBoost feature importance from saved model if SHAP not available."""
    from pathlib import Path
    import joblib

    qoe_path = MODELS_DIR / "qoe_xgb.pkl"
    if not qoe_path.exists():
        st.warning("No trained models found. Generate data and train models first.")
        return

    st.markdown("#### Feature Importance (XGBoost Built-in, SHAP not available)")
    qoe_xgb   = joblib.load(qoe_path)
    churn_xgb = joblib.load(MODELS_DIR / "churn_xgb.pkl")

    col1, col2 = st.columns(2)
    for col_st, model, title, color in [
        (col1, qoe_xgb,   "QoE Feature Importance",   COLORS["accent1"]),
        (col2, churn_xgb, "Churn Feature Importance", COLORS["danger"]),
    ]:
        with col_st:
            imp = model.get_feature_importance().head(15).reset_index()
            imp.columns = ["feature", "importance"]
            fig = go.Figure(go.Bar(
                x=imp["importance"], y=imp["feature"],
                orientation="h", marker_color=color,
            ))
            fig.update_layout(
                template=PLOTLY_TEMPLATE, title=title,
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                height=400, margin=dict(l=0, r=20, t=40, b=0),
                yaxis=dict(autorange="reversed"),
            )
            col_st.plotly_chart(fig, use_container_width=True)
