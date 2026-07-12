"""
Premium dark glassmorphism theme for the QoE dashboard.
Inject with st.markdown(get_css(), unsafe_allow_html=True).
"""

PLOTLY_TEMPLATE = "plotly_dark"

COLORS = {
    "bg":           "#0a0a1a",
    "surface":      "#0f0f2e",
    "card":         "rgba(255,255,255,0.04)",
    "card_border":  "rgba(255,255,255,0.10)",
    "accent1":      "#6366f1",   # indigo
    "accent2":      "#8b5cf6",   # violet
    "accent3":      "#06b6d4",   # cyan
    "accent4":      "#10b981",   # emerald
    "danger":       "#ef4444",
    "warning":      "#f59e0b",
    "success":      "#22c55e",
    "text":         "#e2e8f0",
    "text_muted":   "#94a3b8",
    "chart_grid":   "rgba(255,255,255,0.05)",
}

GRADIENT_GOOD    = "linear-gradient(135deg, #10b981 0%, #059669 100%)"
GRADIENT_MEDIUM  = "linear-gradient(135deg, #f59e0b 0%, #d97706 100%)"
GRADIENT_POOR    = "linear-gradient(135deg, #ef4444 0%, #dc2626 100%)"
GRADIENT_CHURN   = "linear-gradient(135deg, #ec4899 0%, #be185d 100%)"
GRADIENT_PRIMARY = "linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%)"
GRADIENT_CYAN    = "linear-gradient(135deg, #06b6d4 0%, #0284c7 100%)"


def get_css() -> str:
    return f"""
<style>
/* ── Google Fonts ───────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* ── Global reset ───────────────────────────────────────── */
*, *::before, *::after {{ box-sizing: border-box; }}

html, body, .stApp {{
    background: {COLORS['bg']} !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: {COLORS['text']} !important;
}}

/* ── Hide Streamlit chrome ──────────────────────────────── */
#MainMenu {{ visibility: hidden; }}
footer    {{ visibility: hidden; }}
header    {{ visibility: hidden; }}

/* ── Scrollbar ──────────────────────────────────────────── */
::-webkit-scrollbar {{ width: 6px; }}
::-webkit-scrollbar-track {{ background: {COLORS['surface']}; }}
::-webkit-scrollbar-thumb {{ background: {COLORS['accent1']}; border-radius: 3px; }}

/* ── Sidebar ────────────────────────────────────────────── */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #0d0d2b 0%, #0a0a1a 100%) !important;
    border-right: 1px solid {COLORS['card_border']};
}}
section[data-testid="stSidebar"] * {{
    color: {COLORS['text']} !important;
}}

/* ── KPI card ───────────────────────────────────────────── */
.kpi-card {{
    background: {COLORS['card']};
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid {COLORS['card_border']};
    border-radius: 16px;
    padding: 20px 24px;
    margin-bottom: 16px;
    transition: transform 0.2s ease, box-shadow 0.2s ease;
}}
.kpi-card:hover {{
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(99,102,241,0.18);
}}
.kpi-label {{
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    color: {COLORS['text_muted']};
    margin-bottom: 8px;
}}
.kpi-value {{
    font-size: 32px;
    font-weight: 700;
    line-height: 1;
    background: {GRADIENT_PRIMARY};
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}}
.kpi-delta {{
    font-size: 12px;
    font-weight: 500;
    margin-top: 6px;
    color: {COLORS['text_muted']};
}}

/* ── Metric card variants ───────────────────────────────── */
.kpi-good   .kpi-value {{ background: {GRADIENT_GOOD};    -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }}
.kpi-warn   .kpi-value {{ background: {GRADIENT_MEDIUM};  -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }}
.kpi-danger .kpi-value {{ background: {GRADIENT_POOR};    -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }}
.kpi-churn  .kpi-value {{ background: {GRADIENT_CHURN};   -webkit-background-clip: text; background-clip: text; -webkit-text-fill-color: transparent; }}

/* ── Glass section panel ────────────────────────────────── */
.glass-panel {{
    background: {COLORS['card']};
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid {COLORS['card_border']};
    border-radius: 20px;
    padding: 28px;
    margin-bottom: 24px;
}}
.section-title {{
    font-size: 18px;
    font-weight: 700;
    letter-spacing: -0.3px;
    color: {COLORS['text']};
    margin-bottom: 4px;
    display: flex;
    align-items: center;
    gap: 8px;
}}
.section-subtitle {{
    font-size: 13px;
    color: {COLORS['text_muted']};
    margin-bottom: 20px;
}}

/* ── Alert / badge ──────────────────────────────────────── */
.alert-high {{
    background: rgba(239,68,68,0.10);
    border: 1px solid rgba(239,68,68,0.30);
    border-left: 3px solid #ef4444;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 8px;
    font-size: 13px;
}}
.alert-medium {{
    background: rgba(245,158,11,0.10);
    border: 1px solid rgba(245,158,11,0.30);
    border-left: 3px solid #f59e0b;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 8px;
    font-size: 13px;
}}
.alert-low {{
    background: rgba(34,197,94,0.10);
    border: 1px solid rgba(34,197,94,0.30);
    border-left: 3px solid #22c55e;
    border-radius: 8px;
    padding: 12px 16px;
    margin-bottom: 8px;
    font-size: 13px;
}}

/* ── Risk badge ─────────────────────────────────────────── */
.badge-high   {{ background: rgba(239,68,68,0.20);  color: #fca5a5; padding: 2px 10px; border-radius: 20px; font-size: 11px; font-weight: 600; }}
.badge-medium {{ background: rgba(245,158,11,0.20); color: #fde68a; padding: 2px 10px; border-radius: 20px; font-size: 11px; font-weight: 600; }}
.badge-low    {{ background: rgba(34,197,94,0.20);  color: #86efac; padding: 2px 10px; border-radius: 20px; font-size: 11px; font-weight: 600; }}

/* ── Nav button ─────────────────────────────────────────── */
.stRadio > div {{ gap: 4px; }}
.stRadio label {{
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    border-radius: 10px !important;
    padding: 8px 14px !important;
    cursor: pointer !important;
    transition: all 0.2s ease !important;
}}
.stRadio label:hover {{
    background: rgba(99,102,241,0.15) !important;
    border-color: rgba(99,102,241,0.40) !important;
}}

/* ── Streamlit overrides ────────────────────────────────── */
.stSelectbox > div > div {{
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid {COLORS['card_border']} !important;
    border-radius: 8px !important;
    color: {COLORS['text']} !important;
}}
.stSlider .stSlider-thumb {{ background: {COLORS['accent1']} !important; }}
div[data-testid="stMetric"] {{
    background: {COLORS['card']};
    border: 1px solid {COLORS['card_border']};
    border-radius: 12px;
    padding: 16px;
}}
div[data-testid="stMetricValue"] {{ color: {COLORS['text']} !important; font-weight: 700; }}
div[data-testid="stMetricLabel"] {{ color: {COLORS['text_muted']} !important; }}
</style>
"""


def kpi_card(label: str, value: str, delta: str = "", variant: str = "") -> str:
    cls = f"kpi-card kpi-{variant}" if variant else "kpi-card"
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    return f"""
<div class="{cls}">
  <div class="kpi-label">{label}</div>
  <div class="kpi-value">{value}</div>
  {delta_html}
</div>
"""


def glass_panel(title: str, subtitle: str = "", icon: str = "") -> str:
    icon_html = f'<span>{icon}</span>' if icon else ""
    sub_html  = f'<div class="section-subtitle">{subtitle}</div>' if subtitle else ""
    return f"""
<div class="glass-panel">
  <div class="section-title">{icon_html} {title}</div>
  {sub_html}
"""


def alert_html(message: str, level: str = "medium") -> str:
    return f'<div class="alert-{level}">{message}</div>'


def badge(text: str, level: str = "medium") -> str:
    return f'<span class="badge-{level.lower()}">{text}</span>'
