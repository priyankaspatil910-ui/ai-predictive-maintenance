"""Industrial Navy, White, Light-Grey, and Teal CSS styling (Light & Dark modes)."""

from __future__ import annotations

import streamlit as st


def inject_custom_css(dark_mode: bool = False) -> None:
    """Inject responsive industrial UI theme CSS into Streamlit."""
    if dark_mode:
        bg_app = "#0B1120"
        bg_surface = "#111827"
        bg_card = "#1E293B"
        bg_sidebar = "#090E1A"
        text_primary = "#F8FAFC"
        text_secondary = "#94A3B8"
        border_color = "#334155"
        shadow = "0 4px 14px rgba(0, 0, 0, 0.35)"
    else:
        bg_app = "#F4F6F9"
        bg_surface = "#FFFFFF"
        bg_card = "#FFFFFF"
        bg_sidebar = "#0F1E36"
        text_primary = "#0F172A"
        text_secondary = "#475569"
        border_color = "#E2E8F0"
        shadow = "0 2px 10px rgba(15, 23, 42, 0.06)"

    css = f"""
    <style>
    :root {{
        --navy: #0F1E36;
        --navy-mid: #1E3A5F;
        --teal: #0D9488;
        --teal-hover: #0F766E;
        --blue: #2563EB;
        --green: #16A34A;
        --orange: #D97706;
        --red: #DC2626;
        --bg-app: {bg_app};
        --bg-surface: {bg_surface};
        --bg-card: {bg_card};
        --text-primary: {text_primary};
        --text-secondary: {text_secondary};
        --border-color: {border_color};
    }}

    .stApp {{
        background-color: var(--bg-app);
        color: var(--text-primary);
        font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
    }}

    /* Tighten main block padding */
    .block-container {{
        padding-top: 1.25rem;
        padding-bottom: 2.5rem;
        max-width: 1380px;
    }}

    /* Sidebar dark navy industrial look */
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {bg_sidebar} 0%, #152847 100%);
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }}
    section[data-testid="stSidebar"] * {{
        color: #E2E8F0;
    }}
    section[data-testid="stSidebar"] .stButton > button {{
        width: 100%;
        justify-content: flex-start;
        border-radius: 10px;
        border: 1px solid transparent;
        background: transparent;
        color: #CBD5E1;
        font-weight: 500;
        padding: 0.55rem 0.9rem;
        transition: all 0.18s ease;
    }}
    section[data-testid="stSidebar"] .stButton > button:hover {{
        background: rgba(13, 148, 136, 0.18);
        border-color: rgba(13, 148, 136, 0.45);
        color: #FFFFFF;
        transform: translateX(2px);
    }}
    section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
        background: linear-gradient(90deg, #0D9488 0%, #0284C7 100%);
        color: #FFFFFF;
        font-weight: 600;
        box-shadow: 0 4px 12px rgba(13, 148, 136, 0.35);
    }}

    /* Primary & secondary action buttons in main workspace */
    .stMainBlockContainer .stButton > button[kind="primary"],
    .stMainBlockContainer .stFormSubmitButton > button[kind="primary"] {{
        background-color: #0D9488;
        border-color: #0D9488;
        color: #FFFFFF;
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.18s ease;
    }}
    .stMainBlockContainer .stButton > button[kind="primary"]:hover,
    .stMainBlockContainer .stFormSubmitButton > button[kind="primary"]:hover {{
        background-color: #0F766E;
        border-color: #0F766E;
        box-shadow: 0 4px 12px rgba(13, 148, 136, 0.25);
    }}
    .stMainBlockContainer .stButton > button[kind="secondary"] {{
        border-radius: 8px;
        border: 1px solid var(--border-color);
        transition: all 0.18s ease;
    }}

    /* Top navbar container */
    .top-navbar {{
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 14px;
        padding: 0.85rem 1.2rem;
        margin-bottom: 1.1rem;
        box-shadow: {shadow};
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
    }}
    .navbar-title {{
        font-size: 1.25rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 0;
        line-height: 1.25;
    }}
    .navbar-subtitle {{
        font-size: 0.82rem;
        color: var(--text-secondary);
        margin: 0.15rem 0 0 0;
    }}

    /* KPI Summary Cards */
    .kpi-card {{
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        border-top: 4px solid var(--navy-mid);
        border-radius: 12px;
        padding: 1rem 1.1rem;
        box-shadow: {shadow};
        transition: transform 0.18s ease, box-shadow 0.18s ease;
        height: 100%;
    }}
    .kpi-card:hover {{
        transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.10);
    }}
    .kpi-card.teal {{ border-top-color: #0D9488; }}
    .kpi-card.green {{ border-top-color: #16A34A; }}
    .kpi-card.orange {{ border-top-color: #D97706; }}
    .kpi-card.red {{ border-top-color: #DC2626; }}
    .kpi-card.navy {{ border-top-color: #1E3A5F; }}

    .kpi-label {{
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: var(--text-secondary);
        margin-bottom: 0.35rem;
    }}
    .kpi-value {{
        font-size: 1.85rem;
        font-weight: 700;
        color: var(--text-primary);
        line-height: 1.1;
    }}
    .kpi-sub {{
        font-size: 0.78rem;
        color: var(--text-secondary);
        margin-top: 0.35rem;
    }}

    /* Machine Cards */
    .machine-card {{
        background: var(--bg-card);
        border: 1px solid var(--border-color);
        border-radius: 12px;
        padding: 1rem 1.1rem;
        box-shadow: {shadow};
        margin-bottom: 0.75rem;
        transition: border-color 0.18s ease, transform 0.18s ease;
    }}
    .machine-card:hover {{
        border-color: #0D9488;
        transform: translateY(-1px);
    }}
    .machine-card-header {{
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 0.5rem;
        margin-bottom: 0.6rem;
    }}
    .machine-title {{
        font-size: 1.02rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 0;
    }}
    .machine-meta {{
        font-size: 0.8rem;
        color: var(--text-secondary);
    }}

    /* Status & Risk Badges */
    .status-badge {{
        display: inline-block;
        padding: 0.2rem 0.62rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        white-space: nowrap;
    }}
    .badge-healthy, .badge-low, .badge-resolved, .badge-completed {{
        background: rgba(22, 163, 74, 0.14);
        color: #15803D;
        border: 1px solid rgba(22, 163, 74, 0.35);
    }}
    .badge-warning, .badge-medium, .badge-acknowledged, .badge-scheduled {{
        background: rgba(217, 119, 6, 0.14);
        color: #B45309;
        border: 1px solid rgba(217, 119, 6, 0.35);
    }}
    .badge-critical, .badge-high, .badge-active {{
        background: rgba(220, 38, 38, 0.14);
        color: #B91C1C;
        border: 1px solid rgba(220, 38, 38, 0.35);
    }}
    .badge-info, .badge-demo {{
        background: rgba(13, 148, 136, 0.14);
        color: #0F766E;
        border: 1px solid rgba(13, 148, 136, 0.35);
    }}

    /* Section Panel Card */
    .panel-header {{
        font-size: 1.02rem;
        font-weight: 700;
        color: var(--text-primary);
        margin: 0.2rem 0 0.65rem 0;
        padding-bottom: 0.35rem;
        border-bottom: 1px solid var(--border-color);
    }}

    .metric-mini-grid {{
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.45rem;
        margin-top: 0.55rem;
        font-size: 0.82rem;
        color: var(--text-secondary);
    }}
    .metric-mini-item strong {{
        color: var(--text-primary);
    }}

    /* Responsive adjustments */
    @media (max-width: 768px) {{
        .block-container {{
            padding-left: 0.8rem;
            padding-right: 0.8rem;
        }}
        .kpi-value {{
            font-size: 1.5rem;
        }}
        .top-navbar {{
            padding: 0.75rem;
        }}
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
