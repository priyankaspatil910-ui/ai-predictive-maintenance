"""Fixed/collapsible sidebar navigation for the industrial dashboard."""

from __future__ import annotations

import streamlit as st

NAV_ITEMS: list[tuple[str, str]] = [
    ("Dashboard", "📊"),
    ("Machine Monitoring", "🏭"),
    ("AI Predictions", "🤖"),
    ("Maintenance Alerts", "🚨"),
    ("Maintenance History", "🛠️"),
    ("Reports and Analytics", "📈"),
    ("Settings", "⚙️"),
]


def render_sidebar() -> str:
    """Render the industrial sidebar navigation and return the selected page name."""
    with st.sidebar:
        st.markdown(
            """
            <div style="padding: 0.4rem 0.2rem 0.8rem 0.2rem; border-bottom: 1px solid rgba(255,255,255,0.12); margin-bottom: 0.9rem;">
                <div style="font-size: 1.15rem; font-weight: 800; color: #FFFFFF; letter-spacing: 0.02em;">
                    ⚙️ AI-PredictOps
                </div>
                <div style="font-size: 0.76rem; color: #94A3B8; margin-top: 0.2rem;">
                    Industrial Predictive Maintenance
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        active_page = st.session_state.get("current_page", "Dashboard")
        for page_name, icon in NAV_ITEMS:
            is_active = page_name == active_page
            if st.button(
                f"{icon}  {page_name}",
                key=f"nav_{page_name}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
            ):
                st.session_state["current_page"] = page_name
                if page_name != "Machine Monitoring":
                    st.session_state["selected_machine_id"] = None
                st.rerun()

        st.markdown("<div style='height: 1.2rem;'></div>", unsafe_allow_html=True)
        active_alerts_count = sum(
            1 for a in st.session_state.get("alerts", []) if a["status"] != "Resolved"
        )
        st.caption(
            f"Active / Open Alerts: **{active_alerts_count}**\n\n"
            "Prototype Mode: **Sample Fleet + Trained AI4I ML Model**"
        )

    return st.session_state.get("current_page", "Dashboard")
