"""Reusable UI components: KPI cards, badges, machine cards, empty states, and dialogs."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st


def status_badge_html(label: str) -> str:
    """Render an accessible HTML status pill."""
    safe_label = html.escape(str(label))
    key = str(label).strip().lower()
    if key in ("healthy", "low", "resolved", "completed", "non-failure"):
        cls = "badge-healthy"
    elif key in ("warning", "medium", "acknowledged", "scheduled", "in progress"):
        cls = "badge-warning"
    elif key in ("critical", "high", "active", "failure"):
        cls = "badge-critical"
    else:
        cls = "badge-info"
    return f'<span class="status-badge {cls}">{safe_label}</span>'


def render_kpi_card(
    label: str,
    value: str | int,
    subtitle: str,
    accent: str = "navy",
) -> None:
    """Render a styled KPI summary card."""
    st.markdown(
        f"""
        <div class="kpi-card {html.escape(accent)}">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(str(value))}</div>
            <div class="kpi-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_machine_card(machine: dict[str, Any]) -> None:
    """Render a clean machine summary card."""
    badge = status_badge_html(machine["status"])
    risk_pct = f"{machine['failure_probability'] * 100:.1f}%"
    st.markdown(
        f"""
        <div class="machine-card">
            <div class="machine-card-header">
                <div>
                    <div class="machine-title">{html.escape(machine['name'])}</div>
                    <div class="machine-meta">{html.escape(machine['machine_id'])} &bull; {html.escape(machine['machine_type'])} (Type {html.escape(machine['quality_type'])})</div>
                </div>
                {badge}
            </div>
            <div class="metric-mini-grid">
                <div class="metric-mini-item">Health Score: <strong>{machine['health_score']}/100</strong></div>
                <div class="metric-mini-item">Failure Risk: <strong>{risk_pct} ({html.escape(machine['risk_category'])})</strong></div>
                <div class="metric-mini-item">Process Temp: <strong>{machine['process_temp_k']:.1f} K</strong></div>
                <div class="metric-mini-item">Vibration (Demo): <strong>{machine['vibration_mm_s']:.1f} mm/s</strong></div>
                <div class="metric-mini-item">Torque: <strong>{machine['torque_nm']:.1f} Nm</strong></div>
                <div class="metric-mini-item">Operating Hrs: <strong>{machine['operating_hours']:,} h</strong></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str) -> None:
    """Render a consistent empty-state message box."""
    st.info(f"**{title}** — {message}")
