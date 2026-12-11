"""Reusable presentation components for TabSynth Analytics.

Provides styled metric cards, status badges, headers, disclaimer boxes,
empty states, and insight banners using st.html and textwrap.dedent.
"""

import textwrap
from typing import Optional, List, Any
import streamlit as st


def render_page_header(
    title: str,
    subtitle: Optional[str] = None,
    category: Optional[str] = None,
    breadcrumbs: Optional[List[str]] = None,
) -> None:
    """Renders the top breadcrumb and title header for a navigation view."""
    crumbs_html = ""
    if breadcrumbs:
        crumbs_str = " / ".join(breadcrumbs)
        crumbs_html = f'<div class="ts-breadcrumb">🧬 TABSYNTH / {crumbs_str}</div>'
    elif category:
        crumbs_html = f'<div class="ts-breadcrumb">🧬 TABSYNTH / {category.upper()}</div>'

    sub_html = f'<div class="ts-page-subtitle">{subtitle}</div>' if subtitle else ""

    html = f"""
    <div class="ts-page-header">
        {crumbs_html}
        <h1 class="ts-page-title">{title}</h1>
        {sub_html}
    </div>
    """
    st.html(textwrap.dedent(html).strip())


def render_section_header(
    title: str,
    subtitle: Optional[str] = None,
    icon: Optional[str] = None,
) -> None:
    """Renders a section title with optional subtitle and icon."""
    icon_str = f"{icon} " if icon else ""
    sub_html = f'<div class="ts-section-subtitle">{subtitle}</div>' if subtitle else ""
    html = f"""
    <div class="ts-section-header">{icon_str}{title}</div>
    {sub_html}
    """
    st.html(textwrap.dedent(html).strip())


def render_metric_card(
    title: str,
    value: Any,
    icon: Optional[str] = None,
    subtitle: Optional[str] = None,
) -> None:
    """Renders an individual stat card matching the Overview reference."""
    caption_html = f'<div class="ts-metric-caption">{subtitle}</div>' if subtitle else ""

    html = f"""
    <div class="ts-metric-card">
        <div class="ts-metric-label">
            <span>{title}</span>
            <span>{icon or ""}</span>
        </div>
        <div class="ts-metric-value-row">
            <span class="ts-metric-value">{value}</span>
        </div>
        {caption_html}
    </div>
    """
    st.html(textwrap.dedent(html).strip())


def render_insight_banner(
    message: str,
    icon: str = "💡",
    highlight_text: Optional[str] = None,
) -> None:
    """Renders the highlighted analytical insight banner matching the Laptop Mockup reference."""
    html = f"""
    <div class="ts-insight-box">
        <div class="ts-insight-icon">{icon}</div>
        <div class="ts-insight-text">
            <strong>{highlight_text or 'Key Finding'}:</strong> {message}
        </div>
    </div>
    """
    st.html(textwrap.dedent(html).strip())


def get_status_badge_html(status: str, pulse: bool = False) -> str:
    """Returns HTML string for a status pill."""
    status_lower = status.lower()
    display_status = {
        "online": "Available",
        "offline": "Unavailable",
        "in_progress": "In progress",
        "failed": "Needs attention",
        "cancelled": "Cancelled",
        "low_risk": "Low risk",
        "medium_risk": "Medium risk",
        "high_risk": "High risk",
    }.get(status_lower, status.replace("_", " ").title())
    if status_lower in ["completed", "success", "low_risk", "online", "active"]:
        badge_cls = "ts-badge-success"
        dot = "●"
    elif status_lower in ["running", "in_progress", "training", "generating"]:
        badge_cls = "ts-badge-running"
        dot = '<span class="ts-pulse-dot"></span>' if pulse else "●"
    elif status_lower in ["queued", "pending", "medium_risk", "offline"]:
        badge_cls = "ts-badge-warning"
        dot = "●"
    elif status_lower in ["failed", "error", "high_risk"]:
        badge_cls = "ts-badge-error"
        dot = "●"
    elif status_lower in ["cancelled"]:
        badge_cls = "ts-badge-neutral"
        dot = "○"
    else:
        badge_cls = "ts-badge-purple"
        dot = "●"

    return f'<span class="ts-badge {badge_cls}">{dot} {display_status}</span>'


def render_status_badge(status: str, pulse: bool = False) -> None:
    """Renders a standalone status badge pill in Streamlit using st.html."""
    st.html(get_status_badge_html(status, pulse=pulse))


def render_dataset_card(
    name: str,
    num_rows: int,
    num_cols: int,
    continuous_count: int,
    categorical_count: int,
    target_col: Optional[str] = None,
    missing_count: int = 0,
) -> None:
    """Renders a metadata card for a registered dataset."""
    target_badge = (
        f'<span class="ts-badge ts-badge-purple" style="font-size:0.68rem;">Target: {target_col}</span>'
        if target_col
        else '<span class="ts-badge ts-badge-neutral" style="font-size:0.68rem;">Unsupervised</span>'
    )
    missing_badge = (
        '<span class="ts-badge ts-badge-success" style="font-size:0.68rem;">Zero Missing</span>'
        if missing_count == 0
        else f'<span class="ts-badge ts-badge-warning" style="font-size:0.68rem;">{missing_count:,} Missing Cells</span>'
    )

    html = f"""
    <div class="ts-card">
        <div style="display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:0.6rem;">
            <div>
                <div style="font-weight:700; font-size:1.05rem; color:#F8FAFC;">{name}</div>
            </div>
            <div style="display:flex; gap:0.4rem; align-items:center;">
                {target_badge}
                {missing_badge}
            </div>
        </div>
        <div style="display:grid; grid-template-columns: repeat(4, 1fr); gap: 0.5rem; margin-top:0.75rem; padding-top:0.75rem; border-top:1px solid #1E283D;">
            <div>
                <div style="font-size:0.72rem; color:#8F9CAE;">ROWS</div>
                <div style="font-family:'JetBrains Mono'; font-weight:600; color:#F8FAFC;">{num_rows:,}</div>
            </div>
            <div>
                <div style="font-size:0.72rem; color:#8F9CAE;">COLUMNS</div>
                <div style="font-family:'JetBrains Mono'; font-weight:600; color:#F8FAFC;">{num_cols}</div>
            </div>
            <div>
                <div style="font-size:0.72rem; color:#8F9CAE;">NUMERIC FEATURES</div>
                <div style="font-family:'JetBrains Mono'; font-weight:600; color:#06B6D4;">{continuous_count}</div>
            </div>
            <div>
                <div style="font-size:0.72rem; color:#8F9CAE;">CATEGORY FEATURES</div>
                <div style="font-family:'JetBrains Mono'; font-weight:600; color:#8B5CF6;">{categorical_count}</div>
            </div>
        </div>
    </div>
    """
    st.html(textwrap.dedent(html).strip())


def render_disclaimer(
    title: str = "Research Privacy Disclaimer",
    message: Optional[str] = None,
    icon: str = "🛡️",
) -> None:
    """Renders a prominent, high-visibility empirical privacy disclaimer callout."""
    body_text = message or (
        "These checks estimate privacy risk on the records tested. They do not guarantee anonymity "
        "or provide a formal differential privacy guarantee."
    )
    st.warning(body_text, title=title, icon=icon)


def render_empty_state(
    title: str,
    description: str,
    icon: str = "🔍",
) -> None:
    """Renders a clean empty-state placeholder when no data exists."""
    html = f"""
    <div class="ts-empty-state">
        <div class="ts-empty-icon">{icon}</div>
        <div class="ts-empty-title">{title}</div>
        <div class="ts-empty-desc">{description}</div>
    </div>
    """
    st.html(textwrap.dedent(html).strip())


def render_error_callout(
    title: str,
    message: str,
    hint: Optional[str] = None,
) -> None:
    """Renders a structured error callout with actionable resolution hints."""
    st.error(message, title=title)
    if hint:
        st.caption(hint)
