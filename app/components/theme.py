"""Plotly theme and data-backed charts used by the TabSynth workspaces."""

from typing import Optional
import pandas as pd
import plotly.graph_objects as go

# Reference Target Colors
COLORS = {
    "bg_main": "#0A0D14",
    "bg_sidebar": "#0F1420",
    "bg_card": "#131B2E",
    "bg_elevated": "#182238",
    "border": "#1E283D",
    "border_light": "#2D3D5E",
    "purple": "#8B5CF6",
    "purple_glow": "rgba(139, 92, 246, 0.16)",
    "cyan": "#06B6D4",
    "cyan_glow": "rgba(6, 182, 212, 0.16)",
    "green": "#10B981",
    "green_glow": "rgba(16, 185, 129, 0.16)",
    "amber": "#F59E0B",
    "red": "#EF4444",
    "sky": "#38BDF8",
    "pink": "#EC4899",
    "text_main": "#F8FAFC",
    "text_muted": "#8F9CAE",
}

# Distinct Model Palette
BRAND_PALETTE = [
    "#8B5CF6",  # Purple (TabSynth Hybrid)
    "#06B6D4",  # Cyan (TabDDPM MLP)
    "#10B981",  # Emerald (TVAE)
    "#F59E0B",  # Amber (Gaussian Copula)
    "#38BDF8",  # Sky Blue
    "#EC4899",  # Pink
    "#EF4444",  # Rose
    "#8F9CAE",  # Slate
]


def apply_dark_theme(
    fig: go.Figure,
    height: Optional[int] = None,
    title: Optional[str] = None,
    show_legend: bool = True,
) -> go.Figure:
    """Applies the high-contrast dark theme matching the reference mockups."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0A0D14",
        font=dict(
            family="Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif",
            color=COLORS["text_main"],
            size=12,
        ),
        title=dict(
            text=f"<b>{title}</b>" if title else None,
            font=dict(size=14, color=COLORS["text_main"]),
            x=0.01,
            xanchor="left",
        ) if title else None,
        margin=dict(l=40, r=25, t=50 if title else 20, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=11, color=COLORS["text_muted"]),
            bgcolor="rgba(0,0,0,0)",
        ) if show_legend else dict(visible=False),
        colorway=BRAND_PALETTE,
    )
    if height:
        fig.update_layout(height=height)

    # Format Axes
    fig.update_xaxes(
        gridcolor=COLORS["border"],
        zerolinecolor=COLORS["border_light"],
        tickfont=dict(color=COLORS["text_muted"], size=11),
        title_font=dict(color=COLORS["text_main"], size=12),
    )
    fig.update_yaxes(
        gridcolor=COLORS["border"],
        zerolinecolor=COLORS["border_light"],
        tickfont=dict(color=COLORS["text_muted"], size=11),
        title_font=dict(color=COLORS["text_main"], size=12),
    )
    return fig


def create_annotated_correlation_heatmap(
    corr_matrix: pd.DataFrame,
    title: str = "CORRELATION MATRIX",
    height: int = 380,
) -> go.Figure:
    """Creates a 2D correlation matrix with numeric text values labeled in every grid cell."""
    z_vals = corr_matrix.values
    x_labels = list(corr_matrix.columns)
    y_labels = list(corr_matrix.index)

    # Format cell text annotations
    text_vals = [[f"{val:.2f}" for val in row] for row in z_vals]

    # Green-to-dark custom colorscale
    colorscale = [
        [0.0, "#0F1420"],
        [0.3, "#132822"],
        [0.6, "#047857"],
        [1.0, "#10B981"],
    ]

    fig = go.Figure(data=go.Heatmap(
        z=z_vals,
        x=x_labels,
        y=y_labels,
        text=text_vals,
        texttemplate="%{text}",
        textfont=dict(size=10, color="#FFFFFF", family="JetBrains Mono"),
        colorscale=colorscale,
        zmin=-1.0,
        zmax=1.0,
        colorbar=dict(
            title=dict(text="r", font=dict(color=COLORS["text_main"], size=11)),
            tickfont=dict(color=COLORS["text_muted"], size=10),
            thickness=12,
            len=0.85,
        ),
    ))
    return apply_dark_theme(fig, height=height, title=title)


__all__ = [
    "COLORS",
    "BRAND_PALETTE",
    "apply_dark_theme",
    "create_annotated_correlation_heatmap",
]
