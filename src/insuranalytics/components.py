"""Reusable Streamlit UI components shared across all pages."""

from __future__ import annotations

import html
from typing import Literal

import streamlit as st

Tone = Literal["blue", "green", "amber", "red"]


def fmt_number(value: float | int, decimals: int = 0, prefix: str = "", suffix: str = "") -> str:
    """Format a number with non-breaking-friendly spaces as thousand separators."""
    if decimals == 0:
        formatted = f"{value:,.0f}".replace(",", " ")
    else:
        formatted = f"{value:,.{decimals}f}".replace(",", " ")
    return f"{prefix}{formatted}{suffix}"


def kpi_card(
    title: str,
    value: str,
    *,
    tone: Tone = "blue",
    delta: str | None = None,
    delta_positive: bool | None = None,
    sublabel: str | None = None,
    green: bool | None = None,
) -> None:
    """Render a styled KPI card.

    Parameters
    ----------
    title
        Short uppercase label shown above the value.
    value
        Main metric (pre-formatted string).
    tone
        Colour tone. ``blue`` (default), ``green``, ``amber`` or ``red``.
    delta
        Optional small pill rendered top-right (e.g. ``"+5.2%"`` or
        ``"vs avg"``). Pass plain text, no formatting.
    delta_positive
        Tints the delta pill: ``True`` → green, ``False`` → red,
        ``None`` → neutral. Use this for "increase vs target" semantics.
    sublabel
        Optional fine-print caption below the value.
    green
        Deprecated boolean shortcut. ``green=True`` maps to ``tone="green"``;
        kept for backwards compatibility with existing pages.
    """
    if green:
        tone = "green"

    # Escape user-controlled bits (title/value can hold currency, %, etc.)
    safe_title = html.escape(title)
    safe_value = html.escape(value)
    safe_sublabel = html.escape(sublabel) if sublabel else None

    delta_html = ""
    if delta:
        delta_class = "kpi-delta"
        if delta_positive is True:
            delta_class += " kpi-delta-up"
        elif delta_positive is False:
            delta_class += " kpi-delta-down"
        delta_html = f'<span class="{delta_class}">{html.escape(delta)}</span>'

    sublabel_html = (
        f'<div class="kpi-sublabel">{safe_sublabel}</div>' if safe_sublabel else ""
    )

    st.markdown(
        f"""<div class="kpi-card kpi-tone-{tone}">
  <div class="kpi-card-head">
    <h3>{safe_title}</h3>
    {delta_html}
  </div>
  <h1>{safe_value}</h1>
  {sublabel_html}
</div>""",
        unsafe_allow_html=True,
    )


def section_header(text: str) -> None:
    """Render a styled section header."""
    st.markdown(
        f'<div class="section-header">{html.escape(text)}</div>',
        unsafe_allow_html=True,
    )
