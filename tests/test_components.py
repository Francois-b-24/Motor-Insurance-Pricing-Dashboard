"""Tests for src.components — KPI card rendering & escaping."""

from __future__ import annotations

from unittest.mock import patch

from insuranalytics.components import fmt_number, kpi_card, section_header


def _captured_html(call_fn):
    """Call ``call_fn`` and return the HTML passed to ``st.markdown``."""
    with patch("insuranalytics.components.st.markdown") as markdown:
        call_fn()
    assert markdown.called
    return markdown.call_args.args[0]


def test_fmt_number_thousand_separator():
    assert fmt_number(1234567) == "1 234 567"
    assert fmt_number(1234.5, decimals=2, prefix="€") == "€1 234.50"
    assert fmt_number(7, suffix=" PY") == "7 PY"


def test_kpi_card_default_tone_is_blue():
    html = _captured_html(lambda: kpi_card("Policies", "1 234"))
    assert "kpi-tone-blue" in html
    assert "Policies" in html
    assert "1 234" in html
    assert "kpi-delta" not in html
    assert "kpi-sublabel" not in html


def test_kpi_card_green_shortcut_kept_for_backward_compat():
    html = _captured_html(lambda: kpi_card("Pure Premium", "€120", green=True))
    assert "kpi-tone-green" in html


def test_kpi_card_explicit_tone_overrides_green_shortcut():
    html_red = _captured_html(lambda: kpi_card("Risk", "high", tone="red"))
    assert "kpi-tone-red" in html_red


def test_kpi_card_delta_with_direction():
    html = _captured_html(
        lambda: kpi_card("Frequency", "0.072", delta="+5%", delta_positive=True),
    )
    assert "kpi-delta-up" in html
    assert "+5%" in html

    html_down = _captured_html(
        lambda: kpi_card("Frequency", "0.072", delta="-2%", delta_positive=False),
    )
    assert "kpi-delta-down" in html_down


def test_kpi_card_neutral_delta_has_no_direction_class():
    html = _captured_html(lambda: kpi_card("Severity", "€1 800", delta="vs avg"))
    assert "kpi-delta" in html
    assert "kpi-delta-up" not in html and "kpi-delta-down" not in html


def test_kpi_card_escapes_user_supplied_text():
    """Title/value/sublabel flow through ``html.escape`` to prevent any
    accidental injection if a future caller passes raw user data."""
    payload = "<script>alert(1)</script>"
    html = _captured_html(lambda: kpi_card(payload, payload, sublabel=payload))
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


def test_kpi_card_sublabel_renders():
    html = _captured_html(
        lambda: kpi_card("Avg Severity", "€1 800", sublabel="vs €1 750 portfolio avg"),
    )
    assert "kpi-sublabel" in html
    assert "vs €1 750 portfolio avg" in html


def test_section_header_escapes():
    html = _captured_html(lambda: section_header("Risk <test>"))
    assert "section-header" in html
    assert "Risk &lt;test&gt;" in html
