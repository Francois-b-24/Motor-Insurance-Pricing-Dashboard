"""Centralised configuration: colour palette, segment labels, CSS loader."""

from __future__ import annotations

from pathlib import Path
from typing import Final

COLORS: Final[dict] = {
    "primary": "#1e3a5f",
    "secondary": "#3d7bc7",
    "accent": "#e74c3c",
    "success": "#2ecc71",
    "warning": "#f39c12",
    "palette": [
        "#1e3a5f",
        "#3d7bc7",
        "#5ba3e6",
        "#8ec3f5",
        "#c4dff6",
        "#e74c3c",
        "#f39c12",
        "#2ecc71",
    ],
}

SEGMENT_LABELS: Final[dict] = {
    "DrivAge_bin": "Driver Age",
    "VehAge_bin": "Vehicle Age",
    "VehPower_bin": "Vehicle Power",
    "BonusMalus_bin": "Bonus-Malus",
    "Area": "Area (Density)",
    "VehGas": "Fuel Type",
}

_STYLES_PATH: Final[Path] = Path(__file__).resolve().parents[2] / "assets" / "styles.css"


def _load_styles() -> str:
    if not _STYLES_PATH.exists():
        return ""
    return f"<style>\n{_STYLES_PATH.read_text(encoding='utf-8')}\n</style>"


CSS_STYLES: Final[str] = _load_styles()
