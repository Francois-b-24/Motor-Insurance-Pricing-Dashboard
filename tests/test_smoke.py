"""Smoke test: import every page module and check it exposes ``render``.

A full end-to-end Streamlit AppTest run is intentionally avoided here — it
would require the OpenML network call. The Methodology page is the only one
that does not depend on a trained model and can be safely rendered.
"""

from __future__ import annotations

import importlib

import pytest

PAGES = [
    "insuranalytics.pages.portfolio",
    "insuranalytics.pages.glm_model",
    "insuranalytics.pages.pure_premium",
    "insuranalytics.pages.comparison",
    "insuranalytics.pages.monitoring",
    "insuranalytics.pages.commercial",
    "insuranalytics.pages.methodology",
]


@pytest.mark.parametrize("module_path", PAGES)
def test_page_module_exposes_render(module_path: str) -> None:
    mod = importlib.import_module(module_path)
    assert hasattr(mod, "render"), f"{module_path} must define render()"
    assert callable(mod.render)


def test_app_module_imports_without_error() -> None:
    # Streamlit's AppTest would run the script; here we only need to verify
    # imports resolve. We do this by importing the package and config.
    from insuranalytics import config

    assert config.CSS_STYLES.startswith("<style>")
    assert "Driver Age" in config.SEGMENT_LABELS["DrivAge_bin"]
