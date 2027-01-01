"""Motor Insurance Pricing Dashboard — main Streamlit entry point.

Pages live in :mod:`src.pages`; data and models are loaded once and cached
across reruns. Trained models are persisted under ``artifacts/`` so the app
does not retrain on every boot — see :mod:`src.persistence`.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import streamlit as st

# Hosts that only install requirements.txt (e.g. Streamlit Cloud) do not install
# the project package itself, so make ``src/`` importable explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from insuranalytics.config import CSS_STYLES

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _init_sentry() -> None:
    """Initialise Sentry if a DSN is provided via env or st.secrets."""
    dsn = os.environ.get("SENTRY_DSN")
    if not dsn:
        try:
            dsn = st.secrets.get("SENTRY_DSN")  # type: ignore[attr-defined]
        except (FileNotFoundError, KeyError, AttributeError):
            dsn = None
    if not dsn:
        return
    try:
        import sentry_sdk

        sentry_sdk.init(dsn=dsn, traces_sample_rate=0.1, send_default_pii=False)
        logger.info("Sentry initialised")
    except ImportError:
        logger.info("SENTRY_DSN set but sentry-sdk not installed — skipping")


_init_sentry()


st.set_page_config(
    page_title="Motor Insurance Pricing Dashboard",
    page_icon="🏎️",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": (
            "Motor Insurance Pricing Dashboard — End-to-end actuarial "
            "pricing workflow on the freMTPL2 dataset. Built by François "
            "Boussengui."
        ),
    },
)

st.markdown(CSS_STYLES, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Caching
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner="📦 Loading freMTPL2 datasets…")
def load_cached_data():
    from insuranalytics.data_loader import load_data

    return load_data()


@st.cache_data(show_spinner="🧮 Preparing modeling features…")
def get_cached_modeling_data(_df):
    from insuranalytics.data_loader import get_modeling_data

    return get_modeling_data(_df)


@st.cache_resource(show_spinner="🔁 Loading or training models…")
def load_or_train_cached(_X_glm, _X_xgb, _y, _w, _cc, _df_model, *, force_retrain=False):
    from insuranalytics.persistence import load_or_train

    return load_or_train(
        _X_glm,
        _X_xgb,
        _y,
        _w,
        _cc,
        _df_model,
        force_retrain=force_retrain,
    )


def _modeling_artifacts(df, *, force_retrain: bool = False):
    """Return (results, manifest). ``results`` carries everything the pages need."""
    X_glm, X_xgb, y, w, claim_count, df_model = get_cached_modeling_data(df)
    return load_or_train_cached(
        X_glm,
        X_xgb,
        y,
        w,
        claim_count,
        df_model,
        force_retrain=force_retrain,
    )


# ---------------------------------------------------------------------------
# Sidebar — navigation
# ---------------------------------------------------------------------------

PAGES: dict[str, str] = {
    "📊 Portfolio Overview": "portfolio",
    "🎯 GLM Pricing Model": "glm_model",
    "💰 Pure Premium": "pure_premium",
    "🤖 GLM vs XGBoost": "comparison",
    "📈 Model Monitoring": "monitoring",
    "💼 Commercial Pricing": "commercial",
    "📘 Methodology": "methodology",
}

MODEL_PAGES = {"glm_model", "pure_premium", "comparison", "monitoring"}

with st.sidebar:
    st.markdown(
        '<div class="sidebar-brand">'
        '<div class="sidebar-brand-title">🏎️ Pricing Dashboard</div>'
        '<div class="sidebar-brand-sub">Motor TPL · freMTPL2</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        list(PAGES.keys()),
        index=0,
        key="nav_radio",
    )

page_key = PAGES[page]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

df = load_cached_data()


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

if page_key == "portfolio":
    from insuranalytics.pages.portfolio import render

    render(df)

elif page_key == "methodology":
    from insuranalytics.pages.methodology import render

    render(df)

elif page_key == "commercial":
    from insuranalytics.pages.commercial import render

    render(df)

elif page_key in MODEL_PAGES:
    force_retrain = st.session_state.pop("_force_retrain", False)
    results, manifest = _modeling_artifacts(df, force_retrain=force_retrain)

    with st.sidebar:
        st.markdown("---")
        st.markdown("**🧠 Model artefacts**")
        st.caption(f"Trained: `{manifest.trained_at_utc}`")
        st.caption(f"Features: GLM={manifest.n_features_glm} · XGB={manifest.n_features_xgb}")
        if st.button("🔁 Retrain now", help="Force retrain and overwrite cache"):
            load_or_train_cached.clear()
            st.session_state["_force_retrain"] = True
            st.rerun()

    if page_key == "glm_model":
        from insuranalytics.pages.glm_model import render

        render(df, results)
    elif page_key == "pure_premium":
        from insuranalytics.pages.pure_premium import render

        render(df, results)
    elif page_key == "comparison":
        from insuranalytics.pages.comparison import render

        render(results)
    elif page_key == "monitoring":
        from insuranalytics.pages.monitoring import render

        render(df, results)


st.markdown(
    """
    <div class="footer">
        <strong>Motor Insurance Pricing Dashboard</strong> ·
        Built by François Boussengui — Actuarial Data Scientist<br>
        Dataset: freMTPL2 (French Motor TPL) ·
        Models: Poisson GLM (offset) + Gamma GLM + XGBoost
    </div>
    """,
    unsafe_allow_html=True,
)
