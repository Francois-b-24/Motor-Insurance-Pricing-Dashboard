"""Methodology & disclosure page.

Single source of truth for: data sources, modeling choices, simulated
components and known limitations. Everything that could mislead a reader
without context belongs here.
"""

from __future__ import annotations

import streamlit as st

from insuranalytics.components import section_header


def render(df) -> None:
    st.title("📘 Methodology & Disclosures")
    st.markdown(
        "*This page documents every assumption, data source and simulated "
        "component in the dashboard. It is the auditable counterpart of the "
        "analytical pages.*"
    )

    section_header("📦 Data sources")
    st.markdown("""
        | Source | Where | Period | Notes |
        |---|---|---|---|
        | freMTPL2freq | OpenML 41214 | 2003 – 2005 | Policy-level frequency dataset |
        | freMTPL2sev | OpenML 41215 | 2003 – 2005 | Claim-level severity dataset |

        Local parquet snapshots are produced by ``scripts/snapshot_data.py``
        and stored under ``data/raw/`` (gitignored). The loader falls back to
        OpenML when the snapshot is missing.
        """)

    section_header("🧮 Modeling choices")
    st.markdown("""
        * **Frequency** — Poisson GLM fitted on ``ClaimNb`` with
          ``offset = log(Exposure)``. XGBoost mirrors the offset through
          ``base_margin`` so the two are directly comparable.
        * **Severity** — Gamma GLM (log link) fitted on policies with at
          least one claim. Evaluation Gini is computed **on the claims-only
          subset of the test set** to avoid the inflation that occurs when
          predicting a near-constant severity for non-claim policies.
        * **Pure premium** — frequency × share of claims with a positive cost
          × severity. About 27 % of claims have no recorded cost: the
          frequency counts them, the severity model does not.
        * **Encoding** — categoricals are one-hot encoded with
          ``drop_first=True`` for the GLM (avoids perfect collinearity) and
          ``drop_first=False`` for XGBoost (gives the trees the reference
          level explicitly).
        * **Sub-sampling** — modeling pages use a sub-sample
          (100 000 policies, all claim rows retained, non-claim rows
          sampled and weighted by the number of policies they stand for, so
          that predictions and test metrics are at portfolio level). Portfolio analysis uses the full dataset. Numbers
          between pages can therefore differ — by design.
        * **Outlier handling** — severities above the 99.5th percentile of
          non-zero claims are clipped, exposure restricted to ``[0.01, 1.0]``
          and bonus-malus to ``[50, 230]``.
        """)

    section_header("⚠️ Simulated components")
    st.warning(
        "The dataset does not expose a transaction date, competitive market "
        "data or measured price-elasticities. The following components are "
        "**simulated for illustrative purposes** and should not be read as "
        "evidence of drift, market position or behavioural response."
    )
    st.markdown("""
        | Page | Element | Why it is simulated |
        |---|---|---|
        | Portfolio Overview | Monthly trend (2003-2005) | Months are assigned at random over the policy population |
        | Model Monitoring | Monthly A/E ratio, PSI | Months assigned at random over the test set |
        | Commercial Pricing | Segment-level elasticity (ε) | Drawn from a uniform distribution |
        | Commercial Pricing | Competitive landscape | Drawn from a uniform distribution around the commercial premium |

        In a production deployment each of these would be fed from:
        * a transaction log with effective dates
        * an in-force snapshot per period (PSI on the rating factors, not on
          the predictions of a single test set)
        * a quote-conversion log or a price-test A/B for elasticity
        * a price-comparison feed for competitive premiums.
        """)

    section_header("📋 Known limitations")
    st.markdown("""
        * No regional rating variability beyond the ``Region`` one-hot
          encoding — no fixed-effect / spatial smoothing.
        * No interaction features (e.g. ``DrivAge × BonusMalus``).
        * No GLM offset for "anti-selection" or "regulatory caps".
        * No reserving / IBNR view — the analysis is on settled severity
          (already truncated by the 99.5 % cap).
        * Demand model in the Commercial Pricing page is a single-segment
          logit; segment heterogeneity is illustrative only.
        """)

    section_header("🧪 How to reproduce")
    st.markdown("""
        ```bash
        uv sync                              # install dependencies
        python scripts/snapshot_data.py      # download & checksum the data
        python scripts/train_and_persist.py  # persist models to artifacts/
        streamlit run app/streamlit_app.py
        ```

        Tests live in ``tests/`` and run via ``pytest --cov=src``. CI is
        configured in ``.github/workflows/ci.yml``.
        """)
