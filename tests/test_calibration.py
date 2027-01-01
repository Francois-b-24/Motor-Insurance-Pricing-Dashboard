"""Predicted levels must match the portfolio, not the claim-enriched sample."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from insuranalytics.data_loader import _encode, get_modeling_data
from insuranalytics.models import run_models

CAP = 20_000


@pytest.fixture(scope="module")
def portfolio() -> pd.DataFrame:
    """60 000 policies, ~10 % frequency, a quarter of the claims with no recorded cost."""
    rng = np.random.default_rng(7)
    n = 60_000
    df = pd.DataFrame(
        {
            "Exposure": rng.uniform(0.1, 1.0, n),
            "VehPower": rng.integers(4, 15, n),
            "VehAge": rng.integers(0, 30, n),
            "DrivAge": rng.integers(18, 80, n),
            "BonusMalus": rng.integers(50, 120, n),
            "LogDensity": rng.normal(6, 1, n),
            "Area": rng.choice(list("ABC"), n),
            "VehGas": rng.choice(["Regular", "Diesel"], n),
            "VehBrand": rng.choice(["B1", "B2"], n),
            "Region": rng.choice(["R1", "R2"], n),
        }
    )
    rate = 0.1 * np.exp(0.015 * (df["BonusMalus"] - 85))
    df["ClaimNb"] = rng.poisson(df["Exposure"] * rate)
    paid = rng.random(n) < 0.75
    df["TotalClaimAmount"] = df["ClaimNb"] * paid * rng.gamma(2.0, 750.0, n)
    df["Frequency"] = df["ClaimNb"] / df["Exposure"]
    df["PurePremium"] = df["TotalClaimAmount"] / df["Exposure"]
    df["Severity"] = df["TotalClaimAmount"] / df["ClaimNb"].clip(lower=1)
    return df


@pytest.fixture(scope="module")
def results(portfolio):
    return run_models(*get_modeling_data(portfolio, max_rows=CAP))


def test_sample_weights_rebuild_the_portfolio(portfolio):
    df_model = get_modeling_data(portfolio, max_rows=CAP)[-1]
    weights = df_model["SampleWeight"]
    assert len(df_model) == CAP
    assert weights.sum() == pytest.approx(len(portfolio))
    assert (weights[df_model["ClaimNb"] > 0] == 1).all()


def test_no_subsampling_means_unit_weights(portfolio):
    df_model = get_modeling_data(portfolio, max_rows=len(portfolio))[-1]
    assert (df_model["SampleWeight"] == 1).all()


def _portfolio_means(portfolio, results) -> tuple[float, float, float]:
    """Exposure-weighted GLM frequency, XGBoost frequency and GLM pure premium."""
    X = sm.add_constant(_encode(portfolio, drop_first=True), has_constant="add")
    exposure = portfolio["Exposure"]
    glm = results["glm_results"].predict(X, offset=np.zeros(len(X)))
    xgb = results["xgb_model"].predict(
        _encode(portfolio, drop_first=False), base_margin=np.zeros(len(X))
    )
    cost = results["glm_sev_results"].predict(X) * results["paid_claim_share"]
    return (
        float(np.average(glm, weights=exposure)),
        float(np.average(xgb, weights=exposure)),
        float(np.average(glm * cost, weights=exposure)),
    )


def test_predicted_levels_match_the_whole_portfolio(portfolio, results):
    glm, xgb, pure_premium = _portfolio_means(portfolio, results)
    exposure = portfolio["Exposure"].sum()
    assert glm == pytest.approx(portfolio["ClaimNb"].sum() / exposure, rel=0.08)
    assert xgb == pytest.approx(portfolio["ClaimNb"].sum() / exposure, rel=0.08)
    assert pure_premium == pytest.approx(portfolio["TotalClaimAmount"].sum() / exposure, rel=0.12)


def test_test_set_metrics_are_at_portfolio_level(portfolio, results):
    observed = portfolio["ClaimNb"].sum() / portfolio["Exposure"].sum()
    for key in ("glm_metrics_test", "xgb_metrics_test"):
        assert results[key]["Mean Actual"] == pytest.approx(observed, rel=0.12)
        assert results[key]["Mean Predicted"] == pytest.approx(observed, rel=0.12)


def test_paid_claim_share_counts_zero_cost_claims(results):
    assert results["paid_claim_share"] == pytest.approx(0.75, abs=0.05)
