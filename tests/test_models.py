"""Tests for src.models — metrics, GLM training and the full pipeline."""

from __future__ import annotations

import numpy as np
import pytest

from insuranalytics.data_loader import get_modeling_data
from insuranalytics.models import (
    compute_lift_curve,
    compute_metrics,
    gini_coefficient,
    run_models,
    train_glm_frequency,
)


def test_gini_perfect_ranker_is_one():
    rng = np.random.default_rng(0)
    y = rng.poisson(0.1, size=2_000).astype(float)
    # Predicting exactly y is the perfect ranker.
    assert gini_coefficient(y, y) == pytest.approx(1.0, abs=1e-6)


def test_gini_random_ranker_is_near_zero():
    rng = np.random.default_rng(1)
    y = rng.poisson(0.1, size=5_000).astype(float)
    noise = rng.standard_normal(5_000)
    g = gini_coefficient(y, noise)
    assert abs(g) < 0.1


def test_gini_handles_zero_total_loss():
    y = np.zeros(50)
    g = gini_coefficient(y, np.linspace(0, 1, 50))
    assert g == 0.0


def test_lift_curve_orders_ascending(clean_frame):
    _, _, y, w, _, _ = get_modeling_data(clean_frame, max_rows=5_000)
    rng = np.random.default_rng(2)
    pred = y + rng.normal(0, 0.01, size=len(y))
    lift = compute_lift_curve(y, pred, w, n_bins=5)
    assert (lift["avg_predicted"].diff().dropna() >= 0).all()


def test_compute_metrics_contains_expected_keys():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    pred = np.array([0.1, 0.9, 2.1, 2.9])
    m = compute_metrics(y, pred)
    assert set(["RMSE", "MAE", "Gini", "Mean Predicted", "Mean Actual"]) <= set(m)
    assert m["RMSE"] >= 0


def test_glm_frequency_offset_recovers_baseline():
    """Intercept-only Poisson with log-exposure offset must recover the
    portfolio frequency."""
    rng = np.random.default_rng(3)
    n = 5_000
    exposure = rng.uniform(0.1, 1.0, size=n)
    true_rate = 0.07
    cc = rng.poisson(exposure * true_rate)
    import pandas as pd

    X = pd.DataFrame({"const_feature": np.zeros(n)})
    X_test = X.iloc[:200].copy()
    exp_test = exposure[:200]
    _, _, pred_test = train_glm_frequency(X, cc, exposure, X_test, exp_test)
    # Predicted per-policy frequency is approximately the true rate everywhere.
    assert pred_test.mean() == pytest.approx(true_rate, rel=0.1)


def test_run_models_smoke(clean_frame):
    X_glm, X_xgb, y, w, cc, df_model = get_modeling_data(clean_frame, max_rows=4_000)
    results = run_models(X_glm, X_xgb, y, w, cc, df_model)
    assert "glm_results" in results
    assert "xgb_model" in results
    assert "glm_pred_test" in results
    assert results["glm_pred_test"].shape == results["y_test"].shape
    # Severity metrics on claims-only must either be present (when enough
    # claims exist) or an empty dict when degenerate — never a misleading
    # "near-perfect" Gini computed on all rows.
    assert isinstance(results.get("sev_metrics_claims_only"), dict)
