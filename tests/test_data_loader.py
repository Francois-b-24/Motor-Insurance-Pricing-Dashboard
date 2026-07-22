"""Tests for src.data_loader (offline — uses the synthetic frame)."""

from __future__ import annotations

import numpy as np

from insuranalytics.data_loader import get_modeling_data


def test_get_modeling_data_shapes(clean_frame):
    X_glm, X_xgb, y, w, cc, df_model = get_modeling_data(clean_frame, max_rows=10_000)
    assert len(X_glm) == len(X_xgb) == len(y) == len(w) == len(cc) == len(df_model)
    # XGBoost encoding (drop_first=False) has strictly more columns than the GLM one.
    assert X_xgb.shape[1] > X_glm.shape[1]


def test_get_modeling_data_subsamples_and_keeps_all_claims(clean_frame):
    n_claims_total = int((clean_frame["ClaimNb"] > 0).sum())
    cap = max(50, n_claims_total + 100)
    _, _, _, _, cc, df_model = get_modeling_data(clean_frame, max_rows=cap)
    # All claim rows must survive the stratified sub-sampling.
    assert int((df_model["ClaimNb"] > 0).sum()) == n_claims_total
    assert int((cc > 0).sum()) == n_claims_total


def test_get_modeling_data_frequency_consistent(clean_frame):
    _, _, y, w, cc, _ = get_modeling_data(clean_frame, max_rows=10_000)
    np.testing.assert_allclose(y, cc / w, rtol=1e-9)


def test_clean_frame_invariants(clean_frame):
    assert clean_frame["Exposure"].between(0.01, 1.0).all()
    assert clean_frame["BonusMalus"].between(50, 230).all()
    assert (clean_frame["Frequency"] >= 0).all()
