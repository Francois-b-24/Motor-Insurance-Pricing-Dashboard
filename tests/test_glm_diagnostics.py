"""Diagnostics tests — well-specified Poisson should not be flagged as
over-dispersed."""

from __future__ import annotations

import numpy as np
import pandas as pd

from insuranalytics.models import compute_glm_diagnostics, train_glm_frequency


def test_dispersion_near_one_for_well_specified_poisson():
    rng = np.random.default_rng(0)
    n = 8_000
    exposure = rng.uniform(0.2, 1.0, size=n)
    cc = rng.poisson(exposure * 0.07)
    X = pd.DataFrame({"const_feature": np.zeros(n)})
    glm, pred_train, _ = train_glm_frequency(X, cc, exposure, X.iloc[:10], exposure[:10])
    diag = compute_glm_diagnostics(glm, cc / exposure, pred_train, exposure)
    # Dispersion ratio should not flag a problem on data drawn from the model.
    assert "dispersion_ratio" in diag
    assert diag["dispersion_ratio"] < 5.0  # generous bound — empirical noise
    assert diag["pseudo_r2"] >= 0
    assert "aic" in diag and "bic" in diag


def test_diagnostics_empty_on_degenerate_input():
    assert compute_glm_diagnostics(None, None, None) == {}
