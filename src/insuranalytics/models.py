"""Modeling module — GLM (Poisson frequency + Gamma severity) and XGBoost.

Methodological notes
--------------------
* The Poisson GLM is fitted on ``ClaimNb`` with ``offset = log(Exposure)`` —
  the actuarial standard for frequency models. ``freq_weights`` used to be
  passed instead; the new parameterisation produces identical fitted means but
  is clearer to audit and yields correct standard errors.
* The Gamma GLM for severity is fitted on policies with at least one claim
  (severity > 0). It is **evaluated** on the claims-only subset of the test
  set — evaluating on the full test set inflates the apparent Gini because
  the prediction is constant for non-claim policies.
* The modeling sample keeps every claim but only part of the other policies.
  ``SampleWeight`` (see ``data_loader.get_modeling_data``) restores the
  portfolio mix in the frequency fits and in all test-set metrics; without it
  predicted frequencies are several times too high.
* Pure Premium = predicted frequency × share of claims with a positive cost ×
  predicted severity, all expressed in per-policy terms.
* Hyperparameters for XGBoost are loaded from ``configs/models.yaml`` to
  decouple model tuning from application code.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
import yaml
from sklearn.model_selection import train_test_split
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    PerfectSeparationError,
)
from xgboost import XGBRegressor

# Metrics/diagnostics live in :mod:`insuranalytics.evaluation`; the pure-premium
# combination lives in :mod:`insuranalytics.pricing`. They are re-exported here
# so existing importers (`from insuranalytics.models import compute_metrics`,
# `gini_coefficient`, ...) keep working after the split.
from insuranalytics.evaluation import (
    compute_glm_diagnostics,
    compute_lift_curve,
    compute_metrics,
    compute_severity_analysis,
    gini_coefficient,
)
from insuranalytics.pricing import combine_pure_premium

__all__ = [
    "combine_pure_premium",
    "compute_glm_diagnostics",
    "compute_lift_curve",
    "compute_metrics",
    "compute_severity_analysis",
    "gini_coefficient",
    "run_models",
    "train_glm_frequency",
    "train_glm_severity",
    "train_xgboost",
]

logger = logging.getLogger(__name__)

_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "models.yaml"

_DEFAULT_XGB_PARAMS: dict[str, Any] = {
    "objective": "count:poisson",
    "n_estimators": 300,
    "max_depth": 5,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 50,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "random_state": 42,
    "n_jobs": -1,
}


def _load_xgb_params() -> dict[str, Any]:
    """Load XGBoost params from ``configs/models.yaml``, falling back to defaults."""
    if not _CONFIG_PATH.exists():
        logger.info("No %s found — using default XGBoost params", _CONFIG_PATH.name)
        return dict(_DEFAULT_XGB_PARAMS)
    try:
        with _CONFIG_PATH.open() as fh:
            cfg = yaml.safe_load(fh) or {}
        params = dict(_DEFAULT_XGB_PARAMS)
        params.update(cfg.get("xgboost", {}))
        return params
    except (OSError, yaml.YAMLError):
        logger.exception("Could not parse %s — using defaults", _CONFIG_PATH)
        return dict(_DEFAULT_XGB_PARAMS)


# ---------------------------------------------------------------------------
# Frequency models
# ---------------------------------------------------------------------------


def train_glm_frequency(
    X_train: pd.DataFrame,
    claim_count_train: np.ndarray,
    exposure_train: np.ndarray,
    X_test: pd.DataFrame,
    exposure_test: np.ndarray,
    sample_weight_train: np.ndarray | None = None,
):
    """Fit a Poisson GLM on claim counts with ``offset = log(Exposure)``.

    Returns the fitted result object and **per-policy** predicted frequencies
    on train and test sets (the model's mean is ``exposure × frequency``; we
    divide back out to obtain per-policy frequency for downstream pricing).
    ``sample_weight_train`` is the number of policies each row stands for.
    """
    X_train_c = sm.add_constant(X_train, has_constant="add")
    X_test_c = sm.add_constant(X_test, has_constant="add")

    offset_train = np.log(np.clip(exposure_train, 1e-6, None))

    try:
        glm = sm.GLM(
            claim_count_train,
            X_train_c,
            family=sm.families.Poisson(link=sm.families.links.Log()),
            offset=offset_train,
            freq_weights=sample_weight_train,
        ).fit(maxiter=100, method="IRLS")
    except PerfectSeparationError:
        logger.exception("Perfect separation while fitting Poisson GLM")
        raise

    # Predict expected counts then convert to per-policy frequency
    pred_train_counts = glm.predict(X_train_c, offset=offset_train)
    pred_train = pred_train_counts / np.clip(exposure_train, 1e-6, None)

    offset_test = np.log(np.clip(exposure_test, 1e-6, None))
    pred_test_counts = glm.predict(X_test_c, offset=offset_test)
    pred_test = pred_test_counts / np.clip(exposure_test, 1e-6, None)

    return glm, pred_train, pred_test


def train_glm_severity(
    X_train: pd.DataFrame,
    severity_train: np.ndarray,
    weights_train: np.ndarray,
    X_test: pd.DataFrame,
):
    """Gamma GLM (log link) for severity, fitted only on claims (sev > 0)."""
    X_train_c = sm.add_constant(X_train, has_constant="add")
    X_test_c = sm.add_constant(X_test, has_constant="add")

    glm = sm.GLM(
        severity_train,
        X_train_c,
        family=sm.families.Gamma(link=sm.families.links.Log()),
        freq_weights=weights_train,
    ).fit(maxiter=100, method="IRLS")

    pred_train = glm.predict(X_train_c)
    pred_test = glm.predict(X_test_c)
    return glm, pred_train, pred_test


def train_xgboost(
    X_train: pd.DataFrame,
    claim_count_train: np.ndarray,
    exposure_train: np.ndarray,
    X_test: pd.DataFrame,
    exposure_test: np.ndarray,
    sample_weight_train: np.ndarray | None = None,
):
    """XGBoost frequency model. Uses ``base_margin = log(Exposure)`` to align
    with the Poisson offset convention so predictions are comparable to GLM.
    """
    params = _load_xgb_params()
    model = XGBRegressor(**params)
    offset_train = np.log(np.clip(exposure_train, 1e-6, None))
    offset_test = np.log(np.clip(exposure_test, 1e-6, None))

    model.fit(
        X_train,
        claim_count_train,
        sample_weight=sample_weight_train,
        base_margin=offset_train,
        verbose=False,
    )
    pred_train_counts = np.clip(model.predict(X_train, base_margin=offset_train), 0, None)
    pred_test_counts = np.clip(model.predict(X_test, base_margin=offset_test), 0, None)
    pred_train = pred_train_counts / np.clip(exposure_train, 1e-6, None)
    pred_test = pred_test_counts / np.clip(exposure_test, 1e-6, None)
    return model, pred_train, pred_test


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def run_models(
    X_glm: pd.DataFrame,
    X_xgb: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray,
    claim_count: np.ndarray,
    df_model: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Full modeling pipeline.

    * Poisson GLM on claim counts with log-exposure offset.
    * XGBoost on claim counts with log-exposure base_margin.
    * Gamma GLM on severity (claims only).
    * Pure premium = frequency × paid-claim share × severity, evaluated on the
      test set.

    ``df_model["SampleWeight"]``, when present, weights the frequency fits and
    the metrics. The returned ``w_test`` is exposure × sample weight, i.e. the
    portfolio exposure each test row stands for.
    """
    if df_model is None:
        severity = np.zeros(len(y))
        pure_premium = np.zeros(len(y))
    else:
        severity = df_model["Severity"].to_numpy()
        pure_premium = df_model["PurePremium"].to_numpy()
    if df_model is None or "SampleWeight" not in df_model:
        sample_weight = np.ones(len(y))
    else:
        sample_weight = df_model["SampleWeight"].to_numpy()

    (
        X_glm_train,
        X_glm_test,
        X_xgb_train,
        X_xgb_test,
        y_train,
        y_test,
        w_train,
        w_test,
        cc_train,
        cc_test,
        sev_train,
        sev_test,
        _pp_train,
        pp_test,
        sw_train,
        sw_test,
    ) = train_test_split(
        X_glm,
        X_xgb,
        y,
        w,
        claim_count,
        severity,
        pure_premium,
        sample_weight,
        test_size=0.25,
        random_state=42,
    )

    # --- Frequency ---------------------------------------------------------
    glm_freq, glm_freq_pred_train, glm_freq_pred_test = train_glm_frequency(
        X_glm_train,
        cc_train,
        w_train,
        X_glm_test,
        w_test,
        sw_train,
    )
    xgb_model, _xgb_pred_train, xgb_pred_test = train_xgboost(
        X_xgb_train,
        cc_train,
        w_train,
        X_xgb_test,
        w_test,
        sw_train,
    )
    # From here on, weights are the portfolio exposure each row stands for.
    w_train = w_train * sw_train
    w_test = w_test * sw_test

    # --- Severity (claims only) -------------------------------------------
    claims_mask_train = (cc_train > 0) & (sev_train > 0)
    claims_mask_test = (cc_test > 0) & (sev_test > 0)
    avg_severity = (
        float(np.mean(sev_train[claims_mask_train])) if claims_mask_train.any() else 1500.0
    )

    # Frequency counts every claim, severity only those with a positive cost.
    n_claims_train = cc_train.sum()
    paid_claim_share = (
        float(cc_train[claims_mask_train].sum() / n_claims_train)
        if claims_mask_train.any()
        else 1.0
    )

    glm_sev = None
    glm_sev_pred_all_test: np.ndarray | None = None
    glm_sev_pred_claims_test: np.ndarray | None = None

    if int(claims_mask_train.sum()) > 100:
        try:
            glm_sev, _glm_sev_pred_train_claims, _glm_sev_pred_test_claims = train_glm_severity(
                X_glm_train[claims_mask_train],
                sev_train[claims_mask_train],
                cc_train[claims_mask_train],
                X_glm_test[claims_mask_test] if claims_mask_test.any() else X_glm_test.iloc[:1],
            )
            X_test_c = sm.add_constant(X_glm_test, has_constant="add")
            glm_sev_pred_all_test = np.asarray(glm_sev.predict(X_test_c))
            if claims_mask_test.any():
                glm_sev_pred_claims_test = glm_sev_pred_all_test[claims_mask_test]
        except (PerfectSeparationError, ValueError, np.linalg.LinAlgError, ConvergenceWarning):
            logger.exception("Severity GLM fit failed — using portfolio average severity")
            glm_sev = None

    if glm_sev_pred_all_test is None:
        glm_sev_pred_all_test = np.full(len(X_glm_test), avg_severity)

    # --- Pure premium ------------------------------------------------------
    glm_pp_pred_test = combine_pure_premium(
        glm_freq_pred_test, glm_sev_pred_all_test, paid_claim_share
    )
    xgb_pp_pred_test = combine_pure_premium(xgb_pred_test, glm_sev_pred_all_test, paid_claim_share)

    # --- Metrics -----------------------------------------------------------
    # Frequency on the full test set
    glm_metrics_test = compute_metrics(y_test, glm_freq_pred_test, w_test)
    xgb_metrics_test = compute_metrics(y_test, xgb_pred_test, w_test)

    # Pure premium on the full test set
    pp_metrics_glm = compute_metrics(pp_test, glm_pp_pred_test, w_test)
    pp_metrics_xgb = compute_metrics(pp_test, xgb_pp_pred_test, w_test)

    # Severity evaluated **only** on claims (the policies the model is meant
    # to score). Evaluating severity over non-claim rows is misleading.
    sev_metrics_claims_only: dict[str, float] = {}
    if glm_sev_pred_claims_test is not None and claims_mask_test.any():
        sev_metrics_claims_only = compute_metrics(
            sev_test[claims_mask_test],
            glm_sev_pred_claims_test,
            cc_test[claims_mask_test],
        )

    glm_lift = compute_lift_curve(y_test, glm_freq_pred_test, w_test)
    xgb_lift = compute_lift_curve(y_test, xgb_pred_test, w_test)

    try:
        glm_diagnostics = compute_glm_diagnostics(glm_freq, y_train, glm_freq_pred_train, w_train)
    except (ValueError, np.linalg.LinAlgError):
        logger.exception("GLM diagnostics failed")
        glm_diagnostics = {}

    try:
        severity_analysis = compute_severity_analysis(sev_train, cc_train)
    except (ValueError, FloatingPointError):
        logger.exception("Severity distributional analysis failed")
        severity_analysis = {}

    return {
        # Fitted models
        "glm_results": glm_freq,
        "xgb_model": xgb_model,
        "glm_sev_results": glm_sev,
        "avg_severity": avg_severity,
        "paid_claim_share": paid_claim_share,
        # Held-out test splits (raw arrays for plotting + monitoring)
        "df_model": df_model,
        "X_test": X_glm_test,
        "X_test_xgb": X_xgb_test,
        "y_test": y_test,
        "w_test": w_test,
        "sev_train": sev_train,
        # Test-set predictions
        "glm_pred_test": glm_freq_pred_test,
        "xgb_pred_test": xgb_pred_test,
        # Metrics (test set only — train metrics removed as they were unused)
        "glm_metrics_test": glm_metrics_test,
        "xgb_metrics_test": xgb_metrics_test,
        "pp_metrics_glm": pp_metrics_glm,
        "pp_metrics_xgb": pp_metrics_xgb,
        "sev_metrics_claims_only": sev_metrics_claims_only,
        # Lift curves and diagnostics
        "glm_lift": glm_lift,
        "xgb_lift": xgb_lift,
        "glm_diagnostics": glm_diagnostics,
        "severity_analysis": severity_analysis,
    }
