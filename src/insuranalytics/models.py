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
* Pure Premium = predicted frequency × predicted severity, both expressed in
  per-policy terms.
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
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    PerfectSeparationError,
)
from xgboost import XGBRegressor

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
# Metrics
# ---------------------------------------------------------------------------

def gini_coefficient(y_true, y_pred, weights=None) -> float:
    """Normalised (Lorenz-curve) Gini coefficient.

    Returns 1 for a perfect ranker, 0 for random. Implementation uses
    exposure-weighted cumulative shares.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    weights = np.ones(len(y_true)) if weights is None else np.asarray(weights)

    order = np.argsort(y_pred)
    cum_w = np.cumsum(weights[order])
    cum_loss = np.cumsum(y_true[order] * weights[order])

    total_w = cum_w[-1]
    total_loss = cum_loss[-1]
    if total_loss <= 0 or total_w <= 0:
        return 0.0

    lorenz = cum_loss / total_loss
    cum_pop = cum_w / total_w
    gini_raw = float(np.sum((lorenz[:-1] + lorenz[1:]) * np.diff(cum_pop)) - 1)

    order_perfect = np.argsort(y_true)
    cum_w_p = np.cumsum(weights[order_perfect])
    cum_loss_p = np.cumsum(y_true[order_perfect] * weights[order_perfect])
    lorenz_p = cum_loss_p / total_loss
    cum_pop_p = cum_w_p / total_w
    gini_perfect = float(np.sum((lorenz_p[:-1] + lorenz_p[1:]) * np.diff(cum_pop_p)) - 1)

    if gini_perfect == 0:
        return 0.0
    return gini_raw / gini_perfect


def compute_lift_curve(y_true, y_pred, weights=None, n_bins: int = 10) -> pd.DataFrame:
    """Average actual vs predicted by predicted-decile (exposure-weighted)."""
    weights = np.ones(len(y_true)) if weights is None else weights
    df_lift = pd.DataFrame({"y_true": y_true, "y_pred": y_pred, "w": weights})
    df_lift["decile"] = pd.qcut(df_lift["y_pred"], q=n_bins, labels=False, duplicates="drop")

    lift = df_lift.groupby("decile", observed=True)[["y_pred", "y_true", "w"]].apply(
        lambda g: pd.Series({
            "avg_predicted": np.average(g["y_pred"], weights=g["w"]),
            "avg_actual": np.average(g["y_true"], weights=g["w"]),
            "exposure": g["w"].sum(),
            "count": len(g),
        })
    ).reset_index()
    lift = lift.sort_values("avg_predicted")
    lift["decile_label"] = [f"D{i + 1}" for i in range(len(lift))]
    return lift


def compute_metrics(y_true, y_pred, weights=None) -> dict[str, float]:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred, sample_weight=weights))),
        "MAE": float(mean_absolute_error(y_true, y_pred, sample_weight=weights)),
        "Gini": gini_coefficient(y_true, y_pred, weights),
        "Mean Predicted": float(np.average(y_pred, weights=weights)),
        "Mean Actual": float(np.average(y_true, weights=weights)),
    }


# ---------------------------------------------------------------------------
# Frequency models
# ---------------------------------------------------------------------------

def train_glm_frequency(
    X_train: pd.DataFrame,
    claim_count_train: np.ndarray,
    exposure_train: np.ndarray,
    X_test: pd.DataFrame,
    exposure_test: np.ndarray,
):
    """Fit a Poisson GLM on claim counts with ``offset = log(Exposure)``.

    Returns the fitted result object and **per-policy** predicted frequencies
    on train and test sets (the model's mean is ``exposure × frequency``; we
    divide back out to obtain per-policy frequency for downstream pricing).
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
        base_margin=offset_train,
        verbose=False,
    )
    pred_train_counts = np.clip(model.predict(X_train, base_margin=offset_train), 0, None)
    pred_test_counts = np.clip(model.predict(X_test, base_margin=offset_test), 0, None)
    pred_train = pred_train_counts / np.clip(exposure_train, 1e-6, None)
    pred_test = pred_test_counts / np.clip(exposure_test, 1e-6, None)
    return model, pred_train, pred_test


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def compute_glm_diagnostics(glm_results, y_true, y_pred, weights=None) -> dict[str, Any]:
    """Statistical diagnostics for a fitted Poisson GLM.

    Returns an empty dict only if the inputs are degenerate (empty arrays).
    All numeric exceptions are now surfaced through logging rather than
    swallowed silently.
    """
    if glm_results is None or y_true is None or y_pred is None:
        return {}
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.size == 0 or y_pred.size == 0:
        return {}
    weights = np.ones(len(y_true)) if weights is None else np.asarray(weights)

    diag: dict[str, Any] = {
        "deviance": float(glm_results.deviance),
        "null_deviance": float(glm_results.null_deviance),
        "df_resid": int(glm_results.df_resid),
        "df_model": int(glm_results.df_model),
        "aic": float(glm_results.aic),
        "bic": float(glm_results.bic),
    }
    diag["pseudo_r2"] = (
        1 - diag["deviance"] / diag["null_deviance"]
        if diag["null_deviance"] > 0 else 0.0
    )

    y_pred_safe = np.clip(y_pred, 1e-10, None)
    pearson = np.nan_to_num((y_true - y_pred) / np.sqrt(y_pred_safe), nan=0.0, posinf=0.0, neginf=0.0)
    pearson_chi2 = float(np.sum(weights * pearson ** 2))
    diag["pearson_chi2"] = pearson_chi2
    diag["pearson_chi2_pvalue"] = (
        float(max(0, min(1, 1 - stats.chi2.cdf(pearson_chi2, diag["df_resid"]))))
        if diag["df_resid"] > 0 else 1.0
    )

    if "Poisson" in str(getattr(glm_results, "family", "")):
        dispersion = pearson_chi2 / diag["df_resid"] if diag["df_resid"] > 0 else 1.0
        diag["dispersion_ratio"] = dispersion
        diag["overdispersed"] = dispersion > 1.5
        dean_denom = float(np.sqrt(2 * np.sum(weights * y_pred_safe ** 2)))
        if dean_denom > 0:
            dean_stat = float(np.sum(weights * ((y_true - y_pred) ** 2 - y_true)) / dean_denom)
            diag["dean_statistic"] = dean_stat
            diag["dean_pvalue"] = float(max(0, min(1, 2 * (1 - stats.norm.cdf(abs(dean_stat))))))
        else:
            diag["dean_statistic"] = 0.0
            diag["dean_pvalue"] = 1.0

    lr_stat = float(diag["null_deviance"] - diag["deviance"])
    diag["lr_statistic"] = lr_stat
    diag["lr_pvalue"] = (
        float(max(0, min(1, 1 - stats.chi2.cdf(lr_stat, diag["df_model"]))))
        if diag["df_model"] > 0 else 1.0
    )

    max_residuals = 10_000
    diag["pearson_residuals"] = pearson[:max_residuals]
    if hasattr(glm_results, "resid_deviance"):
        dev_res = np.nan_to_num(np.asarray(glm_results.resid_deviance), nan=0.0, posinf=0.0, neginf=0.0)
        diag["deviance_residuals"] = dev_res[:max_residuals]
    else:
        diag["deviance_residuals"] = np.array([])
    return diag


def compute_severity_analysis(severity_values, claim_counts=None) -> dict[str, Any]:
    """Distributional summary of severity (VaR, TVaR, percentiles, moments)."""
    if severity_values is None or len(severity_values) == 0:
        return {}
    severity_values = np.asarray(severity_values)
    claim_counts = np.ones(len(severity_values)) if claim_counts is None else np.asarray(claim_counts)

    mask = severity_values > 0
    if not mask.any():
        return {}
    sev_nz = severity_values[mask]
    counts_nz = claim_counts[mask] if len(claim_counts) == len(severity_values) else np.ones(len(sev_nz))

    mean = float(np.average(sev_nz, weights=counts_nz))
    std = float(np.sqrt(np.average((sev_nz - mean) ** 2, weights=counts_nz)))
    analysis: dict[str, Any] = {
        "mean": mean,
        "median": float(np.median(sev_nz)),
        "std": std,
        "cv": std / mean if mean > 0 else 0.0,
    }
    for p in (50, 75, 90, 95, 99, 99.5, 99.9):
        analysis[f"p{p}"] = float(np.percentile(sev_nz, p))
    analysis["var_95"] = analysis["p95"]
    analysis["var_99"] = analysis["p99"]
    analysis["tvar_95"] = float(sev_nz[sev_nz >= analysis["var_95"]].mean())
    analysis["tvar_99"] = float(sev_nz[sev_nz >= analysis["var_99"]].mean()) if (sev_nz >= analysis["var_99"]).any() else analysis["var_99"]
    analysis["skewness"] = float(stats.skew(sev_nz))
    analysis["kurtosis"] = float(stats.kurtosis(sev_nz))
    log_sev = np.log(sev_nz)
    analysis["log_mean"] = float(np.mean(log_sev))
    analysis["log_std"] = float(np.std(log_sev))
    return analysis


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
    * Pure premium = frequency × severity, evaluated on the test set.
    """
    if df_model is None:
        severity = np.zeros(len(y))
        pure_premium = np.zeros(len(y))
    else:
        severity = df_model["Severity"].to_numpy()
        pure_premium = df_model["PurePremium"].to_numpy()

    (X_glm_train, X_glm_test,
     X_xgb_train, X_xgb_test,
     y_train, y_test,
     w_train, w_test,
     cc_train, cc_test,
     sev_train, sev_test,
     _pp_train, pp_test) = train_test_split(
        X_glm, X_xgb, y, w, claim_count, severity, pure_premium,
        test_size=0.25, random_state=42,
    )

    # --- Frequency ---------------------------------------------------------
    glm_freq, glm_freq_pred_train, glm_freq_pred_test = train_glm_frequency(
        X_glm_train, cc_train, w_train, X_glm_test, w_test,
    )
    xgb_model, _xgb_pred_train, xgb_pred_test = train_xgboost(
        X_xgb_train, cc_train, w_train, X_xgb_test, w_test,
    )

    # --- Severity (claims only) -------------------------------------------
    claims_mask_train = (cc_train > 0) & (sev_train > 0)
    claims_mask_test = (cc_test > 0) & (sev_test > 0)
    avg_severity = float(np.mean(sev_train[claims_mask_train])) if claims_mask_train.any() else 1500.0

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
    glm_pp_pred_test = glm_freq_pred_test * glm_sev_pred_all_test
    xgb_pp_pred_test = xgb_pred_test * glm_sev_pred_all_test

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
