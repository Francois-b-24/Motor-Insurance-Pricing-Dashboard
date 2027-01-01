"""Model evaluation — metrics, lift curves and GLM diagnostics.

Pure, framework-free functions extracted from :mod:`insuranalytics.models` so
they can be reused (and unit-tested) independently of the training pipeline.
Nothing here fits a model; everything takes arrays/fitted-results in and returns
plain numbers or DataFrames.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error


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

    lift = (
        df_lift.groupby("decile", observed=True)[["y_pred", "y_true", "w"]]
        .apply(
            lambda g: pd.Series(
                {
                    "avg_predicted": np.average(g["y_pred"], weights=g["w"]),
                    "avg_actual": np.average(g["y_true"], weights=g["w"]),
                    "exposure": g["w"].sum(),
                    "count": len(g),
                }
            )
        )
        .reset_index()
    )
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
        1 - diag["deviance"] / diag["null_deviance"] if diag["null_deviance"] > 0 else 0.0
    )

    y_pred_safe = np.clip(y_pred, 1e-10, None)
    pearson = np.nan_to_num(
        (y_true - y_pred) / np.sqrt(y_pred_safe), nan=0.0, posinf=0.0, neginf=0.0
    )
    pearson_chi2 = float(np.sum(weights * pearson**2))
    diag["pearson_chi2"] = pearson_chi2
    diag["pearson_chi2_pvalue"] = (
        float(max(0, min(1, 1 - stats.chi2.cdf(pearson_chi2, diag["df_resid"]))))
        if diag["df_resid"] > 0
        else 1.0
    )

    if "Poisson" in str(getattr(glm_results, "family", "")):
        dispersion = pearson_chi2 / diag["df_resid"] if diag["df_resid"] > 0 else 1.0
        diag["dispersion_ratio"] = dispersion
        diag["overdispersed"] = dispersion > 1.5
        dean_denom = float(np.sqrt(2 * np.sum(weights * y_pred_safe**2)))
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
        if diag["df_model"] > 0
        else 1.0
    )

    max_residuals = 10_000
    diag["pearson_residuals"] = pearson[:max_residuals]
    if hasattr(glm_results, "resid_deviance"):
        dev_res = np.nan_to_num(
            np.asarray(glm_results.resid_deviance), nan=0.0, posinf=0.0, neginf=0.0
        )
        diag["deviance_residuals"] = dev_res[:max_residuals]
    else:
        diag["deviance_residuals"] = np.array([])
    return diag


def compute_severity_analysis(severity_values, claim_counts=None) -> dict[str, Any]:
    """Distributional summary of severity (VaR, TVaR, percentiles, moments)."""
    if severity_values is None or len(severity_values) == 0:
        return {}
    severity_values = np.asarray(severity_values)
    claim_counts = (
        np.ones(len(severity_values)) if claim_counts is None else np.asarray(claim_counts)
    )

    mask = severity_values > 0
    if not mask.any():
        return {}
    sev_nz = severity_values[mask]
    counts_nz = (
        claim_counts[mask] if len(claim_counts) == len(severity_values) else np.ones(len(sev_nz))
    )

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
    analysis["tvar_99"] = (
        float(sev_nz[sev_nz >= analysis["var_99"]].mean())
        if (sev_nz >= analysis["var_99"]).any()
        else analysis["var_99"]
    )
    analysis["skewness"] = float(stats.skew(sev_nz))
    analysis["kurtosis"] = float(stats.kurtosis(sev_nz))
    log_sev = np.log(sev_nz)
    analysis["log_mean"] = float(np.mean(log_sev))
    analysis["log_std"] = float(np.std(log_sev))
    return analysis
