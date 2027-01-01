"""MLflow experiment tracking for the pricing pipeline.

Given the dict returned by :func:`insuranalytics.models.run_models`, this module
logs a nested MLflow run structure::

    pricing                     (parent run)
    ├── frequency               (Poisson GLM + XGBoost frequency metrics)
    └── severity                (Gamma GLM severity metrics)

The parent run carries the aggregate pure-premium metrics that tie the two
sub-models together. Runs are stored in a local ``mlruns/`` directory by
default (override with the ``MLFLOW_TRACKING_URI`` env var).

Kept deliberately separate from :mod:`insuranalytics.models` so that the modeling
pipeline has no hard dependency on MLflow: training still works (and the
Streamlit app still boots) if MLflow is not installed. Only the training script
imports this module.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import mlflow
import mlflow.statsmodels
import mlflow.xgboost
import numpy as np

logger = logging.getLogger(__name__)

# MLflow 3 refuses local directories such as ``mlruns/`` unless told otherwise.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRACKING_DIR = REPO_ROOT / "mlruns"
EXPERIMENT_NAME = "motor-insurance-pricing"


def _deviance(fitted_glm: Any) -> float | None:
    """Best-effort extraction of a statsmodels GLM deviance."""
    if fitted_glm is None:
        return None
    dev = getattr(fitted_glm, "deviance", None)
    return float(dev) if dev is not None else None


def _log_fitted_model(model: Any, artifact_path: str, *, flavor: str) -> None:
    """Log a fitted model under its MLflow flavor, tolerating logging failures.

    Model logging touches serialization + optional signature inference and can
    raise on edge cases; a failure here must not abort the training run, so we
    log and continue.
    """
    if model is None:
        return
    try:
        if flavor == "statsmodels":
            mlflow.statsmodels.log_model(model, artifact_path)
        elif flavor == "xgboost":
            # Log the underlying Booster rather than the sklearn XGBRegressor
            # wrapper: mlflow.xgboost.save_model on the wrapper trips a known
            # `_estimator_type undefined` error, whereas the raw Booster is
            # serialized cleanly.
            booster = model.get_booster() if hasattr(model, "get_booster") else model
            mlflow.xgboost.log_model(booster, artifact_path)
        else:  # pragma: no cover - defensive
            logger.warning("Unknown MLflow flavor %s — skipping model log", flavor)
    except (OSError, ValueError, TypeError, AttributeError, ImportError):
        logger.exception("Could not log %s model to MLflow — continuing", artifact_path)


def _log_metrics(metrics: dict[str, float], prefix: str) -> None:
    """Log a metrics dict under a ``prefix`` (skips non-finite values)."""
    for name, value in metrics.items():
        try:
            fval = float(value)
        except (TypeError, ValueError):
            continue
        if np.isfinite(fval):
            mlflow.log_metric(f"{prefix}_{name.lower().replace(' ', '_')}", fval)


def _log_frequency(results: dict[str, Any], xgb_params: dict[str, Any]) -> None:
    """Child run: frequency models (Poisson GLM + XGBoost)."""
    with mlflow.start_run(run_name="frequency", nested=True):
        mlflow.set_tag("model_family", "frequency")
        mlflow.log_param("glm_family", "Poisson")
        mlflow.log_param("glm_link", "log")
        mlflow.log_param("glm_offset", "log(Exposure)")
        for k, v in xgb_params.items():
            mlflow.log_param(f"xgb_{k}", v)

        diag = results.get("glm_diagnostics") or {}
        if "deviance" in diag:
            mlflow.log_metric("glm_poisson_deviance", float(diag["deviance"]))
        if "pseudo_r2" in diag:
            mlflow.log_metric("glm_pseudo_r2", float(diag["pseudo_r2"]))
        if "dispersion_ratio" in diag:
            mlflow.log_metric("glm_dispersion_ratio", float(diag["dispersion_ratio"]))
        # Fallback deviance straight off the fitted object.
        dev = _deviance(results.get("glm_results"))
        if dev is not None and "deviance" not in diag:
            mlflow.log_metric("glm_poisson_deviance", dev)

        _log_metrics(results.get("glm_metrics_test") or {}, "glm")
        _log_metrics(results.get("xgb_metrics_test") or {}, "xgb")

        _log_fitted_model(results.get("glm_results"), "glm_frequency", flavor="statsmodels")
        _log_fitted_model(results.get("xgb_model"), "xgb_frequency", flavor="xgboost")


def _log_severity(results: dict[str, Any]) -> None:
    """Child run: severity model (Gamma GLM, claims only)."""
    with mlflow.start_run(run_name="severity", nested=True):
        mlflow.set_tag("model_family", "severity")
        mlflow.log_param("glm_family", "Gamma")
        mlflow.log_param("glm_link", "log")
        mlflow.log_param("fitted_on", "claims_only")

        dev = _deviance(results.get("glm_sev_results"))
        if dev is not None:
            mlflow.log_metric("glm_gamma_deviance", dev)
        mlflow.log_metric("avg_severity", float(results.get("avg_severity", 0.0)))

        # Gini/RMSE evaluated on the claims-only subset (the honest severity
        # metric — evaluating over non-claim rows inflates it).
        _log_metrics(results.get("sev_metrics_claims_only") or {}, "sev")

        _log_fitted_model(results.get("glm_sev_results"), "glm_severity", flavor="statsmodels")


def _pure_premium_summary(results: dict[str, Any]) -> dict[str, float]:
    """Aggregate pure-premium metrics for the parent run."""
    summary: dict[str, float] = {}
    pp_glm = results.get("pp_metrics_glm") or {}
    pp_xgb = results.get("pp_metrics_xgb") or {}
    if "Gini" in pp_glm:
        summary["pp_glm_gini"] = float(pp_glm["Gini"])
    if "Mean Predicted" in pp_glm:
        summary["pp_glm_mean_predicted"] = float(pp_glm["Mean Predicted"])
    if "Mean Actual" in pp_glm:
        summary["pp_mean_actual"] = float(pp_glm["Mean Actual"])
    if "Gini" in pp_xgb:
        summary["pp_xgb_gini"] = float(pp_xgb["Gini"])
    if "Mean Predicted" in pp_xgb:
        summary["pp_xgb_mean_predicted"] = float(pp_xgb["Mean Predicted"])
    return summary


def log_pipeline_run(
    results: dict[str, Any],
    *,
    xgb_params: dict[str, Any] | None = None,
    feature_hash: str | None = None,
    n_features_glm: int | None = None,
    n_features_xgb: int | None = None,
    tracking_uri: str | None = None,
) -> str:
    """Log a full pricing run (parent + frequency/severity children) to MLflow.

    Returns the parent run id. ``tracking_uri`` defaults to the local
    ``mlruns/`` directory (or ``MLFLOW_TRACKING_URI`` if set in the env).
    """
    uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_DIR.as_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT_NAME)

    xgb_params = xgb_params or {}

    with mlflow.start_run(run_name="pricing") as parent:
        mlflow.set_tag("pipeline", "pricing")
        mlflow.set_tag("dataset", "freMTPL2")
        if feature_hash is not None:
            mlflow.log_param("feature_hash", feature_hash)
        if n_features_glm is not None:
            mlflow.log_param("n_features_glm", n_features_glm)
        if n_features_xgb is not None:
            mlflow.log_param("n_features_xgb", n_features_xgb)

        for name, value in _pure_premium_summary(results).items():
            mlflow.log_metric(name, value)

        _log_frequency(results, xgb_params)
        _log_severity(results)

        logger.info("Logged MLflow pricing run %s to %s", parent.info.run_id, uri)
        return parent.info.run_id
