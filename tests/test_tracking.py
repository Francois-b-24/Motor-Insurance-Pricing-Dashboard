"""Tests for the MLflow tracking helpers.

Only the pure helpers are exercised here — the functions that talk to MLflow
(`log_pipeline_run` and the `_log_*` run wrappers) are integration-tested by
running `scripts/train_and_persist.py`, not unit-tested, to avoid standing up a
tracking server in CI.
"""

from __future__ import annotations

from insuranalytics.tracking import _deviance, _pure_premium_summary


class _FakeGLM:
    def __init__(self, deviance: float) -> None:
        self.deviance = deviance


def test_deviance_reads_fitted_attribute() -> None:
    assert _deviance(_FakeGLM(123.5)) == 123.5


def test_deviance_none_when_model_missing() -> None:
    assert _deviance(None) is None


def test_deviance_none_when_attribute_absent() -> None:
    assert _deviance(object()) is None


def test_pure_premium_summary_extracts_known_keys() -> None:
    results = {
        "pp_metrics_glm": {"Gini": 0.21, "Mean Predicted": 1090.0, "Mean Actual": 782.0},
        "pp_metrics_xgb": {"Gini": 0.27, "Mean Predicted": 1098.0},
    }
    summary = _pure_premium_summary(results)
    assert summary["pp_glm_gini"] == 0.21
    assert summary["pp_xgb_gini"] == 0.27
    assert summary["pp_glm_mean_predicted"] == 1090.0
    assert summary["pp_xgb_mean_predicted"] == 1098.0
    assert summary["pp_mean_actual"] == 782.0


def test_pure_premium_summary_tolerates_missing_metrics() -> None:
    assert _pure_premium_summary({}) == {}
    partial = _pure_premium_summary({"pp_metrics_glm": {"Gini": 0.1}})
    assert partial == {"pp_glm_gini": 0.1}
