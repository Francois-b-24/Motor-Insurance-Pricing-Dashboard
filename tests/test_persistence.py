"""Tests for src.persistence — cache hit/miss logic."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from insuranalytics import persistence
from insuranalytics.persistence import (
    PIPELINE_VERSION,
    ModelManifest,
    _feature_hash,
    load_or_train,
)


@pytest.fixture
def patched_artifacts(tmp_path, monkeypatch):
    """Redirect persistence to a temp directory and stub out training."""
    monkeypatch.setattr(persistence, "ARTIFACTS_DIR", tmp_path)
    monkeypatch.setattr(persistence, "MANIFEST_PATH", tmp_path / "manifest.json")
    monkeypatch.setattr(persistence, "RESULTS_PATH", tmp_path / "results.joblib")

    train_calls = {"count": 0}

    def fake_run_models(*_args, **_kwargs):
        train_calls["count"] += 1
        return {"glm_results": "stub", "trained": True}

    monkeypatch.setattr(persistence, "run_models", fake_run_models)
    return tmp_path, train_calls


def _make_inputs():
    X_glm = pd.DataFrame({"a": [0.0], "b": [0.0]})
    X_xgb = pd.DataFrame({"a": [0.0], "b": [0.0], "c": [0.0]})
    df_model = pd.DataFrame(
        {
            "Severity": [0.0],
            "TotalClaimAmount": [0.0],
            "PurePremium": [0.0],
        }
    )
    return X_glm, X_xgb, [0.0], [1.0], [0], df_model


def test_first_call_trains_and_persists(patched_artifacts):
    tmp_path, train_calls = patched_artifacts
    X_glm, X_xgb, y, w, cc, df_model = _make_inputs()

    results, manifest = load_or_train(X_glm, X_xgb, y, w, cc, df_model)

    assert train_calls["count"] == 1
    assert results["trained"] is True
    assert (tmp_path / "results.joblib").exists()
    assert (tmp_path / "manifest.json").exists()
    stored = json.loads((tmp_path / "manifest.json").read_text())
    assert stored["pipeline_version"] == PIPELINE_VERSION
    assert stored["n_features_glm"] == 2
    assert stored["n_features_xgb"] == 3
    assert manifest.feature_hash == _feature_hash(X_glm, X_xgb)


def test_second_call_uses_cache(patched_artifacts):
    _, train_calls = patched_artifacts
    inputs = _make_inputs()

    load_or_train(*inputs)
    load_or_train(*inputs)  # should hit cache

    assert train_calls["count"] == 1


def test_force_retrain_bypasses_cache(patched_artifacts):
    _, train_calls = patched_artifacts
    inputs = _make_inputs()

    load_or_train(*inputs)
    load_or_train(*inputs, force_retrain=True)

    assert train_calls["count"] == 2


def test_feature_hash_change_invalidates_cache(patched_artifacts):
    _, train_calls = patched_artifacts
    X_glm, X_xgb, y, w, cc, df_model = _make_inputs()

    load_or_train(X_glm, X_xgb, y, w, cc, df_model)

    # Add a new feature → hash changes → must retrain.
    X_glm2 = X_glm.assign(new_feature=0.0)
    load_or_train(X_glm2, X_xgb, y, w, cc, df_model)

    assert train_calls["count"] == 2


def test_corrupt_manifest_falls_back_to_retrain(patched_artifacts):
    tmp_path, train_calls = patched_artifacts
    inputs = _make_inputs()
    load_or_train(*inputs)

    (tmp_path / "manifest.json").write_text("not-json", encoding="utf-8")
    load_or_train(*inputs)

    assert train_calls["count"] == 2


def test_manifest_roundtrip():
    manifest = ModelManifest(
        pipeline_version="0.2.0",
        feature_hash="abc123",
        n_features_glm=10,
        n_features_xgb=12,
        trained_at_utc="2026-05-18T10:00:00+00:00",
    )
    assert ModelManifest.from_json(manifest.to_json()) == manifest
