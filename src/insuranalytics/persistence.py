"""Model persistence — load trained artifacts instead of retraining on boot.

The Streamlit app calls :func:`load_or_train` at startup. If a manifest in
``artifacts/`` matches the current feature set, the cached models are
reused; otherwise a full training cycle runs and the new models are
persisted for next time.

The manifest binds three things together:

* the sorted list of feature column names (any encoding change invalidates
  the cache);
* the application version from ``pyproject.toml`` (a deploy bumps it);
* a UTC timestamp shown in the UI so the user knows model age.

This is intentionally lightweight — no MLflow, no DVC. The failure mode is
always "retrain", never "serve a stale model with mismatched columns".
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from insuranalytics.models import run_models

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
MANIFEST_PATH = ARTIFACTS_DIR / "manifest.json"
RESULTS_PATH = ARTIFACTS_DIR / "results.joblib"

# Bump this when the modeling pipeline changes shape in a way that
# `feature_hash` alone cannot detect (e.g. metric renamed, severity
# evaluation logic changed).
PIPELINE_VERSION = "0.3.0"


@dataclass(frozen=True)
class ModelManifest:
    """What we need to know to decide whether to reuse cached artifacts."""

    pipeline_version: str
    feature_hash: str
    n_features_glm: int
    n_features_xgb: int
    trained_at_utc: str

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> ModelManifest:
        return cls(**json.loads(text))


def _feature_hash(X_glm: pd.DataFrame, X_xgb: pd.DataFrame) -> str:
    """A short, stable hash of the column names of the two encodings."""
    payload = "|".join(sorted(X_glm.columns)) + "::" + "|".join(sorted(X_xgb.columns))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _build_manifest(X_glm: pd.DataFrame, X_xgb: pd.DataFrame) -> ModelManifest:
    return ModelManifest(
        pipeline_version=PIPELINE_VERSION,
        feature_hash=_feature_hash(X_glm, X_xgb),
        n_features_glm=int(X_glm.shape[1]),
        n_features_xgb=int(X_xgb.shape[1]),
        trained_at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def _manifest_matches(current: ModelManifest, stored: ModelManifest) -> bool:
    return (
        current.pipeline_version == stored.pipeline_version
        and current.feature_hash == stored.feature_hash
        and current.n_features_glm == stored.n_features_glm
        and current.n_features_xgb == stored.n_features_xgb
    )


def _load_cached(expected: ModelManifest) -> tuple[dict[str, Any], ModelManifest] | None:
    """Return (results, manifest) if cache hits, else None."""
    if not MANIFEST_PATH.exists() or not RESULTS_PATH.exists():
        return None
    try:
        stored = ModelManifest.from_json(MANIFEST_PATH.read_text("utf-8"))
    except (json.JSONDecodeError, TypeError, ValueError):
        logger.warning("Cannot parse %s — will retrain", MANIFEST_PATH)
        return None
    if not _manifest_matches(expected, stored):
        logger.info(
            "Manifest mismatch (stored feature_hash=%s, current=%s) — retraining",
            stored.feature_hash,
            expected.feature_hash,
        )
        return None
    try:
        results = joblib.load(RESULTS_PATH)
    except (OSError, EOFError, ValueError):
        logger.exception("Cannot load %s — will retrain", RESULTS_PATH)
        return None
    return results, stored


def _persist(results: dict[str, Any], manifest: ModelManifest) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(results, RESULTS_PATH, compress=3)
    MANIFEST_PATH.write_text(manifest.to_json(), encoding="utf-8")
    logger.info("Persisted models to %s (feature_hash=%s)", ARTIFACTS_DIR, manifest.feature_hash)


def load_or_train(
    X_glm: pd.DataFrame,
    X_xgb: pd.DataFrame,
    y,
    w,
    claim_count,
    df_model: pd.DataFrame,
    *,
    force_retrain: bool = False,
) -> tuple[dict[str, Any], ModelManifest]:
    """Return ``(results, manifest)``.

    * If ``artifacts/results.joblib`` + ``artifacts/manifest.json`` exist
      and the manifest matches the current features, those are returned.
    * Otherwise the full pipeline runs and the new artifacts overwrite the
      old ones.

    Set ``force_retrain=True`` to bypass the cache (used by a future "rebuild
    models" button or scheduled job).
    """
    expected = _build_manifest(X_glm, X_xgb)

    if not force_retrain:
        cached = _load_cached(expected)
        if cached is not None:
            results, stored = cached
            logger.info(
                "Loaded models from cache (trained_at_utc=%s)",
                stored.trained_at_utc,
            )
            return results, stored

    logger.info("Training models (this can take ~20s on the full sample)...")
    results = run_models(X_glm, X_xgb, y, w, claim_count, df_model)
    _persist(results, expected)
    return results, expected
