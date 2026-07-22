"""Train and persist the production models, and log the run to MLflow.

Writes ``artifacts/results.joblib`` and ``artifacts/manifest.json``. The
Streamlit app reads these files on boot via
:func:`insuranalytics.persistence.load_or_train` and skips training entirely
when the manifest matches the current features.

The same training results are logged to MLflow as a nested ``pricing`` run
(frequency + severity children) under the local ``mlruns/`` directory. Disable
tracking with ``--no-mlflow`` or by setting ``MLFLOW_DISABLE=1``.

Run after any change that affects the feature set or the modeling pipeline:

    python scripts/train_and_persist.py
    python scripts/train_and_persist.py --no-mlflow
"""

from __future__ import annotations

import argparse
import logging
import os
import sys

from insuranalytics.data_loader import get_modeling_data, load_data
from insuranalytics.persistence import load_or_train

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_and_persist")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Skip MLflow experiment tracking (still trains + persists).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    track = not args.no_mlflow and os.environ.get("MLFLOW_DISABLE") != "1"

    logger.info("Loading data...")
    df = load_data()
    X_glm, X_xgb, y, w, cc, df_model = get_modeling_data(df)

    logger.info("Training & persisting models (force_retrain=True)...")
    results, manifest = load_or_train(X_glm, X_xgb, y, w, cc, df_model, force_retrain=True)
    logger.info("Done — manifest=%s", manifest.to_json())

    if track:
        # Imported lazily so training/persistence never hard-depends on MLflow.
        from insuranalytics.models import _load_xgb_params
        from insuranalytics.tracking import log_pipeline_run

        run_id = log_pipeline_run(
            results,
            xgb_params=_load_xgb_params(),
            feature_hash=manifest.feature_hash,
            n_features_glm=manifest.n_features_glm,
            n_features_xgb=manifest.n_features_xgb,
        )
        logger.info("MLflow pricing run logged: %s", run_id)
    else:
        logger.info("MLflow tracking disabled (--no-mlflow / MLFLOW_DISABLE=1)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
