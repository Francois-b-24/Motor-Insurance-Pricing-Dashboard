"""Train and persist the production models.

Writes ``artifacts/results.joblib`` and ``artifacts/manifest.json``. The
Streamlit app reads these files on boot via :func:`src.persistence.load_or_train`
and skips training entirely when the manifest matches the current features.

Run after any change that affects the feature set or the modeling pipeline:

    python scripts/train_and_persist.py
"""

from __future__ import annotations

import logging
import sys

from insuranalytics.data_loader import get_modeling_data, load_data
from insuranalytics.persistence import load_or_train

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_and_persist")


def main() -> int:
    logger.info("Loading data...")
    df = load_data()
    X_glm, X_xgb, y, w, cc, df_model = get_modeling_data(df)

    logger.info("Training & persisting models (force_retrain=True)...")
    _, manifest = load_or_train(X_glm, X_xgb, y, w, cc, df_model, force_retrain=True)
    logger.info("Done — manifest=%s", manifest.to_json())
    return 0


if __name__ == "__main__":
    sys.exit(main())
