"""Compare MLflow pricing runs from the local ``mlruns/`` store.

Prints a compact table of the parent ``pricing`` runs (most recent first) with
their key aggregate metrics, so you can eyeball how the pure-premium model
evolved across training runs.

    python scripts/compare_runs.py
    python scripts/compare_runs.py --limit 5

To explore interactively instead, launch the MLflow UI:

    mlflow ui --backend-store-uri mlruns
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import mlflow

# MLflow 3 refuses local directories such as ``mlruns/`` unless told otherwise.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACKING_DIR = REPO_ROOT / "mlruns"
EXPERIMENT_NAME = "motor-insurance-pricing"

# Aggregate metrics logged on the parent run (see insuranalytics.tracking).
PARENT_METRICS = [
    "pp_glm_gini",
    "pp_xgb_gini",
    "pp_glm_mean_predicted",
    "pp_xgb_mean_predicted",
    "pp_mean_actual",
]


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=10, help="Max runs to show.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    uri = os.environ.get("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_DIR.as_uri()
    mlflow.set_tracking_uri(uri)

    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        print(f"No experiment '{EXPERIMENT_NAME}' found at {uri}.")
        print("Run `python scripts/train_and_persist.py` first.")
        return 1

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="tags.pipeline = 'pricing'",
        order_by=["start_time DESC"],
        max_results=args.limit,
    )
    if runs.empty:
        print("No 'pricing' runs logged yet.")
        return 1

    cols = ["run_id", "start_time"] + [
        f"metrics.{m}" for m in PARENT_METRICS if f"metrics.{m}" in runs.columns
    ]
    view = runs[cols].copy()
    view["run_id"] = view["run_id"].str.slice(0, 8)
    view.columns = [c.replace("metrics.", "") for c in view.columns]

    with pd_display_options():
        print(f"\nPricing runs @ {uri}\n")
        print(view.to_string(index=False))
    return 0


class pd_display_options:  # noqa: N801 - context manager helper
    """Widen pandas output for the comparison table."""

    def __enter__(self):
        import pandas as pd

        self._ctx = pd.option_context(
            "display.max_columns",
            None,
            "display.width",
            200,
            "display.float_format",
            "{:.4f}".format,
        )
        self._ctx.__enter__()
        return self

    def __exit__(self, *exc):
        self._ctx.__exit__(*exc)
        return False


if __name__ == "__main__":
    sys.exit(main())
