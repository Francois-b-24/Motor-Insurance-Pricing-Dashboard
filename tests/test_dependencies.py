"""Third-party integrations the app and the training script rely on."""

from __future__ import annotations

import mlflow
import pandas as pd

from insuranalytics.tracking import log_pipeline_run


def test_parquet_round_trip(tmp_path):
    """Snapshots are parquet files: pyarrow must work with the pinned NumPy."""
    frame = pd.DataFrame({"IDpol": [1, 2], "Area": ["A", "B"]})
    path = tmp_path / "snapshot.parquet"
    frame.to_parquet(path)
    pd.testing.assert_frame_equal(pd.read_parquet(path), frame)


def test_tracking_writes_to_a_local_directory(tmp_path):
    uri = (tmp_path / "mlruns").as_uri()
    run_id = log_pipeline_run({"pp_metrics_glm": {"Gini": 0.25}}, tracking_uri=uri)
    assert mlflow.get_run(run_id).data.metrics["pp_glm_gini"] == 0.25
