"""Download the freMTPL2 datasets and persist them as Parquet snapshots.

Run this once after cloning. Subsequent application starts read from the
snapshot rather than hitting OpenML, which makes them fast and offline-friendly.
"""

from __future__ import annotations

import hashlib
import logging
import sys
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("snapshot_data")

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

DATASETS = [
    (41214, DATA_DIR / "freMTPL2freq.parquet"),
    (41215, DATA_DIR / "freMTPL2sev.parquet"),
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(dataset_id: int, target: Path) -> None:
    logger.info("Fetching OpenML dataset %s", dataset_id)
    frame: pd.DataFrame = fetch_openml(data_id=dataset_id, as_frame=True, parser="auto").frame
    frame.to_parquet(target, index=False)
    logger.info("Wrote %s (sha256=%s)", target, _sha256(target))


def main() -> int:
    for dataset_id, target in DATASETS:
        snapshot(dataset_id, target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
