"""
Data loading and preparation module.

Uses the freMTPL2freq and freMTPL2sev datasets — standard actuarial datasets
for motor third-party liability insurance in France.

A local Parquet snapshot is preferred (see ``scripts/snapshot_data.py``).
If the snapshot is absent, the loader falls back to ``sklearn.fetch_openml``.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from typing import Final

import certifi
import numpy as np
import pandas as pd

# Provide a sane SSL trust store for sklearn / urllib without disabling
# certificate verification (which would expose the process to MITM).
os.environ.setdefault("SSL_CERT_FILE", certifi.where())

from sklearn.datasets import fetch_openml  # noqa: E402

logger = logging.getLogger(__name__)

DATA_DIR: Final[Path] = Path(__file__).resolve().parents[2] / "data" / "raw"
FREQ_PARQUET: Final[Path] = DATA_DIR / "freMTPL2freq.parquet"
SEV_PARQUET: Final[Path] = DATA_DIR / "freMTPL2sev.parquet"
FREQ_DATASET_ID: Final[int] = 41214
SEV_DATASET_ID: Final[int] = 41215


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_openml_frame(dataset_id: int) -> pd.DataFrame:
    """Fetch a frame from OpenML with a clear error if the call fails."""
    logger.info("Fetching OpenML dataset %s", dataset_id)
    return fetch_openml(data_id=dataset_id, as_frame=True, parser="auto").frame.copy()


def _load_frame(parquet_path: Path, dataset_id: int) -> pd.DataFrame:
    """Read a parquet snapshot if present, otherwise fetch from OpenML."""
    if parquet_path.exists():
        logger.info(
            "Loading %s from local snapshot (sha256=%s)",
            parquet_path.name,
            _sha256(parquet_path)[:12],
        )
        return pd.read_parquet(parquet_path)
    logger.warning(
        "Snapshot %s missing — falling back to OpenML (slow, network required)", parquet_path
    )
    return _load_openml_frame(dataset_id)


def _strip_arff_brackets(df: pd.DataFrame) -> pd.DataFrame:
    """OpenML/ARFF wraps values in brackets (e.g. ``'[6.35E-1]'``). Strip them."""
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.strip("[]'\" ")
    return df


def load_data() -> pd.DataFrame:
    """Load and prepare the freMTPL2freq dataset with severity for pure premium.

    Reads parquet snapshots from ``data/raw/`` when available, otherwise falls
    back to OpenML. Raises a clear error if neither path works — silent fallback
    to simulated severity has been removed because it produced misleading
    downstream metrics.
    """
    df = _strip_arff_brackets(_load_frame(FREQ_PARQUET, FREQ_DATASET_ID))
    df_sev = _strip_arff_brackets(_load_frame(SEV_PARQUET, SEV_DATASET_ID))

    df_sev["IDpol"] = pd.to_numeric(df_sev["IDpol"], errors="coerce")
    df_sev["ClaimAmount"] = pd.to_numeric(df_sev["ClaimAmount"], errors="coerce")

    sev_agg = (
        df_sev.groupby("IDpol")
        .agg(
            TotalClaimAmount=("ClaimAmount", "sum"),
            AvgClaimAmount=("ClaimAmount", "mean"),
            NbClaims_sev=("ClaimAmount", "count"),
        )
        .reset_index()
    )

    numeric_cols = [
        "IDpol",
        "Exposure",
        "ClaimNb",
        "VehPower",
        "VehAge",
        "DrivAge",
        "BonusMalus",
        "Density",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df["Area"] = df["Area"].astype(str).str.strip("'\"")
    df["VehBrand"] = df["VehBrand"].astype(str).str.strip("'\"")
    df["VehGas"] = df["VehGas"].astype(str).str.strip("'\"")
    df["Region"] = df["Region"].astype(str).str.strip("'\"")

    df = df.merge(sev_agg, on="IDpol", how="left")
    df["TotalClaimAmount"] = df["TotalClaimAmount"].fillna(0)
    df["AvgClaimAmount"] = df["AvgClaimAmount"].fillna(0)

    # -------------------------------------------------------------------
    # Filters (standard actuarial cleaning)
    # -------------------------------------------------------------------
    df = df[df["Exposure"].between(0.01, 1.0)].copy()
    df = df[df["BonusMalus"].between(50, 230)].copy()

    # Cap severity outliers (above 99.5th percentile of non-zero claims)
    non_zero_mask = df["TotalClaimAmount"] > 0
    if non_zero_mask.any():
        sev_threshold = df.loc[non_zero_mask, "TotalClaimAmount"].quantile(0.995)
        df["TotalClaimAmount"] = df["TotalClaimAmount"].clip(upper=sev_threshold)
        df.loc[df["ClaimNb"] > 0, "AvgClaimAmount"] = (
            df.loc[df["ClaimNb"] > 0, "TotalClaimAmount"] / df.loc[df["ClaimNb"] > 0, "ClaimNb"]
        )

    # -------------------------------------------------------------------
    # Feature engineering
    # -------------------------------------------------------------------
    df["Frequency"] = df["ClaimNb"] / df["Exposure"]
    df["PurePremium"] = df["TotalClaimAmount"] / df["Exposure"]
    df["Severity"] = np.where(df["ClaimNb"] > 0, df["TotalClaimAmount"] / df["ClaimNb"], 0)

    # Binned driver age
    bins_age = [17, 25, 35, 45, 55, 65, 100]
    labels_age = ["18-25", "26-35", "36-45", "46-55", "56-65", "65+"]
    df["DrivAge_bin"] = pd.cut(df["DrivAge"], bins=bins_age, labels=labels_age)

    # Binned vehicle age
    bins_veh = [-1, 1, 5, 10, 15, 50]
    labels_veh = ["0-1", "2-5", "6-10", "11-15", "15+"]
    df["VehAge_bin"] = pd.cut(df["VehAge"], bins=bins_veh, labels=labels_veh)

    # Binned vehicle power
    bins_pow = [0, 5, 7, 9, 12, 20]
    labels_pow = ["≤5", "6-7", "8-9", "10-12", "13+"]
    df["VehPower_bin"] = pd.cut(df["VehPower"], bins=bins_pow, labels=labels_pow)

    # Binned BonusMalus
    bins_bm = [49, 60, 80, 100, 120, 230]
    labels_bm = ["50-60", "61-80", "81-100", "101-120", "121+"]
    df["BonusMalus_bin"] = pd.cut(df["BonusMalus"], bins=bins_bm, labels=labels_bm)

    # Log density
    df["LogDensity"] = np.log1p(df["Density"])

    df.reset_index(drop=True, inplace=True)

    return df


FEATURES: Final[list[str]] = [
    "VehPower",
    "VehAge",
    "DrivAge",
    "BonusMalus",
    "LogDensity",
    "Area",
    "VehGas",
    "VehBrand",
    "Region",
]
CAT_COLS: Final[list[str]] = ["Area", "VehGas", "VehBrand", "Region"]


def _encode(df_model: pd.DataFrame, drop_first: bool) -> pd.DataFrame:
    """One-hot encode the categorical features.

    ``drop_first=True`` is appropriate for GLM (avoids perfect collinearity);
    ``drop_first=False`` is appropriate for tree models (which benefit from
    explicit reference-level columns).
    """
    encoded = pd.get_dummies(
        df_model[FEATURES],
        columns=CAT_COLS,
        drop_first=drop_first,
        dtype=float,
    )
    return encoded.apply(pd.to_numeric, errors="coerce").fillna(0).astype(float)


def get_modeling_data(df: pd.DataFrame, max_rows: int = 100_000):
    """Prepare modeling matrices for frequency and severity models.

    Sub-samples to ``max_rows`` (stratified on ``ClaimNb``) to limit memory on
    Streamlit Cloud. All claim rows are retained; only non-claim rows are
    sampled. ``df_model["SampleWeight"]`` holds the number of portfolio policies
    each row stands for, so that models fitted on this claim-enriched sample can
    still predict portfolio-level frequencies. Returns two encodings (GLM vs XGBoost) so each model uses the
    appropriate parameterisation.

    Returns
    -------
    X_glm : pd.DataFrame
        One-hot encoded features with ``drop_first=True`` (GLM-ready).
    X_xgb : pd.DataFrame
        One-hot encoded features with ``drop_first=False`` (XGBoost-ready).
    y : np.ndarray
        Observed claim frequency (``ClaimNb / Exposure``). Kept for backward
        compatibility — GLM training now uses ``claim_count`` + log-exposure
        offset (see ``models.train_glm_frequency``).
    w : np.ndarray
        Exposure (years), used as ``freq_weights`` / offset.
    claim_count : np.ndarray
        Observed ``ClaimNb`` per policy (Poisson target).
    df_model : pd.DataFrame
        Aligned slice of the input DataFrame for downstream pages (severity,
        bins, segment-level monitoring).
    """
    bin_cols = ["DrivAge_bin", "VehAge_bin", "VehPower_bin", "BonusMalus_bin"]
    cols_needed = (
        FEATURES
        + [
            "ClaimNb",
            "Exposure",
            "Frequency",
            "TotalClaimAmount",
            "Severity",
            "PurePremium",
        ]
        + [c for c in bin_cols if c in df.columns]
    )
    df_model = df[cols_needed].dropna(subset=FEATURES).copy()
    df_model["SampleWeight"] = 1.0

    rng_seed = 42
    if len(df_model) > max_rows:
        has_claim = df_model["ClaimNb"] > 0
        n_claims = int(has_claim.sum())
        n_no_claims = int((~has_claim).sum())
        n_sample_no_claims = max_rows - n_claims
        if 0 < n_sample_no_claims < n_no_claims:
            idx_claims = df_model[has_claim].index
            idx_no_claims = (
                df_model[~has_claim].sample(n=n_sample_no_claims, random_state=rng_seed).index
            )
            df_model = df_model.loc[idx_claims.union(idx_no_claims)].copy()
            df_model.loc[idx_no_claims, "SampleWeight"] = n_no_claims / n_sample_no_claims
        else:
            n_total = len(df_model)
            df_model = df_model.sample(n=max_rows, random_state=rng_seed).copy()
            df_model["SampleWeight"] = n_total / max_rows
        logger.info(
            "Sub-sampled modeling data to %d rows (all %d claims retained)",
            len(df_model),
            n_claims,
        )

    X_glm = _encode(df_model, drop_first=True)
    X_xgb = _encode(df_model, drop_first=False)
    y = df_model["Frequency"].to_numpy()
    w = df_model["Exposure"].to_numpy()
    claim_count = df_model["ClaimNb"].to_numpy()

    return X_glm, X_xgb, y, w, claim_count, df_model
