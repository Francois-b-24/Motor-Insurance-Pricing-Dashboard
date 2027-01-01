"""Shared pytest fixtures.

The fixtures here build a small synthetic policy book that mimics the
freMTPL2 schema. We avoid hitting OpenML during tests so the suite runs
offline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def _make_raw_frame(n: int = 4_000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    exposure = np.clip(rng.beta(2, 2, size=n), 0.02, 1.0)
    drivage = rng.integers(18, 80, size=n)
    bonusmalus = np.clip(rng.normal(80, 20, size=n).astype(int), 50, 230)
    vehpower = rng.integers(4, 15, size=n)
    vehage = rng.integers(0, 30, size=n)
    density = np.clip(rng.lognormal(mean=5, sigma=1, size=n), 1, 30_000)
    area = rng.choice(list("ABCDEF"), size=n)
    vehgas = rng.choice(["Regular", "Diesel"], size=n)
    vehbrand = rng.choice([f"B{i}" for i in range(12)], size=n)
    region = rng.choice([f"R{i}" for i in range(10)], size=n)

    # Poisson claims with a sensible mean rate per exposure year.
    base_rate = 0.07
    lin = 0.02 * (drivage < 25).astype(float) + 0.01 * (bonusmalus - 100) / 50
    mu = exposure * base_rate * np.exp(lin)
    claim_nb = rng.poisson(mu)

    total_claim = np.where(
        claim_nb > 0,
        rng.gamma(shape=2.0, scale=1500.0, size=n) * claim_nb,
        0.0,
    )
    avg_claim = np.where(claim_nb > 0, total_claim / np.maximum(claim_nb, 1), 0.0)

    return pd.DataFrame(
        {
            "IDpol": np.arange(n),
            "Exposure": exposure,
            "ClaimNb": claim_nb,
            "VehPower": vehpower,
            "VehAge": vehage,
            "DrivAge": drivage,
            "BonusMalus": bonusmalus,
            "VehBrand": vehbrand,
            "VehGas": vehgas,
            "Area": area,
            "Density": density,
            "Region": region,
            "TotalClaimAmount": total_claim,
            "AvgClaimAmount": avg_claim,
        }
    )


@pytest.fixture(scope="session")
def raw_frame() -> pd.DataFrame:
    """Raw, pre-cleaning synthetic frame mimicking freMTPL2freq + sev."""
    return _make_raw_frame()


@pytest.fixture(scope="session")
def clean_frame(raw_frame: pd.DataFrame) -> pd.DataFrame:
    """Frame after the application's standard cleaning pipeline.

    Reproduces the steps in ``src/data_loader.py:load_data`` after the
    OpenML fetch, so unit tests don't need network access.
    """
    df = raw_frame.copy()
    df = df[df["Exposure"].between(0.01, 1.0)].copy()
    df = df[df["BonusMalus"].between(50, 230)].copy()
    df["Frequency"] = df["ClaimNb"] / df["Exposure"]
    df["PurePremium"] = df["TotalClaimAmount"] / df["Exposure"]
    df["Severity"] = np.where(df["ClaimNb"] > 0, df["TotalClaimAmount"] / df["ClaimNb"], 0.0)
    df["LogDensity"] = np.log1p(df["Density"])

    df["DrivAge_bin"] = pd.cut(
        df["DrivAge"],
        bins=[17, 25, 35, 45, 55, 65, 100],
        labels=["18-25", "26-35", "36-45", "46-55", "56-65", "65+"],
    )
    df["VehAge_bin"] = pd.cut(
        df["VehAge"],
        bins=[-1, 1, 5, 10, 15, 50],
        labels=["0-1", "2-5", "6-10", "11-15", "15+"],
    )
    df["VehPower_bin"] = pd.cut(
        df["VehPower"],
        bins=[0, 5, 7, 9, 12, 20],
        labels=["<=5", "6-7", "8-9", "10-12", "13+"],
    )
    df["BonusMalus_bin"] = pd.cut(
        df["BonusMalus"],
        bins=[49, 60, 80, 100, 120, 230],
        labels=["50-60", "61-80", "81-100", "101-120", "121+"],
    )
    return df.reset_index(drop=True)
