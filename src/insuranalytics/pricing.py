"""Pricing layer — combine frequency and severity into a pure premium.

The pure premium of a policy is the expected total claim cost per unit of
exposure. Under the standard frequency/severity decomposition it is simply the
product of the two per-policy predictions::

    pure_premium = E[claim frequency] * E[claim severity]

The severity model is fitted on claims with a positive cost, while the frequency
model counts every claim, including those with no recorded cost. ``paid_claim_share``
(share of claims with a positive cost) reconciles the two::

    pure_premium = frequency * paid_claim_share * severity

Both predictions are expressed in per-policy terms (the frequency model divides its
expected counts back out by exposure; the severity model predicts average cost
per claim), so their product is directly the per-policy pure premium — no
further exposure adjustment is needed here.
"""

from __future__ import annotations

import numpy as np


def combine_pure_premium(
    freq_pred: np.ndarray,
    severity_pred: np.ndarray,
    paid_claim_share: float = 1.0,
) -> np.ndarray:
    """Return the per-policy pure premium ``frequency * paid_claim_share * severity``.

    Parameters
    ----------
    freq_pred:
        Predicted per-policy claim frequency (e.g. from the Poisson GLM or
        XGBoost).
    severity_pred:
        Predicted average claim severity, aligned element-wise with
        ``freq_pred``.
    paid_claim_share:
        Share of claims with a positive cost. Leave at 1 when the severity
        already averages over every claim counted by the frequency.
    """
    freq_pred = np.asarray(freq_pred, dtype=float)
    severity_pred = np.asarray(severity_pred, dtype=float)
    return freq_pred * paid_claim_share * severity_pred
