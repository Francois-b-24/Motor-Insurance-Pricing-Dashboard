"""Pricing layer — combine frequency and severity into a pure premium.

The pure premium of a policy is the expected total claim cost per unit of
exposure. Under the standard frequency/severity decomposition it is simply the
product of the two per-policy predictions::

    pure_premium = E[claim frequency] * E[claim severity]

Both inputs are expressed in per-policy terms (the frequency model divides its
expected counts back out by exposure; the severity model predicts average cost
per claim), so their product is directly the per-policy pure premium — no
further exposure adjustment is needed here.
"""

from __future__ import annotations

import numpy as np


def combine_pure_premium(
    freq_pred: np.ndarray,
    severity_pred: np.ndarray,
) -> np.ndarray:
    """Return the per-policy pure premium ``frequency * severity``.

    Parameters
    ----------
    freq_pred:
        Predicted per-policy claim frequency (e.g. from the Poisson GLM or
        XGBoost).
    severity_pred:
        Predicted average claim severity, aligned element-wise with
        ``freq_pred``.
    """
    freq_pred = np.asarray(freq_pred, dtype=float)
    severity_pred = np.asarray(severity_pred, dtype=float)
    return freq_pred * severity_pred
