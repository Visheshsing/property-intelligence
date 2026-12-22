"""Split-conformal prediction ranges for a price model.

Scores are log(actual / predicted) on a held-out calibration set, so the range scales with the price
(a ₹5 Cr flat gets a wider ₹ range than a ₹1 Cr one) and always stays positive."""
import math

import numpy as np


def fit_conformal(y_true, y_pred, coverage: float = 0.8) -> dict:
    """Finite-sample corrected lower/upper quantiles of the log-ratio so ~`coverage` of new listings fall inside."""
    scores = np.sort(np.log(np.asarray(y_true, dtype=float) / np.asarray(y_pred, dtype=float)))
    n = len(scores)
    alpha = 1 - coverage
    low_rank = max(math.floor((n + 1) * alpha / 2), 1)
    high_rank = min(math.ceil((n + 1) * (1 - alpha / 2)), n)
    return {"q_low": float(scores[low_rank - 1]), "q_high": float(scores[high_rank - 1]), "coverage": float(coverage),
            "n_calibration": int(n)}


def interval(estimate: float, conformal: dict) -> tuple[float, float]:
    return estimate * math.exp(conformal["q_low"]), estimate * math.exp(conformal["q_high"])
