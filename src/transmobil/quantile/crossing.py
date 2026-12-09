"""EF1.5 : détection et correction du croisement des quantiles."""
from __future__ import annotations
import numpy as np

def crossing_rate(preds: np.ndarray) -> float:
    """preds: (n, k) triés par quantile croissant en colonnes."""
    return float(np.mean(preds[:, 1:] < preds[:, :-1]))

def sort_quantiles(preds: np.ndarray) -> np.ndarray:
    """Correction par tri (méthode simple, Chernozhukov-compatible)."""
    return np.sort(preds, axis=1)