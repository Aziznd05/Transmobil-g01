"""EF2.2 : Conformalized Quantile Regression (CQR, Romano et al., 2019)."""
from __future__ import annotations
import numpy as np

def fit_cqr(y_calib: np.ndarray, lo_calib: np.ndarray, hi_calib: np.ndarray, alpha: float = 0.10) -> float:
    """Calcule le qhat (score de non-conformité) pour le CQR."""
    scores = np.maximum(lo_calib - y_calib, y_calib - hi_calib)
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(scores)[min(k, n) - 1])

def predict_cqr(lo: np.ndarray, hi: np.ndarray, qhat: float) -> tuple[np.ndarray, np.ndarray]:
    """Élargit les bornes inférieure et supérieure avec qhat."""
    return lo - qhat, hi + qhat