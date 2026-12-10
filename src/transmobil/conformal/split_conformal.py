"""EF2.1 : split conformal sur résidus absolus autour de q50."""
from __future__ import annotations
import numpy as np

def fit_split(y_calib: np.ndarray, yhat_calib: np.ndarray, alpha: float = 0.10) -> float:
    """Calcule le quantile des résidus absolus sur le jeu de calibration."""
    scores = np.abs(y_calib - yhat_calib)
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(scores)[min(k, n) - 1])

def predict_split(yhat: np.ndarray, qhat: float) -> tuple[np.ndarray, np.ndarray]:
    """Applique l'intervalle de largeur constante."""
    return yhat - qhat, yhat + qhat