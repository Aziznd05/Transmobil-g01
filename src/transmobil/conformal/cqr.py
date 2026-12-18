from dataclasses import dataclass
from typing import Any
import numpy as np


@dataclass
class CQRConformalRegressor:
    """Conformalized Quantile Regression (CQR)."""

    model_lo: Any
    model_hi: Any
    alpha: float = 0.1
    q_hat_: float | None = None

    def _predict_raw(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        lo = np.asarray(self.model_lo.predict(X), dtype=float)
        hi = np.asarray(self.model_hi.predict(X), dtype=float)
        # Correction du croisement des quantiles
        lo_fixed = np.minimum(lo, hi)
        hi_fixed = np.maximum(lo, hi)
        return lo_fixed, hi_fixed

    def fit(self, X_train: Any, y_train: Any, X_calib: Any, y_calib: Any) -> "CQRConformalRegressor":
        self.model_lo.fit(X_train, y_train)
        self.model_hi.fit(X_train, y_train)

        lo_cal, hi_cal = self._predict_raw(X_calib)
        y_calib = np.asarray(y_calib, dtype=float)
        scores = np.maximum(lo_cal - y_calib, y_calib - hi_cal)
        scores = scores[np.isfinite(scores)]
        n = len(scores)

        level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.q_hat_ = float(max(0.0, np.quantile(scores, level, method="higher")))
        return self

    def predict_interval(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        if self.q_hat_ is None:
            raise RuntimeError("CQR non calibré.")
        lo, hi = self._predict_raw(X)
        lower = np.maximum(lo - self.q_hat_, 0.0)
        upper = np.maximum(hi + self.q_hat_, lower)
        return lower, upper
    
def fit_cqr(
    X_train,
    y_train,
    X_cal,
    y_cal,
    alpha: float = 0.1,
    model_lo=None,
    model_hi=None,
):
    """
    Wrapper fonctionnel autour de CQRConformalRegressor.
    Retourne un dictionnaire d'état compatible avec predict_cqr.
    """
    if model_lo is None or model_hi is None:
        raise ValueError("model_lo et model_hi doivent être fournis.")
    cqr = CQRConformalRegressor(
        model_lo=model_lo,
        model_hi=model_hi,
        alpha=alpha,
    )
    cqr.fit(X_train, y_train, X_cal, y_cal)
    return {
        "model": cqr,
        "alpha": alpha,
    }


def predict_cqr(state, X):
    """
    Génère les intervalles à partir de l'état retourné par fit_cqr.
    Retourne (lower, upper) ou (y_pred, lower, upper) selon l'attendu.
    """
    cqr = state["model"]
    lower, upper = cqr.predict_interval(X)
    # Si evaluate_cqr attend (y_pred, lower, upper), tu peux calculer y_pred :
    # y_pred = (lower + upper) / 2
    # return y_pred, lower, upper
    return lower, upper

from typing import Any, Dict
import numpy as np

def fit_cqr(
    y_cal: np.ndarray,
    lo_cal: np.ndarray,
    hi_cal: np.ndarray,
    alpha: float = 0.1,
) -> float:
    """
    Calcule le quantile conforme qhat à partir des prédictions quantiles
    déjà faites sur le jeu de calibration (lo_cal, hi_cal) et des vraies valeurs y_cal.
    """
    y_cal = np.asarray(y_cal, dtype=float)
    lo_cal = np.asarray(lo_cal, dtype=float)
    hi_cal = np.asarray(hi_cal, dtype=float)

    # Correction du croisement des quantiles
    lo_fixed = np.minimum(lo_cal, hi_cal)
    hi_fixed = np.maximum(lo_cal, hi_cal)

    scores = np.maximum(lo_fixed - y_cal, y_cal - hi_fixed)
    scores = scores[np.isfinite(scores)]
    n = len(scores)
    if n == 0:
        raise ValueError("Aucun score de calibration valide (NaN/inf).")

    level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
    qhat = float(np.quantile(scores, level, method="higher"))
    return max(0.0, qhat)


def predict_cqr(
    lo: np.ndarray,
    hi: np.ndarray,
    qhat: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Construit les intervalles CQR à partir des quantiles prédits et de qhat.
    """
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)

    lo_fixed = np.minimum(lo, hi)
    hi_fixed = np.maximum(lo, hi)

    lower = np.maximum(lo_fixed - qhat, 0.0)
    upper = np.maximum(hi_fixed + qhat, lower)
    return lower, upper