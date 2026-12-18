from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


class PointRegressor(Protocol):
    def fit(self, X: Any, y: Any) -> Any: ...
    def predict(self, X: Any) -> np.ndarray: ...


@dataclass
class SplitConformalRegressor:
    """Split conformal pour régression à intervalle symétrique."""

    base_model: PointRegressor
    alpha: float = 0.1
    q_hat_: float | None = None

    def fit(self, X_train: Any, y_train: Any, X_calib: Any, y_calib: Any) -> "SplitConformalRegressor":
        self.base_model.fit(X_train, y_train)
        y_calib_pred = np.asarray(self.base_model.predict(X_calib), dtype=float)
        y_calib = np.asarray(y_calib, dtype=float)

        # Score de non-conformité absolu
        scores = np.abs(y_calib - y_calib_pred)
        scores = scores[np.isfinite(scores)]
        n = len(scores)
        if n == 0:
            raise ValueError("Aucun score de calibration valide (NaN/inf).")

        # Quantile conforme à échantillon fini
        level = min(1.0, np.ceil((n + 1) * (1.0 - self.alpha)) / n)
        self.q_hat_ = float(np.quantile(scores, level, method="higher"))
        return self

    def predict_interval(self, X: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.q_hat_ is None:
            raise RuntimeError("Le modèle n'est pas calibré : appelle fit() d'abord.")
        y_pred = np.asarray(self.base_model.predict(X), dtype=float)
        lower = y_pred - self.q_hat_
        upper = y_pred + self.q_hat_
        # On borne éventuellement à >= 0 pour une durée de trajet
        lower = np.maximum(lower, 0.0)
        return y_pred, lower, upper