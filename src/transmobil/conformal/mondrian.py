from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Hashable

import numpy as np


@dataclass
class CQRMondrian:
    """CQR Mondrian : un qhat par groupe (segment)."""

    alpha: float = 0.1
    min_group_size: int = 50
    qhat_by_group_: dict[Hashable, float] = field(default_factory=dict)
    qhat_global_: float | None = None

    @staticmethod
    def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
        scores = scores[np.isfinite(scores)]
        n = len(scores)
        if n == 0:
            return 0.0
        level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
        return float(max(0.0, np.quantile(scores, level, method="higher")))

    def fit(
        self,
        y_cal: np.ndarray,
        lo_cal: np.ndarray,
        hi_cal: np.ndarray,
        groups_cal: np.ndarray,
    ) -> "CQRMondrian":
        y_cal = np.asarray(y_cal, dtype=float)
        lo_cal = np.minimum(lo_cal, hi_cal)
        hi_cal = np.maximum(lo_cal, hi_cal)
        scores = np.maximum(lo_cal - y_cal, y_cal - hi_cal)
        groups_cal = np.asarray(groups_cal)

        # Fallback global
        self.qhat_global_ = self._conformal_quantile(scores, self.alpha)

        self.qhat_by_group_ = {}
        for g in np.unique(groups_cal):
            mask = groups_cal == g
            if mask.sum() >= self.min_group_size:
                self.qhat_by_group_[g] = self._conformal_quantile(
                    scores[mask], self.alpha
                )
        return self

    def predict_interval(
        self,
        lo: np.ndarray,
        hi: np.ndarray,
        groups: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.qhat_global_ is None:
            raise RuntimeError("Modèle Mondrian non calibré.")
        lo = np.asarray(lo, dtype=float)
        hi = np.asarray(hi, dtype=float)
        lo_fixed = np.minimum(lo, hi)
        hi_fixed = np.maximum(lo, hi)
        groups = np.asarray(groups)

        qhats = np.array(
            [self.qhat_by_group_.get(g, self.qhat_global_) for g in groups],
            dtype=float,
        )
        lower = np.maximum(lo_fixed - qhats, 0.0)
        upper = np.maximum(hi_fixed + qhats, lower)
        return lower, upper