from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

import numpy as np


@dataclass
class AdaptiveConformalCQR:
    """
    ACI pour CQR :
    - alpha_t est mis à jour après chaque observation (ou batch)
      alpha_{t+1} = alpha_t + gamma * (alpha_target - err_t)
      où err_t = 1 si y_t hors intervalle, 0 sinon.
    - qhat_t est recalculé sur le buffer de scores de non-conformité
      avec le niveau 1 - alpha_t (quantile conforme à échantillon fini).
    """

    alpha_target: float = 0.1
    gamma: float = 0.02
    min_alpha: float = 0.005
    max_alpha: float = 0.5
    max_buffer: int = 5000

    scores_: list[float] = field(default_factory=list)
    alpha_t_: float = 0.1
    qhat_: float = 0.0

    def __post_init__(self) -> None:
        self.alpha_t_ = float(self.alpha_target)

    @staticmethod
    def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
        scores = scores[np.isfinite(scores)]
        n = len(scores)
        if n == 0:
            return 0.0
        level = min(1.0, np.ceil((n + 1) * (1.0 - alpha)) / n)
        return float(max(0.0, np.quantile(scores, level, method="higher")))

    def _refresh_qhat(self) -> None:
        if not self.scores_:
            self.qhat_ = 0.0
            return
        arr = np.asarray(self.scores_, dtype=float)
        self.qhat_ = self._conformal_quantile(arr, self.alpha_t_)

    def fit(self, scores_cal: Iterable[float]) -> "AdaptiveConformalCQR":
        self.scores_ = [float(s) for s in scores_cal if np.isfinite(s)]
        if len(self.scores_) > self.max_buffer:
            self.scores_ = self.scores_[-self.max_buffer:]
        self.alpha_t_ = float(self.alpha_target)
        self._refresh_qhat()
        return self

    def predict_interval(
        self, lo: np.ndarray, hi: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        lo = np.asarray(lo, dtype=float)
        hi = np.asarray(hi, dtype=float)
        lo_fixed = np.minimum(lo, hi)
        hi_fixed = np.maximum(lo, hi)
        lower = np.maximum(lo_fixed - self.qhat_, 0.0)
        upper = np.maximum(hi_fixed + self.qhat_, lower)
        return lower, upper

    def update(
        self,
        y_true: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
        lo_raw: np.ndarray | None = None,
        hi_raw: np.ndarray | None = None,
    ) -> dict[str, float]:
        """
        Mise à jour en ligne (ou par batch) après observation des vraies valeurs.
        Si lo_raw/hi_raw sont fournis, les nouveaux scores de non-conformité
        sont ajoutés au buffer pour raffiner qhat.
        """
        y_true = np.asarray(y_true, dtype=float)
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)

        covered = (y_true >= lower) & (y_true <= upper)
        err = (~covered).astype(float)

        # Mise à jour séquentielle de alpha_t (ordre chronologique)
        a = self.alpha_t_
        for e in err:
            a = a + self.gamma * (self.alpha_target - e)
            a = float(np.clip(a, self.min_alpha, self.max_alpha))
        self.alpha_t_ = a

        if lo_raw is not None and hi_raw is not None:
            lo_raw = np.asarray(lo_raw, dtype=float)
            hi_raw = np.asarray(hi_raw, dtype=float)
            lo_f = np.minimum(lo_raw, hi_raw)
            hi_f = np.maximum(lo_raw, hi_raw)
            new_scores = np.maximum(lo_f - y_true, y_true - hi_f)
            for s in new_scores:
                if np.isfinite(s):
                    self.scores_.append(float(s))
            if len(self.scores_) > self.max_buffer:
                self.scores_ = self.scores_[-self.max_buffer:]

        self._refresh_qhat()
        return {
            "alpha_t": self.alpha_t_,
            "qhat": self.qhat_,
            "batch_coverage": float(np.mean(covered)),
        }