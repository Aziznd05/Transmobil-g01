from __future__ import annotations

from typing import Hashable

import numpy as np
import pandas as pd


def coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    return float(np.mean((y_true >= lower) & (y_true <= upper)))


def mean_width(lower: np.ndarray, upper: np.ndarray) -> float:
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    return float(np.mean(upper - lower))


def winkler_score(
    y_true: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.1,
) -> float:
    """Interval score de Winkler (plus bas = meilleur)."""
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    width = hi - lo
    pen_lo = np.maximum(lo - y, 0.0)
    pen_hi = np.maximum(y - hi, 0.0)
    score = width + (2.0 / alpha) * (pen_lo + pen_hi)
    return float(np.mean(score))


def pinball_loss(
    y_true: np.ndarray,
    y_pred_quantile: np.ndarray,
    tau: float,
) -> float:
    """Pinball loss pour un quantile tau."""
    y = np.asarray(y_true, dtype=float)
    q = np.asarray(y_pred_quantile, dtype=float)
    diff = y - q
    loss = np.maximum(tau * diff, (tau - 1.0) * diff)
    return float(np.mean(loss))


def conditional_coverage_table(
    df: pd.DataFrame,
    segment_cols: list[str],
    y_col: str = "duration_min",
    lo_col: str = "lower",
    hi_col: str = "upper",
) -> pd.DataFrame:
    """Couverture et largeur moyenne par segment (ex. mode, is_peak, weather_group)."""
    out = []
    for keys, g in df.groupby(segment_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(segment_cols, keys))
        row["n"] = len(g)
        row["coverage"] = coverage(g[y_col], g[lo_col], g[hi_col])
        row["mean_width"] = mean_width(g[lo_col], g[hi_col])
        row["winkler"] = winkler_score(g[y_col], g[lo_col], g[hi_col])
        out.append(row)
    return pd.DataFrame(out).sort_values(["n"], ascending=False).reset_index(drop=True)