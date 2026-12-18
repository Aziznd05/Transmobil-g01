import numpy as np
import pytest

from transmobil.conformal.split_conformal import SplitConformalRegressor
from transmobil.conformal.cqr import CQRConformalRegressor


class DummyPointModel:
    def fit(self, X, y):
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.mean_)


class DummyQuantileModel:
    def __init__(self, q):
        self.q = q

    def fit(self, X, y):
        self.val_ = float(np.quantile(y, self.q))
        return self

    def predict(self, X):
        return np.full(len(X), self.val_)


def make_data(n=2000, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    y = 20.0 + X[:, 0] * 3.0 + rng.normal(0, 2.0, size=n)
    y = np.maximum(y, 0.0)
    return X, y


def test_split_conformal_coverage_and_bounds():
    X, y = make_data()
    X_tr, y_tr = X[:1200], y[:1200]
    X_cal, y_cal = X[1200:1600], y[1200:1600]
    X_te, y_te = X[1600:], y[1600:]

    model = SplitConformalRegressor(base_model=DummyPointModel(), alpha=0.1)
    model.fit(X_tr, y_tr, X_cal, y_cal)
    y_pred, lower, upper = model.predict_interval(X_te)

    assert model.q_hat_ is not None and model.q_hat_ >= 0
    assert np.all(lower >= 0)
    assert np.all(upper >= lower)
    coverage = np.mean((y_te >= lower) & (y_te <= upper))
    assert coverage >= 0.80  # tolérance sur données synthétiques


def test_cqr_no_crossing_and_coverage():
    X, y = make_data()
    X_tr, y_tr = X[:1200], y[:1200]
    X_cal, y_cal = X[1200:1600], y[1200:1600]
    X_te, y_te = X[1600:], y[1600:]

    model = CQRConformalRegressor(
        model_lo=DummyQuantileModel(0.05),
        model_hi=DummyQuantileModel(0.95),
        alpha=0.1,
    )
    model.fit(X_tr, y_tr, X_cal, y_cal)
    lower, upper = model.predict_interval(X_te)

    assert model.q_hat_ is not None
    assert np.all(lower >= 0)
    assert np.all(upper >= lower)
    coverage = np.mean((y_te >= lower) & (y_te <= upper))
    assert coverage >= 0.80


def test_predict_before_fit_raises():
    X, _ = make_data(10)
    with pytest.raises(RuntimeError):
        SplitConformalRegressor(base_model=DummyPointModel()).predict_interval(X)
    with pytest.raises(RuntimeError):
        CQRConformalRegressor(DummyQuantileModel(0.05), DummyQuantileModel(0.95)).predict_interval(X)

import numpy as np
import pytest

from transmobil.conformal.split_conformal import SplitConformalRegressor
from transmobil.conformal.cqr import CQRConformalRegressor, fit_cqr, predict_cqr
from transmobil.conformal.mondrian import CQRMondrian

class ConstantQuantileModel:
    """Modèle quantile trivial : prédit une constante (moyenne du train)."""

    def fit(self, X, y):
        self.value_ = float(np.mean(y))
        return self

    def predict(self, X):
        return np.full(len(X), self.value_, dtype=float)


def make_grouped_data(n: int = 3000, seed: int = 123):
    rng = np.random.default_rng(seed)
    groups = rng.integers(0, 2, size=n)
    # Groupe 0 : bruit faible (sd=1), groupe 1 : bruit fort (sd=10)
    noise = rng.normal(0.0, 1.0, size=n) * np.where(groups == 0, 1.0, 10.0)
    y = 50.0 + noise  # centré à 50 pour éviter le clipping à 0
    X = rng.normal(size=(n, 2))
    return X, y, groups


def test_mondrian_improves_group_coverage_homogeneity():
    X, y, groups = make_grouped_data(n=3000, seed=123)

    n_train, n_cal = 1200, 1000
    X_tr, y_tr = X[:n_train], y[:n_train]
    X_cal = X[n_train:n_train + n_cal]
    y_cal = y[n_train:n_train + n_cal]
    g_cal = groups[n_train:n_train + n_cal]
    X_te = X[n_train + n_cal:]
    y_te = y[n_train + n_cal:]
    g_te = groups[n_train + n_cal:]

    lo_model = ConstantQuantileModel().fit(X_tr, y_tr)
    hi_model = ConstantQuantileModel().fit(X_tr, y_tr)

    lo_cal, hi_cal = lo_model.predict(X_cal), hi_model.predict(X_cal)
    lo_te, hi_te = lo_model.predict(X_te), hi_model.predict(X_te)

    alpha = 0.1

    # --- CQR global ---
    qhat_global = fit_cqr(y_cal, lo_cal, hi_cal, alpha=alpha)
    lo_g, hi_g = predict_cqr(lo_te, hi_te, qhat_global)

    # --- CQR Mondrian ---
    mondrian = CQRMondrian(alpha=alpha, min_group_size=50).fit(
        y_cal, lo_cal, hi_cal, g_cal
    )
    lo_m, hi_m = mondrian.predict_interval(lo_te, hi_te, g_te)

    def per_group_cov(lo, hi):
        covs = {}
        for g in (0, 1):
            mask = g_te == g
            covs[g] = float(
                np.mean((y_te[mask] >= lo[mask]) & (y_te[mask] <= hi[mask]))
            )
        return covs

    cov_global = per_group_cov(lo_g, hi_g)
    cov_mondrian = per_group_cov(lo_m, hi_m)

    spread_global = max(cov_global.values()) - min(cov_global.values())
    spread_mondrian = max(cov_mondrian.values()) - min(cov_mondrian.values())

    # Mondrian doit réduire fortement l'écart entre groupes
    assert spread_mondrian < spread_global, (
        f"Dispersion attendue plus faible avec Mondrian. "
        f"global={cov_global}, mondrian={cov_mondrian}"
    )
    assert spread_mondrian < 0.08, (
        f"Couvertures Mondrian trop dispersées : {cov_mondrian}"
    )
    # Et chaque groupe doit rester proche de la cible 90 %
    for g in (0, 1):
        assert 0.78 <= cov_mondrian[g] <= 0.98, (
            f"Groupe {g} hors tolérance : {cov_mondrian[g]:.3f}"
        )

from transmobil.conformal.aci import AdaptiveConformalCQR


def test_aci_adapts_to_distribution_shift():
    rng = np.random.default_rng(7)
    n_cal = 1000
    n_stream = 1500

    # Calibration : bruit modéré
    scores_cal = np.abs(rng.normal(0.0, 5.0, size=n_cal))

    # Flux : d'abord bruit modéré, puis bruit x3 (shift)
    noise_stream = rng.normal(0.0, 5.0, size=n_stream)
    noise_stream[n_stream // 2:] = rng.normal(0.0, 15.0, size=n_stream - n_stream // 2)
    y_stream = 30.0 + noise_stream

    # Modèle quantile trivial : prédit 30 partout
    lo_raw = np.full(n_stream, 30.0)
    hi_raw = np.full(n_stream, 30.0)

    alpha = 0.1
    aci = AdaptiveConformalCQR(alpha_target=alpha, gamma=0.02).fit(scores_cal)

    covered_flags = []
    alpha_hist = []
    for i in range(n_stream):
        lo_i = lo_raw[i:i + 1]
        hi_i = hi_raw[i:i + 1]
        lower, upper = aci.predict_interval(lo_i, hi_i)
        covered_flags.append(bool(lower[0] <= y_stream[i] <= upper[0]))
        alpha_hist.append(aci.alpha_t_)
        aci.update(
            y_true=y_stream[i:i + 1],
            lower=lower,
            upper=upper,
            lo_raw=lo_i,
            hi_raw=hi_i,
        )

    # Couverture glissante sur la seconde moitié (après shift)
    tail = np.asarray(covered_flags[-400:], dtype=float)
    tail_coverage = float(np.mean(tail))

    # L'ACI doit rester proche de 90 % malgré le shift
    assert 0.80 <= tail_coverage <= 0.98, (
        f"Couverture ACI après shift trop éloignée de 90 % : {tail_coverage:.3f}"
    )
    
        # alpha_t (taux de non-couverture) doit avoir diminué pour élargir les intervalles
    assert min(alpha_hist[-400:]) < alpha, (
        "alpha_t aurait dû diminuer sous la cible après le shift de distribution."
    )
    
    