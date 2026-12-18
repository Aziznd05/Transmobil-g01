from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from transmobil.conformal.cqr import fit_cqr, predict_cqr
from transmobil.metrics.interval_metrics import (
    conditional_coverage_table,
    coverage,
    mean_width,
    pinball_loss,
    winkler_score,
)

FORBIDDEN_FEATURES = {"arrival_ts"}


def _find_file(candidates: list[str]) -> Path | None:
    for rel in candidates:
        p = Path(rel)
        if p.exists():
            return p
    return None


def _read_any(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "duration_min" not in out.columns:
        raise ValueError("La colonne `duration_min` est absente du jeu de données.")

    out["duration_min"] = pd.to_numeric(out["duration_min"], errors="coerce")
    out = out.dropna(subset=["duration_min"]).reset_index(drop=True)

    if "departure_ts" in out.columns:
        ts = pd.to_datetime(out["departure_ts"], errors="coerce")
        if "hour" not in out.columns:
            out["hour"] = ts.dt.hour + ts.dt.minute / 60.0
        if "dow" not in out.columns:
            out["dow"] = ts.dt.day_of_week
        if "month" not in out.columns:
            out["month"] = ts.dt.month

    if "hour" not in out.columns:
        out["hour"] = 8.0
    if "dow" not in out.columns:
        out["dow"] = 0
    if "month" not in out.columns:
        out["month"] = 1

    if "mode" not in out.columns:
        out["mode"] = "bus"
    out["mode"] = out["mode"].fillna("unknown").astype(str)

    if "weather" not in out.columns:
        out["weather"] = "unknown"
    out["weather"] = out["weather"].fillna("unknown").astype(str)

    if "is_peak" not in out.columns:
        if {"is_peak_am", "is_peak_pm"}.issubset(out.columns):
            is_am = pd.to_numeric(out["is_peak_am"], errors="coerce").fillna(0)
            is_pm = pd.to_numeric(out["is_peak_pm"], errors="coerce").fillna(0)
            out["is_peak"] = ((is_am == 1) | (is_pm == 1)).astype(int)
        else:
            out["is_peak"] = out["hour"].isin([7, 8, 9, 16, 17, 18, 19]).astype(int)

    if "weather_group" not in out.columns:
        out["weather_group"] = out["weather"].astype(str)

    return out


def _load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_p = _find_file([
        "data/processed/train_feat.parquet",
        "data/processed/train.parquet",
    ])
    calib_p = _find_file([
        "data/processed/calib_feat.parquet",
        "data/processed/calib.parquet",
        "data/processed/calibration_feat.parquet",
    ])
    valid_p = _find_file([
        "data/processed/valid_feat.parquet",
        "data/processed/valid.parquet",
        "data/processed/validation_feat.parquet",
    ])

    if calib_p is not None and valid_p is not None:
        calib_df = _prepare_df(_read_any(calib_p))
        valid_df = _prepare_df(_read_any(valid_p))
        train_df = _prepare_df(_read_any(train_p)) if train_p is not None else calib_df.copy()
        return train_df, calib_df, valid_df

    raw_p = _find_file([
        "data/transmobil_trips_2025_01_09.csv",
        "data/raw/transmobil_trips_2025_01_09.csv",
    ])
    if raw_p is None:
        raise FileNotFoundError("Aucun fichier de données trouvé (parquet ou CSV brut).")

    df = _prepare_df(_read_any(raw_p))
    train_df = df[df["month"].isin(range(1, 8))].copy()
    calib_df = df[df["month"] == 8].copy()
    valid_df = df[df["month"] == 9].copy()

    if len(calib_df) < 50 or len(valid_df) < 50:
        cut1 = int(len(df) * 0.7)
        cut2 = int(len(df) * 0.85)
        train_df = df.iloc[:cut1].copy()
        calib_df = df.iloc[cut1:cut2].copy()
        valid_df = df.iloc[cut2:].copy()

    return train_df, calib_df, valid_df


def _select_feature_cols(df: pd.DataFrame) -> list[str]:
    drop_cols = {
        "duration_min",
        "arrival_ts",
        "departure_ts",
        "trip_id",
        "lower",
        "upper",
        "width",
        "covered",
        "month",
    }
    cols = [c for c in df.columns if c not in drop_cols]
    cols = [c for c in cols if c not in FORBIDDEN_FEATURES]
    return cols


def _fit_predict_quantiles(
    train_df: pd.DataFrame,
    calib_df: pd.DataFrame,
    valid_df: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    feature_cols = _select_feature_cols(train_df)
    for c in feature_cols:
        if c not in calib_df.columns:
            calib_df[c] = train_df[c].iloc[0]
        if c not in valid_df.columns:
            valid_df[c] = train_df[c].iloc[0]

    try:
        from lightgbm import LGBMRegressor

        X_tr = train_df[feature_cols].copy()
        X_ca = calib_df[feature_cols].copy()
        X_va = valid_df[feature_cols].copy()

        for X in (X_tr, X_ca, X_va):
            for c in X.columns:
                if X[c].dtype == object:
                    X[c] = X[c].astype("category")

        y_tr = train_df["duration_min"].to_numpy(dtype=float)

        common_kwargs = dict(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        model_lo = LGBMRegressor(objective="quantile", alpha=0.05, **common_kwargs)
        model_hi = LGBMRegressor(objective="quantile", alpha=0.95, **common_kwargs)

        model_lo.fit(X_tr, y_tr)
        model_hi.fit(X_tr, y_tr)

        lo_ca = np.asarray(model_lo.predict(X_ca), dtype=float)
        hi_ca = np.asarray(model_hi.predict(X_ca), dtype=float)
        lo_va = np.asarray(model_lo.predict(X_va), dtype=float)
        hi_va = np.asarray(model_hi.predict(X_va), dtype=float)
        return lo_ca, hi_ca, lo_va, hi_va
    except Exception:
        # Fallback simple par mode x is_peak
        tmp = train_df.copy()
        q_lo = tmp.groupby(["mode", "is_peak"])["duration_min"].quantile(0.05).to_dict()
        q_hi = tmp.groupby(["mode", "is_peak"])["duration_min"].quantile(0.95).to_dict()
        g_lo = float(train_df["duration_min"].quantile(0.05))
        g_hi = float(train_df["duration_min"].quantile(0.95))

        def pred_q(df: pd.DataFrame, table: dict, default: float) -> np.ndarray:
            out = []
            for m, p in zip(df["mode"].astype(str), df["is_peak"].astype(int)):
                out.append(float(table.get((m, p), default)))
            return np.asarray(out, dtype=float)

        lo_ca = pred_q(calib_df, q_lo, g_lo)
        hi_ca = pred_q(calib_df, q_hi, g_hi)
        lo_va = pred_q(valid_df, q_lo, g_lo)
        hi_va = pred_q(valid_df, q_hi, g_hi)
        return lo_ca, hi_ca, lo_va, hi_va


def main() -> None:
    print("Chargement des données de calibration et validation...")
    train_df, calib_df, valid_df = _load_datasets()

    print("Prédiction des quantiles sur la calibration et la validation...")
    lo_ca, hi_ca, lo_va, hi_va = _fit_predict_quantiles(train_df, calib_df, valid_df)

    y_ca = calib_df["duration_min"].to_numpy(dtype=float)
    y_va = valid_df["duration_min"].to_numpy(dtype=float)

    print("Calibration CQR...")
    alpha = 0.10
    qhat = fit_cqr(y_ca, lo_ca, hi_ca, alpha=alpha)
    lower_va, upper_va = predict_cqr(lo_va, hi_va, qhat)

    covered = (y_va >= lower_va) & (y_va <= upper_va)
    cov_emp = float(np.mean(covered))
    width_emp = float(np.mean(upper_va - lower_va))

    print(f"Valeur de qhat (élargissement) : {qhat:.2f} minutes")
    print("\n--- RÉSULTATS DE LA COUVERTURE ---")
    print(f"Couverture empirique visée : {100.0 * (1.0 - alpha):.1f} %")
    print(f"Couverture empirique réelle : {100.0 * cov_emp:.2f} %")
    print(f"Largeur moyenne de l'intervalle : {width_emp:.2f} minutes")

    print(f"\nWinkler interval score : {winkler_score(y_va, lower_va, upper_va, alpha=alpha):.3f}")
    print(f"Pinball loss tau=0.05  : {pinball_loss(y_va, lo_va, 0.05):.3f}")
    print(f"Pinball loss tau=0.95  : {pinball_loss(y_va, hi_va, 0.95):.3f}")

    # Construction propre du DataFrame de validation
    val_df = valid_df.copy()
    val_df["lower"] = lower_va
    val_df["upper"] = upper_va
    val_df["width"] = val_df["upper"] - val_df["lower"]
    val_df["covered"] = (
        (val_df["duration_min"] >= val_df["lower"])
        & (val_df["duration_min"] <= val_df["upper"])
    ).astype(int)

    # Colonnes dérivées pour la couverture conditionnelle
    if "is_peak" not in val_df.columns:
        if {"is_peak_am", "is_peak_pm"}.issubset(val_df.columns):
            is_am = pd.to_numeric(val_df["is_peak_am"], errors="coerce").fillna(0)
            is_pm = pd.to_numeric(val_df["is_peak_pm"], errors="coerce").fillna(0)
            val_df["is_peak"] = ((is_am == 1) | (is_pm == 1)).astype(int)
        elif "hour" in val_df.columns:
            val_df["is_peak"] = val_df["hour"].isin([7, 8, 9, 16, 17, 18, 19]).astype(int)

    if "weather_group" not in val_df.columns and "weather" in val_df.columns:
        val_df["weather_group"] = val_df["weather"].fillna("unknown").astype(str)

    val_df.to_csv("predictions.csv", index=False)
    print("Exporté -> predictions.csv")

    seg_cols = [c for c in ["mode", "is_peak", "weather_group"] if c in val_df.columns]
    if seg_cols:
        tab = conditional_coverage_table(val_df, seg_cols)
        print("\n--- COUVERTURE CONDITIONNELLE PAR SEGMENT ---")
        print(tab.to_string(index=False))


if __name__ == "__main__":
    main()