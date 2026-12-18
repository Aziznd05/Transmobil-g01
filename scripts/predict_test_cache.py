from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from transmobil.conformal.cqr import fit_cqr, predict_cqr
from transmobil.data.features import build_features

FORBIDDEN = {"arrival_ts"}


def find_file(candidates: list[str]) -> Path:
    for rel in candidates:
        p = Path(rel)
        if p.exists():
            return p
    raise FileNotFoundError(f"Fichier introuvable parmi : {candidates}")


def read_any(path: Path) -> pd.DataFrame:
    return pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)


def prep(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "departure_ts" in out.columns:
        out["departure_ts"] = pd.to_datetime(out["departure_ts"], errors="coerce")
    out = build_features(out)
    leaked = FORBIDDEN.intersection(out.columns)
    if leaked:
        out = out.drop(columns=list(leaked))
    return out


def main() -> None:
    test_path = find_file([
        "test_cache.csv",
        "data/test_cache.csv",
        "data/raw/test_cache.csv",
    ])
    raw_test = read_any(test_path)
    print(f"Chargement {test_path.name} : {len(raw_test)} lignes")

    if "traffic_index" in raw_test.columns:
        n_miss = int(raw_test["traffic_index"].isna().sum())
        print(f"traffic_index manquants : {n_miss} ({n_miss / len(raw_test):.2%})")

    test_df = prep(raw_test)

    train_path = find_file([
        "data/processed/train_feat.parquet",
        "data/processed/train.parquet",
    ])
    calib_path = find_file([
        "data/processed/calib_feat.parquet",
        "data/processed/calib.parquet",
    ])

    train_df = read_any(train_path)
    calib_df = read_any(calib_path)

    if "hour" not in train_df.columns:
        train_df = prep(train_df)
    if "hour" not in calib_df.columns:
        calib_df = prep(calib_df)

    drop_cols = {
        "duration_min",
        "arrival_ts",
        "departure_ts",
        "trip_id",
        "origin_stop",
        "dest_stop",
        "lower",
        "upper",
        "width",
        "covered",
        "month",
    }
    feature_cols = [
        c for c in train_df.columns
        if c not in drop_cols and c not in FORBIDDEN
    ]
    print(f"Features ({len(feature_cols)}) : {feature_cols}")

    for c in feature_cols:
        if c not in test_df.columns:
            test_df[c] = np.nan

    X_tr = train_df[feature_cols].copy()
    X_ca = calib_df[feature_cols].copy()
    X_te = test_df[feature_cols].copy()

    y_tr = train_df["duration_min"].to_numpy(dtype=float)
    y_ca = calib_df["duration_min"].to_numpy(dtype=float)

    # Détection robuste des colonnes numériques vs catégorielles
    num_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(X_tr[c])]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    # Colonnes catégorielles / texte -> catégorie alignée sur train
    for c in cat_cols:
        X_tr[c] = X_tr[c].astype(str).fillna("unknown")
        X_ca[c] = X_ca[c].astype(str).fillna("unknown")
        X_te[c] = X_te[c].astype(str).fillna("unknown")
        cats = pd.Categorical(X_tr[c]).categories
        X_tr[c] = pd.Categorical(X_tr[c], categories=cats)
        X_ca[c] = pd.Categorical(X_ca[c], categories=cats)
        X_te[c] = pd.Categorical(X_te[c], categories=cats)

    # Colonnes numériques -> conversion + médiane du train
    for c in num_cols:
        X_tr[c] = pd.to_numeric(X_tr[c], errors="coerce")
        X_ca[c] = pd.to_numeric(X_ca[c], errors="coerce")
        X_te[c] = pd.to_numeric(X_te[c], errors="coerce")

        med = X_tr[c].median()
        if pd.isna(med):
            med = 0.0

        X_tr[c] = X_tr[c].fillna(med)
        X_ca[c] = X_ca[c].fillna(med)
        X_te[c] = X_te[c].fillna(med)

    try:
        from lightgbm import LGBMRegressor

        params = dict(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        lo_model = LGBMRegressor(objective="quantile", alpha=0.05, **params)
        hi_model = LGBMRegressor(objective="quantile", alpha=0.95, **params)

        lo_model.fit(X_tr, y_tr)
        hi_model.fit(X_tr, y_tr)

        lo_ca = np.asarray(lo_model.predict(X_ca), dtype=float)
        hi_ca = np.asarray(hi_model.predict(X_ca), dtype=float)
        lo_te = np.asarray(lo_model.predict(X_te), dtype=float)
        hi_te = np.asarray(hi_model.predict(X_te), dtype=float)
        model_name = "lightgbm-quantile"
    except Exception as e:
        print(f"[WARN] LightGBM indisponible ({e}) — fallback lookup")
        tmp = train_df.copy()
        if "is_peak" not in tmp.columns:
            tmp["is_peak"] = 0
        q_lo = tmp.groupby(["mode", "is_peak"])["duration_min"].quantile(0.05).to_dict()
        q_hi = tmp.groupby(["mode", "is_peak"])["duration_min"].quantile(0.95).to_dict()
        g_lo = float(train_df["duration_min"].quantile(0.05))
        g_hi = float(train_df["duration_min"].quantile(0.95))

        def pred_q(df: pd.DataFrame, table: dict, default: float) -> np.ndarray:
            peak = df["is_peak"] if "is_peak" in df.columns else 0
            return np.asarray(
                [
                    float(table.get((str(m), int(p)), default))
                    for m, p in zip(df["mode"].astype(str), peak)
                ],
                dtype=float,
            )

        lo_ca = pred_q(calib_df, q_lo, g_lo)
        hi_ca = pred_q(calib_df, q_hi, g_hi)
        lo_te = pred_q(test_df, q_lo, g_lo)
        hi_te = pred_q(test_df, q_hi, g_hi)
        model_name = "fallback-lookup"

    alpha = 0.10
    qhat = fit_cqr(y_ca, lo_ca, hi_ca, alpha=alpha)
    lower, upper = predict_cqr(lo_te, hi_te, qhat)

    point = np.clip((lo_te + hi_te) / 2.0, lower, upper)
    width = upper - lower

    out = pd.DataFrame({"trip_id": raw_test["trip_id"].values})
    if "departure_ts" in raw_test.columns:
        out["departure_ts"] = raw_test["departure_ts"].values
    if "mode" in raw_test.columns:
        out["mode"] = raw_test["mode"].values
    out["duration_min"] = np.round(point, 3)
    out["lower"] = np.round(lower, 3)
    out["upper"] = np.round(upper, 3)
    out["width"] = np.round(width, 3)

    assert np.all(out["lower"] >= 0)
    assert np.all(out["upper"] >= out["lower"])

    out_path = Path("predictions_test_cache.csv")
    out.to_csv(out_path, index=False)

    print(f"\nModèle utilisé : {model_name}")
    print(f"qhat CQR (alpha={alpha}) : {qhat:.3f} min")
    print(f"Prédictions exportées -> {out_path} ({len(out)} lignes)")
    print(f"Largeur moyenne : {width.mean():.2f} min (min={width.min():.2f}, max={width.max():.2f})")
    print(out.head(5).to_string(index=False))


if __name__ == "__main__":
    main()