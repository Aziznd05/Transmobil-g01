"""EF1.3 + EF1.5 : LightGBM quantile et correction du croisement."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib
from transmobil.quantile.crossing import sort_quantiles, crossing_rate

QUANTILES = [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95]
MODEL_DIR = Path("models/lgbm")

FEATURE_COLS = [
    "line_id", "mode", "n_stops", "distance_km", "hour", "dow",
    "is_weekend", "is_peak_am", "is_peak_pm", "month",
    "weather", "event", "traffic_index", "traffic_missing",
    "driver_experience_y", "vehicle_age_y", "stops_per_km",
    "driver_x_vehicle", "hour_x_mode", "peak_x_weather",
]

CATEGORICAL_COLS = ["line_id", "mode", "weather", "event", "hour_x_mode", "peak_x_weather"]

def _fit_one(X_tr, y_tr, X_va, y_va, q, params, n_rounds=200):
    dtrain = lgb.Dataset(X_tr, y_tr)
    dvalid = lgb.Dataset(X_va, y_va, reference=dtrain)
    
    p = {**params, "objective": "quantile", "alpha": q, "metric": "quantile",
         "verbosity": -1, "learning_rate": 0.05, "num_leaves": 63,
         "feature_fraction": 0.85, "bagging_fraction": 0.8, "bagging_freq": 5}
         
    return lgb.train(p, dtrain, n_rounds, valid_sets=[dvalid],
                     callbacks=[lgb.early_stopping(20, verbose=False)])

def train_all():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    print("Chargement des données...")
    tr = pd.read_parquet("data/processed/train_feat.parquet")
    va = pd.read_parquet("data/processed/valid_feat.parquet")
    
    # Échantillonnage pour aller plus vite
    tr = tr.sample(frac=0.2, random_state=42)
    va = va.sample(frac=0.2, random_state=42)
    print(f"Taille train (échantillon) : {len(tr)} lignes")
    
    X_tr, y_tr = tr[FEATURE_COLS].copy(), tr["duration_min"].values
    X_va, y_va = va[FEATURE_COLS].copy(), va["duration_min"].values
    
    # ⚠️ CORRECTION : Conversion explicite des colonnes textuelles en "category"
    for col in CATEGORICAL_COLS:
        X_tr[col] = X_tr[col].astype('category')
        X_va[col] = X_va[col].astype('category')
    
    best_params = {"num_leaves": 31, "learning_rate": 0.1, "feature_fraction": 0.8}
    
    models = {}
    print("Entraînement des modèles quantiles...")
    for q in QUANTILES:
        print(f" -> Quantile {q}")
        models[q] = _fit_one(X_tr, y_tr, X_va, y_va, q, best_params)
        joblib.dump(models[q], MODEL_DIR / f"q{int(q*100):02d}.joblib")

    print("Entraînement terminé ! Les modèles sont dans models/lgbm/")
    return models

if __name__ == "__main__":
    models = train_all()