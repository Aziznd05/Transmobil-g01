"""Script pour évaluer la couverture du CQR sur le jeu de validation (Mois 9)."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from transmobil.conformal.cqr import fit_cqr, predict_cqr
from transmobil.quantile.crossing import sort_quantiles
from transmobil.quantile.lgbm_quantile import FEATURE_COLS, CATEGORICAL_COLS, QUANTILES

def main():
    print("Chargement des données de calibration et validation...")
    ca = pd.read_parquet("data/processed/calib_feat.parquet")
    va = pd.read_parquet("data/processed/valid_feat.parquet")

    models = {q: joblib.load(f"models/lgbm/q{int(q*100):02d}.joblib") for q in QUANTILES}

    X_ca = ca[FEATURE_COLS].copy()
    X_va = va[FEATURE_COLS].copy()
    for col in CATEGORICAL_COLS:
        X_ca[col] = X_ca[col].astype('category')
        X_va[col] = X_va[col].astype('category')

    y_ca = ca["duration_min"].values
    y_va = va["duration_min"].values

    print("Prédiction des quantiles sur la calibration et la validation...")
    raw_ca = np.column_stack([models[q].predict(X_ca) for q in QUANTILES])
    raw_va = np.column_stack([models[q].predict(X_va) for q in QUANTILES])
    
    preds_ca = sort_quantiles(raw_ca)
    preds_va = sort_quantiles(raw_va)

    lo_ca, hi_ca = preds_ca[:, 0], preds_ca[:, 6]
    lo_va, hi_va = preds_va[:, 0], preds_va[:, 6]

    print("Calibration CQR...")
    qhat = fit_cqr(y_ca, lo_ca, hi_ca, alpha=0.10)
    print(f"Valeur de qhat (élargissement) : {qhat:.2f} minutes")

    lower_va, upper_va = predict_cqr(lo_va, hi_va, qhat)

    covered = (y_va >= lower_va) & (y_va <= upper_va)
    coverage = np.mean(covered)
    
    print("\n--- RÉSULTATS DE LA COUVERTURE ---")
    print(f"Couverture empirique visée : 90.0 %")
    print(f"Couverture empirique réelle : {coverage * 100:.2f} %")
    print(f"Largeur moyenne de l'intervalle : {np.mean(upper_va - lower_va):.2f} minutes")

if __name__ == "__main__":
    main()