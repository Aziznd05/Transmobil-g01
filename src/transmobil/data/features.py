"""Pipeline de features. Interdit toute fuite via arrival_ts."""
import pandas as pd

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ts = out["departure_ts"]
    
    # Variables temporelles
    out["hour"] = ts.dt.hour + ts.dt.minute / 60
    out["dow"] = ts.dt.dayofweek
    out["is_weekend"] = (out["dow"] >= 5).astype(int)
    out["month"] = ts.dt.month
    out["is_peak_am"] = out["hour"].between(6.5, 9.5).astype(int)
    out["is_peak_pm"] = out["hour"].between(16.5, 19.5).astype(int)

    # Interactions
    out["hour_x_mode"] = out["hour"].astype(str) + "_" + out["mode"]
    out["peak_x_weather"] = out["is_peak_am"].astype(str) + out["is_peak_pm"].astype(str) + "_" + out["weather"]

    # Gestion du traffic_index manquant
    out["traffic_missing"] = out["traffic_index"].isna().astype(int)
    out["traffic_index"] = out["traffic_index"].fillna(out["traffic_index"].median())

    # Variables dérivées
    out["stops_per_km"] = out["n_stops"] / out["distance_km"].clip(lower=0.1)
    out["driver_x_vehicle"] = out["driver_experience_y"] * out["vehicle_age_y"]

    # ⚠️ ANTI-FUITE : on supprime explicitement arrival_ts
    out = out.drop(columns=["arrival_ts"], errors="ignore")
    return out

if __name__ == "__main__":
    from pathlib import Path
    proc = Path("data/processed")
    print("Création des features...")
    for name in ["train", "calib", "valid"]:
        p = proc / f"{name}.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            df_feat = build_features(df)
            df_feat.to_parquet(proc / f"{name}_feat.parquet")
            print(f"{name}_feat.parquet généré.")