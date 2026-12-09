"""Chargement, validation et découpage temporel."""
from pathlib import Path
import pandas as pd

DATA_DIR = Path("data/raw")

def load_trips(path: Path = DATA_DIR / "transmobil_trips_2025_01_09.csv") -> pd.DataFrame:
    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path, parse_dates=["departure_ts", "arrival_ts"])
    return df

def split_temporal(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Découpage imposé : Mois 1-7 (train), Mois 8 (calib), Mois 9 (valid)."""
    m = df["departure_ts"].dt.month
    return df[m <= 7].copy(), df[m == 8].copy(), df[m == 9].copy()

if __name__ == "__main__":
    print("Chargement des données...")
    try:
        df = load_trips()
        tr, ca, va = split_temporal(df)
        
        out = Path("data/processed")
        out.mkdir(parents=True, exist_ok=True)
        
        tr.to_parquet(out / "train.parquet")
        ca.to_parquet(out / "calib.parquet")
        va.to_parquet(out / "valid.parquet")
        
        print(f"Succès ! train={len(tr)} | calib={len(ca)} | valid={len(va)}")
    except Exception as e:
        print(f"Erreur : {e}")