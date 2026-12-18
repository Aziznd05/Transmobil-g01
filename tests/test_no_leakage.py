from pathlib import Path
import pandas as pd
import numpy as np

from transmobil.data.features import build_features


def make_raw_df(arrival_ts_values: list[str]) -> pd.DataFrame:
    n = len(arrival_ts_values)
    return pd.DataFrame(
        {
            "departure_ts": pd.date_range("2025-08-01 08:00:00", periods=n, freq="15min"),
            "arrival_ts": pd.to_datetime(arrival_ts_values),
            "duration_min": [25.0] * n,
            "distance_km": [8.0] * n,
            "n_stops": [12] * n,
            "traffic_index": [1.1] * n,
            "driver_experience_y": [5.0] * n,
            "vehicle_age_y": [3.0] * n,
            "mode": ["bus"] * n,
            "weather": ["clear"] * n,
            "line_id": ["L1"] * n,
            "stop_id": ["S1"] * n,
            "is_peak": [1] * n,
            "hour": [8] * n,
            "weekday": [0] * n,
        }
    )


def test_arrival_ts_not_in_features():
    df = make_raw_df(["2025-08-01 08:25:00"])
    feat = build_features(df)
    assert "arrival_ts" not in feat.columns, "FUITE : arrival_ts présent dans les features."


def test_features_invariant_to_arrival_ts():
    df1 = make_raw_df(["2025-08-01 08:25:00"])
    df2 = make_raw_df(["2025-08-01 09:59:00"])

    feat1 = build_features(df1).reset_index(drop=True)
    feat2 = build_features(df2).reset_index(drop=True)

    pd.testing.assert_frame_equal(feat1, feat2)


def test_processed_parquets_no_arrival_ts():
    proc = Path("data/processed")
    if not proc.exists():
        return
    for p in proc.glob("*_feat.parquet"):
        df = pd.read_parquet(p)
        assert "arrival_ts" not in df.columns, f"FUITE dans {p.name}"
        