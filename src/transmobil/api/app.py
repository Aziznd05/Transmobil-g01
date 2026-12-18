from __future__ import annotations

import json
import os
import sqlite3
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from transmobil.conformal.aci import AdaptiveConformalCQR
from transmobil.conformal.cqr import CQRConformalRegressor
from transmobil.metrics.interval_metrics import (
    conditional_coverage_table,
    coverage,
    mean_width,
    winkler_score,
)

# ---------------------------------------------------------------------------
# Chemins & constantes
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[3]
DB_PATH = Path(os.getenv("TRANSMOBIL_DB", ROOT / "logs" / "transmobil.sqlite3"))
MODEL_PATH = Path(os.getenv("TRANSMOBIL_MODEL", ROOT / "models" / "cqr_model.joblib"))

FORBIDDEN_FEATURES = {"arrival_ts"}
STATE: dict[str, Any] = {}


def _candidate_roots() -> list[Path]:
    roots = [ROOT, Path.cwd()]
    if ROOT.parent not in roots:
        roots.append(ROOT.parent)
    return roots


def find_project_file(rel_path: str) -> Path | None:
    for base in _candidate_roots():
        p = base / rel_path
        if p.exists():
            return p
        p2 = base / "transmobil-g01" / rel_path
        if p2.exists():
            return p2
    return None


def assert_no_leakage(feature_cols: list[str]) -> None:
    leaked = FORBIDDEN_FEATURES.intersection(feature_cols)
    if leaked:
        raise ValueError(
            f"FUITE DE DONNEES : colonnes interdites dans les features: {sorted(leaked)}"
        )


def _read_any(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


# ---------------------------------------------------------------------------
# Modèle quantile de secours (si pas de joblib)
# ---------------------------------------------------------------------------
class LookupQuantileModel:
    def __init__(self, q: float):
        self.q = q
        self.global_: float = 0.0
        self.by_mode_peak_: dict[tuple[str, int], float] = {}
        self.by_mode_: dict[str, float] = {}

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LookupQuantileModel":
        y = np.asarray(y, dtype=float)
        y = y[np.isfinite(y)]
        if len(y) == 0:
            self.global_ = 0.0
            return self
        self.global_ = float(np.quantile(y, self.q))

        tmp = X.copy()
        tmp["_y"] = np.asarray(y, dtype=float)[: len(tmp)]

        if "mode" in tmp.columns:
            for mode, g in tmp.groupby("mode"):
                self.by_mode_[str(mode)] = float(np.quantile(g["_y"], self.q))

        if {"mode", "is_peak"}.issubset(tmp.columns):
            for (mode, peak), g in tmp.groupby(["mode", "is_peak"]):
                self.by_mode_peak_[(str(mode), int(peak))] = float(
                    np.quantile(g["_y"], self.q)
                )
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        n = len(X)
        out = np.full(n, self.global_, dtype=float)
        has_mode = "mode" in X.columns
        has_peak = "is_peak" in X.columns

        for i in range(n):
            mode = str(X["mode"].iloc[i]) if has_mode else "bus"
            peak = int(X["is_peak"].iloc[i]) if has_peak else 0
            key = (mode, peak)
            if key in self.by_mode_peak_:
                out[i] = self.by_mode_peak_[key]
            elif mode in self.by_mode_:
                out[i] = self.by_mode_[mode]
        return out


# ---------------------------------------------------------------------------
# Chargement des données / modèle
# ---------------------------------------------------------------------------
def _find_train_calib_files() -> tuple[Path | None, Path | None, Path | None]:
    train = find_project_file("data/processed/train_feat.parquet") or find_project_file(
        "data/processed/train.parquet"
    )
    calib = find_project_file("data/processed/calib_feat.parquet") or find_project_file(
        "data/processed/calib.parquet"
    )
    valid = find_project_file("data/processed/valid_feat.parquet") or find_project_file(
        "data/processed/valid.parquet"
    )
    raw_csv = find_project_file("data/transmobil_trips_2025_01_09.csv")
    predictions_csv = find_project_file("predictions.csv")

    if train is None and raw_csv is not None:
        train = raw_csv
    if calib is None and raw_csv is not None:
        calib = raw_csv
    if train is None and predictions_csv is not None:
        train = predictions_csv
    if calib is None and predictions_csv is not None:
        calib = predictions_csv

    return train, calib, valid


def _find_raw_data() -> Path | None:
    candidates = [
        "data/transmobil_trips_2025_01_09.csv",
        "predictions.csv",
        "data/processed/valid_feat.parquet",
        "data/processed/valid.parquet",
        "data/processed/train_feat.parquet",
    ]
    for rel in candidates:
        p = find_project_file(rel)
        if p is not None:
            return p
    proc = find_project_file("data/processed")
    if proc is not None and proc.is_dir():
        parquets = sorted(proc.glob("*.parquet"))
        if parquets:
            return parquets[0]
    return None


def _prepare_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "departure_ts" in out.columns:
        ts = pd.to_datetime(out["departure_ts"], errors="coerce")
        if "hour" not in out.columns:
            out["hour"] = ts.dt.hour + ts.dt.minute / 60.0
        if "weekday" not in out.columns:
            out["weekday"] = ts.dt.day_of_week
        if "month" not in out.columns:
            out["month"] = ts.dt.month

    if "hour" not in out.columns:
        out["hour"] = 8.0
    if "weekday" not in out.columns:
        out["weekday"] = 0
    if "month" not in out.columns:
        out["month"] = 1

    if "is_peak" not in out.columns:
        out["is_peak"] = out["hour"].isin([7, 8, 9, 16, 17, 18, 19]).astype(int)

    if "mode" not in out.columns:
        out["mode"] = "bus"

    out["duration_min"] = pd.to_numeric(out["duration_min"], errors="coerce")
    out = out.dropna(subset=["duration_min"]).copy()
    return out


def _load_fallback_predictor() -> dict[str, Any]:
    train_path, calib_path, _ = _find_train_calib_files()
    if train_path is None or calib_path is None:
        raise RuntimeError(
            "Aucun fichier de donnees trouve (predictions.csv, parquet ou CSV brut)."
        )

    train_df = _prepare_df(_read_any(train_path))
    calib_df = _prepare_df(_read_any(calib_path))

    if train_path == calib_path:
        cut = max(50, int(len(train_df) * 0.8))
        calib_df = train_df.iloc[cut:].copy()
        train_df = train_df.iloc[:cut].copy()

    preferred_cols = [
        "mode",
        "hour",
        "weekday",
        "is_peak",
        "weather",
        "traffic_index",
        "line_id",
        "stop_id",
    ]
    feature_cols = [c for c in preferred_cols if c in train_df.columns]
    assert_no_leakage(feature_cols)

    for c in feature_cols:
        if c not in calib_df.columns:
            calib_df[c] = train_df[c].iloc[0]

    lo_model = LookupQuantileModel(0.05)
    hi_model = LookupQuantileModel(0.95)
    cqr = CQRConformalRegressor(
        model_lo=lo_model,
        model_hi=hi_model,
        alpha=0.1,
    )
    cqr.fit(
        train_df[feature_cols],
        train_df["duration_min"].to_numpy(dtype=float),
        calib_df[feature_cols],
        calib_df["duration_min"].to_numpy(dtype=float),
    )
    return {
        "model": cqr,
        "feature_cols": feature_cols,
        "alpha": 0.1,
        "version": f"cqr-fallback-{train_path.name}",
    }


def _load_predictor() -> dict[str, Any]:
    if MODEL_PATH.exists():
        try:
            import joblib

            obj = joblib.load(MODEL_PATH)
            if isinstance(obj, dict) and "model" in obj:
                cols = list(obj.get("feature_cols", []))
                assert_no_leakage(cols)
                return {
                    "model": obj["model"],
                    "feature_cols": cols,
                    "alpha": float(obj.get("alpha", 0.1)),
                    "version": str(obj.get("version", "cqr-joblib")),
                }
        except Exception:
            pass
    return _load_fallback_predictor()


def _init_aci_from_disk(model: Any, alpha: float) -> AdaptiveConformalCQR:
    aci = AdaptiveConformalCQR(alpha_target=alpha, gamma=0.02)

    replay_path = find_project_file("logs/aci_replay.csv")
    if replay_path is not None:
        try:
            df = pd.read_csv(replay_path)
            if {"qhat", "alpha_t"}.issubset(df.columns) and len(df) > 0:
                aci.qhat_ = float(df["qhat"].iloc[-1])
                aci.alpha_t_ = float(df["alpha_t"].iloc[-1])
                aci.scores_ = [aci.qhat_] * 100
                return aci
        except Exception:
            pass

    pred_csv = find_project_file("predictions.csv")
    if pred_csv is not None:
        try:
            pdf = pd.read_csv(pred_csv)
            if {"lower", "upper"}.issubset(pdf.columns) and len(pdf) > 0:
                widths = (pdf["upper"].to_numpy() - pdf["lower"].to_numpy()) / 2.0
                q_med = float(np.nanmedian(widths))
                if np.isfinite(q_med) and q_med > 0:
                    aci.qhat_ = q_med
                    aci.scores_ = [q_med] * 100
                    return aci
        except Exception:
            pass

    q0 = float(getattr(model, "q_hat_", 0.0) or 0.0)
    aci.qhat_ = max(0.0, q0)
    aci.scores_ = [aci.qhat_] * 100 if aci.qhat_ > 0 else []
    return aci


# ---------------------------------------------------------------------------
# SQLite
# ---------------------------------------------------------------------------
def init_db() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                y_true REAL NOT NULL,
                lower REAL NOT NULL,
                upper REAL NOT NULL,
                covered INTEGER NOT NULL,
                alpha_t REAL,
                qhat REAL,
                meta TEXT
            )
            """
        )
        conn.commit()


def get_feedback_df(limit: int = 500) -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM feedback ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()

    if not rows:
        return pd.DataFrame(
            columns=["id", "ts", "y_true", "lower", "upper", "covered", "alpha_t", "qhat", "meta"]
        )

    df = pd.DataFrame([dict(r) for r in rows]).sort_values("id").reset_index(drop=True)
    df["width"] = df["upper"] - df["lower"]
    return df


# ---------------------------------------------------------------------------
# Lifespan FastAPI
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    pred = _load_predictor()
    STATE["predictor"] = pred
    STATE["aci"] = _init_aci_from_disk(pred["model"], pred["alpha"])
    STATE["started_at"] = datetime.now(timezone.utc).isoformat()
    yield


app = FastAPI(title="TransMobil SA API", version="1.0.0", lifespan=lifespan)


# ---------------------------------------------------------------------------
# Schémas Pydantic
# ---------------------------------------------------------------------------
class PredictRequest(BaseModel):
    mode: str = Field(..., description="Mode de transport (bus, brt, minibus)")
    hour: int = Field(..., ge=0, le=23, description="Heure de depart (0-23)")
    weekday: int = Field(0, ge=0, le=6, description="Jour de la semaine (0=lundi)")
    weather: str = Field("clear")
    traffic_index: float | None = Field(None, ge=0)
    is_peak: int | None = Field(None, ge=0, le=1)
    line_id: str | None = None
    stop_id: str | None = None


class PredictResponse(BaseModel):
    trip_id: str
    duration_min: float
    lower: float
    upper: float
    width: float
    alpha: float
    model_version: str


class FeedbackRequest(BaseModel):
    y_true: float = Field(..., ge=0)
    lower: float = Field(..., ge=0)
    upper: float = Field(..., ge=0)
    lo_raw: float | None = None
    hi_raw: float | None = None
    trip_id: str | None = None
    segment: dict[str, Any] | None = None


class ChatRequest(BaseModel):
    messages: list[dict[str, Any]] = Field(..., min_length=1)


# ---------------------------------------------------------------------------
# Prédiction
# ---------------------------------------------------------------------------
def _extract_raw_quantiles(model: CQRConformalRegressor, X: pd.DataFrame) -> tuple[float, float]:
    if hasattr(model, "_predict_raw"):
        lo, hi = model._predict_raw(X)
        return float(lo[0]), float(hi[0])

    lo_m = getattr(model, "model_lo", None)
    hi_m = getattr(model, "model_hi", None)
    if lo_m is not None and hi_m is not None:
        lo = float(np.asarray(lo_m.predict(X), dtype=float)[0])
        hi = float(np.asarray(hi_m.predict(X), dtype=float)[0])
        return min(lo, hi), max(lo, hi)

    lower, upper = model.predict_interval(X)
    return float(lower[0]), float(upper[0])


def _predict_interval_from_req(req: PredictRequest) -> tuple[float, float, float, float]:
    pred = STATE["predictor"]
    aci: AdaptiveConformalCQR = STATE["aci"]
    model: CQRConformalRegressor = pred["model"]

    row = req.model_dump()
    if row.get("is_peak") is None:
        row["is_peak"] = int(req.hour in (7, 8, 9, 16, 17, 18, 19))

    X = pd.DataFrame([row])
    for c in pred["feature_cols"]:
        if c not in X.columns:
            X[c] = "unknown" if c in {"weather", "line_id", "stop_id"} else 0.0

    if "traffic_index" in X.columns and pd.isna(X["traffic_index"].iloc[0]):
        X["traffic_index"] = 1.0

    X = X[pred["feature_cols"]]

    lo0, hi0 = _extract_raw_quantiles(model, X)
    q = float(aci.qhat_)
    lower = max(0.0, lo0 - q)
    upper = max(hi0 + q, lower)
    point = float(np.clip((lo0 + hi0) / 2.0, lower, upper))
    return point, lower, upper, upper - lower


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> dict[str, Any]:
    pred = STATE.get("predictor", {})
    aci: AdaptiveConformalCQR | None = STATE.get("aci")
    return {
        "status": "ok",
        "model_version": pred.get("version"),
        "feature_cols": pred.get("feature_cols", []),
        "alpha_t": None if aci is None else aci.alpha_t_,
        "qhat": None if aci is None else aci.qhat_,
        "db": str(DB_PATH),
        "started_at": STATE.get("started_at"),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    point, lower, upper, width = _predict_interval_from_req(req)
    pred = STATE["predictor"]
    aci: AdaptiveConformalCQR = STATE["aci"]
    return PredictResponse(
        trip_id=str(uuid.uuid4()),
        duration_min=round(point, 3),
        lower=round(lower, 3),
        upper=round(upper, 3),
        width=round(width, 3),
        alpha=aci.alpha_t_,
        model_version=pred["version"],
    )


@app.post("/feedback")
def feedback(req: FeedbackRequest) -> dict[str, Any]:
    aci: AdaptiveConformalCQR = STATE["aci"]
    y = np.array([req.y_true], dtype=float)
    lower = np.array([req.lower], dtype=float)
    upper = np.array([req.upper], dtype=float)
    lo_raw = None if req.lo_raw is None else np.array([req.lo_raw], dtype=float)
    hi_raw = None if req.hi_raw is None else np.array([req.hi_raw], dtype=float)

    res = aci.update(y, lower, upper, lo_raw=lo_raw, hi_raw=hi_raw)
    covered = int(lower[0] <= req.y_true <= upper[0])

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO feedback (ts, y_true, lower, upper, covered, alpha_t, qhat, meta)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now(timezone.utc).isoformat(),
                req.y_true,
                req.lower,
                req.upper,
                covered,
                aci.alpha_t_,
                aci.qhat_,
                json.dumps(req.segment or {}, ensure_ascii=False),
            ),
        )
        conn.commit()

    return {
        "status": "updated",
        "covered": bool(covered),
        "alpha_t": aci.alpha_t_,
        "qhat": aci.qhat_,
        "batch_coverage": res.get("batch_coverage"),
    }


@app.get("/coverage")
def get_coverage(limit: int = 500) -> dict[str, Any]:
    aci: AdaptiveConformalCQR = STATE["aci"]
    df = get_feedback_df(limit=limit)

    out: dict[str, Any] = {
        "target_coverage": 1.0 - aci.alpha_target,
        "alpha_target": aci.alpha_target,
        "alpha_t": aci.alpha_t_,
        "qhat": aci.qhat_,
        "n_feedback": int(len(df)),
    }

    if not df.empty:
        y = df["y_true"].to_numpy(dtype=float)
        lo = df["lower"].to_numpy(dtype=float)
        hi = df["upper"].to_numpy(dtype=float)
        out["rolling_coverage"] = coverage(y, lo, hi)
        out["mean_width"] = mean_width(lo, hi)
        out["winkler"] = winkler_score(y, lo, hi, alpha=aci.alpha_target)
        out["last_ts"] = str(df["ts"].iloc[-1])

    pred_csv = find_project_file("predictions.csv")
    if pred_csv is not None:
        try:
            pdf = pd.read_csv(pred_csv)
            if {"mode", "duration_min", "lower", "upper"}.issubset(pdf.columns):
                tab = conditional_coverage_table(pdf, ["mode"])
                out["validation_by_mode"] = tab.to_dict(orient="records")
        except Exception:
            pass

    return out


@app.post("/chat")
def chat(req: ChatRequest) -> dict[str, Any]:
    from transmobil.agent.agent import run_agent

    def ctx_predict(**kwargs) -> dict[str, Any]:
        clean = {
            "mode": str(kwargs.get("mode", "bus")),
            "hour": int(kwargs.get("hour", 8)),
            "weekday": int(kwargs.get("weekday", 0)),
            "weather": str(kwargs.get("weather", "clear")),
            "traffic_index": kwargs.get("traffic_index"),
            "is_peak": kwargs.get("is_peak"),
            "line_id": kwargs.get("line_id"),
            "stop_id": kwargs.get("stop_id"),
        }
        r = PredictRequest(**clean)
        point, lower, upper, width = _predict_interval_from_req(r)
        return {
            "duration_min": round(point, 3),
            "lower": round(lower, 3),
            "upper": round(upper, 3),
            "width": round(width, 3),
            "alpha": STATE["aci"].alpha_t_,
            "model_version": STATE["predictor"]["version"],
        }

    def ctx_conditional_coverage(segment_cols: list[str] | None = None, **kwargs) -> dict[str, Any]:
        pred_csv = find_project_file("predictions.csv")
        if pred_csv is None:
            return {"error": "predictions.csv absent"}
        pdf = pd.read_csv(pred_csv)
        cols = [c for c in (segment_cols or ["mode"]) if c in pdf.columns]
        if not cols:
            return {"error": "Aucune colonne de segment disponible"}
        tab = conditional_coverage_table(pdf, cols)
        return {"segment_cols": cols, "rows": tab.to_dict(orient="records")}

    def ctx_context_info(hour: int | None = None, **kwargs) -> dict[str, Any]:
        data_path = _find_raw_data()
        if data_path is None:
            return {"traffic_index_mean": 1.0, "weather_mode": "clear"}
        df = _read_any(data_path)
        res: dict[str, Any] = {}
        if "traffic_index" in df.columns:
            if hour is not None and "hour" in df.columns:
                sub = df[df["hour"] == int(hour)]
                res["traffic_index_mean"] = (
                    float(sub["traffic_index"].mean())
                    if len(sub)
                    else float(df["traffic_index"].mean())
                )
            else:
                res["traffic_index_mean"] = float(df["traffic_index"].mean())
        if "weather" in df.columns and len(df):
            res["weather_mode"] = str(df["weather"].mode().iloc[0])
        return res

    context = {
        "predict": ctx_predict,
        "coverage": lambda **kw: get_coverage(limit=int(kw.get("limit", 500))),
        "conditional_coverage": ctx_conditional_coverage,
        "aci_state": lambda **kw: {
            "alpha_target": STATE["aci"].alpha_target,
            "alpha_t": STATE["aci"].alpha_t_,
            "qhat": STATE["aci"].qhat_,
            "gamma": STATE["aci"].gamma,
        },
        "model_info": lambda **kw: {
            "version": STATE["predictor"]["version"],
            "feature_cols": STATE["predictor"]["feature_cols"],
            "alpha": STATE["predictor"]["alpha"],
        },
        "context_info": ctx_context_info,
        "feedback": lambda **kw: feedback(
            FeedbackRequest(
                y_true=float(kw["y_true"]),
                lower=float(kw["lower"]),
                upper=float(kw["upper"]),
                lo_raw=kw.get("lo_raw"),
                hi_raw=kw.get("hi_raw"),
            )
        ),
    }

    return run_agent(req.messages, context)