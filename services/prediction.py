"""
prediction.py
-------------
Wildfire spread prediction engine.

Uses a trained Gradient Boosting ML model when available (models/ directory).
Falls back to the weighted physics formula if the model is not yet trained.

Run scripts/train_model.py once to generate the model files.
"""

import os
import json
import numpy as np
import pandas as pd
from pathlib import Path

from utils.geo_utils import destination_point, wind_to_fire_bearing
from utils.risk_utils import classify_risk

MODELS_DIR = Path(__file__).parent.parent / "models"

# ---------------------------------------------------------------------------
# Load ML model (optional — falls back gracefully)
# ---------------------------------------------------------------------------
_ml_model  = None
_ml_scaler = None
_ml_features = None

def _load_ml_model():
    global _ml_model, _ml_scaler, _ml_features
    model_path  = MODELS_DIR / "fire_spread_model.pkl"
    scaler_path = MODELS_DIR / "scaler.pkl"
    feats_path  = MODELS_DIR / "feature_cols.json"

    if model_path.exists() and scaler_path.exists():
        try:
            import joblib
            _ml_model   = joblib.load(model_path)
            _ml_scaler  = joblib.load(scaler_path)
            _ml_features = json.loads(feats_path.read_text()) if feats_path.exists() else None
            print(f"[Prediction] ML model loaded from {MODELS_DIR}")
        except Exception as exc:
            print(f"[Prediction] Could not load ML model: {exc}. Using formula fallback.")
    else:
        print("[Prediction] No trained model found. Using physics formula. Run scripts/train_model.py to train.")

_load_ml_model()

FORECAST_HOURS = [1, 3, 6]

# ---------------------------------------------------------------------------
# Spread rate
# ---------------------------------------------------------------------------

def compute_spread_rate(
    wind_speed: float,
    temperature: float,
    humidity: float,
    ndvi: float,
    slope_deg: float = 5.0,
    aspect_deg: float = 180.0,
    fuel_moisture: float = 12.0,
) -> float:
    """
    Predict wildfire spread rate in km/h.

    Uses ML model if trained, otherwise falls back to the physics formula.
    """
    if _ml_model is not None and _ml_scaler is not None:
        return _ml_predict(wind_speed, temperature, humidity, ndvi,
                           slope_deg, aspect_deg, fuel_moisture)
    return _formula_predict(wind_speed, temperature, humidity, ndvi,
                            slope_deg, fuel_moisture)


def _ml_predict(ws, temp, hum, ndvi, slope, aspect, fuel_moist) -> float:
    """Use trained Gradient Boosting model."""
    from datetime import datetime
    now = datetime.utcnow()

    features = np.array([[
        ws, temp, hum, ndvi,
        slope,
        np.sin(np.radians(aspect)),
        np.cos(np.radians(aspect)),
        fuel_moist,
        float(now.hour),
        float(now.month),
    ]])

    features_scaled = _ml_scaler.transform(features)
    spread = float(_ml_model.predict(features_scaled)[0])
    return round(max(0.0, spread), 2)


def _formula_predict(ws, temp, hum, ndvi, slope=5.0, fuel_moist=12.0) -> float:
    """Physics-based formula fallback (normalised weighted sum)."""
    _NORM = {
        "wind_speed":  (0.0,  30.0),
        "ndvi":        (0.0,   0.9),
        "temperature": (-10.0, 50.0),
        "humidity":    (0.0,  100.0),
    }
    def norm(v, key):
        lo, hi = _NORM[key]
        return float(np.clip((v - lo) / (hi - lo), 0.0, 1.0))

    slope_factor = 1 + 0.05 * slope
    moist_factor = np.clip(1 - fuel_moist / 30, 0, 1) ** 1.5

    raw = (
        0.4 * norm(ws,   "wind_speed") +
        0.3 * norm(ndvi, "ndvi") +
        0.2 * norm(temp, "temperature") -
        0.1 * norm(hum,  "humidity")
    )
    spread = float(np.clip(raw, 0, 1) * 80 * slope_factor * moist_factor)
    return round(spread, 2)


# ---------------------------------------------------------------------------
# Spread simulation
# ---------------------------------------------------------------------------

def simulate_spread(lat, lon, wind_direction, spread_rate_kmh) -> list:
    """Calculate future fire front positions at 1h, 3h, 6h."""
    fire_bearing = wind_to_fire_bearing(wind_direction)
    positions = []
    for hours in FORECAST_HOURS:
        dist_km = spread_rate_kmh * hours
        flat, flon = destination_point(lat, lon, fire_bearing, dist_km)
        positions.append({
            "hours":       hours,
            "distance_km": round(dist_km, 2),
            "latitude":    round(flat, 5),
            "longitude":   round(flon, 5),
            "risk_level":  classify_risk(spread_rate_kmh),
        })
    return positions


# ---------------------------------------------------------------------------
# Full enrichment pipeline
# ---------------------------------------------------------------------------

def enrich_hotspots(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add NDVI, terrain, spread_rate, risk_level, and spread_positions
    to the hotspot DataFrame.
    """
    from services.ndvi_api    import fetch_ndvi
    from services.terrain_api import fetch_terrain

    df = df.copy()

    ndvi_results    = []
    terrain_results = []

    for _, row in df.iterrows():
        nd = fetch_ndvi(row["latitude"], row["longitude"])
        tr = fetch_terrain(row["latitude"], row["longitude"])
        ndvi_results.append(nd)
        terrain_results.append(tr)

    df["ndvi"]           = [r["ndvi"]           for r in ndvi_results]
    df["ndvi_source"]    = [r["ndvi_source"]     for r in ndvi_results]
    df["elevation_m"]    = [r["elevation_m"]     for r in terrain_results]
    df["slope_deg"]      = [r["slope_deg"]       for r in terrain_results]
    df["aspect_deg"]     = [r["aspect_deg"]      for r in terrain_results]
    df["terrain_source"] = [r["terrain_source"]  for r in terrain_results]

    # Fuel moisture proxy: estimated from humidity + temperature
    df["fuel_moisture"] = (df["humidity"] * 0.25 + (100 - df["temperature"]) * 0.1).clip(3, 30)

    df["spread_rate_kmh"] = df.apply(
        lambda r: compute_spread_rate(
            r["wind_speed"], r["temperature"], r["humidity"],
            r["ndvi"], r["slope_deg"], r["aspect_deg"], r["fuel_moisture"]
        ), axis=1
    )

    df["risk_level"] = df["spread_rate_kmh"].apply(classify_risk)

    df["spread_positions"] = df.apply(
        lambda r: simulate_spread(
            r["latitude"], r["longitude"],
            r["wind_direction"], r["spread_rate_kmh"]
        ), axis=1
    )

    return df
