"""
scripts/train_model.py
-----------------------
Train a Gradient Boosting wildfire spread rate predictor.

HOW TO USE:
-----------
1. With REAL data (best accuracy):
   - Download NASA FIRMS historical archive: https://firms.modaps.eosdis.nasa.gov/download/
   - Download USFS Fire Occurrence DB: https://www.fs.usda.gov/rds/archive/Catalog/RDS-2013-0009.6
   - Place as data/historical_fires.csv with columns:
       wind_speed, temperature, humidity, ndvi, slope_deg, aspect_deg,
       fuel_moisture_pct, hour_of_day, month, spread_rate_kmh
   - Run: python scripts/train_model.py --data data/historical_fires.csv

2. Without real data (demo mode):
   - Run: python scripts/train_model.py
   - Uses synthetic data based on Rothermel fire physics
   - Still produces a usable model; accuracy improves dramatically with real data.

Output: models/fire_spread_model.pkl + models/scaler.pkl
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

# Add project root to path so we can import from services/utils
sys.path.insert(0, str(Path(__file__).parent.parent))

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score


FEATURE_COLS = [
    "wind_speed",       # m/s
    "temperature",      # °C
    "humidity",         # %
    "ndvi",             # 0–1
    "slope_deg",        # degrees
    "aspect_sin",       # sin(aspect) — encodes aspect circularly
    "aspect_cos",       # cos(aspect)
    "fuel_moisture",    # % (dead fine fuel moisture)
    "hour_of_day",      # 0–23
    "month",            # 1–12
]

MODELS_DIR = Path(__file__).parent.parent / "models"


# ---------------------------------------------------------------------------
# Data generation (Rothermel-inspired physics simulation)
# ---------------------------------------------------------------------------

def generate_synthetic_data(n: int = 8000, seed: int = 42) -> pd.DataFrame:
    """
    Generate physically plausible synthetic fire spread training data.

    Based on Rothermel (1972) surface fire spread model principles:
    - Wind is the dominant driver
    - Low humidity + high temperature accelerate spread
    - High NDVI = more fuel = faster spread
    - Steep upslope aspect increases spread significantly
    - Higher fuel moisture dramatically reduces spread
    """
    rng = np.random.default_rng(seed)

    wind_speed    = rng.uniform(0,  25,  n)   # m/s
    temperature   = rng.uniform(-5, 48,  n)   # °C
    humidity      = rng.uniform(5,  95,  n)   # %
    ndvi          = rng.uniform(0,  0.9, n)
    slope_deg     = rng.uniform(0,  45,  n)   # degrees
    aspect_deg    = rng.uniform(0,  360, n)
    fuel_moisture = rng.uniform(3,  30,  n)   # %
    hour_of_day   = rng.integers(0, 24,  n)
    month         = rng.integers(1, 13,  n)

    # ----- Rothermel-inspired spread rate calculation -----
    # Wind effect (strongest driver, exponential at high speeds)
    wind_effect = 0.4 * wind_speed + 0.015 * wind_speed**2

    # Fuel moisture effect (inverse — wet fuel burns slower)
    # Critical threshold ~30% → fire self-extinguishes above that
    moisture_factor = np.clip(1 - fuel_moisture / 30, 0, 1) ** 1.5

    # Temperature × humidity interaction (hot + dry = dangerous)
    thermo = (temperature / 50) * (1 - humidity / 100)
    thermo = np.clip(thermo, 0, 1)

    # NDVI fuel load (more vegetation = more fuel available)
    fuel_load = ndvi * 0.8 + 0.1

    # Slope effect (Rothermel: fire doubles per ~10° increase upslope)
    slope_rad    = np.radians(slope_deg)
    slope_factor = 1 + 0.08 * slope_deg  # simplified Rothermel slope factor

    # Aspect: fire spreads fastest on south-facing slopes (N hemisphere)
    # (more solar radiation → drier fuel)
    aspect_factor = 1 + 0.15 * np.sin(np.radians(aspect_deg - 180))

    # Diurnal cycle: fires peak 14:00–16:00 local
    diurnal = 0.8 + 0.2 * np.sin(np.pi * (hour_of_day - 6) / 12)
    diurnal = np.clip(diurnal, 0.5, 1.0)

    # Seasonal cycle: summer months (NH) are worst
    seasonal = 0.7 + 0.3 * np.sin(np.pi * (month - 4) / 6)
    seasonal = np.clip(seasonal, 0.4, 1.0)

    # Combine all factors
    spread = (
        (wind_effect * 1.8 +
         thermo * 15 +
         fuel_load * 8)
        * moisture_factor
        * slope_factor
        * aspect_factor
        * diurnal
        * seasonal
    )

    # Add realistic noise
    noise = rng.normal(0, 2, n)
    spread = np.clip(spread + noise, 0.1, 120)

    return pd.DataFrame({
        "wind_speed":    wind_speed,
        "temperature":   temperature,
        "humidity":      humidity,
        "ndvi":          ndvi,
        "slope_deg":     slope_deg,
        "aspect_sin":    np.sin(np.radians(aspect_deg)),
        "aspect_cos":    np.cos(np.radians(aspect_deg)),
        "fuel_moisture": fuel_moisture,
        "hour_of_day":   hour_of_day.astype(float),
        "month":         month.astype(float),
        "spread_rate_kmh": spread,
    })


def load_real_data(csv_path: str) -> pd.DataFrame:
    """
    Load and validate real historical fire data from a CSV.
    Expected columns: wind_speed, temperature, humidity, ndvi,
                      slope_deg, aspect_deg, fuel_moisture_pct,
                      hour_of_day, month, spread_rate_kmh
    """
    df = pd.read_csv(csv_path)
    print(f"[Train] Loaded {len(df)} records from {csv_path}")

    # Rename common alternate column names
    rename = {"fuel_moisture_pct": "fuel_moisture", "aspect_deg": "aspect_deg"}
    df = df.rename(columns=rename)

    if "aspect_deg" in df.columns:
        df["aspect_sin"] = np.sin(np.radians(df["aspect_deg"]))
        df["aspect_cos"] = np.cos(np.radians(df["aspect_deg"]))

    required = FEATURE_COLS + ["spread_rate_kmh"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"CSV missing columns: {missing}")

    df = df[required].dropna()
    print(f"[Train] {len(df)} clean records after dropping NaN rows.")
    return df


# ---------------------------------------------------------------------------
# Training pipeline
# ---------------------------------------------------------------------------

def train(df: pd.DataFrame) -> None:
    X = df[FEATURE_COLS]
    y = df["spread_rate_kmh"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    print("[Train] Fitting Gradient Boosting model…")
    model = GradientBoostingRegressor(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.8,
        min_samples_leaf=10,
        random_state=42,
    )
    model.fit(X_train_s, y_train)

    # Evaluation
    y_pred = model.predict(X_test_s)
    mae    = mean_absolute_error(y_test, y_pred)
    r2     = r2_score(y_test, y_pred)
    cv     = cross_val_score(model, X_train_s, y_train, cv=5, scoring="r2")

    print(f"\n{'='*50}")
    print(f"  Test MAE : {mae:.2f} km/h")
    print(f"  Test R²  : {r2:.4f}")
    print(f"  CV R²    : {cv.mean():.4f} ± {cv.std():.4f}")
    print(f"{'='*50}\n")

    # Feature importance
    print("Feature importances:")
    for feat, imp in sorted(
        zip(FEATURE_COLS, model.feature_importances_),
        key=lambda x: -x[1]
    ):
        bar = "█" * int(imp * 50)
        print(f"  {feat:20s} {bar} {imp:.4f}")

    # Save
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model,  MODELS_DIR / "fire_spread_model.pkl")
    joblib.dump(scaler, MODELS_DIR / "scaler.pkl")

    # Save feature column list so prediction.py can verify alignment
    import json
    with open(MODELS_DIR / "feature_cols.json", "w") as f:
        json.dump(FEATURE_COLS, f)

    print(f"[Train] Model saved to {MODELS_DIR}/")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train wildfire spread ML model")
    parser.add_argument("--data", type=str, default=None,
                        help="Path to historical fires CSV (optional)")
    parser.add_argument("--samples", type=int, default=8000,
                        help="Synthetic samples if no real data (default: 8000)")
    args = parser.parse_args()

    if args.data:
        df = load_real_data(args.data)
    else:
        print(f"[Train] No real data provided — generating {args.samples} synthetic samples.")
        print("[Train] For better accuracy, see README for real data sources.\n")
        df = generate_synthetic_data(n=args.samples)

    train(df)
    print("[Train] Done.")
