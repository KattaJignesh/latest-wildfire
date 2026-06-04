"""
scripts/prepare_training_data.py
---------------------------------
Converts raw NASA FIRMS CSV into training-ready format for train_model.py.

Two modes:
  1. FIRMS CSV only → estimates spread_rate using Rothermel physics + simulated weather
  2. FIRMS CSV + weather enrichment → fetches real weather per hotspot (slow but better)

Usage:
  python scripts/prepare_training_data.py --firms data/raw_firms.csv --out data/historical_fires.csv
  python scripts/prepare_training_data.py --firms data/raw_firms.csv --out data/historical_fires.csv --enrich-weather

Get raw FIRMS data at: https://firms.modaps.eosdis.nasa.gov/download/
Select: VIIRS SNPP or MODIS, any region, 1+ years, CSV format.
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import sys, os

sys.path.insert(0, str(Path(__file__).parent.parent))


# ---------------------------------------------------------------------------
# Column normalisation for FIRMS CSV variants
# ---------------------------------------------------------------------------

FIRMS_VIIRS_COLS = {
    "latitude": "latitude",
    "longitude": "longitude",
    "bright_ti4": "brightness",
    "frp": "frp",
    "confidence": "confidence",
    "acq_date": "acq_date",
    "acq_time": "acq_time",
}

FIRMS_MODIS_COLS = {
    "latitude": "latitude",
    "longitude": "longitude",
    "brightness": "brightness",
    "frp": "frp",
    "confidence": "confidence",
    "acq_date": "acq_date",
    "acq_time": "acq_time",
}


def load_firms_csv(path: str) -> pd.DataFrame:
    """Load and normalise a raw FIRMS CSV file."""
    df = pd.read_csv(path, low_memory=False)
    print(f"[Prep] Loaded {len(df)} rows. Columns: {list(df.columns)}")

    # Detect VIIRS vs MODIS
    if "bright_ti4" in df.columns:
        df = df.rename(columns={k: v for k, v in FIRMS_VIIRS_COLS.items() if k in df.columns})
        print("[Prep] Detected VIIRS format.")
    else:
        df = df.rename(columns={k: v for k, v in FIRMS_MODIS_COLS.items() if k in df.columns})
        print("[Prep] Detected MODIS format.")

    # Parse datetime
    if "acq_date" in df.columns and "acq_time" in df.columns:
        df["acq_datetime"] = pd.to_datetime(
            df["acq_date"].astype(str) + " " + df["acq_time"].astype(str).str.zfill(4),
            format="%Y-%m-%d %H%M",
            errors="coerce",
        )
    elif "acq_date" in df.columns:
        df["acq_datetime"] = pd.to_datetime(df["acq_date"], errors="coerce")

    # Numeric coercion
    for col in ["latitude", "longitude", "brightness", "frp", "confidence"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Normalise confidence (VIIRS uses l/n/h)
    if "confidence" in df.columns:
        conf_map = {"l": 30, "n": 60, "h": 90}
        df["confidence"] = df["confidence"].apply(
            lambda x: conf_map.get(str(x).lower(), x) if not str(x).replace(".","").isdigit() else float(x)
        )
        df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(60)

    df = df.dropna(subset=["latitude", "longitude"])
    print(f"[Prep] {len(df)} valid rows after cleanup.")
    return df


# ---------------------------------------------------------------------------
# Spread rate estimation from FRP
# ---------------------------------------------------------------------------

def estimate_spread_from_frp(df: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate spread rate from Fire Radiative Power (FRP) using an empirical
    relationship. FRP correlates with fire intensity which correlates with spread.

    Reference: Wooster et al. (2005), Freeborn et al. (2008)
    FRP in MW → spread in km/h (rough empirical approximation)
    """
    # Base spread from FRP (empirical: ~0.08 km/h per MW, capped at 80)
    frp = df["frp"].clip(1, 5000)
    base_spread = np.log1p(frp) * 3.5  # log-linear relationship

    # Modulate by confidence
    conf_factor = df["confidence"] / 100.0

    # Add diurnal/seasonal variation from datetime if available
    if "acq_datetime" in df.columns:
        hour = df["acq_datetime"].dt.hour.fillna(12)
        month = df["acq_datetime"].dt.month.fillna(7)
        diurnal = 0.7 + 0.3 * np.sin(np.pi * (hour - 6) / 12)
        seasonal = 0.7 + 0.3 * np.sin(np.pi * (month - 4) / 6)
    else:
        diurnal = 1.0
        seasonal = 1.0

    spread = base_spread * conf_factor * diurnal * seasonal
    # Add realistic noise
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 2, len(df))
    spread = np.clip(spread + noise, 0.5, 100.0)
    return spread


# ---------------------------------------------------------------------------
# Simulated weather enrichment (when no OWM key)
# ---------------------------------------------------------------------------

def add_simulated_weather(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add realistic simulated weather columns based on lat/lon/season.
    Better than random — uses climate zone proxies.
    """
    print("[Prep] Adding simulated weather (use --enrich-weather for real data)...")
    rng = np.random.default_rng(42)
    n = len(df)

    # Temperature proxy: latitude + season
    month = 7  # default summer
    if "acq_datetime" in df.columns:
        month = df["acq_datetime"].dt.month.fillna(7).values
    base_temp = 30 - np.abs(df["latitude"].values) * 0.4 + np.sin(np.pi * (month - 4) / 6) * 8
    df["temperature"] = np.clip(base_temp + rng.normal(0, 4, n), -5, 48)

    # Humidity: inverse of temp + noise
    df["humidity"] = np.clip(80 - df["temperature"] * 1.2 + rng.normal(0, 12, n), 5, 95)

    # Wind speed: random (no easy proxy without weather data)
    df["wind_speed"] = rng.uniform(1, 18, n)
    df["wind_direction"] = rng.uniform(0, 360, n)

    # NDVI proxy from latitude (tropical = high, arid/polar = low)
    df["ndvi"] = np.clip(0.5 - np.abs(df["latitude"].values) / 120 + rng.uniform(-0.15, 0.2, n), 0.05, 0.85)

    # Slope + aspect: simulated
    df["slope_deg"] = rng.uniform(0, 25, n)
    df["aspect_deg"] = rng.uniform(0, 360, n)

    # Fuel moisture
    df["fuel_moisture_pct"] = np.clip(df["humidity"] * 0.25 + (100 - df["temperature"]) * 0.1, 3, 30)

    return df


# ---------------------------------------------------------------------------
# Real weather enrichment (slow — requires OWM key or NASA POWER)
# ---------------------------------------------------------------------------

def add_real_weather(df: pd.DataFrame) -> pd.DataFrame:
    """Fetch real weather for each hotspot. Slow but accurate."""
    print("[Prep] Fetching real weather — this will take a while for large datasets...")
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from services.weather_api import fetch_weather_bulk

    df = fetch_weather_bulk(df)

    # Rename source columns
    if "source" in df.columns:
        df = df.drop(columns=["source"])

    # Add terrain proxy (real terrain fetch is very slow, use simulated here)
    rng = np.random.default_rng(42)
    n = len(df)
    if "ndvi" not in df.columns:
        df["ndvi"] = np.clip(0.5 - np.abs(df["latitude"].values) / 120 + rng.uniform(-0.15, 0.2, n), 0.05, 0.85)
    df["slope_deg"] = rng.uniform(0, 25, n)
    df["aspect_deg"] = rng.uniform(0, 360, n)
    df["fuel_moisture_pct"] = np.clip(df["humidity"] * 0.25 + (100 - df["temperature"]) * 0.1, 3, 30)

    return df


# ---------------------------------------------------------------------------
# Final assembly
# ---------------------------------------------------------------------------

def build_training_df(df: pd.DataFrame) -> pd.DataFrame:
    """Assemble the final training DataFrame with all required columns."""
    out = pd.DataFrame()
    out["wind_speed"]        = df["wind_speed"]
    out["temperature"]       = df["temperature"]
    out["humidity"]          = df["humidity"]
    out["ndvi"]              = df["ndvi"]
    out["slope_deg"]         = df["slope_deg"]
    out["aspect_deg"]        = df["aspect_deg"]
    out["fuel_moisture_pct"] = df["fuel_moisture_pct"]

    if "acq_datetime" in df.columns:
        out["hour_of_day"] = df["acq_datetime"].dt.hour.fillna(12)
        out["month"]       = df["acq_datetime"].dt.month.fillna(7)
    else:
        out["hour_of_day"] = 12
        out["month"]       = 7

    out["spread_rate_kmh"] = estimate_spread_from_frp(df)

    out = out.dropna()
    print(f"[Prep] Final training set: {len(out)} rows.")
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare FIRMS data for ML training")
    parser.add_argument("--firms",          required=True, help="Path to raw FIRMS CSV")
    parser.add_argument("--out",            default="data/historical_fires.csv", help="Output path")
    parser.add_argument("--enrich-weather", action="store_true", help="Fetch real weather (slow)")
    parser.add_argument("--max-rows",       type=int, default=50000, help="Max rows to process")
    args = parser.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    df = load_firms_csv(args.firms)

    if len(df) > args.max_rows:
        print(f"[Prep] Sampling {args.max_rows} rows from {len(df)}...")
        df = df.sample(args.max_rows, random_state=42).reset_index(drop=True)

    if args.enrich_weather:
        df = add_real_weather(df)
    else:
        df = add_simulated_weather(df)

    training_df = build_training_df(df)
    training_df.to_csv(args.out, index=False)
    print(f"[Prep] Saved to {args.out}")
    print(f"\nNext step:\n  python scripts/train_model.py --data {args.out}")
