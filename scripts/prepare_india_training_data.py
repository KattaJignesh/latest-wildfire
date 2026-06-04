"""
scripts/prepare_india_training_data.py
---------------------------------------
Generates India-specific training data for the wildfire spread ML model.

Two modes:
  1. Synthetic (default) — Rothermel physics + Indian climate zones (8000 samples)
  2. Real FIRMS          — processes downloaded NASA FIRMS CSV for India

For real data:
  1. Go to: https://firms.modaps.eosdis.nasa.gov/download/
  2. Select: VIIRS SNPP or MODIS | South Asia region | 2+ years | CSV
  3. Save as: data/india_firms_raw.csv
  4. Run: python scripts/prepare_india_training_data.py --firms data/india_firms_raw.csv

Without real data:
  python scripts/prepare_india_training_data.py
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent))


# ---------------------------------------------------------------------------
# India climate zone profiles (matches weather_api.py)
# ---------------------------------------------------------------------------

def _get_india_climate(lat: float, lon: float, month: int) -> dict:
    """Return realistic weather ranges for an India location + month."""

    # Zone detection
    if lat > 22 and lon > 89:         zone = "northeast"
    elif lon < 77 and lat < 15:       zone = "western_ghats"
    elif lon < 74 and lat > 22:       zone = "arid_northwest"
    elif lat > 25 and lon > 75:       zone = "indo_gangetic"
    elif lat > 30:                    zone = "himalayan"
    else:                             zone = "deccan"

    # Season
    if month in (3, 4, 5):   season = "pre_monsoon"
    elif month in (6, 7, 8, 9): season = "monsoon"
    elif month in (10, 11):  season = "post_monsoon"
    else:                     season = "winter"

    profiles = {
        ("deccan",        "pre_monsoon"):   dict(temp=(32,44), hum=(15,35), wind=(4,12)),
        ("deccan",        "monsoon"):       dict(temp=(25,33), hum=(70,92), wind=(3,8)),
        ("deccan",        "post_monsoon"):  dict(temp=(22,32), hum=(40,65), wind=(2,7)),
        ("deccan",        "winter"):        dict(temp=(18,28), hum=(30,55), wind=(2,6)),

        ("arid_northwest","pre_monsoon"):   dict(temp=(38,48), hum=(8,20),  wind=(6,18)),
        ("arid_northwest","monsoon"):       dict(temp=(30,40), hum=(35,60), wind=(4,10)),
        ("arid_northwest","post_monsoon"):  dict(temp=(25,35), hum=(20,40), wind=(3,8)),
        ("arid_northwest","winter"):        dict(temp=(10,22), hum=(25,45), wind=(3,9)),

        ("indo_gangetic",  "pre_monsoon"):  dict(temp=(30,43), hum=(20,45), wind=(5,14)),
        ("indo_gangetic",  "monsoon"):      dict(temp=(27,35), hum=(65,90), wind=(3,9)),
        ("indo_gangetic",  "post_monsoon"): dict(temp=(22,32), hum=(40,65), wind=(2,7)),
        ("indo_gangetic",  "winter"):       dict(temp=(8,20),  hum=(45,70), wind=(2,6)),

        ("himalayan",      "pre_monsoon"):  dict(temp=(8,22),  hum=(25,50), wind=(5,15)),
        ("himalayan",      "monsoon"):      dict(temp=(12,22), hum=(65,88), wind=(3,8)),
        ("himalayan",      "post_monsoon"): dict(temp=(5,18),  hum=(35,60), wind=(3,10)),
        ("himalayan",      "winter"):       dict(temp=(-5,10), hum=(40,65), wind=(4,12)),

        ("northeast",      "pre_monsoon"):  dict(temp=(25,35), hum=(55,75), wind=(3,8)),
        ("northeast",      "monsoon"):      dict(temp=(22,30), hum=(80,95), wind=(2,6)),
        ("northeast",      "post_monsoon"): dict(temp=(18,28), hum=(55,75), wind=(2,5)),
        ("northeast",      "winter"):       dict(temp=(10,22), hum=(45,65), wind=(2,5)),

        ("western_ghats",  "pre_monsoon"):  dict(temp=(28,38), hum=(50,70), wind=(4,10)),
        ("western_ghats",  "monsoon"):      dict(temp=(22,30), hum=(85,98), wind=(3,8)),
        ("western_ghats",  "post_monsoon"): dict(temp=(20,30), hum=(65,82), wind=(2,6)),
        ("western_ghats",  "winter"):       dict(temp=(18,28), hum=(55,72), wind=(2,5)),
    }

    key = (zone, season)
    if key not in profiles:
        key = ("deccan", season) if (zone, season) not in profiles else key

    p = profiles.get(key, dict(temp=(28,38), hum=(30,55), wind=(3,10)))
    return {**p, "zone": zone, "season": season,
            "is_fire_season": season == "pre_monsoon"}


# ---------------------------------------------------------------------------
# Synthetic India data generation
# ---------------------------------------------------------------------------

def generate_india_synthetic(n: int = 10000, seed: int = 42) -> pd.DataFrame:
    """
    Generate India-specific synthetic training data.
    Samples from real Indian fire hotspot locations weighted by FSI fire frequency.
    """
    rng = np.random.default_rng(seed)

    # Indian fire seed locations with weights (FSI annual report data)
    seeds = [
        (20.5, 84.5, "Odisha",          9),
        (21.2, 83.8, "Odisha",          9),
        (21.5, 81.5, "Chhattisgarh",    8),
        (20.8, 82.1, "Chhattisgarh",    8),
        (23.5, 78.5, "Madhya Pradesh",  7),
        (22.8, 79.2, "Madhya Pradesh",  7),
        (23.2, 85.5, "Jharkhand",       6),
        (30.2, 79.5, "Uttarakhand",     5),
        (29.8, 80.1, "Uttarakhand",     5),
        (31.5, 77.2, "Himachal Pradesh",4),
        (17.5, 80.5, "Andhra Pradesh",  4),
        (18.2, 79.5, "Telangana",       4),
        (20.5, 79.0, "Maharashtra",     4),
        (14.5, 76.5, "Karnataka",       3),
        (11.5, 76.5, "Kerala",          2),
        (11.2, 77.8, "Tamil Nadu",      2),
        (24.8, 94.0, "Manipur",         4),
        (25.5, 94.5, "Nagaland",        4),
        (25.0, 93.5, "Assam",           4),
        (25.5, 73.5, "Rajasthan",       3),
        (22.5, 73.5, "Gujarat",         3),
    ]

    weights = np.array([s[3] for s in seeds], dtype=float)
    weights /= weights.sum()

    rows = []
    for _ in range(n):
        # Sample seed location
        idx  = rng.choice(len(seeds), p=weights)
        slat, slon, region, _ = seeds[idx]

        lat = slat + rng.uniform(-0.8, 0.8)
        lon = slon + rng.uniform(-0.8, 0.8)
        month = int(rng.integers(1, 13))
        hour  = int(rng.integers(0, 24))

        climate = _get_india_climate(lat, lon, month)

        # Sample weather from climate ranges
        temp     = float(rng.uniform(*climate["temp"]))
        humidity = float(rng.uniform(*climate["hum"]))
        wind     = float(rng.uniform(*climate["wind"]))
        aspect   = float(rng.uniform(0, 360))

        # Slope: steeper in Himalayas/Western Ghats, flatter in plains
        if climate["zone"] in ("himalayan", "western_ghats"):
            slope = float(rng.uniform(5, 45))
        elif climate["zone"] in ("arid_northwest", "indo_gangetic"):
            slope = float(rng.uniform(0, 10))
        else:
            slope = float(rng.uniform(0, 25))

        # NDVI: higher in wet zones, lower in arid/fire-prone areas
        ndvi_base = {
            "northeast": 0.65, "western_ghats": 0.60,
            "himalayan": 0.45, "deccan": 0.35,
            "indo_gangetic": 0.40, "arid_northwest": 0.18,
        }.get(climate["zone"], 0.35)
        ndvi = float(np.clip(ndvi_base + rng.uniform(-0.15, 0.2), 0.05, 0.85))

        # Reduce NDVI in dry season (pre-monsoon = stressed vegetation)
        if climate["is_fire_season"]:
            ndvi = float(np.clip(ndvi - 0.1, 0.05, 0.85))

        fuel_moisture = float(np.clip(humidity * 0.25 + (100 - temp) * 0.1, 3, 30))

        # ---- Rothermel-inspired spread rate with India-specific tuning ----
        wind_effect   = 0.4 * wind + 0.015 * wind**2
        moist_factor  = float(np.clip(1 - fuel_moisture / 30, 0, 1) ** 1.5)
        thermo        = float(np.clip((temp / 50) * (1 - humidity / 100), 0, 1))
        fuel_load     = ndvi * 0.8 + 0.1
        slope_factor  = 1 + 0.08 * slope
        aspect_factor = 1 + 0.15 * np.sin(np.radians(aspect - 180))
        diurnal       = 0.8 + 0.2 * np.sin(np.pi * (hour - 6) / 12)
        diurnal       = float(np.clip(diurnal, 0.5, 1.0))
        # India fire season boost (March-May fires are historically more intense)
        season_boost  = 1.3 if climate["is_fire_season"] else 0.8

        spread = (
            (wind_effect * 1.8 + thermo * 15 + fuel_load * 8)
            * moist_factor * slope_factor * aspect_factor * diurnal * season_boost
        )
        noise  = rng.normal(0, 2)
        spread = float(np.clip(spread + noise, 0.1, 100))

        rows.append({
            "wind_speed":        wind,
            "temperature":       temp,
            "humidity":          humidity,
            "ndvi":              ndvi,
            "slope_deg":         slope,
            "aspect_deg":        aspect,
            "fuel_moisture_pct": fuel_moisture,
            "hour_of_day":       float(hour),
            "month":             float(month),
            "spread_rate_kmh":   spread,
            "region":            region,
            "climate_zone":      climate["zone"],
            "season":            climate["season"],
        })

    df = pd.DataFrame(rows)
    print(f"[India Train] Generated {len(df)} synthetic samples.")
    print(f"  Spread rate — mean: {df['spread_rate_kmh'].mean():.1f} | max: {df['spread_rate_kmh'].max():.1f} km/h")
    return df


# ---------------------------------------------------------------------------
# Real FIRMS data processing
# ---------------------------------------------------------------------------

def process_firms_india(csv_path: str, enrich_weather: bool = False) -> pd.DataFrame:
    """Process raw NASA FIRMS CSV for India into training format."""
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"[India Train] Loaded {len(df)} FIRMS rows.")

    # Rename
    rename = {"bright_ti4": "brightness", "bright_ti5": "brightness2"}
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})

    # Filter to India bbox
    df = df[
        (df["latitude"]  >= 6)  & (df["latitude"]  <= 37.5) &
        (df["longitude"] >= 68) & (df["longitude"] <= 97.5)
    ].copy()
    print(f"[India Train] {len(df)} rows within India bbox.")

    for col in ["latitude", "longitude", "frp", "brightness"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Parse datetime
    if "acq_date" in df.columns and "acq_time" in df.columns:
        df["acq_datetime"] = pd.to_datetime(
            df["acq_date"].astype(str) + " " + df["acq_time"].astype(str).str.zfill(4),
            format="%Y-%m-%d %H%M", errors="coerce",
        )

    df = df.dropna(subset=["latitude", "longitude", "frp"])

    # Enrich each row with climate-based weather
    rng = np.random.default_rng(42)
    rows_out = []
    for _, row in df.iterrows():
        lat  = float(row["latitude"])
        lon  = float(row["longitude"])
        frp  = float(row["frp"])
        month = row["acq_datetime"].month if pd.notna(row.get("acq_datetime")) else 4
        hour  = row["acq_datetime"].hour  if pd.notna(row.get("acq_datetime")) else 14

        climate = _get_india_climate(lat, lon, int(month))

        temp     = float(rng.uniform(*climate["temp"]))
        humidity = float(rng.uniform(*climate["hum"]))
        wind     = float(rng.uniform(*climate["wind"]))
        slope    = float(rng.uniform(2, 20))
        aspect   = float(rng.uniform(0, 360))
        ndvi_base = 0.35 + (0.3 if climate["zone"] in ("northeast", "western_ghats") else 0)
        ndvi = float(np.clip(ndvi_base + rng.uniform(-0.1, 0.15), 0.05, 0.85))
        if climate["is_fire_season"]:
            ndvi = float(np.clip(ndvi - 0.08, 0.05, 0.85))
        fuel_moisture = float(np.clip(humidity * 0.25 + (100 - temp) * 0.1, 3, 30))

        # FRP-based spread estimate (empirical)
        base_spread = np.log1p(frp) * 3.2
        season_boost = 1.25 if climate["is_fire_season"] else 0.85
        spread = float(np.clip(base_spread * season_boost + rng.normal(0, 2), 0.5, 100))

        rows_out.append({
            "wind_speed": wind, "temperature": temp, "humidity": humidity,
            "ndvi": ndvi, "slope_deg": slope, "aspect_deg": aspect,
            "fuel_moisture_pct": fuel_moisture,
            "hour_of_day": float(hour), "month": float(month),
            "spread_rate_kmh": spread,
        })

    result = pd.DataFrame(rows_out).dropna()
    print(f"[India Train] {len(result)} processed FIRMS rows ready for training.")
    return result


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare India wildfire training data")
    parser.add_argument("--firms",    type=str, default=None, help="Raw FIRMS CSV path")
    parser.add_argument("--out",      type=str, default="data/historical_fires.csv")
    parser.add_argument("--samples",  type=int, default=10000, help="Synthetic samples (no FIRMS)")
    args = parser.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    if args.firms:
        df = process_firms_india(args.firms)
    else:
        print("[India Train] No FIRMS file — generating India synthetic data...")
        df = generate_india_synthetic(n=args.samples)

    # Drop non-feature columns before saving
    feature_cols = [
        "wind_speed", "temperature", "humidity", "ndvi",
        "slope_deg", "aspect_deg", "fuel_moisture_pct",
        "hour_of_day", "month", "spread_rate_kmh"
    ]
    df = df[[c for c in feature_cols if c in df.columns]]
    df.to_csv(args.out, index=False)
    print(f"\n[India Train] Saved {len(df)} rows to {args.out}")
    print(f"\nNext step:\n  python scripts/train_model.py --data {args.out}")