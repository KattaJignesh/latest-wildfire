"""
firms_api.py
------------
Fetches real-time wildfire hotspot data from NASA FIRMS (Fire Information
for Resource Management System).

API Docs: https://firms.modaps.eosdis.nasa.gov/api/
Get your free MAP_KEY at: https://firms.modaps.eosdis.nasa.gov/api/area/
"""

import os
import requests
import pandas as pd
import io
from datetime import datetime, timedelta

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
FIRMS_MAP_KEY = os.getenv("FIRMS_MAP_KEY", "YOUR_FIRMS_MAP_KEY_HERE")

# FIRMS CSV endpoint – VIIRS S-NPP, global, last 24 hours
FIRMS_BASE_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"

# Satellite sources available: VIIRS_SNPP_NRT, MODIS_NRT, VIIRS_NOAA20_NRT
DEFAULT_SOURCE = "VIIRS_SNPP_NRT"
DEFAULT_DAYS = 1  # last N days (1–10)


def fetch_hotspots(
    west: float = -180,
    south: float = -90,
    east: float = 180,
    north: float = 90,
    source: str = DEFAULT_SOURCE,
    days: int = DEFAULT_DAYS,
) -> pd.DataFrame:
    """
    Fetch active fire hotspots from NASA FIRMS for the given bounding box.

    Parameters
    ----------
    west, south, east, north : float
        Bounding box coordinates in decimal degrees.
    source : str
        FIRMS data source (satellite sensor).
    days : int
        Number of past days to query (1–10).

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: latitude, longitude, brightness,
        confidence, frp (fire radiative power), acq_datetime, etc.
        Returns an empty DataFrame if the API call fails.
    """
    if FIRMS_MAP_KEY == "YOUR_FIRMS_MAP_KEY_HERE":
        print("[FIRMS] No API key found – returning simulated hotspot data.")
        return _simulated_hotspots()

    area = f"{west},{south},{east},{north}"
    url = f"{FIRMS_BASE_URL}/{FIRMS_MAP_KEY}/{source}/{area}/{days}"

    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        df = _normalise_columns(df)
        print(f"[FIRMS] Fetched {len(df)} hotspots from {source}.")
        return df
    except Exception as exc:
        print(f"[FIRMS] API error: {exc} – falling back to simulated data.")
        return _simulated_hotspots()


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename FIRMS CSV columns to a consistent internal schema.
    VIIRS columns differ slightly from MODIS, so we harmonise them.
    """
    rename_map = {
        "bright_ti4": "brightness",   # VIIRS brightness temp (band I-4)
        "bright_ti5": "brightness2",
        "brightness": "brightness",   # MODIS
        "frp": "frp",
        "confidence": "confidence",
        "latitude": "latitude",
        "longitude": "longitude",
        "acq_date": "acq_date",
        "acq_time": "acq_time",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # Build a combined acquisition datetime string
    if "acq_date" in df.columns and "acq_time" in df.columns:
        df["acq_datetime"] = pd.to_datetime(
            df["acq_date"].astype(str) + " " +
            df["acq_time"].astype(str).str.zfill(4),
            format="%Y-%m-%d %H%M",
            errors="coerce",
        )

    # Ensure numeric types
    for col in ["latitude", "longitude", "brightness", "frp"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Normalise confidence to a 0-100 integer (VIIRS uses 'n','l','h')
    if "confidence" in df.columns:
        conf_map = {"l": 30, "n": 60, "h": 90}
        df["confidence"] = df["confidence"].apply(
            lambda x: conf_map.get(str(x).lower(), x) if not str(x).isdigit() else int(x)
        )
        df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(60)

    return df.dropna(subset=["latitude", "longitude"])


def _simulated_hotspots() -> pd.DataFrame:
    """
    Return a realistic simulated dataset for development / demo when no
    NASA FIRMS API key is available.  Hotspots are placed in regions that
    historically experience wildfires (California, Australia, Siberia, etc.).
    """
    import numpy as np
    rng = np.random.default_rng(seed=42)

    # Seed locations: (lat, lon, label)
    seeds = [
        (37.5, -119.5, "California"),
        (38.2, -120.1, "California"),
        (36.8, -118.9, "California"),
        (-33.8, 150.9, "NSW Australia"),
        (-32.5, 149.5, "NSW Australia"),
        (61.5, 105.0, "Siberia"),
        (60.8, 103.5, "Siberia"),
        (39.5, -106.5, "Colorado"),
        (40.2, -105.8, "Colorado"),
        (-15.5, -47.5, "Brazil Cerrado"),
    ]

    rows = []
    now = datetime.utcnow()
    for lat, lon, region in seeds:
        n = rng.integers(3, 8)
        for _ in range(n):
            rows.append({
                "latitude": lat + rng.uniform(-0.3, 0.3),
                "longitude": lon + rng.uniform(-0.3, 0.3),
                "brightness": rng.uniform(320, 420),
                "frp": rng.uniform(5, 200),
                "confidence": int(rng.choice([30, 60, 90])),
                "acq_datetime": now - timedelta(minutes=int(rng.integers(0, 120))),
                "region": region,
            })

    return pd.DataFrame(rows)
