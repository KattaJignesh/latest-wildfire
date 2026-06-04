"""
firms_api.py
------------
Fetches real-time wildfire hotspot data from NASA FIRMS focused on India.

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

FIRMS_BASE_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"

DEFAULT_SOURCE = "VIIRS_SNPP_NRT"
DEFAULT_DAYS = 1

# ---------------------------------------------------------------------------
# India + surrounding region bounding box
# Covers: India, Sri Lanka, Bangladesh, Nepal, Bhutan, Pakistan border
# ---------------------------------------------------------------------------
INDIA_BBOX = {
    "west":  68.0,
    "south":  6.0,
    "east":  97.5,
    "north": 37.5,
}

# High fire-risk states/regions in India with seed coordinates
# Sources: FSI (Forest Survey of India) annual fire reports
INDIA_FIRE_SEEDS = [
    # Odisha (highest fire count in India historically)
    (20.5, 84.5, "Odisha"),
    (21.2, 83.8, "Odisha"),
    (19.8, 85.2, "Odisha"),

    # Chhattisgarh (dense forests, frequent fires)
    (21.5, 81.5, "Chhattisgarh"),
    (20.8, 82.1, "Chhattisgarh"),
    (22.2, 80.8, "Chhattisgarh"),

    # Madhya Pradesh
    (23.5, 78.5, "Madhya Pradesh"),
    (22.8, 79.2, "Madhya Pradesh"),
    (24.1, 77.8, "Madhya Pradesh"),

    # Jharkhand
    (23.2, 85.5, "Jharkhand"),
    (23.8, 84.9, "Jharkhand"),

    # Uttarakhand (Himalayan foothills, frequent forest fires)
    (30.2, 79.5, "Uttarakhand"),
    (29.8, 80.1, "Uttarakhand"),
    (30.5, 78.8, "Uttarakhand"),

    # Himachal Pradesh
    (31.5, 77.2, "Himachal Pradesh"),
    (32.1, 76.8, "Himachal Pradesh"),

    # Andhra Pradesh / Telangana
    (17.5, 80.5, "Andhra Pradesh"),
    (16.8, 81.2, "Andhra Pradesh"),
    (18.2, 79.5, "Telangana"),

    # Maharashtra (Vidarbha region)
    (20.5, 79.0, "Maharashtra"),
    (21.0, 78.5, "Maharashtra"),

    # Karnataka (Western Ghats + Deccan)
    (14.5, 76.5, "Karnataka"),
    (15.2, 75.8, "Karnataka"),

    # Kerala (Western Ghats)
    (11.5, 76.5, "Kerala"),
    (10.8, 76.9, "Kerala"),

    # Tamil Nadu (dry deciduous)
    (11.2, 77.8, "Tamil Nadu"),
    (11.8, 78.5, "Tamil Nadu"),

    # Manipur / Nagaland (Northeast, shifting cultivation fires)
    (24.8, 94.0, "Manipur"),
    (25.5, 94.5, "Nagaland"),
    (25.0, 93.5, "Assam"),

    # Mizoram / Tripura
    (23.5, 92.8, "Mizoram"),
    (23.2, 91.8, "Tripura"),

    # Rajasthan (dry thorn forest)
    (25.5, 73.5, "Rajasthan"),
    (26.2, 74.0, "Rajasthan"),

    # Gujarat (dry forests)
    (22.5, 73.5, "Gujarat"),
    (21.8, 72.8, "Gujarat"),
]


def fetch_hotspots(
    west: float  = INDIA_BBOX["west"],
    south: float = INDIA_BBOX["south"],
    east: float  = INDIA_BBOX["east"],
    north: float = INDIA_BBOX["north"],
    source: str  = DEFAULT_SOURCE,
    days: int    = DEFAULT_DAYS,
) -> pd.DataFrame:
    """
    Fetch active fire hotspots from NASA FIRMS for India region.

    Defaults to the India bounding box. Pass custom bbox to override.
    """
    if FIRMS_MAP_KEY == "YOUR_FIRMS_MAP_KEY_HERE":
        print("[FIRMS] No API key — returning India-focused simulated hotspot data.")
        return _simulated_hotspots_india()

    area = f"{west},{south},{east},{north}"
    url  = f"{FIRMS_BASE_URL}/{FIRMS_MAP_KEY}/{source}/{area}/{days}"

    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))

        if df.empty:
            print("[FIRMS] API returned empty — using India simulated data.")
            return _simulated_hotspots_india()

        df = _normalise_columns(df)
        print(f"[FIRMS] Fetched {len(df)} India hotspots from {source}.")
        return df

    except Exception as exc:
        print(f"[FIRMS] API error: {exc} — India simulated fallback.")
        return _simulated_hotspots_india()


def fetch_hotspots_global(days: int = DEFAULT_DAYS) -> pd.DataFrame:
    """Fetch global hotspots (fallback for comparison view)."""
    return fetch_hotspots(
        west=-180, south=-90, east=180, north=90, days=days
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename_map = {
        "bright_ti4": "brightness",
        "bright_ti5": "brightness2",
        "brightness": "brightness",
        "frp": "frp",
        "confidence": "confidence",
        "latitude": "latitude",
        "longitude": "longitude",
        "acq_date": "acq_date",
        "acq_time": "acq_time",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    if "acq_date" in df.columns and "acq_time" in df.columns:
        df["acq_datetime"] = pd.to_datetime(
            df["acq_date"].astype(str) + " " +
            df["acq_time"].astype(str).str.zfill(4),
            format="%Y-%m-%d %H%M",
            errors="coerce",
        )

    for col in ["latitude", "longitude", "brightness", "frp"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "confidence" in df.columns:
        conf_map = {"l": 30, "n": 60, "h": 90}
        df["confidence"] = df["confidence"].apply(
            lambda x: conf_map.get(str(x).lower(), x)
            if not str(x).replace(".", "").isdigit() else float(x)
        )
        df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(60)

    return df.dropna(subset=["latitude", "longitude"])


def _simulated_hotspots_india() -> pd.DataFrame:
    """
    Realistic India-focused simulated fire dataset.
    Based on FSI fire hotspot distribution — Odisha, Chhattisgarh,
    MP, Jharkhand account for ~60% of India's forest fires.
    """
    import numpy as np
    rng = np.random.default_rng(seed=int(datetime.utcnow().hour))  # changes hourly

    rows = []
    now  = datetime.utcnow()

    # Weight by historical fire frequency (FSI data)
    weights = {
        "Odisha": 8,
        "Chhattisgarh": 7,
        "Madhya Pradesh": 6,
        "Jharkhand": 5,
        "Uttarakhand": 4,
        "Himachal Pradesh": 3,
        "Andhra Pradesh": 4,
        "Telangana": 3,
        "Maharashtra": 4,
        "Karnataka": 3,
        "Kerala": 2,
        "Tamil Nadu": 2,
        "Manipur": 3,
        "Nagaland": 3,
        "Assam": 3,
        "Mizoram": 2,
        "Tripura": 2,
        "Rajasthan": 2,
        "Gujarat": 2,
    }

    for lat, lon, region in INDIA_FIRE_SEEDS:
        n_fires = weights.get(region, 2)
        n_fires = rng.integers(max(1, n_fires - 2), n_fires + 3)

        for _ in range(int(n_fires)):
            # FRP varies by season: March–May is peak fire season in India
            month = now.month
            is_peak = 3 <= month <= 5  # pre-monsoon fire season
            frp_base = rng.uniform(15, 250) if is_peak else rng.uniform(5, 100)

            rows.append({
                "latitude":     lat + rng.uniform(-0.4, 0.4),
                "longitude":    lon + rng.uniform(-0.4, 0.4),
                "brightness":   rng.uniform(310, 430),
                "frp":          frp_base,
                "confidence":   int(rng.choice([30, 60, 90])),
                "acq_datetime": now - timedelta(minutes=int(rng.integers(0, 180))),
                "region":       region,
                "country":      "India",
            })

    df = pd.DataFrame(rows)
    print(f"[FIRMS] Simulated {len(df)} India hotspots across {len(INDIA_FIRE_SEEDS)} seed locations.")
    return df