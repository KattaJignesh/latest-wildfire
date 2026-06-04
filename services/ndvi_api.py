"""
ndvi_api.py
-----------
Fetches real NDVI (vegetation index) data.

Priority order:
  1. Google Earth Engine (GEE) — best, requires free GEE account
  2. NASA Earthdata MODIS MOD13A3 via earthaccess — requires free NASA account
  3. Deterministic simulation — always available fallback

Setup for real NDVI:
  Option A – Google Earth Engine (recommended):
    pip install earthengine-api
    earthengine authenticate          # one-time browser login
    Set GEE_PROJECT in .env

  Option B – NASA Earthdata:
    pip install earthaccess
    Set EARTHDATA_USERNAME + EARTHDATA_PASSWORD in .env

Both are completely free for research/non-commercial use.
"""

import os
import numpy as np
from typing import Optional

GEE_PROJECT         = os.getenv("GEE_PROJECT", "")
EARTHDATA_USERNAME  = os.getenv("EARTHDATA_USERNAME", "")
EARTHDATA_PASSWORD  = os.getenv("EARTHDATA_PASSWORD", "")

# Cache NDVI by 0.1° grid cell to avoid repeated API calls
_ndvi_cache: dict = {}


def fetch_ndvi(lat: float, lon: float) -> dict:
    """
    Return real NDVI for the given location.

    Returns
    -------
    dict  {ndvi: float, source: str}
    """
    grid_key = (round(lat, 1), round(lon, 1))
    if grid_key in _ndvi_cache:
        return _ndvi_cache[grid_key]

    result = None

    # --- Try Google Earth Engine first ---
    if GEE_PROJECT:
        try:
            result = _fetch_gee(lat, lon)
        except Exception as exc:
            print(f"[GEE] NDVI failed: {exc}")

    # --- Try NASA Earthdata ---
    if result is None and EARTHDATA_USERNAME:
        try:
            result = _fetch_earthaccess(lat, lon)
        except Exception as exc:
            print(f"[Earthdata] NDVI failed: {exc}")

    # --- Fallback ---
    if result is None:
        result = _simulated_ndvi(lat, lon)

    _ndvi_cache[grid_key] = result
    return result


def fetch_ndvi_bulk(hotspots) -> list:
    """Return list of NDVI dicts for each hotspot row."""
    return [
        fetch_ndvi(row["latitude"], row["longitude"])
        for _, row in hotspots.iterrows()
    ]


# ---------------------------------------------------------------------------
# Source A: Google Earth Engine
# ---------------------------------------------------------------------------

def _fetch_gee(lat: float, lon: float) -> dict:
    """
    Fetch latest MODIS NDVI composite from Google Earth Engine.
    Requires: pip install earthengine-api  +  earthengine authenticate
    """
    import ee  # type: ignore

    try:
        ee.Initialize(project=GEE_PROJECT)
    except Exception:
        ee.Initialize()

    point = ee.Geometry.Point([lon, lat])

    # MODIS Terra Vegetation Indices, 500m monthly composite
    dataset = (
        ee.ImageCollection("MODIS/061/MOD13A1")
        .filterDate("2024-01-01", "2025-06-01")
        .sort("system:time_start", False)
        .first()
        .select("NDVI")
    )

    value = dataset.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=point,
        scale=500,
    ).getInfo()

    raw = value.get("NDVI")
    if raw is None:
        raise ValueError("GEE returned None for NDVI")

    ndvi = float(raw) * 0.0001   # MODIS scale factor
    ndvi = float(np.clip(ndvi, -1.0, 1.0))

    print(f"[GEE] NDVI={ndvi:.3f} at ({lat:.2f},{lon:.2f})")
    return {"ndvi": ndvi, "ndvi_source": "google_earth_engine"}


# ---------------------------------------------------------------------------
# Source B: NASA Earthdata / earthaccess
# ---------------------------------------------------------------------------

def _fetch_earthaccess(lat: float, lon: float) -> dict:
    """
    Fetch MODIS MOD13A3 monthly NDVI via NASA earthaccess library.
    Requires: pip install earthaccess h5py
    """
    import earthaccess  # type: ignore
    import h5py         # type: ignore

    earthaccess.login(
        username=EARTHDATA_USERNAME,
        password=EARTHDATA_PASSWORD,
        persist=False,
    )

    results = earthaccess.search_data(
        short_name="MOD13A3",
        bounding_box=(lon - 0.05, lat - 0.05, lon + 0.05, lat + 0.05),
        temporal=("2024-01-01", "2025-06-01"),
        count=1,
    )

    if not results:
        raise ValueError("No MOD13A3 granules found")

    files = earthaccess.download(results, local_path="/tmp/ndvi_modis/")
    if not files:
        raise ValueError("Download failed")

    with h5py.File(files[0], "r") as f:
        key = "MOD_Grid_monthly_1km_VI/Data Fields/1 km monthly NDVI"
        raw = f[key][:]
        ndvi_raw = raw[raw.shape[0] // 2, raw.shape[1] // 2]

    ndvi = float(ndvi_raw) * 0.0001
    ndvi = float(np.clip(ndvi, -1.0, 1.0))

    print(f"[Earthdata] NDVI={ndvi:.3f} at ({lat:.2f},{lon:.2f})")
    return {"ndvi": ndvi, "ndvi_source": "nasa_modis_earthdata"}


# ---------------------------------------------------------------------------
# Source C: Simulated fallback
# ---------------------------------------------------------------------------

def _simulated_ndvi(lat: float, lon: float) -> dict:
    """
    Deterministic NDVI simulation based on latitude (biome proxy).
    Same location always returns same value.
    """
    rng  = np.random.default_rng(seed=int(abs(lat * 1000 + lon * 100)) % (2**32))
    base = 0.5 - abs(lat) / 180.0 * 0.3
    ndvi = float(np.clip(base + rng.uniform(-0.15, 0.2), 0.0, 0.9))
    return {"ndvi": ndvi, "ndvi_source": "simulated"}
