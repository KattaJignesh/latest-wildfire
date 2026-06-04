"""
terrain_api.py
--------------
Fetches terrain data (elevation, slope, aspect) for wildfire spread modelling.

Fire spreads significantly faster uphill — a 10° slope roughly doubles
the spread rate compared to flat ground (Rothermel, 1972).

Priority order:
  1. Open-Elevation API (free, no key, ~90m SRTM resolution)
  2. OpenTopoData API  (free, no key, multiple DEMs available)
  3. Simulated terrain — always available fallback
"""

import requests
import numpy as np

_terrain_cache: dict = {}

# Grid offset for numerical slope/aspect calculation (degrees)
_DELTA = 0.001   # ~111 metres at equator


def fetch_terrain(lat: float, lon: float) -> dict:
    """
    Fetch elevation, slope (degrees), and aspect (degrees from N) for a point.

    Returns
    -------
    dict  {elevation_m, slope_deg, aspect_deg, terrain_source}
    """
    grid_key = (round(lat, 2), round(lon, 2))
    if grid_key in _terrain_cache:
        return _terrain_cache[grid_key]

    result = None

    try:
        result = _fetch_open_elevation(lat, lon)
    except Exception as exc:
        print(f"[OpenElevation] Failed: {exc}")

    if result is None:
        try:
            result = _fetch_opentopodata(lat, lon)
        except Exception as exc:
            print(f"[OpenTopoData] Failed: {exc}")

    if result is None:
        result = _simulated_terrain(lat, lon)

    _terrain_cache[grid_key] = result
    return result


# ---------------------------------------------------------------------------
# Source A: Open-Elevation (free, no key)
# ---------------------------------------------------------------------------

def _fetch_open_elevation(lat: float, lon: float) -> dict:
    """
    Fetch elevation for a 3×3 grid of points, then compute slope + aspect
    numerically using finite differences.
    """
    # Build a 3×3 neighbourhood to estimate gradient
    points = []
    for dlat in (-_DELTA, 0, _DELTA):
        for dlon in (-_DELTA, 0, _DELTA):
            points.append({"latitude": lat + dlat, "longitude": lon + dlon})

    resp = requests.post(
        "https://api.open-elevation.com/api/v1/lookup",
        json={"locations": points},
        timeout=15,
    )
    resp.raise_for_status()
    elevs = [r["elevation"] for r in resp.json()["results"]]

    # 3×3 grid layout
    # [0,1,2]  → top row    (lat+delta)
    # [3,4,5]  → mid row    (lat)
    # [6,7,8]  → bot row    (lat-delta)
    z = np.array(elevs).reshape(3, 3).astype(float)
    centre_elev = float(z[1, 1])

    # Slope: max gradient magnitude (degrees)
    dz_dx = (z[1, 2] - z[1, 0]) / (2 * _DELTA * 111_320)   # east gradient
    dz_dy = (z[0, 1] - z[2, 1]) / (2 * _DELTA * 111_320)   # north gradient
    slope_rad = np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))
    slope_deg = float(np.degrees(slope_rad))

    # Aspect: upslope direction (degrees from N, clockwise)
    aspect_rad = np.arctan2(-dz_dx, dz_dy)
    aspect_deg = float((np.degrees(aspect_rad) + 360) % 360)

    print(f"[OpenElevation] elev={centre_elev:.0f}m slope={slope_deg:.1f}° aspect={aspect_deg:.0f}°")
    return {
        "elevation_m":    centre_elev,
        "slope_deg":      round(slope_deg, 2),
        "aspect_deg":     round(aspect_deg, 1),
        "terrain_source": "open_elevation",
    }


# ---------------------------------------------------------------------------
# Source B: OpenTopoData (free, no key, higher quality)
# ---------------------------------------------------------------------------

def _fetch_opentopodata(lat: float, lon: float) -> dict:
    """Use OpenTopoData SRTM30m DEM as alternative."""
    # Build 3×3 grid string
    locs = "|".join(
        f"{lat + dlat},{lon + dlon}"
        for dlat in (-_DELTA, 0, _DELTA)
        for dlon in (-_DELTA, 0, _DELTA)
    )
    resp = requests.get(
        f"https://api.opentopodata.org/v1/srtm30m?locations={locs}",
        timeout=15,
    )
    resp.raise_for_status()
    results = resp.json()["results"]
    elevs = [r["elevation"] or 0 for r in results]

    z = np.array(elevs).reshape(3, 3).astype(float)
    centre_elev = float(z[1, 1])

    dz_dx = (z[1, 2] - z[1, 0]) / (2 * _DELTA * 111_320)
    dz_dy = (z[0, 1] - z[2, 1]) / (2 * _DELTA * 111_320)
    slope_deg  = float(np.degrees(np.arctan(np.sqrt(dz_dx**2 + dz_dy**2))))
    aspect_deg = float((np.degrees(np.arctan2(-dz_dx, dz_dy)) + 360) % 360)

    return {
        "elevation_m":    centre_elev,
        "slope_deg":      round(slope_deg, 2),
        "aspect_deg":     round(aspect_deg, 1),
        "terrain_source": "opentopodata_srtm30m",
    }


# ---------------------------------------------------------------------------
# Source C: Simulated
# ---------------------------------------------------------------------------

def _simulated_terrain(lat: float, lon: float) -> dict:
    rng = np.random.default_rng(seed=int(abs(lat * 1000 + lon * 100)) % (2**32))
    return {
        "elevation_m":    float(rng.uniform(50, 2000)),
        "slope_deg":      float(rng.uniform(0, 25)),
        "aspect_deg":     float(rng.uniform(0, 360)),
        "terrain_source": "simulated",
    }
