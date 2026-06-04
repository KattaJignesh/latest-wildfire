"""
weather_api.py
--------------
Fetches real-time weather data.

Priority order:
  1. OpenWeatherMap One Call API (real-time, ~10 min updates) — needs OWM_API_KEY
  2. NASA POWER API (daily lag, no key needed) — automatic fallback
  3. Simulated data — final fallback if both APIs fail

Set OWM_API_KEY in your .env for real-time weather.
Get free key at: https://openweathermap.org/api
"""

import os
import requests
import pandas as pd
import numpy as np
from typing import Optional

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OWM_API_KEY    = os.getenv("OWM_API_KEY", "")
POWER_BASE_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"
OWM_BASE_URL   = "https://api.openweathermap.org/data/3.0/onecall"
COMMUNITY      = "RE"
POWER_PARAMS   = "WS10M,WD10M,T2M,RH2M"


def fetch_weather(lat: float, lon: float) -> dict:
    """
    Fetch weather for a point. Tries OWM first, then NASA POWER, then simulates.
    """
    if OWM_API_KEY:
        try:
            return _fetch_owm(lat, lon)
        except Exception as e:
            print(f"[OWM] Failed ({e}), trying NASA POWER...")

    try:
        return _fetch_power(lat, lon)
    except Exception as e:
        print(f"[POWER] Failed ({e}), using simulation.")
        return _simulated_weather(lat, lon)


def fetch_weather_bulk(hotspots: pd.DataFrame) -> pd.DataFrame:
    """
    Enrich hotspot DataFrame with weather. Deduplicates requests on 0.5° grid.
    """
    if hotspots.empty:
        return hotspots

    hotspots = hotspots.copy()
    hotspots["_grid_lat"] = (hotspots["latitude"]  / 0.5).round() * 0.5
    hotspots["_grid_lon"] = (hotspots["longitude"] / 0.5).round() * 0.5

    grid_keys = hotspots[["_grid_lat", "_grid_lon"]].drop_duplicates()
    cache: dict = {}

    for _, row in grid_keys.iterrows():
        key = (row["_grid_lat"], row["_grid_lon"])
        if key not in cache:
            cache[key] = fetch_weather(row["_grid_lat"], row["_grid_lon"])

    def _map(row):
        return pd.Series(cache[(row["_grid_lat"], row["_grid_lon"])])

    weather_df = hotspots.apply(_map, axis=1)
    return pd.concat(
        [hotspots.drop(columns=["_grid_lat", "_grid_lon"]), weather_df], axis=1
    )


# ---------------------------------------------------------------------------
# Source implementations
# ---------------------------------------------------------------------------

def _fetch_owm(lat: float, lon: float) -> dict:
    """OpenWeatherMap One Call 3.0 — real-time, updated every ~10 minutes."""
    resp = requests.get(
        OWM_BASE_URL,
        params={
            "lat": lat, "lon": lon,
            "appid": OWM_API_KEY,
            "units": "metric",
            "exclude": "minutely,daily,alerts",
        },
        timeout=10,
    )
    resp.raise_for_status()
    c = resp.json()["current"]
    return {
        "wind_speed":     float(c.get("wind_speed", 5)),
        "wind_direction": float(c.get("wind_deg",   180)),
        "temperature":    float(c.get("temp",        25)),
        "humidity":       float(c.get("humidity",    40)),
        "source": "openweathermap_live",
    }


def _fetch_power(lat: float, lon: float) -> dict:
    """NASA POWER hourly — ~1-day lag but globally available, no key needed."""
    from datetime import datetime, timedelta
    end   = datetime.utcnow()
    start = end - timedelta(days=1)

    resp = requests.get(
        POWER_BASE_URL,
        params={
            "parameters": POWER_PARAMS,
            "community":  COMMUNITY,
            "longitude":  round(lon, 4),
            "latitude":   round(lat, 4),
            "start":      start.strftime("%Y%m%d"),
            "end":        end.strftime("%Y%m%d"),
            "format":     "JSON",
            "time-standard": "UTC",
            "header":     "true",
        },
        timeout=20,
    )
    resp.raise_for_status()
    props = resp.json()["properties"]["parameter"]

    def latest(d):
        for v in reversed(list(d.values())):
            if v not in (-999, -999.0, None):
                return float(v)
        return None

    ws  = latest(props.get("WS10M", {}))
    wd  = latest(props.get("WD10M", {}))
    t2m = latest(props.get("T2M",   {}))
    rh  = latest(props.get("RH2M",  {}))

    if any(v is None for v in (ws, wd, t2m, rh)):
        raise ValueError("Missing POWER values")

    return {
        "wind_speed": ws, "wind_direction": wd,
        "temperature": t2m, "humidity": rh,
        "source": "nasa_power",
    }


def _simulated_weather(lat: float, lon: float) -> dict:
    from datetime import datetime
    rng   = np.random.default_rng(seed=int(abs(lat * 1000 + lon * 100)) % (2**32))
    month = datetime.utcnow().month
    base  = 35 - abs(lat) * 0.5 + (5 if 4 <= month <= 9 else -5)
    return {
        "wind_speed":     float(rng.uniform(1.0, 15.0)),
        "wind_direction": float(rng.uniform(0, 360)),
        "temperature":    float(rng.uniform(base - 5, base + 10)),
        "humidity":       float(rng.uniform(10, 65)),
        "source": "simulated",
    }
