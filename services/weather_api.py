"""
weather_api.py
--------------
Fetches real-time weather data. India-aware simulation fallback
uses IMD (India Meteorological Department) climate zone proxies.

Priority order:
  1. OpenWeatherMap One Call API (real-time) — needs OWM_API_KEY
  2. NASA POWER API (daily lag, no key needed)
  3. India climate-zone simulation — final fallback

Set OWM_API_KEY in .env for real-time weather.
Free key: https://openweathermap.org/api
"""

import os
import requests
import pandas as pd
import numpy as np
from typing import Optional
from datetime import datetime

OWM_API_KEY    = os.getenv("OWM_API_KEY", "")
POWER_BASE_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"
OWM_BASE_URL   = "https://api.openweathermap.org/data/3.0/onecall"
COMMUNITY      = "RE"
POWER_PARAMS   = "WS10M,WD10M,T2M,RH2M"

# ---------------------------------------------------------------------------
# India climate zones (IMD classification)
# Used for realistic simulation when APIs are unavailable
# ---------------------------------------------------------------------------

def _india_climate_zone(lat: float, lon: float) -> str:
    """Classify a point into an Indian climate zone."""
    # Northeast (Assam, Meghalaya, Manipur etc.)
    if lat > 22 and lon > 89:
        return "tropical_wet"
    # Western Ghats / Kerala / coastal Karnataka
    if lon < 77 and lat < 15:
        return "tropical_wet"
    # Rajasthan / Gujarat dry belt
    if lon < 74 and lat > 22:
        return "arid"
    # Indo-Gangetic Plain
    if lat > 25 and lat < 32 and lon > 75 and lon < 88:
        return "semi_arid"
    # Himalayas / Uttarakhand / HP
    if lat > 30:
        return "alpine"
    # Deccan Plateau default
    return "tropical_dry"


def _india_season(month: int) -> str:
    """IMD season classification."""
    if month in (12, 1, 2):
        return "winter"
    elif month in (3, 4, 5):
        return "pre_monsoon"   # peak fire season
    elif month in (6, 7, 8, 9):
        return "monsoon"
    else:
        return "post_monsoon"


# Climate zone weather profiles (temp_base, humidity_base, wind_base)
_CLIMATE_PROFILES = {
    "tropical_wet":  {"temp": 28, "humidity": 75, "wind": 4},
    "tropical_dry":  {"temp": 32, "humidity": 35, "wind": 6},
    "arid":          {"temp": 36, "humidity": 20, "wind": 8},
    "semi_arid":     {"temp": 30, "humidity": 40, "wind": 5},
    "alpine":        {"temp": 12, "humidity": 55, "wind": 7},
}

_SEASON_MODIFIERS = {
    "winter":       {"temp": -8,  "humidity": +10, "wind": -1},
    "pre_monsoon":  {"temp": +6,  "humidity": -15, "wind": +3},  # hot & dry = fire risk
    "monsoon":      {"temp": -4,  "humidity": +40, "wind": +2},  # very low fire risk
    "post_monsoon": {"temp": -2,  "humidity": +5,  "wind": -1},
}


def fetch_weather(lat: float, lon: float) -> dict:
    """Fetch weather for a point. Tries OWM → NASA POWER → India simulation."""
    if OWM_API_KEY:
        try:
            return _fetch_owm(lat, lon)
        except Exception as e:
            print(f"[OWM] Failed ({e}), trying NASA POWER...")

    try:
        return _fetch_power(lat, lon)
    except Exception as e:
        print(f"[POWER] Failed ({e}), using India climate simulation.")
        return _simulated_weather_india(lat, lon)


def fetch_weather_bulk(hotspots: pd.DataFrame) -> pd.DataFrame:
    """Enrich hotspot DataFrame with weather. Deduplicates on 0.5° grid."""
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
    """OpenWeatherMap One Call 3.0 — real-time."""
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
        "temperature":    float(c.get("temp",        30)),
        "humidity":       float(c.get("humidity",    40)),
        "source": "openweathermap_live",
    }


def _fetch_power(lat: float, lon: float) -> dict:
    """NASA POWER hourly — ~1-day lag, globally available."""
    from datetime import timedelta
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


def _simulated_weather_india(lat: float, lon: float) -> dict:
    """
    India climate-zone aware simulation.
    Uses IMD zone classification + seasonal modifiers for realistic values.
    """
    rng    = np.random.default_rng(seed=int(abs(lat * 1000 + lon * 100)) % (2**32))
    month  = datetime.utcnow().month
    zone   = _india_climate_zone(lat, lon)
    season = _india_season(month)

    profile = _CLIMATE_PROFILES.get(zone, _CLIMATE_PROFILES["tropical_dry"])
    mods    = _SEASON_MODIFIERS.get(season, _SEASON_MODIFIERS["post_monsoon"])

    temp     = profile["temp"]     + mods["temp"]     + float(rng.uniform(-3, 3))
    humidity = profile["humidity"] + mods["humidity"] + float(rng.uniform(-8, 8))
    wind     = profile["wind"]     + mods["wind"]     + float(rng.uniform(-2, 4))

    return {
        "wind_speed":     float(np.clip(wind, 0.5, 20)),
        "wind_direction": float(rng.uniform(0, 360)),
        "temperature":    float(np.clip(temp, 5, 48)),
        "humidity":       float(np.clip(humidity, 8, 95)),
        "source": f"simulated_india_{zone}_{season}",
    }