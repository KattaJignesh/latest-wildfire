"""
app.py
------
AI Wildfire Detection and Spread Prediction System — Flask entry point.

Run locally:
    pip install -r requirements.txt
    python scripts/train_model.py      # one-time: train the ML model
    python app.py

Environment variables (.env):
    FIRMS_MAP_KEY       – NASA FIRMS API key (free: firms.modaps.eosdis.nasa.gov)
    OWM_API_KEY         – OpenWeatherMap key (free: openweathermap.org)
    ANTHROPIC_API_KEY   – Claude AI key (console.anthropic.com)
    GEE_PROJECT         – Google Earth Engine project (earthengine.google.com)
    EARTHDATA_USERNAME  – NASA Earthdata user (urs.earthdata.nasa.gov)
    EARTHDATA_PASSWORD  – NASA Earthdata password
    FLASK_DEBUG         – Set to 1 for hot reload
    PORT                – Server port (default: 5000)
"""

import os
import json
import time
import threading
from datetime import datetime

from flask import Flask, render_template, jsonify, request
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from services.firms_api   import fetch_hotspots
from services.weather_api import fetch_weather_bulk
from services.prediction  import enrich_hotspots
from services.ai_report   import generate_incident_report, generate_executive_summary
from utils.map_builder    import build_map
from utils.risk_utils     import RISK_COLOURS

import anthropic as _ant_check
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")

# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["SECRET_KEY"] = os.urandom(24)

_cache: dict = {
    "hotspots_df":   pd.DataFrame(),
    "last_updated":  None,
    "is_loading":    False,
    "data_sources":  {},
}
_CACHE_TTL = 30 * 60


def _refresh_data() -> None:
    if _cache["is_loading"]:
        return
    _cache["is_loading"] = True
    print("[app] Refreshing wildfire data…")

    try:
        df = fetch_hotspots()
        if df.empty:
            print("[app] No hotspots returned.")
            return

        if len(df) > 120:
            df = df.sample(120, random_state=42).reset_index(drop=True)

        df = fetch_weather_bulk(df)
        df = enrich_hotspots(df)

        _cache["hotspots_df"]  = df
        _cache["last_updated"] = datetime.utcnow()

        # Record which data sources are active
        sources = {}
        if not df.empty:
            sources["weather"] = df["source"].iloc[0] if "source" in df.columns else "unknown"
            sources["ndvi"]    = df["ndvi_source"].iloc[0] if "ndvi_source" in df.columns else "unknown"
            sources["terrain"] = df["terrain_source"].iloc[0] if "terrain_source" in df.columns else "unknown"
            sources["ml_model"] = "trained_gbm" if _is_ml_model_loaded() else "physics_formula"
            sources["ai_reports"] = "claude_api" if ANTHROPIC_API_KEY else "template"
        _cache["data_sources"] = sources

        print(f"[app] Cache updated: {len(df)} hotspots. Sources: {sources}")
    except Exception as exc:
        print(f"[app] Refresh error: {exc}")
    finally:
        _cache["is_loading"] = False


def _is_ml_model_loaded() -> bool:
    from services.prediction import _ml_model
    return _ml_model is not None


def _background_refresh():
    while True:
        time.sleep(_CACHE_TTL)
        _refresh_data()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    if _cache["hotspots_df"].empty and not _cache["is_loading"]:
        loader = threading.Thread(target=_refresh_data, daemon=True)
        loader.start()
    return render_template("index.html",
                           has_ai=bool(ANTHROPIC_API_KEY))


@app.route("/api/map")
def api_map():
    return build_map(_cache["hotspots_df"])


@app.route("/api/stats")
def api_stats():
    df = _cache["hotspots_df"]
    if df.empty:
        return jsonify({
            "total_hotspots": 0, "risk_counts": {}, "avg_spread_rate": 0,
            "max_spread_rate": 0, "last_updated": "Loading…",
            "hotspots": [], "data_sources": _cache.get("data_sources", {}),
        })

    risk_counts = df["risk_level"].value_counts().to_dict()
    top = df.nlargest(12, "spread_rate_kmh")

    hotspot_list = []
    for _, row in top.iterrows():
        positions = row.get("spread_positions", [])
        if not isinstance(positions, list):
            positions = []
        hotspot_list.append({
            "latitude":       round(row["latitude"], 4),
            "longitude":      round(row["longitude"], 4),
            "temperature":    round(row.get("temperature", 0), 1),
            "humidity":       round(row.get("humidity", 0), 1),
            "wind_speed":     round(row.get("wind_speed", 0), 1),
            "wind_direction": round(row.get("wind_direction", 0), 0),
            "ndvi":           round(row.get("ndvi", 0), 3),
            "ndvi_source":    row.get("ndvi_source", "simulated"),
            "frp":            round(row.get("frp", 0), 1),
            "confidence":     int(row.get("confidence", 0)),
            "elevation_m":    round(row.get("elevation_m", 0), 0),
            "slope_deg":      round(row.get("slope_deg", 0), 1),
            "aspect_deg":     round(row.get("aspect_deg", 0), 0),
            "terrain_source": row.get("terrain_source", "simulated"),
            "fuel_moisture":  round(row.get("fuel_moisture", 12), 1),
            "spread_rate_kmh": round(row.get("spread_rate_kmh", 0), 1),
            "risk_level":     row.get("risk_level", "Unknown"),
            "source":         row.get("source", "simulated"),
            "spread_positions": positions,
        })

    lu = _cache["last_updated"]
    return jsonify({
        "total_hotspots":  int(len(df)),
        "risk_counts":     risk_counts,
        "risk_colours":    RISK_COLOURS,
        "avg_spread_rate": round(float(df["spread_rate_kmh"].mean()), 1),
        "max_spread_rate": round(float(df["spread_rate_kmh"].max()), 1),
        "last_updated":    lu.strftime("%Y-%m-%d %H:%M UTC") if lu else "Loading…",
        "hotspots":        hotspot_list,
        "data_sources":    _cache.get("data_sources", {}),
    })


@app.route("/api/report/<int:idx>")
def api_report(idx: int):
    """Generate an AI incident report for one hotspot."""
    df = _cache["hotspots_df"]
    if idx < 0 or idx >= len(df):
        return jsonify({"error": "Invalid hotspot index"}), 404

    row = df.iloc[idx].to_dict()
    # Sanitise for JSON
    clean = {}
    for k, v in row.items():
        if k == "spread_positions":
            clean[k] = v if isinstance(v, list) else []
        elif hasattr(v, "item"):
            clean[k] = float(v)
        elif hasattr(v, "isoformat"):
            clean[k] = v.isoformat()
        else:
            clean[k] = v

    report = generate_incident_report(clean)
    return jsonify({"report": report, "hotspot_idx": idx})


@app.route("/api/summary")
def api_summary():
    """Generate an AI executive summary across all active hotspots."""
    df = _cache["hotspots_df"]
    if df.empty:
        return jsonify({"summary": "No hotspot data loaded yet."})

    top = df.nlargest(20, "spread_rate_kmh")
    hotspot_list = []
    for _, row in top.iterrows():
        hotspot_list.append({
            "latitude":       float(row["latitude"]),
            "longitude":      float(row["longitude"]),
            "spread_rate_kmh": float(row.get("spread_rate_kmh", 0)),
            "risk_level":     row.get("risk_level", "Unknown"),
            "wind_speed":     float(row.get("wind_speed", 0)),
            "temperature":    float(row.get("temperature", 0)),
            "source":         row.get("source", "simulated"),
        })

    summary = generate_executive_summary(hotspot_list)
    return jsonify({"summary": summary})


@app.route("/api/refresh", methods=["POST"])
def api_refresh():
    t = threading.Thread(target=_refresh_data, daemon=True)
    t.start()
    return jsonify({"status": "refreshing"})


@app.route("/api/sources")
def api_sources():
    """Return which data sources are currently active."""
    return jsonify(_cache.get("data_sources", {}))


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    loader    = threading.Thread(target=_refresh_data, daemon=True)
    refresher = threading.Thread(target=_background_refresh, daemon=True)
    loader.start()
    refresher.start()

    port  = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
