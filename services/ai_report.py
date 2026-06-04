"""
ai_report.py
------------
Uses the Google Gemini API to generate professional wildfire
incident reports and executive summaries from structured sensor data.

Requires: pip install google-generativeai
Set GEMINI_API_KEY in your .env file.
Get a key at: https://aistudio.google.com/app/apikey

If no key is set, a structured template report is returned instead.
"""

import os
import json
from datetime import datetime

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")


def generate_incident_report(hotspot: dict) -> str:
    """
    Generate a professional wildfire incident report for a single hotspot.

    Parameters
    ----------
    hotspot : dict
        Enriched hotspot record (weather + terrain + prediction fields).

    Returns
    -------
    str  Natural-language incident report (markdown formatted).
    """
    if GEMINI_API_KEY:
        try:
            return _gemini_incident_report(hotspot)
        except Exception as exc:
            print(f"[AI Report] Gemini API error: {exc} — using template.")

    return _template_incident_report(hotspot)


def generate_executive_summary(hotspots: list) -> str:
    """
    Generate an executive summary across all active hotspots.

    Parameters
    ----------
    hotspots : list[dict]  All enriched hotspot records.

    Returns
    -------
    str  Executive summary (markdown formatted).
    """
    if not hotspots:
        return "No active fire hotspots detected at this time."

    if GEMINI_API_KEY:
        try:
            return _gemini_executive_summary(hotspots)
        except Exception as exc:
            print(f"[AI Summary] Gemini API error: {exc} — using template.")

    return _template_executive_summary(hotspots)


# ---------------------------------------------------------------------------
# Gemini API implementations
# ---------------------------------------------------------------------------

def _gemini_incident_report(hotspot: dict) -> str:
    """Call Gemini to write a professional incident briefing."""
    import google.generativeai as genai

    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-1.5-flash")

    payload = {
        "coordinates":     f"{hotspot.get('latitude', 0):.4f}°N, {hotspot.get('longitude', 0):.4f}°E",
        "temperature_C":   round(hotspot.get("temperature", 0), 1),
        "humidity_pct":    round(hotspot.get("humidity", 0), 1),
        "wind_speed_ms":   round(hotspot.get("wind_speed", 0), 1),
        "wind_direction":  f"{hotspot.get('wind_direction', 0):.0f}°",
        "ndvi":            round(hotspot.get("ndvi", 0), 3),
        "ndvi_source":     hotspot.get("ndvi_source", "unknown"),
        "elevation_m":     round(hotspot.get("elevation_m", 0), 0),
        "slope_deg":       round(hotspot.get("slope_deg", 0), 1),
        "aspect_deg":      round(hotspot.get("aspect_deg", 0), 0),
        "frp_mw":          round(hotspot.get("frp", 0), 1),
        "brightness_K":    round(hotspot.get("brightness", 0), 1),
        "confidence_pct":  int(hotspot.get("confidence", 0)),
        "spread_rate_kmh": round(hotspot.get("spread_rate_kmh", 0), 1),
        "risk_level":      hotspot.get("risk_level", "Unknown"),
        "forecast_1h_km":  _get_forecast_dist(hotspot, 1),
        "forecast_3h_km":  _get_forecast_dist(hotspot, 3),
        "forecast_6h_km":  _get_forecast_dist(hotspot, 6),
        "weather_source":  hotspot.get("source", "unknown"),
        "terrain_source":  hotspot.get("terrain_source", "unknown"),
        "report_time_utc": datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
    }

    prompt = f"""You are a professional wildfire incident commander writing an operational briefing
for fire crews and emergency managers. Use the sensor and prediction data below.

Write a structured incident report with these sections:
1. **SITUATION SUMMARY** (2-3 sentences: where, how big, immediate threat)
2. **ENVIRONMENTAL CONDITIONS** (weather driving the fire behaviour)
3. **TERRAIN ASSESSMENT** (how slope/aspect affects spread)
4. **SPREAD PREDICTION** (1h, 3h, 6h forecast in plain English)
5. **RISK ASSESSMENT** (risk level justification)
6. **RECOMMENDED ACTIONS** (3-5 specific, actionable items for responders)

Be direct, precise, and professional. Use metric units. No fluff.

Fire Data:
{json.dumps(payload, indent=2)}"""

    response = model.generate_content(prompt)
    return response.text


def _gemini_executive_summary(hotspots: list) -> str:
    """Call Gemini to write a multi-fire executive summary."""
    import google.generativeai as genai

    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel("gemini-1.5-flash")

    extreme = [h for h in hotspots if h.get("risk_level") == "Extreme"]
    high    = [h for h in hotspots if h.get("risk_level") == "High"]
    top3    = sorted(hotspots, key=lambda x: x.get("spread_rate_kmh", 0), reverse=True)[:3]

    summary_data = {
        "report_time":    datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC"),
        "total_hotspots": len(hotspots),
        "extreme_count":  len(extreme),
        "high_count":     len(high),
        "avg_spread_kmh": round(sum(h.get("spread_rate_kmh", 0) for h in hotspots) / len(hotspots), 1),
        "max_spread_kmh": round(max(h.get("spread_rate_kmh", 0) for h in hotspots), 1),
        "top_3_fires": [
            {
                "coords": f"{h.get('latitude', 0):.3f}°, {h.get('longitude', 0):.3f}°",
                "risk":   h.get("risk_level"),
                "spread": f"{h.get('spread_rate_kmh', 0):.1f} km/h",
                "wind":   f"{h.get('wind_speed', 0):.1f} m/s",
                "temp":   f"{h.get('temperature', 0):.1f}°C",
            }
            for h in top3
        ],
    }

    prompt = f"""You are a national wildfire operations analyst providing an executive briefing
for senior emergency management officials.

Write a concise 3-paragraph executive summary:
1. Overall situation (number of fires, geographic spread, highest threats)
2. Key environmental drivers (weather patterns, vegetation conditions)
3. Priority actions and resources needed at national level

Be factual, urgent where warranted, and actionable. Do not use bullet points — write in paragraphs.

Current situation data:
{json.dumps(summary_data, indent=2)}"""

    response = model.generate_content(prompt)
    return response.text


# ---------------------------------------------------------------------------
# Template fallbacks (no API key required)
# ---------------------------------------------------------------------------

def _template_incident_report(h: dict) -> str:
    risk    = h.get("risk_level", "Unknown")
    spread  = h.get("spread_rate_kmh", 0)
    wind_s  = h.get("wind_speed", 0)
    temp    = h.get("temperature", 0)
    hum     = h.get("humidity", 0)
    slope   = h.get("slope_deg", 0)
    now     = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    dist_1h = _get_forecast_dist(h, 1)
    dist_3h = _get_forecast_dist(h, 3)
    dist_6h = _get_forecast_dist(h, 6)

    return f"""## Wildfire Incident Report — {now}

**1. SITUATION SUMMARY**
Active fire detected at {h.get('latitude', 0):.4f}°N, {h.get('longitude', 0):.4f}°E.
Fire Radiative Power: {h.get('frp', 0):.1f} MW. Detection confidence: {h.get('confidence', 0)}%.
Risk classification: **{risk}**.

**2. ENVIRONMENTAL CONDITIONS**
- Temperature: {temp:.1f}°C | Humidity: {hum:.1f}% | Wind: {wind_s:.1f} m/s from {h.get('wind_direction', 0):.0f}°
- NDVI (vegetation density): {h.get('ndvi', 0):.3f} ({h.get('ndvi_source', 'simulated')})
- Weather data source: {h.get('source', 'simulated')}

**3. TERRAIN ASSESSMENT**
- Elevation: {h.get('elevation_m', 0):.0f} m | Slope: {slope:.1f}° | Aspect: {h.get('aspect_deg', 0):.0f}°
- {"Steep terrain will accelerate upslope spread significantly." if slope > 15 else "Moderate terrain — slope effect on spread is limited."}

**4. SPREAD PREDICTION**
- Predicted spread rate: **{spread:.1f} km/h**
- +1 hour: {dist_1h:.1f} km from current position
- +3 hours: {dist_3h:.1f} km from current position
- +6 hours: {dist_6h:.1f} km from current position

**5. RISK ASSESSMENT**
Risk level **{risk}** based on spread rate of {spread:.1f} km/h.
{"Immediate evacuation consideration required." if risk in ("High", "Extreme") else "Monitor closely for escalation."}

**6. RECOMMENDED ACTIONS**
- Deploy aerial reconnaissance to confirm fire perimeter
- Establish communication with local incident command
- {"Issue evacuation orders for areas within 20 km downwind." if risk == "Extreme" else "Pre-position ground crews at nearest access road."}
- Monitor wind forecast for direction changes every 30 minutes
- Update prediction model as new satellite passes occur (~3h intervals)

*Report generated by AI Wildfire Detection System. Add GEMINI_API_KEY to .env for AI-powered reports.*
"""


def _template_executive_summary(hotspots: list) -> str:
    extreme = sum(1 for h in hotspots if h.get("risk_level") == "Extreme")
    high    = sum(1 for h in hotspots if h.get("risk_level") == "High")
    avg_s   = sum(h.get("spread_rate_kmh", 0) for h in hotspots) / len(hotspots)
    max_s   = max(h.get("spread_rate_kmh", 0) for h in hotspots)
    now     = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    return f"""## Executive Summary — {now}

**Current Situation:** {len(hotspots)} active fire hotspots detected globally.
{extreme} fires are at EXTREME risk, {high} at HIGH risk.
Maximum predicted spread rate: {max_s:.1f} km/h. Average: {avg_s:.1f} km/h.

**Priority:** {"Immediate multi-agency response required for extreme-risk fires." if extreme > 0 else "Sustained monitoring and pre-positioning of resources recommended."}

*Add GEMINI_API_KEY to .env for Gemini-powered AI analysis.*
"""


def _get_forecast_dist(hotspot: dict, hours: int) -> float:
    positions = hotspot.get("spread_positions", [])
    for p in positions:
        if p.get("hours") == hours:
            return p.get("distance_km", 0)
    return hotspot.get("spread_rate_kmh", 0) * hours