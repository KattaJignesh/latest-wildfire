"""
risk_utils.py
-------------
Risk classification utilities for the wildfire spread prediction system.
"""

# ---------------------------------------------------------------------------
# Risk thresholds (km/hr spread rate)
# ---------------------------------------------------------------------------
RISK_THRESHOLDS = {
    "Low":      (0,  20),
    "Moderate": (20, 40),
    "High":     (40, 60),
    "Extreme":  (60, float("inf")),
}

# Folium / HTML colour for each risk level
RISK_COLOURS = {
    "Low":      "#4CAF50",   # green
    "Moderate": "#FF9800",   # orange
    "High":     "#F44336",   # red
    "Extreme":  "#9C27B0",   # purple
}

# Marker icon colour supported by Folium's default icon set
RISK_MARKER_COLOURS = {
    "Low":      "green",
    "Moderate": "orange",
    "High":     "red",
    "Extreme":  "purple",
}


def classify_risk(spread_rate_kmh: float) -> str:
    """
    Return the risk level string for a given spread rate.

    Parameters
    ----------
    spread_rate_kmh : float  Predicted wildfire spread rate in km/hr.

    Returns
    -------
    str  One of: 'Low', 'Moderate', 'High', 'Extreme'.
    """
    for level, (lo, hi) in RISK_THRESHOLDS.items():
        if lo <= spread_rate_kmh < hi:
            return level
    return "Extreme"  # safety fallback


def risk_colour(risk_level: str) -> str:
    """Return the hex colour string for a given risk level."""
    return RISK_COLOURS.get(risk_level, "#9C27B0")


def risk_marker_colour(risk_level: str) -> str:
    """Return the Folium-compatible marker colour string for a given risk level."""
    return RISK_MARKER_COLOURS.get(risk_level, "purple")


def risk_badge_html(risk_level: str) -> str:
    """
    Return a small HTML badge snippet for use inside Folium popups.
    """
    colour = risk_colour(risk_level)
    return (
        f'<span style="background:{colour};color:#fff;padding:2px 8px;'
        f'border-radius:4px;font-weight:bold;">{risk_level}</span>'
    )
