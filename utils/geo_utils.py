"""
geo_utils.py
------------
Geospatial helper functions for wildfire spread simulation.

All calculations use the WGS-84 spherical Earth model (radius = 6371 km),
which gives < 0.5% error for distances up to a few hundred kilometres.
"""

import math

EARTH_RADIUS_KM = 6371.0


def destination_point(
    lat: float,
    lon: float,
    bearing_deg: float,
    distance_km: float,
) -> tuple[float, float]:
    """
    Calculate the destination point given a start location, bearing, and distance.

    Uses the haversine / spherical-Earth formula.

    Parameters
    ----------
    lat, lon     : float  Start location (decimal degrees).
    bearing_deg  : float  True bearing in degrees (0° = North, 90° = East).
                          Meteorological wind direction is *from* which direction,
                          so fire travels *toward* (bearing_deg + 180) % 360.
                          The caller (simulate_spread) handles this convention.
    distance_km  : float  Distance to travel along the bearing.

    Returns
    -------
    (dest_lat, dest_lon) : tuple[float, float]  Decimal degrees.
    """
    if distance_km <= 0:
        return lat, lon

    lat_r = math.radians(lat)
    lon_r = math.radians(lon)
    bearing_r = math.radians(bearing_deg)

    angular_dist = distance_km / EARTH_RADIUS_KM  # radians

    dest_lat_r = math.asin(
        math.sin(lat_r) * math.cos(angular_dist)
        + math.cos(lat_r) * math.sin(angular_dist) * math.cos(bearing_r)
    )

    dest_lon_r = lon_r + math.atan2(
        math.sin(bearing_r) * math.sin(angular_dist) * math.cos(lat_r),
        math.cos(angular_dist) - math.sin(lat_r) * math.sin(dest_lat_r),
    )

    # Normalise longitude to [-180, 180]
    dest_lon_r = (dest_lon_r + math.pi) % (2 * math.pi) - math.pi

    return math.degrees(dest_lat_r), math.degrees(dest_lon_r)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate the great-circle distance (km) between two points.

    Parameters
    ----------
    lat1, lon1 : float  First point (decimal degrees).
    lat2, lon2 : float  Second point (decimal degrees).

    Returns
    -------
    float  Distance in kilometres.
    """
    lat1_r, lon1_r = math.radians(lat1), math.radians(lon1)
    lat2_r, lon2_r = math.radians(lat2), math.radians(lon2)

    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(a))


def bearing_to_compass(degrees: float) -> str:
    """
    Convert a numeric bearing to a 16-point compass label.

    Parameters
    ----------
    degrees : float  Bearing in [0, 360).

    Returns
    -------
    str  e.g. 'N', 'NNE', 'NE', 'ENE', …
    """
    compass = [
        "N", "NNE", "NE", "ENE",
        "E", "ESE", "SE", "SSE",
        "S", "SSW", "SW", "WSW",
        "W", "WNW", "NW", "NNW",
    ]
    idx = round(degrees / 22.5) % 16
    return compass[idx]


def wind_to_fire_bearing(wind_direction_deg: float) -> float:
    """
    Convert meteorological wind direction (the direction *from* which wind
    blows) to the bearing *toward* which the fire will spread.

    Example: Wind blowing FROM the North (270°) pushes fire SOUTHWARD (90°).

    Parameters
    ----------
    wind_direction_deg : float  Meteorological wind direction [0, 360).

    Returns
    -------
    float  Fire spread bearing [0, 360).
    """
    return (wind_direction_deg + 180.0) % 360.0
