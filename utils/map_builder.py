"""
map_builder.py
--------------
Builds the interactive Folium map from enriched hotspot data.

Layers:
  1. Active fire markers (coloured by risk level)
  2. Spread path lines (dashed, wind direction)
  3. Predicted future fire position markers (1h, 3h, 6h)
  4. LayerControl so users can toggle each forecast hour
"""

import folium
from folium import plugins
import pandas as pd
from utils.geo_utils import bearing_to_compass, wind_to_fire_bearing
from utils.risk_utils import risk_marker_colour, risk_colour, risk_badge_html


# Hour → circle colour for future markers
HOUR_COLOURS = {1: "#FF6B00", 3: "#CC2200", 6: "#7B0080"}
HOUR_RADIUS   = {1: 8_000, 3: 12_000, 6: 18_000}   # metres


def build_map(df: pd.DataFrame) -> str:
    """
    Build a Folium map from enriched hotspot data and return the HTML string.

    Parameters
    ----------
    df : pd.DataFrame
        Enriched hotspot DataFrame; must include all weather + prediction cols.

    Returns
    -------
    str  Full HTML of the rendered Folium map.
    """
    if df.empty:
        centre = [20.0, 0.0]
        zoom = 2
    else:
        centre = [df["latitude"].mean(), df["longitude"].mean()]
        zoom = 4

    # -----------------------------------------------------------------------
    # Base map
    # -----------------------------------------------------------------------
    m = folium.Map(
        location=centre,
        zoom_start=zoom,
        tiles=None,          # we add tiles manually to support layer switching
    )

    # Tile layers
    folium.TileLayer("CartoDB dark_matter", name="Dark (default)", control=True).add_to(m)
    folium.TileLayer("OpenStreetMap",       name="Street Map",     control=True).add_to(m)
    folium.TileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri",
        name="Satellite",
        control=True,
    ).add_to(m)

    # -----------------------------------------------------------------------
    # Feature groups (one per forecast horizon for layer toggle)
    # -----------------------------------------------------------------------
    fg_current = folium.FeatureGroup(name="🔴 Current Hotspots", show=True)
    fg_1h  = folium.FeatureGroup(name="🟠 Spread +1 hour",  show=True)
    fg_3h  = folium.FeatureGroup(name="🔴 Spread +3 hours", show=True)
    fg_6h  = folium.FeatureGroup(name="🟣 Spread +6 hours", show=True)
    fg_path = folium.FeatureGroup(name="↗ Spread paths",    show=True)

    for _, row in df.iterrows():
        _add_hotspot_marker(fg_current, row)
        _add_spread_paths(fg_path, fg_1h, fg_3h, fg_6h, row)

    for fg in (fg_current, fg_path, fg_1h, fg_3h, fg_6h):
        fg.add_to(m)

    # -----------------------------------------------------------------------
    # Plugins
    # -----------------------------------------------------------------------
    plugins.Fullscreen(position="topright").add_to(m)
    plugins.MiniMap(toggle_display=True).add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)

    return m._repr_html_()


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _add_hotspot_marker(feature_group: folium.FeatureGroup, row: pd.Series) -> None:
    """Add a single fire hotspot marker with a rich popup."""
    risk  = row.get("risk_level", "Unknown")
    color = risk_marker_colour(risk)
    badge = risk_badge_html(risk)

    compass = bearing_to_compass(row.get("wind_direction", 0))
    popup_html = f"""
    <div style="font-family:sans-serif;min-width:220px;">
      <h4 style="margin:0 0 6px;color:#c0392b;">🔥 Active Fire</h4>
      <table style="width:100%;border-collapse:collapse;font-size:13px;">
        <tr><td><b>Coordinates</b></td>
            <td>{row['latitude']:.4f}°, {row['longitude']:.4f}°</td></tr>
        <tr><td><b>Temperature</b></td>
            <td>{row.get('temperature', 'N/A'):.1f} °C</td></tr>
        <tr><td><b>Humidity</b></td>
            <td>{row.get('humidity', 'N/A'):.1f} %</td></tr>
        <tr><td><b>Wind Speed</b></td>
            <td>{row.get('wind_speed', 'N/A'):.1f} m/s</td></tr>
        <tr><td><b>Wind Direction</b></td>
            <td>{row.get('wind_direction', 'N/A'):.0f}° ({compass})</td></tr>
        <tr><td><b>NDVI</b></td>
            <td>{row.get('ndvi', 'N/A'):.3f}</td></tr>
        <tr><td><b>FRP</b></td>
            <td>{row.get('frp', 'N/A'):.1f} MW</td></tr>
        <tr><td><b>Confidence</b></td>
            <td>{row.get('confidence', 'N/A')}%</td></tr>
        <tr><td><b>Spread Rate</b></td>
            <td>{row.get('spread_rate_kmh', 'N/A'):.1f} km/hr</td></tr>
        <tr><td><b>Risk Level</b></td>
            <td>{badge}</td></tr>
      </table>
    </div>
    """

    folium.Marker(
        location=[row["latitude"], row["longitude"]],
        popup=folium.Popup(popup_html, max_width=300),
        tooltip=f"🔥 Risk: {risk} | {row.get('spread_rate_kmh', 0):.1f} km/hr",
        icon=folium.Icon(color=color, icon="fire", prefix="fa"),
    ).add_to(feature_group)


def _add_spread_paths(
    fg_path: folium.FeatureGroup,
    fg_1h: folium.FeatureGroup,
    fg_3h: folium.FeatureGroup,
    fg_6h: folium.FeatureGroup,
    row: pd.Series,
) -> None:
    """Draw the predicted spread path line and future position markers."""
    positions = row.get("spread_positions", [])
    if not positions:
        return

    fire_bearing = wind_to_fire_bearing(row.get("wind_direction", 0))
    fg_map = {1: fg_1h, 3: fg_3h, 6: fg_6h}

    for pos in positions:
        hrs  = pos["hours"]
        colour = HOUR_COLOURS.get(hrs, "#FF0000")
        radius = HOUR_RADIUS.get(hrs, 10_000)

        # Dashed path line: current → future position
        folium.PolyLine(
            locations=[
                [row["latitude"],   row["longitude"]],
                [pos["latitude"],   pos["longitude"]],
            ],
            color=colour,
            weight=2,
            opacity=0.7,
            dash_array="6 4",
            tooltip=f"+{hrs}h spread path",
        ).add_to(fg_path)

        # Future position circle
        popup_html = f"""
        <div style="font-family:sans-serif;min-width:180px;">
          <h4 style="margin:0 0 6px;color:{colour};">⏱ +{hrs} Hour Prediction</h4>
          <table style="font-size:13px;">
            <tr><td><b>Lat / Lon</b></td>
                <td>{pos['latitude']:.4f}°, {pos['longitude']:.4f}°</td></tr>
            <tr><td><b>Distance</b></td>
                <td>{pos['distance_km']:.1f} km from origin</td></tr>
            <tr><td><b>Direction</b></td>
                <td>{fire_bearing:.0f}° ({bearing_to_compass(fire_bearing)})</td></tr>
            <tr><td><b>Risk</b></td>
                <td>{risk_badge_html(pos['risk_level'])}</td></tr>
          </table>
        </div>
        """

        folium.Circle(
            location=[pos["latitude"], pos["longitude"]],
            radius=radius,
            color=colour,
            fill=True,
            fill_opacity=0.25,
            popup=folium.Popup(popup_html, max_width=280),
            tooltip=f"+{hrs}h | {pos['distance_km']:.1f} km | {pos['risk_level']}",
        ).add_to(fg_map[hrs])
