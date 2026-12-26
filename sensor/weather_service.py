"""
Lightweight Local Weather Fetcher for Legacy PSCam Sensor sidebar widget.
Uses only Python standard library modules (`urllib.request`, `json`) with short
network timeouts and silent offline fallback (zero API keys, zero extra deps).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Callable, Optional, Tuple
from urllib.request import Request, urlopen

_USER_AGENT = "LegacyPSCam-Sensor/WeatherWidget"
_GEO_ENDPOINTS = (
    "https://ipwho.is/",
    "https://get.geojs.io/v1/ip/geo.json",
    "https://ipapi.co/json/",
)
_OPEN_METEO_URL = (
    "https://api.open-meteo.com/v1/forecast"
    "?latitude={lat:.4f}&longitude={lon:.4f}"
    "&current=temperature_2m,apparent_temperature,weather_code,wind_speed_10m"
    "&timezone=auto"
)

# WMO weather codes grouped into the 5 supported sidebar icon categories:
# "sun", "sun_cloud", "cloud", "wind", "rain"
_RAIN_WMO_CODES = frozenset(
    {
        51, 53, 55, 56, 57,       # Drizzle / freezing drizzle
        61, 63, 65, 66, 67,       # Rain / freezing rain
        71, 73, 75, 77,           # Snow / snow grains
        80, 81, 82, 85, 86,       # Rain / snow showers
        95, 96, 99,               # Thunderstorm
    }
)
_CLOUD_WMO_CODES = frozenset({3, 45, 48})
_SUN_CLOUD_WMO_CODES = frozenset({2})
_SUN_WMO_CODES = frozenset({0, 1})
WINDY_THRESHOLD_KMH = 28.0


@dataclass(frozen=True)
class LocalWeather:
    """Snapshot of local weather displayed in the sidebar weather balloon."""

    city: str
    temp_c: float
    feels_like_c: float
    condition: str          # One of: "sun", "sun_cloud", "cloud", "wind", "rain"
    wind_kmh: float = 0.0
    weather_code: int = 0
    description: str = ""


def classify_weather_condition(weather_code: int, wind_kmh: float = 0.0) -> Tuple[str, str]:
    """
    Maps a WMO weather code + wind speed (km/h) to one of the 5 icon keys
    (`sun`, `sun_cloud`, `cloud`, `wind`, `rain`) and a short English label.
    """
    try:
        code = int(weather_code)
    except Exception:
        code = -1
    try:
        wind = float(wind_kmh)
    except Exception:
        wind = 0.0

    if code in _RAIN_WMO_CODES:
        if code in (95, 96, 99):
            return ("rain", "Thunderstorm")
        if code in (51, 53, 55, 56, 57):
            return ("rain", "Drizzle")
        if code in (71, 73, 75, 77, 85, 86):
            return ("rain", "Snow")
        return ("rain", "Rain")

    if wind >= WINDY_THRESHOLD_KMH:
        return ("wind", "Windy")

    if code in _SUN_WMO_CODES:
        return ("sun", "Sunny")
    if code in _SUN_CLOUD_WMO_CODES:
        return ("sun_cloud", "Partly Cloudy")
    if code in _CLOUD_WMO_CODES:
        return ("cloud", "Foggy" if code in (45, 48) else "Cloudy")

    return ("sun_cloud", "Partly Cloudy")


def _clean_city_name(raw_city: Any) -> str:
    text = str(raw_city or "").replace("\r", " ").replace("\n", " ").strip()
    text = " ".join(text.split())
    if len(text) > 40:
        text = text[:39].rstrip() + "…"
    return text


def _fetch_json(
    url: str,
    timeout: float = 5.0,
    opener: Optional[Callable[..., Any]] = None,
) -> Optional[dict]:
    req = Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
    fn = opener or urlopen
    try:
        with fn(req, timeout=timeout) as resp:
            raw = resp.read(65536)
        data = json.loads(raw.decode("utf-8", errors="replace"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def parse_geo_payload(payload: Any) -> Optional[Tuple[str, float, float]]:
    """Extracts `(city, lat, lon)` from ipwho.is, geojs.io, or ipapi.co JSON payloads."""
    if not isinstance(payload, dict):
        return None
    if payload.get("success") is False or payload.get("error"):
        return None
    try:
        lat = float(payload.get("latitude"))
        lon = float(payload.get("longitude"))
    except (TypeError, ValueError):
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None
    city = _clean_city_name(
        payload.get("city")
        or payload.get("region")
        or payload.get("country")
        or "Local"
    )
    return (city or "Local", lat, lon)


def parse_open_meteo_payload(payload: Any, city: str) -> Optional[LocalWeather]:
    """Parses Open-Meteo `current` JSON into a validated `LocalWeather` instance."""
    if not isinstance(payload, dict):
        return None
    current = payload.get("current")
    if not isinstance(current, dict):
        return None
    try:
        temp_c = float(current["temperature_2m"])
        feels_c = float(current.get("apparent_temperature", temp_c))
        code = int(current.get("weather_code", 0))
        wind_kmh = float(current.get("wind_speed_10m", 0.0))
    except (KeyError, TypeError, ValueError):
        return None

    condition, desc = classify_weather_condition(code, wind_kmh)
    return LocalWeather(
        city=_clean_city_name(city) or "Local",
        temp_c=temp_c,
        feels_like_c=feels_c,
        condition=condition,
        wind_kmh=max(0.0, wind_kmh),
        weather_code=code,
        description=desc,
    )


def fetch_local_weather(
    timeout: float = 5.0,
    opener: Optional[Callable[..., Any]] = None,
) -> Optional[LocalWeather]:
    """
    Resolves approximate local city via IP geolocation and fetches current local weather
    from Open-Meteo. Always fails silently to `None` when offline or timed out.
    """
    geo: Optional[Tuple[str, float, float]] = None
    for endpoint in _GEO_ENDPOINTS:
        payload = _fetch_json(endpoint, timeout=timeout, opener=opener)
        geo = parse_geo_payload(payload)
        if geo is not None:
            break
    if geo is None:
        return None

    city, lat, lon = geo
    weather_url = _OPEN_METEO_URL.format(lat=lat, lon=lon)
    weather_payload = _fetch_json(weather_url, timeout=timeout, opener=opener)
    return parse_open_meteo_payload(weather_payload, city)
