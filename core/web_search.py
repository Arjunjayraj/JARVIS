"""Safe read-only live web lookup (Open-Meteo weather, Google News RSS, Wikipedia)."""

from __future__ import annotations

import html
import json
import logging
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime

from security.audit import audit_event
from security.privacy import is_sensitive_text

logger = logging.getLogger("jarvis.core.web_search")

MAX_RESPONSE_BYTES = 262_144  # 256 KB hard cap
USER_AGENT = "JARVIS-Assistant/1.0 (https://localhost)"

_WMO_WEATHER_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Foggy",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Light freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Light freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    85: "Slight snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

_WEATHER_KEYWORDS = (
    "weather",
    "temperature",
    "forecast",
    "rain today",
    "raining",
    "humidity",
    "how hot",
    "how cold",
    "wind speed",
)

_LIVE_INFO_PATTERNS = (
    re.compile(r"\b(news|headlines?|latest|breaking|recent)\b"),
    re.compile(r"\b(current\s+(?:president|prime minister|ceo|price|score|version|status|leader|champion))\b"),
    re.compile(r"\b(who won|what happened|score of|match score|stock price)\b"),
    re.compile(r"\b(bitcoin|ethereum|crypto)\s*(?:price|value)?\b"),
    re.compile(r"\b(exchange rate|currency rate|usd to|inr to|eur to)\b"),
    re.compile(r"\b(search for|look up|google)\b"),
    re.compile(r"\b(today's|today)\s+(?:news|updates?|events?|weather|matches?|games?|price)\b"),
)

_GREETING_ONLY_RE = re.compile(
    r"^(?:hi|hello|hey|good morning|good afternoon|good evening|how are you|who are you|thanks?|thank you|bye|goodbye)$"
)


@dataclass(frozen=True)
class WebSearchResult:
    """Compact live external context returned by a read-only HTTPS lookup."""

    source: str
    summary: str
    latency_ms: float
    item_count: int


def _clean_text(raw: str, *, max_chars: int = 240) -> str:
    unescaped = html.unescape(raw or "")
    stripped = re.sub(r"<[^>]+>", " ", unescaped)
    stripped = re.sub(r"[\x00-\x1f\x7f]+", " ", stripped)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    if len(stripped) > max_chars:
        return stripped[: max_chars - 3].rstrip() + "..."
    return stripped


def _http_get_text(url: str, *, timeout_sec: float = 4.0) -> str:
    if not url.startswith("https://"):
        raise ValueError(f"Refusing non-HTTPS web lookup URL: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=max(1.0, float(timeout_sec))) as resp:
        raw = resp.read(MAX_RESPONSE_BYTES)
    return raw.decode("utf-8", errors="replace")


def _http_get_json(url: str, *, timeout_sec: float = 4.0) -> dict[str, object]:
    text = _http_get_text(url, timeout_sec=timeout_sec)
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object from web lookup endpoint.")
    return data


def _is_weather_query(query: str) -> bool:
    lower = query.lower()
    return any(kw in lower for kw in _WEATHER_KEYWORDS)


def extract_weather_location(query: str) -> str | None:
    """Extract a city or place name from a natural-language weather question."""
    cleaned = re.sub(r"[?!.,;]+", " ", query).strip()
    patterns = (
        r"\b(?:weather|temperature|forecast|humidity|wind speed)\s+(?:in|for|at|around|near)\s+([a-zA-Z][a-zA-Z\s\-']{1,40})$",
        r"\b(?:weather|temperature|forecast|humidity|wind speed)\s+(?:in|for|at|around|near)\s+([a-zA-Z][a-zA-Z\s\-']{1,40}?)(?:\s+(?:today|tomorrow|now|right now|this week)\b|$)",
        r"\b(?:how hot|how cold)\s+is\s+it\s+(?:in|at)\s+([a-zA-Z][a-zA-Z\s\-']{1,40}?)(?:\s+(?:today|now|right now)\b|$)",
        r"^([a-zA-Z][a-zA-Z\s\-']{1,30})\s+(?:weather|temperature|forecast)(?:\s+(?:today|now|right now)\b|$)",
    )
    ignore = {"today", "tomorrow", "now", "outside", "here", "my", "the", "what", "whats", "is", "like"}
    for pattern in patterns:
        match = re.search(pattern, cleaned, flags=re.IGNORECASE)
        if not match:
            continue
        candidate = re.sub(r"\s+", " ", match.group(1)).strip()
        candidate = re.sub(
            r"\b(?:today|tomorrow|now|right now|currently|please)\b", "", candidate, flags=re.IGNORECASE
        ).strip()
        if not candidate:
            continue
        words = [w for w in candidate.lower().split() if w]
        if words and all(w in ignore for w in words):
            continue
        if len(candidate) >= 2:
            return candidate
    return None


def needs_live_web_info(query: str) -> bool:
    """Return True when a user query likely requires fresh real-time external information."""
    cleaned = query.strip()
    if not cleaned or is_sensitive_text(cleaned):
        return False
    lower = re.sub(r"[^a-z0-9' ]+", " ", cleaned.lower())
    lower = re.sub(r"\s+", " ", lower).strip()
    if not lower or _GREETING_ONLY_RE.match(lower):
        return False
    if _is_weather_query(lower):
        return True
    current_year = str(datetime.now().year)
    if current_year in lower:
        return True
    return any(pattern.search(lower) for pattern in _LIVE_INFO_PATTERNS)


def fetch_weather(location: str, *, timeout_sec: float = 4.0) -> WebSearchResult | None:
    """Fetch current weather and today's high/low from Open-Meteo (free, no API key)."""
    city = location.strip()
    if not city:
        return None
    start = time.perf_counter()
    geo_url = (
        "https://geocoding-api.open-meteo.com/v1/search?"
        + urllib.parse.urlencode({"name": city, "count": 1, "format": "json"})
    )
    geo = _http_get_json(geo_url, timeout_sec=timeout_sec)
    results = geo.get("results")
    if not isinstance(results, list) or not results or not isinstance(results[0], dict):
        return None

    place = results[0]
    lat = place.get("latitude")
    lon = place.get("longitude")
    if lat is None or lon is None:
        return None
    name = _clean_text(str(place.get("name", city)), max_chars=60)
    country = _clean_text(str(place.get("country", "")), max_chars=60)
    label = f"{name}, {country}" if country else name

    forecast_url = (
        "https://api.open-meteo.com/v1/forecast?"
        + urllib.parse.urlencode(
            {
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
                "daily": "temperature_2m_max,temperature_2m_min",
                "timezone": "auto",
                "forecast_days": 1,
            }
        )
    )
    wx = _http_get_json(forecast_url, timeout_sec=timeout_sec)
    current = wx.get("current") if isinstance(wx.get("current"), dict) else {}
    daily = wx.get("daily") if isinstance(wx.get("daily"), dict) else {}

    temp_c = current.get("temperature_2m")
    feels_c = current.get("apparent_temperature")
    humidity = current.get("relative_humidity_2m")
    wind_kmh = current.get("wind_speed_10m")
    code = current.get("weather_code")
    condition = _WMO_WEATHER_CODES.get(int(code), "Mixed conditions") if isinstance(code, (int, float)) else "Unknown"

    parts = [f"Weather in {label}: {condition}"]
    if temp_c is not None:
        parts.append(f"temperature {temp_c}°C")
    if feels_c is not None:
        parts.append(f"feels like {feels_c}°C")
    if humidity is not None:
        parts.append(f"humidity {humidity}%")
    if wind_kmh is not None:
        parts.append(f"wind {wind_kmh} km/h")

    max_list = daily.get("temperature_2m_max") if isinstance(daily.get("temperature_2m_max"), list) else []
    min_list = daily.get("temperature_2m_min") if isinstance(daily.get("temperature_2m_min"), list) else []
    if max_list and min_list:
        parts.append(f"today's high {max_list[0]}°C, low {min_list[0]}°C")

    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return WebSearchResult(
        source="open-meteo",
        summary="; ".join(parts) + ".",
        latency_ms=latency_ms,
        item_count=1,
    )


def fetch_google_news(
    query: str,
    *,
    max_items: int = 5,
    timeout_sec: float = 4.0,
) -> WebSearchResult | None:
    """Fetch recent headlines from Google News RSS search (free, no API key)."""
    cleaned_q = re.sub(r"\s+", " ", query.strip())
    if not cleaned_q:
        return None
    start = time.perf_counter()
    url = (
        "https://news.google.com/rss/search?"
        + urllib.parse.urlencode(
            {"q": cleaned_q, "hl": "en-US", "gl": "US", "ceid": "US:en"}
        )
    )
    xml_text = _http_get_text(url, timeout_sec=timeout_sec)
    root = ET.fromstring(xml_text)

    lines: list[str] = []
    for item in root.findall("./channel/item"):
        if len(lines) >= max(1, int(max_items)):
            break
        title = _clean_text(item.findtext("title") or "", max_chars=180)
        pub_date = _clean_text(item.findtext("pubDate") or "", max_chars=40)
        source_name = _clean_text(item.findtext("source") or "", max_chars=60)
        if not title:
            continue
        meta_bits = [b for b in (source_name, pub_date) if b]
        if meta_bits:
            lines.append(f"- {title} ({', '.join(meta_bits)})")
        else:
            lines.append(f"- {title}")

    if not lines:
        return None
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return WebSearchResult(
        source="google-news-rss",
        summary="\n".join(lines),
        latency_ms=latency_ms,
        item_count=len(lines),
    )


def fetch_wikipedia_summary(
    query: str,
    *,
    max_items: int = 3,
    timeout_sec: float = 4.0,
) -> WebSearchResult | None:
    """Fallback factual search via Wikipedia MediaWiki API (free, no API key)."""
    cleaned_q = re.sub(r"\s+", " ", query.strip())
    if not cleaned_q:
        return None
    start = time.perf_counter()
    url = (
        "https://en.wikipedia.org/w/api.php?"
        + urllib.parse.urlencode(
            {
                "action": "query",
                "list": "search",
                "srlimit": max(1, int(max_items)),
                "format": "json",
                "utf8": 1,
                "srsearch": cleaned_q,
            }
        )
    )
    data = _http_get_json(url, timeout_sec=timeout_sec)
    query_obj = data.get("query") if isinstance(data.get("query"), dict) else {}
    hits = query_obj.get("search") if isinstance(query_obj.get("search"), list) else []

    lines: list[str] = []
    for hit in hits:
        if not isinstance(hit, dict):
            continue
        title = _clean_text(str(hit.get("title", "")), max_chars=100)
        snippet = _clean_text(str(hit.get("snippet", "")), max_chars=220)
        if title and snippet:
            lines.append(f"- {title}: {snippet}")

    if not lines:
        return None
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return WebSearchResult(
        source="wikipedia",
        summary="\n".join(lines),
        latency_ms=latency_ms,
        item_count=len(lines),
    )


def lookup_live_info(
    query: str,
    default_location: str | None = None,
    *,
    timeout_sec: float = 4.0,
) -> WebSearchResult | None:
    """Dispatch a privacy-checked live weather, news, or factual lookup."""
    if not query or is_sensitive_text(query):
        return None

    result: WebSearchResult | None = None
    try:
        if _is_weather_query(query):
            city = extract_weather_location(query) or (
                default_location.strip() if default_location and default_location.strip() else None
            )
            if not city:
                return WebSearchResult(
                    source="weather-hint",
                    summary=(
                        "No city was specified and no default city is saved in memory. "
                        "Politely ask the user which city they want the weather for."
                    ),
                    latency_ms=0.0,
                    item_count=0,
                )
            result = fetch_weather(city, timeout_sec=timeout_sec)
        else:
            result = fetch_google_news(query, timeout_sec=timeout_sec)
            if result is None:
                result = fetch_wikipedia_summary(query, timeout_sec=timeout_sec)
    except Exception as exc:
        logger.warning("Live web lookup failed: %s", exc)
        audit_event(
            action="web_search_performed",
            actor="brain",
            status="error",
            details={"error_type": type(exc).__name__},
        )
        return None

    if result is not None:
        audit_event(
            action="web_search_performed",
            actor="brain",
            status="ok",
            details={
                "source": result.source,
                "item_count": result.item_count,
                "latency_ms": result.latency_ms,
            },
        )
    return result
