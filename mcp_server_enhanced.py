#!/usr/bin/env python3
"""
Pure Data Tools MCP Server (No LLM Calls)
─────────────────────────────────────────────────────────────────────
A FastMCP server that exposes ONLY data tools and computations:

Weather tools:
    1. get_weather(lat, lon)     → current weather data
    2. convert_c_to_f(c)         → temperature conversion

Office data tools:
    3. load_office_data()        → loads office CSV data
    4. get_revenue_stats()       → revenue statistics (raw data)
    5. get_employee_stats()      → employee statistics (raw data)
    6. filter_offices_by_year(year) → offices opened after year
    7. calculate_efficiency()    → revenue per employee (raw data)
    8. get_office_details(city) → specific office information

IMPORTANT: This server provides ONLY data and computations.
All LLM calls, query interpretation, and response formatting 
happen on the client/agent side.
"""

from __future__ import annotations

# ── stdlib ──────────────────────────────────────────────────────────
import time
from typing import Final
from pathlib import Path

# ── 3rd-party ───────────────────────────────────────────────────────
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from fastmcp import FastMCP
import pandas as pd

# ╔══════════════════════════════════════════════════════════════════╗
# 1.  Weather constants and configuration                            ║
# ╚══════════════════════════════════════════════════════════════════╝
WEATHER_CODES: Final[dict[int, str]] = {
    0:  "Clear sky",                     1:  "Mainly clear",
    2:  "Partly cloudy",                 3:  "Overcast",
    45: "Fog",                           48: "Depositing rime fog",
    51: "Light drizzle",                 53: "Moderate drizzle",
    55: "Dense drizzle",                 56: "Light freezing drizzle",
    57: "Dense freezing drizzle",        61: "Slight rain",
    63: "Moderate rain",                 65: "Heavy rain",
    66: "Light freezing rain",           67: "Heavy freezing rain",
    71: "Slight snow fall",              73: "Moderate snow fall",
    75: "Heavy snow fall",               77: "Snow grains",
    80: "Slight rain showers",           81: "Moderate rain showers",
    82: "Violent rain showers",          85: "Slight snow showers",
    86: "Heavy snow showers",            95: "Thunderstorm",
    96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail",
}

MAX_RETRIES    = 3
BACKOFF_FACTOR = 1.5
TRANSIENT_CODES = {429, 500, 502, 503, 504}

retry_cfg = Retry(
    total=MAX_RETRIES - 1,
    backoff_factor=BACKOFF_FACTOR,
    status_forcelist=list(TRANSIENT_CODES),
    allowed_methods=["GET"],
    raise_on_status=False,
)

session = requests.Session()
session.mount("https://", HTTPAdapter(max_retries=retry_cfg))

# ╔══════════════════════════════════════════════════════════════════╗
# 2.  Office data configuration                                      ║
# ╚══════════════════════════════════════════════════════════════════╝
OFFICE_DATA_PATH = Path("data/offices.csv")

# Cache for office data to avoid reloading on every request
_office_data_cache = None

def _get_office_data() -> pd.DataFrame:
    """Get office data, using cache if available."""
    global _office_data_cache
    if _office_data_cache is None:
        if not OFFICE_DATA_PATH.exists():
            raise FileNotFoundError(f"Office data not found at {OFFICE_DATA_PATH}")
        _office_data_cache = pd.read_csv(OFFICE_DATA_PATH)
    return _office_data_cache

# ╔══════════════════════════════════════════════════════════════════╗
# 3.  FastMCP server and tool definitions                            ║
# ╚══════════════════════════════════════════════════════════════════╝
mcp = FastMCP("EnhancedOfficeServer")

# ─── Weather Tools ──────────────────────────────────────────────────

@mcp.tool
def get_weather(lat: float, lon: float) -> dict:
    """
    Fetch current weather from Open-Meteo API.

    Parameters
    ----------
    lat, lon : float
        Geographic coordinates in decimal degrees.

    Returns
    -------
    dict
        {"temperature": float, "code": int, "conditions": str}
    """
    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}&current_weather=true"
    )

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = session.get(url, timeout=15)

            if resp.status_code in TRANSIENT_CODES:
                raise requests.HTTPError(resp.status_code)
            resp.raise_for_status()

            cw = resp.json()["current_weather"]
            code = cw["weathercode"]
            return {
                "temperature": cw["temperature"],
                "code":        code,
                "conditions":  WEATHER_CODES.get(code, "Unknown"),
            }

        except (requests.RequestException, KeyError, ValueError):
            if attempt == MAX_RETRIES:
                raise
            time.sleep(BACKOFF_FACTOR ** (attempt - 1))

@mcp.tool
def convert_c_to_f(c: float) -> float:
    """Convert Celsius to Fahrenheit."""
    return c * 9 / 5 + 32

# ─── Office Data Analysis Tools (Canonical Queries) ────────────────

@mcp.tool
def load_office_data() -> dict:
    """
    Load office data and return basic statistics.

    Returns
    -------
    dict
        {"status": str, "count": int, "columns": list}
    """
    try:
        df = _get_office_data()
        return {
            "status": "success",
            "count": len(df),
            "columns": list(df.columns)
        }
    except FileNotFoundError as e:
        return {"status": "error", "message": str(e)}

@mcp.tool
def get_revenue_stats() -> dict:
    """
    Get raw revenue statistics (no human formatting).

    Returns
    -------
    dict
        {"average": float, "min": float, "max": float, "total": float, "count": int}
    """
    try:
        df = _get_office_data()
        return {
            "average": float(df["revenue_million"].mean()),
            "min": float(df["revenue_million"].min()),
            "max": float(df["revenue_million"].max()),
            "total": float(df["revenue_million"].sum()),
            "count": len(df)
        }
    except Exception as e:
        return {"error": str(e)}

@mcp.tool  
def get_employee_stats() -> dict:
    """
    Get raw employee statistics (no human formatting).

    Returns
    -------
    dict
        {"max_office": str, "max_count": int, "total": int, "average": float, "min": int}
    """
    try:
        df = _get_office_data()
        idx = df["employees"].idxmax()
        return {
            "max_office": df.loc[idx, "city"],
            "max_count": int(df.loc[idx, "employees"]),
            "total": int(df["employees"].sum()),
            "average": float(df["employees"].mean()),
            "min": int(df["employees"].min())
        }
    except Exception as e:
        return {"error": str(e)}

@mcp.tool
def filter_offices_by_year(year: int) -> dict:
    """
    Get raw list of offices opened after specified year.

    Parameters
    ----------
    year : int
        Year threshold

    Returns
    -------
    dict
        {"offices": [{"city": str, "state": str, "opened_year": int}], "count": int}
    """
    try:
        df = _get_office_data()
        filtered = df[df["opened_year"] > year]
        offices = []
        for _, row in filtered.iterrows():
            offices.append({
                "city": row["city"],
                "state": row["state"], 
                "opened_year": int(row["opened_year"])
            })
        return {
            "offices": offices,
            "count": len(filtered)
        }
    except Exception as e:
        return {"error": str(e)}

@mcp.tool
def calculate_efficiency() -> dict:
    """
    Calculate raw revenue per employee data (no human formatting).

    Returns
    -------
    dict
        {"offices": [{"city": str, "efficiency": float}], "max_office": str, "max_efficiency": float}
    """
    try:
        df = _get_office_data()
        df["efficiency"] = df["revenue_million"] / df["employees"]
        
        offices = []
        for _, row in df.iterrows():
            offices.append({
                "city": row["city"],
                "efficiency": float(row["efficiency"])
            })
            
        idx = df["efficiency"].idxmax()
        
        return {
            "offices": offices,
            "max_office": df.loc[idx, "city"],
            "max_efficiency": float(df.loc[idx, "efficiency"])
        }
    except Exception as e:
        return {"error": str(e)}

@mcp.tool
def get_office_details(city: str) -> dict:
    """
    Get raw office data for specific city (no human formatting).

    Parameters
    ----------
    city : str
        City name to look up

    Returns
    -------
    dict
        Raw office data or {"error": str}
    """
    try:
        df = _get_office_data()
        city_data = df[df["city"].str.lower() == city.lower()]
        
        if city_data.empty:
            return {"error": f"Office in {city} not found"}
        
        row = city_data.iloc[0]
        return {
            "city": row["city"],
            "state": row["state"],
            "employees": int(row["employees"]),
            "revenue_million": float(row["revenue_million"]),
            "opened_year": int(row["opened_year"])
        }
    except Exception as e:
        return {"error": str(e)}

# ╔══════════════════════════════════════════════════════════════════╗
# 4.  Server startup                                                 ║
# ╚══════════════════════════════════════════════════════════════════╝
if __name__ == "__main__":
    print("Starting Pure Data Tools MCP Server...")
    print("Available tools:")
    print("  Weather: get_weather, convert_c_to_f")
    print("  Office:  load_office_data, get_revenue_stats, get_employee_stats,")
    print("           filter_offices_by_year, calculate_efficiency, get_office_details")
    print("\nIMPORTANT: This server provides ONLY data tools.")
    print("All LLM calls happen on the client side.")
    print("\nServer endpoint: POST http://127.0.0.1:8000/mcp/")
    
    mcp.run(
        transport="http",
        host="127.0.0.1",
        port=8000,
        path="/mcp/",
    )