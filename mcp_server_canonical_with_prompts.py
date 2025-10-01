#!/usr/bin/env python3
"""
MCP Server with Canonical Query Classification & Prompt Resources
─────────────────────────────────────────────────────────────────
This server provides a sophisticated approach to canonical queries:

1. CLASSIFICATION TOOLS - Help determine which canonical query to use
2. PROMPT RESOURCES - Direct access to prompt templates via MCP resources  
3. DATA TOOLS - Provide raw data for analysis
4. VALIDATION TOOLS - Verify query parameters and constraints

The client/agent:
- Uses classification tools to determine intent
- Gets prompt templates directly via MCP prompt resources
- Retrieves raw data for analysis
- Executes all LLM calls locally

This architecture separates:
- Query catalog/classification (server)
- Data access (server) 
- Prompt templates (server resources)
- LLM execution (client)
- Result formatting (client)
"""

from __future__ import annotations

import time
from typing import Final, List, Dict, Any
from pathlib import Path
import json

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from fastmcp import FastMCP
import pandas as pd

# ╔══════════════════════════════════════════════════════════════════╗
# 1. Configuration and Constants                                     ║
# ╚══════════════════════════════════════════════════════════════════╝
WEATHER_CODES: Final[dict[int, str]] = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog", 51: "Light drizzle", 
    53: "Moderate drizzle", 55: "Dense drizzle", 61: "Slight rain",
    63: "Moderate rain", 65: "Heavy rain", 71: "Slight snow fall",
    73: "Moderate snow fall", 75: "Heavy snow fall", 95: "Thunderstorm",
}

MAX_RETRIES = 3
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

OFFICE_DATA_PATH = Path("data/offices.csv")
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
# 2. Canonical Query Definitions (For Classification Only)           ║
# ╚══════════════════════════════════════════════════════════════════╝
CANONICAL_QUERIES = {
    "revenue_stats": {
        "description": "Calculate revenue statistics across all offices",
        "parameters": [],
        "data_requirements": ["revenue_million", "city"],
        "example_queries": [
            "What's the average revenue?",
            "Show me revenue statistics",
            "How much revenue do we make?",
            "Which office has the highest revenue?",
            "What office makes the most money?",
            "Which location has the lowest revenue?"
        ]
    },
    
    "employee_analysis": {
        "description": "Analyze employee distribution across offices", 
        "parameters": [],
        "data_requirements": ["employees", "city"],
        "example_queries": [
            "Which office has the most employees?",
            "How many employees do we have?",
            "What's the employee distribution?",
            "Show me staffing levels",
            "Which location has the most staff?"
        ]
    },
    
    "office_profile": {
        "description": "Detailed profile of a specific office",
        "parameters": ["city"],
        "data_requirements": ["city", "state", "employees", "revenue_million", "opened_year"],
        "example_queries": [
            "Tell me about the Chicago office",
            "What's the profile of New York?",
            "Show me details for the Austin office",
            "Give me information about San Francisco"
        ]
    },
    
    "efficiency_analysis": {
        "description": "Calculate revenue efficiency (revenue per employee)",
        "parameters": [],
        "data_requirements": ["revenue_million", "employees", "city"],
        "example_queries": [
            "Which office is most efficient?",
            "Show me revenue per employee",
            "What's our efficiency analysis?",
            "Which location has the best efficiency?"
        ]
    },
    
    "growth_analysis": {
        "description": "Analyze offices opened after a certain year",
        "parameters": ["year_threshold"],
        "data_requirements": ["opened_year", "city", "revenue_million", "employees"],
        "example_queries": [
            "Which offices opened after 2014?",
            "Show me our growth since 2015",
            "What new offices do we have?",
            "Analyze recent expansions"
        ]
    },
    
    "location_analysis": {
        "description": "Geographic distribution of offices",
        "parameters": [],
        "data_requirements": ["city", "state", "revenue_million", "employees"],
        "example_queries": [
            "Where are our offices located?",
            "Show me geographic distribution",
            "What states are we in?",
            "Analyze our locations"
        ]
    },
    
    "comparative_analysis": {
        "description": "Compare performance between offices",
        "parameters": [],
        "data_requirements": ["city", "revenue_million", "employees", "opened_year"],
        "example_queries": [
            "Compare office performance",
            "Show me office rankings",
            "Which offices perform best?",
            "Rank our locations"
        ]
    }
}

# ╔══════════════════════════════════════════════════════════════════╗
# 3. FastMCP Server Setup                                            ║
# ╚══════════════════════════════════════════════════════════════════╝
mcp = FastMCP(name="CanonicalQueryServer")

# ╔══════════════════════════════════════════════════════════════════╗
# 4. Weather Tools (unchanged)                                       ║
# ╚══════════════════════════════════════════════════════════════════╝
@mcp.tool
def get_weather(lat: float, lon: float) -> dict:
    """Fetch current weather from Open-Meteo API."""
    url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&current_weather=true"
    
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = session.get(url, timeout=10)
            r.raise_for_status()
            data = r.json()
            
            if "current_weather" not in data:
                return {"error": "Weather data not available"}
            
            weather = data["current_weather"]
            return {
                "temperature": weather.get("temperature"),
                "conditions": WEATHER_CODES.get(weather.get("weathercode", 0), "Unknown")
            }
            
        except requests.RequestException as e:
            if attempt == MAX_RETRIES:
                return {"error": f"Weather request failed: {str(e)}"}
            time.sleep(BACKOFF_FACTOR ** (attempt - 1))

@mcp.tool
def convert_c_to_f(c: float) -> float:
    """Convert Celsius to Fahrenheit."""
    return c * 9 / 5 + 32

# ╔══════════════════════════════════════════════════════════════════╗
# 5. Query Classification Tools                                      ║
# ╚══════════════════════════════════════════════════════════════════╝
@mcp.tool
def list_canonical_queries() -> dict:
    """
    List all available canonical queries with descriptions.
    
    Returns
    -------
    dict
        {"queries": list of query info}
    """
    queries = []
    for name, config in CANONICAL_QUERIES.items():
        queries.append({
            "name": name,
            "description": config["description"],
            "parameters": config["parameters"],
            "data_requirements": config["data_requirements"],
            "example_queries": config["example_queries"][:3]  # Limit examples
        })
    
    return {"queries": queries}

@mcp.tool
def classify_canonical_query(user_query: str) -> dict:
    """
    Classify which canonical query best matches user intent using pattern matching.
    
    Parameters
    ----------
    user_query : str
        Natural language query from user
        
    Returns
    -------
    dict
        {"suggested_query": str, "confidence": float, "alternatives": list, "reason": str}
    """
    user_lower = user_query.lower()
    scores = {}
    
    # Simple keyword matching for classification
    for query_name, config in CANONICAL_QUERIES.items():
        score = 0
        examples = config["example_queries"]
        
        # Check for keyword matches
        for example in examples:
            example_words = set(example.lower().split())
            user_words = set(user_lower.split())
            overlap = len(example_words.intersection(user_words))
            if overlap > 0:
                score += overlap / len(example_words)
        
        # Boost score for direct keyword matches
        if "revenue" in user_lower and "revenue" in query_name:
            score += 0.5
        if "employee" in user_lower and "employee" in query_name:
            score += 0.5
        if "efficiency" in user_lower and "efficiency" in query_name:
            score += 0.5
        if any(word in user_lower for word in ["opened", "growth", "new"]) and "growth" in query_name:
            score += 0.4
            
        # Special handling for office_profile vs other queries
        if query_name == "office_profile":
            # Only boost office_profile if query contains a specific office/city name
            # AND is not asking for comparisons/statistics
            comparison_words = ["highest", "lowest", "most", "least", "average", "total", "compare", "which", "what"]
            profile_words = ["profile", "about", "tell", "details", "information"]
            
            # Strong boost for profile-specific words
            if any(word in user_lower for word in profile_words):
                score += 0.8
            elif any(word in user_lower for word in comparison_words) and not any(word in user_lower for word in profile_words):
                # This is likely a comparison query, not an office profile
                score = max(0, score - 0.5)
            elif "office" in user_lower:
                # Check if there's a specific city/location mentioned
                words = user_lower.split()
                has_specific_location = False
                for i, word in enumerate(words):
                    if word in ["office", "location", "branch"] and i + 1 < len(words):
                        next_word = words[i + 1]
                        if next_word.title() in ["Chicago", "New", "San", "Los", "Austin", "Boston", "Denver", "Seattle", "Miami", "Atlanta"]:
                            has_specific_location = True
                            break
                
                if has_specific_location:
                    score += 0.6
        
        scores[query_name] = score
    
    if not scores or max(scores.values()) == 0:
        return {
            "suggested_query": "revenue_stats",  # Default fallback
            "confidence": 0.0,
            "alternatives": [],
            "reason": "No matching canonical query found"
        }
    
    best_query = max(scores, key=scores.get)
    confidence = min(scores[best_query], 1.0)
    
    # Get alternatives (other queries with score > 0)
    alternatives = [
        {"query": name, "score": score} 
        for name, score in sorted(scores.items(), key=lambda x: x[1], reverse=True)
        if score > 0 and name != best_query
    ][:3]
    
    return {
        "suggested_query": best_query,
        "confidence": confidence,
        "alternatives": alternatives,
        "reason": f"Best keyword match with confidence {confidence:.2f}"
    }

# ╔══════════════════════════════════════════════════════════════════╗
# 6. Model Configuration Resource                                    ║
# ╚══════════════════════════════════════════════════════════════════╝

@mcp.resource("mcp://config/model")
def get_model_config() -> str:
    """Get the recommended LLM model configuration for this server."""
    return "llama3.2"

# ╔══════════════════════════════════════════════════════════════════╗
# 7. Prompt Resources (Replacing get_query_template tool)            ║
# ╚══════════════════════════════════════════════════════════════════╝

@mcp.prompt
def revenue_stats_prompt():
    """Prompt template for revenue statistics analysis."""
    return [{
        "role": "user",
        "content": """Analyze the office revenue data and provide a summary.

Data: {data}

Calculate and present:
1. Average revenue across all offices
2. Minimum and maximum revenue (include office names)
3. Total revenue
4. Number of offices
5. Office with the highest revenue
6. Office with the lowest revenue

Format as a clear, business-friendly summary."""
    }]

@mcp.prompt
def employee_analysis_prompt():
    """Prompt template for employee distribution analysis."""
    return [{
        "role": "user", 
        "content": """Analyze the employee distribution data.

Data: {data}

Identify and present:
1. Office with the most employees
2. Total employees across all offices
3. Average employees per office
4. Employee distribution insights

Provide a clear summary of our workforce distribution."""
    }]

@mcp.prompt
def office_profile_prompt(city: str = "CITY_PLACEHOLDER"):
    """Prompt template for specific office profile analysis."""
    return [{
        "role": "user",
        "content": f"""Provide a detailed profile for the {city} office.

Data: {{data}}

Include in your analysis:
1. Basic office information (location, employees, revenue)
2. Performance metrics (revenue per employee)
3. Comparative analysis (how it ranks among all offices)
4. Business insights and observations

Format as a comprehensive office profile report."""
    }]

@mcp.prompt
def efficiency_analysis_prompt():
    """Prompt template for efficiency analysis."""
    return [{
        "role": "user",
        "content": """Analyze office efficiency based on revenue per employee.

Data: {data}

Calculate and present:
1. Revenue per employee for each office
2. Most and least efficient offices
3. Average efficiency across all offices
4. Efficiency rankings and insights

Highlight which offices are performing exceptionally well or need attention."""
    }]

@mcp.prompt
def growth_analysis_prompt(year_threshold: int = 2014):
    """Prompt template for growth analysis."""
    return [{
        "role": "user",
        "content": f"""Analyze offices opened after {year_threshold}.

Data: {{data}}

Focus on:
1. Number of offices opened after {year_threshold}
2. Growth patterns and expansion strategy
3. Performance of newer offices vs established ones
4. Geographic expansion insights

Provide insights into our growth trajectory and expansion success."""
    }]

@mcp.prompt
def location_analysis_prompt():
    """Prompt template for geographic location analysis."""
    return [{
        "role": "user",
        "content": """Analyze the geographic distribution of our offices.

Data: {data}

Examine:
1. States and cities where we operate
2. Geographic spread and coverage
3. Regional performance patterns
4. Market presence analysis

Provide insights into our geographic footprint and regional strategies."""
    }]

@mcp.prompt
def comparative_analysis_prompt():
    """Prompt template for comparative office analysis."""
    return [{
        "role": "user", 
        "content": """Compare performance across all offices.

Data: {data}

Provide:
1. Office rankings by revenue
2. Office rankings by employee count
3. Performance tiers (high/medium/low performers)
4. Comparative insights and trends

Create a comprehensive performance comparison of all offices."""
    }]

# ╔══════════════════════════════════════════════════════════════════╗
# 8. Data Access Tools                                               ║
# ╚══════════════════════════════════════════════════════════════════╝
@mcp.tool  
def get_office_dataset() -> dict:
    """
    Get the complete office dataset.
    
    Returns
    -------
    dict
        {"data": list, "columns": list, "count": int}
    """
    try:
        df = _get_office_data()
        return {
            "data": df.to_dict(orient="records"),
            "columns": list(df.columns),
            "count": len(df)
        }
    except Exception as e:
        return {"error": str(e)}

@mcp.tool
def get_filtered_office_data(columns: list = None, filters: dict = None) -> dict:
    """
    Get filtered office data for specific analysis.
    
    Parameters
    ----------
    columns : list, optional
        Specific columns to return
    filters : dict, optional
        Filters to apply (e.g., {"opened_year": {"gt": 2014}})
        
    Returns
    -------
    dict
        {"data": list, "count": int, "filters_applied": dict}
    """
    try:
        df = _get_office_data()
        
        # Apply filters
        if filters:
            for col, condition in filters.items():
                if col in df.columns:
                    if isinstance(condition, dict):
                        if "gt" in condition:
                            df = df[df[col] > condition["gt"]]
                        if "lt" in condition:
                            df = df[df[col] < condition["lt"]]
                        if "eq" in condition:
                            df = df[df[col] == condition["eq"]]
                    else:
                        df = df[df[col] == condition]
        
        # Select columns
        if columns:
            available_cols = [col for col in columns if col in df.columns]
            df = df[available_cols]
        
        return {
            "data": df.to_dict(orient="records"),
            "count": len(df),
            "filters_applied": filters or {},
            "columns": list(df.columns)
        }
    except Exception as e:
        return {"error": str(e)}

# ╔══════════════════════════════════════════════════════════════════╗
# 8. Validation Tools                                                ║
# ╚══════════════════════════════════════════════════════════════════╝
@mcp.tool
def validate_query_parameters(query_name: str, parameters: dict) -> dict:
    """
    Validate parameters for a canonical query.
    
    Parameters
    ----------
    query_name : str
        Name of the canonical query
    parameters : dict
        Parameters to validate
        
    Returns
    -------
    dict
        {"valid": bool, "missing": list, "invalid": list}
    """
    if query_name not in CANONICAL_QUERIES:
        return {"valid": False, "error": f"Unknown query: {query_name}"}
    
    config = CANONICAL_QUERIES[query_name]
    required_params = config["parameters"]
    
    missing = [p for p in required_params if p not in parameters]
    provided_params = set(parameters.keys())
    valid_params = set(required_params)
    invalid = list(provided_params - valid_params)
    
    return {
        "valid": len(missing) == 0,
        "missing": missing,
        "invalid": invalid,
        "required": required_params
    }

# ╔══════════════════════════════════════════════════════════════════╗
# 10. Server Startup                                                 ║
# ╚══════════════════════════════════════════════════════════════════╝
if __name__ == "__main__":
    print("Starting Canonical Query Classification MCP Server with Prompt Resources...")
    print("\nAvailable tool categories:")
    print("  🌤️  Weather: get_weather, convert_c_to_f")
    print("  🔍 Classification: list_canonical_queries, classify_canonical_query")
    print("  📝 Prompt Resources: revenue_stats_prompt, employee_analysis_prompt, etc.")
    print("  🔧 Config Resources: mcp://config/model")
    print("  📊 Data: get_office_dataset, get_filtered_office_data")
    print("  ✅ Validation: validate_query_parameters")
    print("\nWorkflow:")
    print("  1. Client sends natural language query")
    print("  2. Use classify_canonical_query to determine intent")
    print("  3. Get prompt template via MCP prompt resource")
    print("  4. Use data tools to get required data")
    print("  5. Client executes LLM with template + data")
    print("\nServer endpoint: POST http://127.0.0.1:8000/mcp/")
    
    mcp.run(transport="http", host="127.0.0.1", port=8000, path="/mcp/")