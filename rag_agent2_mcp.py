#!/usr/bin/env python3
# rag_agent2_mcp.py — RAG agent using MCP server for canonical queries
#
# NEW ARCHITECTURE
# ----------------
# • Weather functionality: Uses existing RAG + MCP weather workflow
# • Office data analysis: Delegates to MCP server canonical query tools
# • Clean separation: Agent handles orchestration, MCP server handles data processing
# • Reusable tools: Multiple agents can leverage the same MCP office analysis tools
#
# Prerequisites
#   pip install langchain-ollama litellm
#
# Usage
# -----
#   Start the enhanced MCP server first:
#     python3 mcp_server_enhanced.py
#   
#   Then run this agent:
#     python3 rag_agent2_mcp.py

# ────────────────────────── standard libs ───────────────────────────
import asyncio
import json
import re
from pathlib import Path
from typing import List, Optional, Tuple

# ────────────────────────── third-party libs ────────────────────────
import requests
import chromadb
from chromadb.config import Settings, DEFAULT_TENANT, DEFAULT_DATABASE
from sentence_transformers import SentenceTransformer
from fastmcp import Client
from fastmcp.exceptions import ToolError
from langchain_ollama import ChatOllama          # NEW: local Llama 3.2
import litellm

# ╔══════════════════════════════════════════════════════════════════╗
# 1.  Config / constants                                             ║
# ╚══════════════════════════════════════════════════════════════════╝
CHROMA_PATH      = Path("./chroma_db")          # where the vector DB lives
COLLECTION_NAME  = "codebase"                   # collection inside Chroma
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"           # SBERT model for queries
MCP_ENDPOINT     = "http://127.0.0.1:8000/mcp/" # FastMCP server
TOP_K            = 5                            # RAG: retrieve top-5 chunks
MODEL            = "ollama/llama3.2"            # LLM for planning

# Regex patterns for lat/lon and various city formats
COORD_RE        = re.compile(r"\b(-?\d{1,2}(?:\.\d+)?)[,\s]+(-?\d{1,3}(?:\.\d+)?)\b")
CITY_STATE_RE   = re.compile(r"\b([A-Z][a-z]+(?: [A-Z][a-z]+)*),\s*([A-Z]{2})\b")
CITY_COUNTRY_RE = re.compile(r"\b([A-Z][a-z]+(?: [A-Z][a-z]+)*),\s*([A-Z][a-z]{2,})\b")
CITY_RE         = re.compile(r"\b([A-Z][a-z]+(?: [A-Z][a-z]+)*)\b")
STOPWORDS = {"office", "hq", "center", "centre"}  # ignore tokens like "HQ"

# ╔══════════════════════════════════════════════════════════════════╗
# 2.  Vector search helpers                                          ║
# ╚══════════════════════════════════════════════════════════════════╝
def open_collection() -> chromadb.Collection:
    """Return (or create) the Chroma collection."""
    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH),
        settings=Settings(),
        tenant=DEFAULT_TENANT,
        database=DEFAULT_DATABASE,
    )
    return client.get_or_create_collection(COLLECTION_NAME)

def rag_search(query: str,
               model: SentenceTransformer,
               coll: chromadb.Collection) -> List[str]:
    """
    Embed the *query*, search the vector DB, and return the text of the
    top-k chunks (empty list if collection is empty).
    """
    q_emb = model.encode(query).tolist()
    res = coll.query(
        query_embeddings=[q_emb],
        n_results=TOP_K,
        include=["documents"],
    )
    return res["documents"][0] if res["documents"] else []

# ╔══════════════════════════════════════════════════════════════════╗
# 3.  Information-extraction helpers                                 ║
# ╚══════════════════════════════════════════════════════════════════╝
def find_coords(texts: List[str]) -> Optional[Tuple[float, float]]:
    """First valid lat/lon in the supplied texts, else None."""
    for txt in texts:
        for m in COORD_RE.finditer(txt):
            lat, lon = map(float, m.groups())
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                return lat, lon
    return None

def find_city_state(texts: List[str]) -> Optional[str]:
    """Return first "City, ST" (US/CA style) found."""
    for txt in texts:
        if (m := CITY_STATE_RE.search(txt)):
            return m.group(0)
    return None

def find_city_country(texts: List[str]) -> Optional[str]:
    """Return first "City, Country" found."""
    for txt in texts:
        if (m := CITY_COUNTRY_RE.search(txt)):
            return m.group(0)
    return None

def guess_city(texts: List[str]) -> Optional[str]:
    """
    Fallback: first capitalised token not in STOPWORDS and >2 chars.
    """
    for txt in texts:
        for m in CITY_RE.finditer(txt):
            token = m.group(1).strip()
            if len(token) > 2 and token.split()[-1].lower() not in STOPWORDS:
                return token
    return None

def geocode(name: str) -> Optional[Tuple[float, float]]:
    """
    Ask Open-Meteo's geocoding API for coords.
    If "City, XX" fails, retry with just "City".
    """
    url = "https://geocoding-api.open-meteo.com/v1/search"

    def _lookup(n: str):
        try:
            r = requests.get(url, params={"name": n, "count": 1}, timeout=10)
            r.raise_for_status()
            data = r.json()
            if data.get("results"):
                hit = data["results"][0]
                return hit["latitude"], hit["longitude"]
        except Exception:
            pass
        return None

    coords = _lookup(name)
    if coords:
        return coords
    if "," in name:                              # retry with simpler string
        return _lookup(name.split(",", 1)[0].strip())
    return None

# ╔══════════════════════════════════════════════════════════════════╗
# 4.  unwrap(): CallToolResult → plain Python                        ║
# ╚══════════════════════════════════════════════════════════════════╝
def unwrap(obj):
    """
    FastMCP returns a CallToolResult wrapper.  This helper converts *any*
    shape used across FastMCP versions into plain dict / number / string.
    """
    if hasattr(obj, "structured_content") and obj.structured_content:
        return unwrap(obj.structured_content)
    if hasattr(obj, "data") and obj.data:
        return unwrap(obj.data)
    if isinstance(obj, list) and len(obj) == 1:
        return unwrap(obj[0])              # unwrap single-element list
    if isinstance(obj, dict):
        numeric_vals = [v for v in obj.values() if isinstance(v, (int, float))]
        if len(numeric_vals) == 1:         # {'value': 78.8}
            return numeric_vals[0]
    return obj

# ╔══════════════════════════════════════════════════════════════════╗
# 4a. MCP-based canonical queries (NEW ARCHITECTURE)                 ║
# ╚══════════════════════════════════════════════════════════════════╝
async def handle_canonical_query(query_type: str, **kwargs) -> str:
    """Handle canonical queries by calling MCP server tools and formatting results with LLM."""
    async with Client(MCP_ENDPOINT) as mcp:
        try:
            # Get raw data from MCP server tools (no formatting)
            if query_type == "average_revenue":
                result = await mcp.call_tool("get_revenue_stats", {})
                data = unwrap(result)
                if "error" in data:
                    return f"Error: {data['error']}"
                avg = data.get("average", 0)
                return f"Average revenue across all offices is ${avg:.2f} million."
            
            elif query_type == "most_employees":
                result = await mcp.call_tool("get_employee_stats", {})
                data = unwrap(result)
                if "error" in data:
                    return f"Error: {data['error']}"
                office = data.get("max_office", "Unknown")
                max_emp = data.get("max_count", 0)
                return f"{office} office has the most employees: {max_emp}."
            
            elif query_type.startswith("opened_after_"):
                year = int(query_type.split("_")[-1])
                result = await mcp.call_tool("filter_offices_by_year", {"year": year})
                data = unwrap(result)
                if "error" in data:
                    return f"Error: {data['error']}"
                offices = [office["city"] for office in data.get("offices", [])]
                count = data.get("count", 0)
                if count == 0:
                    return f"No offices opened after {year}."
                return f"Offices opened after {year}: {', '.join(offices)}."
            
            elif query_type == "highest_revenue_per_employee":
                result = await mcp.call_tool("calculate_efficiency", {})
                data = unwrap(result)
                if "error" in data:
                    return f"Error: {data['error']}"
                office = data.get("max_office", "Unknown")
                efficiency = data.get("max_efficiency", 0)
                return f"{office} office has the highest revenue per employee: ${efficiency:.2f}M per employee."
            
            elif query_type.startswith("compare_"):
                city = query_type.replace("compare_", "").replace("_", " ").title()
                result = await mcp.call_tool("get_office_details", {"city": city})
                data = unwrap(result)
                if "error" in data:
                    return f"{city} office not found in data."
                return f"{data['city']}, {data['state']} office: {data['employees']} employees, ${data['revenue_million']}M revenue, opened in {data['opened_year']}."
            
            else:
                return f"Unknown canonical query type: {query_type}"
                
        except ToolError as e:
            return f"Error calling MCP server: {e}"
        except Exception as e:
            return f"Unexpected error: {e}"

def llm_decide_next_action(user_query, memory, data_loaded):
    """Use LLM to decide which canonical query to execute."""
    history = "\n".join([f"User: {m['user']}\nAgent: {m['agent']}" for m in memory[-3:]])
    
    prompt = f"""
You are a helpful AI assistant for analyzing office data and providing weather information.

Tools available:
- canonical_query: analyzes office data via MCP server tools
- weather_lookup: gets weather for office locations via RAG search

Canonical query options:
  - average_revenue, most_employees, opened_after_<year>, highest_revenue_per_employee, compare_<city>

For weather queries, use weather_lookup action.

Respond ONLY in JSON format:
{{"thought": "reasoning", "action": "canonical_query|weather_lookup", "args": {{"query": "canonical_query_type"}}}}

Recent conversation: {history}
User asks: "{user_query}"
"""

    response = litellm.completion(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return response["choices"][0]["message"]["content"]

# ╔══════════════════════════════════════════════════════════════════╗
# 5.  Main workflow (async) - now uses MCP server for data analysis  ║
# ╚══════════════════════════════════════════════════════════════════╝
async def run(prompt: str, use_canonical: bool = False) -> None:
    """
    Original weather workflow OR canonical queries mode using MCP server.
    """
    if use_canonical:
        return await run_canonical_mode(prompt)
    
    # Original weather workflow (unchanged)
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    coll        = open_collection()

    # Vector search
    rag_hits = rag_search(prompt, embed_model, coll)
    top_hit  = rag_hits[0] if rag_hits else ""
    if top_hit:
        print("\nTop RAG hit:\n", top_hit, "\n")

    # — step 1: direct coordinates? —
    coords = find_coords([top_hit, prompt])

    # — step 2: if no coords, derive city then geocode —
    if not coords:
        city_str = (
            find_city_state([top_hit, prompt])
            or find_city_country([top_hit, prompt])
            or guess_city([top_hit, prompt])
        )
        if city_str:
            print(f"No coords found; geocoding '{city_str}'.")
            coords = geocode(city_str)

    if not coords:
        print("Could not determine latitude/longitude.\n")
        return

    lat, lon = coords
    print(f"Using coordinates: {lat:.4f}, {lon:.4f}\n")

    # — step 3: call MCP tools —
    async with Client(MCP_ENDPOINT) as mcp:
        try:
            w_raw = await mcp.call_tool("get_weather", {"lat": lat, "lon": lon})
        except ToolError as e:
            print(f"Error calling get_weather: {e}")
            return

        weather = unwrap(w_raw)
        if not isinstance(weather, dict):
            print(f"Unexpected get_weather result: {weather}")
            return

        temp_c = weather.get("temperature")
        cond   = weather.get("conditions", "Unknown")

        try:
            tf_raw = await mcp.call_tool("convert_c_to_f", {"c": temp_c})
            temp_f = float(unwrap(tf_raw))
        except (ToolError, ValueError) as e:
            print(f"Temperature conversion failed: {e}")
            return
                
    # — Step 4: LLM-crafted final summary —─────────────────────────
    safe_line = re.sub(r"\d+\s+\S+(?:\s+\S+)*,?\s*", "", top_hit, count=1).strip()
    city_part = ", ".join(top_hit.split(",", 2)[1:]).strip() or "N/A"

    llm = ChatOllama(model="llama3.2", temperature=0.2)

    system_msg = (
        "You are a helpful business assistant. "
        "It is safe to summarise this public-facing office information. "
        "Do NOT reproduce any street address—only office name, city, "
        "state, or country."
    )

    user_msg = (
        "Using the details below, write **three short sentences** (≤60 words):\n"
        f"• Office: {safe_line}\n"
        f"• Location context: {city_part}\n"
        f"• Weather: {cond}, {temp_f:.1f} °F\n\n"
        "Sentence-1  → Office name + city/country.\n"
        "Sentence-2  → Current weather.\n"
        "Sentence-3  → One interesting fact about the city "
        "(history, culture, or geography).\n"
    )

    summary = llm.invoke(
        [{"role": "system", "content": system_msg},
         {"role": "user",   "content": user_msg}]
    ).content.strip()

    print(summary + "\n")

async def run_canonical_mode(prompt: str) -> None:
    """Canonical queries mode using MCP server tools."""
    memory = []
    user_query = prompt
    
    # Use LLM to decide what to do
    llm_response = llm_decide_next_action(user_query, memory, True)

    try:
        plan = json.loads(llm_response)
    except json.JSONDecodeError:
        print("Could not parse LLM plan.")
        return

    action = plan["action"]

    if action == "canonical_query":
        query_type = plan["args"].get("query", "")
        result = await handle_canonical_query(query_type)
        print(result)

    elif action == "weather_lookup":
        # Fall back to original weather workflow
        await run(prompt, use_canonical=False)

    else:
        print(f"Unknown action: {action}")

# ╔══════════════════════════════════════════════════════════════════╗
# 6.  Command-line REPL - now uses MCP server for canonical queries  ║
# ╚══════════════════════════════════════════════════════════════════╝
if __name__ == "__main__":
    print("Office-aware weather agent (MCP Server Architecture).")
    print("Make sure mcp_server_enhanced.py is running first!")
    print("Type 'exit' to quit.\n")
    
    while True:
        prompt = input("Prompt: ").strip()
        if prompt.lower() == "exit":
            break
        if prompt:
            # Auto-detect canonical queries
            use_canonical = any(word in prompt.lower() for word in 
                              ["average", "most employees", "opened after", "compare", "revenue per employee"])
            
            if prompt.startswith("--canonical "):
                use_canonical = True
                prompt = prompt[12:]
            
            asyncio.run(run(prompt, use_canonical))