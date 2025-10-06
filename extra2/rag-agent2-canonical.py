#!/usr/bin/env python3
# rag_agent.py — now ends with an LLM-generated, human-friendly summary
#
# NEW FEATURES
# ------------
# • After tool calls succeed we invoke Llama-3 (via LangChain-Ollama) so the
#   model writes a concise paragraph that includes:
#       • Office name (if available) and city / country
#       • Current weather (conditions + °F)
#       • ONE interesting fact about the city
# • Works even if the indexed PDF line is messy; we hand the *raw* top-hit
#   line plus structured weather data to the LLM and let it compose.
# • CANONICAL QUERIES: Added support for structured office data analysis
#
# Prerequisites (additions)
#   pip install langchain-ollama litellm pandas
#
# Example
# -------
#   Prompt:  paris marketing office
#
#   Top RAG hit:
#     Paris Office 88 Champs-Élysées, Paris, France  95  9M  Marketing, Sales
#
#   Final summary:
#     **Paris Office — Paris, France**  
#     It's currently Clear sky and 74.1 °F.  
#     Fun fact: Paris's Avenue des Champs-Élysées is often called "the world's
#     most beautiful avenue" and hosts the Tour de France finish each year.


# ────────────────────────── standard libs ───────────────────────────
import asyncio
import json
import re
import pandas as pd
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
# 4a. Canonical queries support (NEW)                                ║
# ╚══════════════════════════════════════════════════════════════════╝
def load_office_data():
    """Load office data from CSV."""
    try:
        df = pd.read_csv("data/offices.csv")
        return df.to_dict(orient="list")
    except FileNotFoundError:
        return {}

def analyze_offices(data, query, memory):
    """Analyze office data using canonical queries."""
    if not data:
        return "Office data not available."
    
    df = pd.DataFrame(data)
    q = query.strip().lower()

    if q == "average_revenue":
        avg = df["revenue_million"].mean()
        return f"Average revenue across all offices is ${avg:.2f} million."
    if q == "most_employees":
        idx = df["employees"].idxmax()
        return f"{df.loc[idx, 'city']} office has the most employees: {df.loc[idx, 'employees']}."
    if q.startswith("opened_after_"):
        try:
            year = int(q.split("_")[-1])
            filtered = df[df["opened_year"] > year]
            if filtered.empty:
                return f"No offices opened after {year}."
            cities = ", ".join(filtered["city"])
            return f"Offices opened after {year}: {cities}."
        except:
            return "Invalid year in query."
    if q == "highest_revenue_per_employee":
        df["rev_per_emp"] = df["revenue_million"] / df["employees"]
        idx = df["rev_per_emp"].idxmax()
        return f"{df.loc[idx, 'city']} office has the highest revenue per employee: ${df.loc[idx, 'rev_per_emp']:.2f}M per employee."
    if q.startswith("compare_"):
        city_name = q.replace("compare_", "").replace("_", " ").title()
        city_data = df[df["city"].str.lower() == city_name.lower()]
        if city_data.empty:
            return f"{city_name} office not found in data."
        row = city_data.iloc[0]
        return f"{city_name} office: {row['employees']} employees, ${row['revenue_million']}M revenue, opened in {row['opened_year']}."
    return f"No matching analysis found for canonical query: {query}"

def llm_decide_next_action(user_query, memory, data_loaded):
    """Use LLM to decide which canonical query to execute."""
    history = "\n".join([f"User: {m['user']}\nAgent: {m['agent']}" for m in memory[-3:]])
    
    prompt = f"""
You are a helpful AI assistant for analyzing office data and providing weather information.

Tools available:
- load_data(): loads office CSV data
- analyze_offices(data, query, memory): analyzes office data
- weather_lookup(query): gets weather for office locations via RAG search

Canonical queries for analyze_offices:
  - average_revenue, most_employees, opened_after_<year>, highest_revenue_per_employee, compare_<city>

For weather queries, use weather_lookup action.

Respond ONLY in JSON format:
{{"thought": "reasoning", "action": "load_data|analyze_offices|weather_lookup", "args": {{"query": "canonical_query"}}}}

Recent conversation: {history}
Data loaded: {data_loaded}
User asks: "{user_query}"
"""

    response = litellm.completion(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0
    )
    return response["choices"][0]["message"]["content"]

# ╔══════════════════════════════════════════════════════════════════╗
# 5.  Main workflow (async) - now supports canonical queries         ║
# ╚══════════════════════════════════════════════════════════════════╝
async def run(prompt: str, use_canonical: bool = False) -> None:
    """
    Original weather workflow OR canonical queries mode.
    If use_canonical=True, uses LLM planner for structured queries.
    Otherwise, runs original RAG weather workflow.
    """
    if use_canonical:
        return await run_canonical_mode(prompt)
    
    # Original workflow (unchanged)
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
    # 1. Strip any street-address segment so we don't reveal an exact location.
    #    Pattern: leading digits + word chars until the first comma.
    safe_line = re.sub(r"\d+\s+\S+(?:\s+\S+)*,?\s*", "", top_hit, count=1).strip()

    # 2. Pull what looks like the city/country piece (everything *after* the
    #    first comma), just for the model's context.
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
    """Canonical queries mode with LLM planner."""
    data_loaded = False
    data = None
    memory = []

    # Simple heuristic: if asking about data analysis, use canonical mode
    user_query = prompt
    
    for iteration in range(3):  # Max 3 iterations to prevent loops
        llm_response = llm_decide_next_action(user_query, memory, data_loaded)

        try:
            plan = json.loads(llm_response)
        except json.JSONDecodeError:
            print("Could not parse LLM plan.")
            break

        action = plan["action"]

        if action == "load_data":
            data = load_office_data()
            data_loaded = True
            print("Office data loaded.")
            continue

        elif action == "analyze_offices":
            if not data_loaded:
                data = load_office_data()
                data_loaded = True
            
            query = plan["args"].get("query", "")
            result = analyze_offices(data, query, memory)
            print(result)
            memory.append({"user": user_query, "agent": result})
            break

        elif action == "weather_lookup":
            # Fall back to original weather workflow
            await run(prompt, use_canonical=False)
            break

        else:
            print(f"Unknown action: {action}")
            break

# ╔══════════════════════════════════════════════════════════════════╗
# 6.  Command-line REPL - now supports canonical queries             ║
# ╚══════════════════════════════════════════════════════════════════╝
if __name__ == "__main__":
    print("Office-aware weather agent. Type 'exit' to quit.")
    print("Add '--canonical' for structured data analysis mode.\n")
    while True:
        prompt = input("Prompt: ").strip()
        if prompt.lower() == "exit":
            break
        if prompt:
            # Check for canonical mode
            use_canonical = False
            if prompt.startswith("--canonical "):
                use_canonical = True
                prompt = prompt[12:]  # Remove --canonical prefix
            elif any(word in prompt.lower() for word in ["average", "most employees", "opened after", "compare", "revenue per employee"]):
                # Auto-detect data analysis queries
                use_canonical = True
            
            asyncio.run(run(prompt, use_canonical))