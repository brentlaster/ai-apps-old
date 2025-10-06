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
from sentence_transformers import SentenceTransformer
from fastmcp import Client
from fastmcp.exceptions import ToolError
from langchain_ollama import ChatOllama
import litellm

# ╔══════════════════════════════════════════════════════════════════╗
# 1.  Config / constants                                             ║
# ╚══════════════════════════════════════════════════════════════════╝
CHROMA_PATH      = Path("./chroma_db")          # where the vector DB lives
COLLECTION_NAME  = "codebase"                   # collection inside Chroma
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"           # SBERT model for queries
MCP_ENDPOINT     = "http://127.0.0.1:8000/mcp/" # FastMCP server
TOP_K            = 5                            # RAG: retrieve top-5 chunks
OLLAMA_MODEL     = "llama3.2:1b"                # Lightweight 1B parameter model for Hugging Face Spaces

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
    # Ensure the directory exists
    CHROMA_PATH.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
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
    csv_path = Path("data/offices.csv")
    print(f"[load_office_data] Looking for CSV at: {csv_path.absolute()}")
    print(f"[load_office_data] File exists: {csv_path.exists()}")

    try:
        df = pd.read_csv(csv_path)
        print(f"[load_office_data] Loaded {len(df)} rows from CSV")
        data_dict = df.to_dict(orient="list")
        print(f"[load_office_data] Converted to dict with keys: {list(data_dict.keys())}")
        return data_dict
    except FileNotFoundError as e:
        print(f"[load_office_data] ERROR: File not found - {e}")
        print(f"[load_office_data] Current directory: {Path.cwd()}")
        print(f"[load_office_data] Directory contents: {list(Path.cwd().iterdir())}")
        return {}
    except Exception as e:
        print(f"[load_office_data] ERROR: {type(e).__name__}: {e}")
        return {}

def analyze_offices(data, query, memory):
    """Analyze office data using canonical queries."""
    print(f"[analyze_offices] Analyzing with query: {query}")

    if not data:
        return "Office data not available."

    df = pd.DataFrame(data)
    q = query.strip().lower()

    print(f"[analyze_offices] Data has {len(df)} offices")

    if q == "average_revenue":
        avg = df["revenue_million"].mean()
        return f"Average revenue across all offices is ${avg:.2f} million."

    elif q == "most_employees":
        idx = df["employees"].idxmax()
        return f"{df.loc[idx, 'city']} office has the most employees: {df.loc[idx, 'employees']}."

    elif q == "highest_revenue":
        idx = df["revenue_million"].idxmax()
        return f"{df.loc[idx, 'city']} office has the highest revenue: ${df.loc[idx, 'revenue_million']:.2f} million."

    elif q == "lowest_revenue":
        idx = df["revenue_million"].idxmin()
        return f"{df.loc[idx, 'city']} office has the lowest revenue: ${df.loc[idx, 'revenue_million']:.2f} million."

    elif q == "total_revenue":
        total = df["revenue_million"].sum()
        return f"Total revenue across all offices is ${total:.2f} million."

    elif q == "office_count":
        return f"Total number of offices: {len(df)}."

    elif q.startswith("opened_after_"):
        try:
            year = int(q.split("_")[-1])
            filtered = df[df["opened_year"] > year]
            if filtered.empty:
                return f"No offices opened after {year}."
            cities = ", ".join(filtered["city"])
            return f"Offices opened after {year}: {cities}."
        except:
            return "Invalid year in query."

    elif q == "highest_revenue_per_employee":
        df["rev_per_emp"] = df["revenue_million"] / df["employees"]
        idx = df["rev_per_emp"].idxmax()
        return f"{df.loc[idx, 'city']} office has the highest revenue per employee: ${df.loc[idx, 'rev_per_emp']:.2f}M per employee."

    elif q.startswith("compare_"):
        city_name = q.replace("compare_", "").replace("_", " ").title()
        city_data = df[df["city"].str.lower() == city_name.lower()]
        if city_data.empty:
            return f"{city_name} office not found in data."
        row = city_data.iloc[0]
        return f"{city_name} office: {row['employees']} employees, ${row['revenue_million']}M revenue, opened in {row['opened_year']}."

    print(f"[analyze_offices] No matching query found for: {query}")
    return f"No matching analysis found for canonical query: {query}"

def llm_decide_next_action(user_query, memory, data_loaded):
    """Use LLM to decide which canonical query to execute."""
    print(f"[llm_decide_next_action] user_query='{user_query}', data_loaded={data_loaded}")

    # If data not loaded, must load it first
    if not data_loaded:
        print(f"[llm_decide_next_action] Data not loaded, returning load_data action")
        return json.dumps({"action": "load_data"})

    # Use LLM to map natural language to canonical query
    system_msg = """You are an AI that converts natural language questions about office data into structured queries.

Available canonical queries:
- "highest_revenue" - Which office has the highest/most revenue
- "lowest_revenue" - Which office has the lowest/least revenue
- "average_revenue" - What is the average revenue across offices
- "total_revenue" - What is the total/sum revenue
- "most_employees" - Which office has the most employees
- "office_count" - How many offices are there

You MUST respond with ONLY valid JSON in this format:
{"action": "analyze_offices", "args": {"query": "CANONICAL_QUERY_NAME"}}

Replace CANONICAL_QUERY_NAME with one of the options above."""

    user_msg = f"""User question: "{user_query}"

Which canonical query matches this question? Respond with JSON only."""

    print(f"[llm_decide_next_action] Calling Ollama to map query...")
    try:
        llm = ChatOllama(model=OLLAMA_MODEL, temperature=0, format="json")
        response = llm.invoke([
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg}
        ])
        result = response.content.strip()
        print(f"[llm_decide_next_action] LLM response: {result}")

        # Validate it's valid JSON
        parsed = json.loads(result)
        if "action" in parsed and "args" in parsed:
            return result
        else:
            print(f"[llm_decide_next_action] Invalid response structure, using fallback")
            raise ValueError("Invalid JSON structure")

    except Exception as e:
        print(f"[llm_decide_next_action] Error with LLM: {e}, using fallback")
        # Fallback to rule-based if LLM fails
        query_lower = user_query.lower()
        if "highest revenue" in query_lower or "most revenue" in query_lower:
            canonical_query = "highest_revenue"
        elif "lowest revenue" in query_lower:
            canonical_query = "lowest_revenue"
        elif "average revenue" in query_lower:
            canonical_query = "average_revenue"
        elif "total revenue" in query_lower:
            canonical_query = "total_revenue"
        elif "most employees" in query_lower:
            canonical_query = "most_employees"
        elif "how many offices" in query_lower:
            canonical_query = "office_count"
        else:
            canonical_query = "highest_revenue"

        return json.dumps({"action": "analyze_offices", "args": {"query": canonical_query}})

# ╔══════════════════════════════════════════════════════════════════╗
# 5.  Main workflow (async) - now supports canonical queries         ║
# ╚══════════════════════════════════════════════════════════════════╝
async def run(prompt: str, use_canonical: bool = False) -> None:
    """
    Original weather workflow OR canonical queries mode.
    If use_canonical=True, uses LLM planner for structured queries.
    Otherwise, runs original RAG weather workflow.
    """
    print(f"[run] Starting with use_canonical={use_canonical}")

    if use_canonical:
        print("[run] Entering canonical mode")
        return await run_canonical_mode(prompt)
    
    # Original workflow (unchanged)
    print("[run] Loading embedding model...")
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    print("[run] Opening ChromaDB collection...")
    coll        = open_collection()

    # Vector search
    print(f"[run] Performing RAG search for: {prompt}")
    rag_hits = rag_search(prompt, embed_model, coll)
    top_hit  = rag_hits[0] if rag_hits else ""
    print(f"[run] RAG search returned {len(rag_hits)} hits")
    if top_hit:
        print("\nTop RAG hit:\n", top_hit, "\n")

    # — step 1: direct coordinates? —
    print("[run] Step 1: Looking for direct coordinates...")
    coords = find_coords([top_hit, prompt])
    print(f"[run] Direct coords found: {coords}")

    # — step 2: if no coords, derive city then geocode —
    if not coords:
        print("[run] Step 2: No direct coords, trying to extract city...")
        city_str = (
            find_city_state([top_hit, prompt])
            or find_city_country([top_hit, prompt])
            or guess_city([top_hit, prompt])
        )
        print(f"[run] Extracted city: {city_str}")
        if city_str:
            print(f"No coords found; geocoding '{city_str}'.")
            coords = geocode(city_str)
            print(f"[run] Geocoded to: {coords}")

    if not coords:
        print("Could not determine latitude/longitude.\n")
        print("[run] FAILED: No coordinates found")
        return

    lat, lon = coords
    print(f"Using coordinates: {lat:.4f}, {lon:.4f}\n")
    print(f"[run] Step 3: Calling MCP server at {MCP_ENDPOINT}")

    # — step 3: call MCP tools —
    max_retries = 3
    retry_delay = 2

    for retry in range(max_retries):
        try:
            print(f"[run] MCP connection attempt {retry + 1}/{max_retries}")
            # FastMCP Client expects just the URL string
            mcp_client = Client(MCP_ENDPOINT)
            async with mcp_client as mcp:
                print(f"[run] Connected to MCP server successfully")
                try:
                    print(f"[run] Calling get_weather tool with lat={lat}, lon={lon}")
                    w_raw = await mcp.call_tool("get_weather", {"lat": lat, "lon": lon})
                    print(f"[run] get_weather returned: {w_raw}")
                except ToolError as e:
                    print(f"Error calling get_weather: {e}")
                    print(f"[run] FAILED: get_weather tool error")
                    return

                weather = unwrap(w_raw)
                print(f"[run] Unwrapped weather data: {weather}")
                if not isinstance(weather, dict):
                    print(f"Unexpected get_weather result: {weather}")
                    print(f"[run] FAILED: Unexpected weather format")
                    return

                temp_c = weather.get("temperature")
                cond   = weather.get("conditions", "Unknown")
                print(f"[run] Weather: {temp_c}°C, {cond}")

                try:
                    print(f"[run] Converting {temp_c}°C to Fahrenheit...")
                    tf_raw = await mcp.call_tool("convert_c_to_f", {"c": temp_c})
                    temp_f = float(unwrap(tf_raw))
                    print(f"[run] Converted to {temp_f}°F")
                except (ToolError, ValueError) as e:
                    print(f"Temperature conversion failed: {e}")
                    print(f"[run] FAILED: Temperature conversion error")
                    return
            print(f"[run] MCP calls completed successfully")
            break  # Success, exit retry loop

        except ConnectionRefusedError as e:
            if retry < max_retries - 1:
                print(f"[run] MCP server not ready, retrying in {retry_delay}s... (attempt {retry + 1}/{max_retries})")
                print(f"MCP server not ready, retrying in {retry_delay}s... (attempt {retry + 1}/{max_retries})")
                await asyncio.sleep(retry_delay)
            else:
                print(f"Error connecting to MCP server at {MCP_ENDPOINT}: {e}")
                print(f"[run] FAILED: MCP connection refused after {max_retries} attempts")
                print("Please ensure the MCP server is running.")
                return
        except Exception as e:
            print(f"Error connecting to MCP server at {MCP_ENDPOINT}: {e}")
            print(f"[run] FAILED: MCP connection error: {type(e).__name__}")
            print("Please ensure the MCP server is running.")
            import traceback
            traceback.print_exc()
            return
                
    # — Step 4: LLM-crafted final summary —─────────────────────────
    print(f"[run] Step 4: Generating LLM summary...")
    # 1. Strip any street-address segment so we don't reveal an exact location.
    #    Pattern: leading digits + word chars until the first comma.
    safe_line = re.sub(r"\d+\s+\S+(?:\s+\S+)*,?\s*", "", top_hit, count=1).strip() if top_hit else "Location"

    # 2. Pull what looks like the city/country piece (everything *after* the
    #    first comma), just for the model's context.
    city_part = ", ".join(top_hit.split(",", 2)[1:]).strip() if top_hit else "N/A"

    print(f"[run] Initializing ChatOllama with model llama3.2...")
    try:
        llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.2)
        print(f"[run] ChatOllama initialized successfully")
    except Exception as e:
        print(f"[run] FAILED: Could not initialize ChatOllama: {e}")
        import traceback
        traceback.print_exc()
        return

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

    print(f"[run] Calling Ollama LLM to generate summary...")
    try:
        response = llm.invoke(
            [{"role": "system", "content": system_msg},
             {"role": "user",   "content": user_msg}]
        )
        summary = response.content.strip()
        print(f"[run] LLM response received, length: {len(summary)} chars")
        print(f"[run] Summary: {summary}")
    except Exception as e:
        print(f"[run] FAILED: Ollama LLM call failed: {e}")
        import traceback
        traceback.print_exc()
        return

    print(summary + "\n")
    print(f"[run] SUCCESS: Query completed successfully")

async def run_canonical_mode(prompt: str) -> None:
    """Canonical queries mode with LLM planner."""
    print(f"[run_canonical_mode] Starting with prompt: {prompt}")

    data_loaded = False
    data = None
    memory = []

    # Simple heuristic: if asking about data analysis, use canonical mode
    user_query = prompt

    for iteration in range(3):  # Max 3 iterations to prevent loops
        print(f"[run_canonical_mode] Iteration {iteration + 1}/3")

        llm_response = llm_decide_next_action(user_query, memory, data_loaded)
        print(f"[run_canonical_mode] LLM raw response: {llm_response}")

        try:
            plan = json.loads(llm_response)
            print(f"[run_canonical_mode] Parsed plan: {plan}")
        except json.JSONDecodeError as e:
            print(f"[run_canonical_mode] Could not parse LLM plan: {e}")
            print(f"[run_canonical_mode] Raw response was: {llm_response}")
            break

        action = plan.get("action", "")
        print(f"[run_canonical_mode] Action: {action}")

        if action == "load_data":
            print(f"[run_canonical_mode] Loading office data...")
            data = load_office_data()
            data_loaded = True
            print(f"[run_canonical_mode] Office data loaded. Keys: {list(data.keys()) if data else 'None'}")
            print(f"[run_canonical_mode] Data has {len(data.get('city', [])) if data else 0} offices")
            continue

        elif action == "analyze_offices":
            print(f"[run_canonical_mode] Analyzing offices...")
            print(f"[run_canonical_mode] data_loaded={data_loaded}, data is None: {data is None}")

            if not data_loaded:
                print(f"[run_canonical_mode] Data not loaded, loading now...")
                data = load_office_data()
                data_loaded = True

            if not data:
                print(f"[run_canonical_mode] ERROR: data is empty or None!")
                print(f"[run_canonical_mode] Attempting to reload data...")
                data = load_office_data()
                print(f"[run_canonical_mode] Reloaded data: {list(data.keys()) if data else 'Still None'}")

            query = plan.get("args", {}).get("query", "")
            print(f"[run_canonical_mode] Canonical query: {query}")
            print(f"[run_canonical_mode] Passing data to analyze_offices, type: {type(data)}, empty: {not data}")
            raw_result = analyze_offices(data, query, memory)
            print(f"[run_canonical_mode] Raw analysis result: {raw_result}")

            # Use LLM to interpret and present the results naturally
            print(f"[run_canonical_mode] Calling LLM to generate natural language response...")
            try:
                llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.3)

                system_msg = """You are a helpful business analyst assistant. Your job is to take data analysis results and present them in a clear, professional, conversational way.

Guidelines:
- Be concise but informative
- Use natural language, not technical jargon
- Highlight key insights
- Use bullet points or formatting when appropriate
- Sound professional but friendly"""

                user_msg = f"""The user asked: "{user_query}"

The data analysis returned: "{raw_result}"

Please provide a natural, conversational response that answers the user's question based on this data."""

                response = llm.invoke([
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg}
                ])

                final_response = response.content.strip()
                print(f"[run_canonical_mode] LLM generated response: {final_response}")
                print(final_response)

                memory.append({"user": user_query, "agent": final_response})
            except Exception as e:
                print(f"[run_canonical_mode] Error generating LLM response: {e}")
                # Fallback to raw result if LLM fails
                print(raw_result)
                memory.append({"user": user_query, "agent": raw_result})

            print(f"[run_canonical_mode] SUCCESS: Analysis complete")
            break

        elif action == "weather_lookup":
            print(f"[run_canonical_mode] Switching to weather workflow...")
            # Fall back to original weather workflow
            await run(prompt, use_canonical=False)
            break

        else:
            print(f"Unknown action: {action}")
            print(f"[run_canonical_mode] FAILED: Unknown action")
            break

# ╔══════════════════════════════════════════════════════════════════╗
# 6.  Streamlit-compatible wrapper function                          ║
# ╚══════════════════════════════════════════════════════════════════╝
async def process_query(query: str) -> str:
    """
    Wrapper function for Streamlit that captures output and returns result.
    Auto-detects whether to use canonical mode or weather mode.
    """
    import io
    import sys

    print(f"\n{'='*60}")
    print(f"[process_query] Starting query: {query}")
    print(f"{'='*60}\n")

    # Capture stdout
    old_stdout = sys.stdout
    sys.stdout = captured_output = io.StringIO()

    try:
        # Auto-detect query type - check for data analysis keywords
        canonical_keywords = [
            "revenue", "employees", "office", "offices", "highest", "lowest",
            "average", "most", "least", "compare", "comparison", "data", "statistics",
            "opened", "year", "total", "which", "how many"
        ]

        # Check for weather keywords
        weather_keywords = ["weather", "temperature", "forecast", "rain", "sunny", "cloudy"]

        query_lower = query.lower()
        has_canonical = any(word in query_lower for word in canonical_keywords)
        has_weather = any(word in query_lower for word in weather_keywords)

        # If both or neither, default to canonical for business queries
        if has_canonical and not has_weather:
            use_canonical = True
        elif has_weather and not has_canonical:
            use_canonical = False
        else:
            # Default to canonical for ambiguous queries
            use_canonical = True

        print(f"[process_query] Mode detected: {'canonical' if use_canonical else 'weather'}", file=old_stdout)
        print(f"[process_query] Query keywords - canonical:{has_canonical}, weather:{has_weather}", file=old_stdout)

        await run(query, use_canonical)

        # Get captured output
        result = captured_output.getvalue()
        print(f"[process_query] Captured output length: {len(result)} chars", file=old_stdout)
        print(f"[process_query] Output preview: {result[:200]}...", file=old_stdout)

        final_result = result if result.strip() else "Query processed successfully."
        print(f"[process_query] Returning result: {final_result[:100]}...", file=old_stdout)
        return final_result

    except Exception as e:
        print(f"[process_query] ERROR: {type(e).__name__}: {e}", file=old_stdout)
        import traceback
        traceback.print_exc(file=old_stdout)
        raise
    finally:
        sys.stdout = old_stdout
        print(f"[process_query] Query processing complete\n", file=old_stdout)

# ╔══════════════════════════════════════════════════════════════════╗
# 7.  Command-line REPL - now supports canonical queries             ║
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