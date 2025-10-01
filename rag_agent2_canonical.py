#!/usr/bin/env python3
# rag_agent2_canonical.py — RAG agent using MCP canonical query classification & prompt templates
#
# CANONICAL QUERY CLASSIFICATION ARCHITECTURE
# --------------------------------------------
# This agent uses a sophisticated 4-step process:
#
# 1. CLASSIFICATION: Ask MCP server to determine user intent → canonical query
# 2. TEMPLATE: Get structured prompt template from MCP server  
# 3. DATA: Retrieve required data from MCP server
# 4. EXECUTION: Run LLM locally with template + data
#
# Benefits:
# - Consistent query interpretation via server-side classification
# - Reusable prompt templates ensure consistent LLM responses
# - Clear separation: server handles query catalog, client handles LLM
# - Scalable: new canonical queries added server-side, no agent changes

import asyncio
import json
import re
from pathlib import Path
from typing import List, Optional, Tuple

import requests
import chromadb
from chromadb.config import Settings, DEFAULT_TENANT, DEFAULT_DATABASE
from sentence_transformers import SentenceTransformer
from fastmcp import Client
from fastmcp.exceptions import ToolError
from langchain_ollama import ChatOllama

# ╔══════════════════════════════════════════════════════════════════╗
# 1. Configuration                                                   ║
# ╚══════════════════════════════════════════════════════════════════╝
CHROMA_PATH      = Path("./chroma_db")
COLLECTION_NAME  = "codebase"
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
MCP_ENDPOINT     = "http://127.0.0.1:8000/mcp/"
TOP_K            = 5
DEFAULT_MODEL    = "llama3.2"  # Fallback if resource unavailable

# Regex patterns for location extraction
COORD_RE        = re.compile(r"\b(-?\d{1,2}(?:\.\d+)?)[,\s]+(-?\d{1,3}(?:\.\d+)?)\b")
CITY_STATE_RE   = re.compile(r"\b([A-Z][a-z]+(?: [A-Z][a-z]+)*),\s*([A-Z]{2})\b")
CITY_COUNTRY_RE = re.compile(r"\b([A-Z][a-z]+(?: [A-Z][a-z]+)*),\s*([A-Z][a-z]{2,})\b")
CITY_RE         = re.compile(r"\b([A-Z][a-z]+(?: [A-Z][a-z]+)*)\b")
STOPWORDS = {"office", "hq", "center", "centre"}

# ╔══════════════════════════════════════════════════════════════════╗
# 2. Vector search helpers (unchanged)                               ║
# ╚══════════════════════════════════════════════════════════════════╝
def open_collection() -> chromadb.Collection:
    """Return (or create) the Chroma collection, populated with PDF data if needed."""
    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH),
        settings=Settings(),
        tenant=DEFAULT_TENANT,
        database=DEFAULT_DATABASE,
    )
    
    collection = client.get_or_create_collection(COLLECTION_NAME)
    
    # Check if we need to populate the collection
    if collection.count() == 0:
        print("📄 Setting up vector database from offices.pdf...")
        populate_vector_db_from_pdf(collection)
    
    return collection

def populate_vector_db_from_pdf(collection: chromadb.Collection):
    """Extract text from offices.pdf and populate ChromaDB."""
    try:
        import pdfplumber
        
        pdf_path = Path("data/offices.pdf")
        if not pdf_path.exists():
            print("⚠️ offices.pdf not found, skipping vector DB setup")
            return
        
        # Extract text from PDF
        text_content = ""
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text_content += page_text + "\n"
        
        if not text_content.strip():
            print("⚠️ No text extracted from PDF")
            return
        
        # Split into chunks (simple line-based splitting)
        lines = [line.strip() for line in text_content.split('\n') if line.strip()]
        
        # Filter out header/empty lines and keep office entries
        office_lines = []
        for line in lines:
            # Skip header line and short lines
            if (len(line) > 20 and 
                not line.startswith("Office Name") and
                any(word in line for word in ["Office", "HQ", "Hub", "Center", "St,", "Ave,", "Blvd,"])):
                office_lines.append(line)
        
        if not office_lines:
            print("⚠️ No office data found in PDF")
            return
        
        # Add to ChromaDB
        embed_model = SentenceTransformer(EMBED_MODEL_NAME)
        
        for i, line in enumerate(office_lines):
            # Create embedding
            embedding = embed_model.encode(line).tolist()
            
            # Add to collection
            collection.add(
                ids=[f"office_{i}"],
                documents=[line],
                embeddings=[embedding]
            )
        
        print(f"✅ Added {len(office_lines)} office entries to vector database")
        
    except ImportError:
        print("⚠️ pdfplumber not available, install with: pip install pdfplumber")
    except Exception as e:
        print(f"⚠️ Error setting up vector database: {e}")

def rag_search(query: str, model: SentenceTransformer, coll: chromadb.Collection) -> List[str]:
    """Embed query and search vector DB."""
    q_emb = model.encode(query).tolist()
    res = coll.query(query_embeddings=[q_emb], n_results=TOP_K, include=["documents"])
    return res["documents"][0] if res["documents"] else []

# ╔══════════════════════════════════════════════════════════════════╗
# 3. Location extraction helpers (unchanged)                         ║
# ╚══════════════════════════════════════════════════════════════════╝
def find_coords(texts: List[str]) -> Optional[Tuple[float, float]]:
    for txt in texts:
        for m in COORD_RE.finditer(txt):
            lat, lon = map(float, m.groups())
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                return lat, lon
    return None

def find_city_state(texts: List[str]) -> Optional[str]:
    for txt in texts:
        if (m := CITY_STATE_RE.search(txt)):
            return m.group(0)
    return None

def find_city_country(texts: List[str]) -> Optional[str]:
    for txt in texts:
        if (m := CITY_COUNTRY_RE.search(txt)):
            return m.group(0)
    return None

def guess_city(texts: List[str]) -> Optional[str]:
    """
    Extract city names from text using a simple but reliable approach.
    """
    # Known city names for better matching
    known_cities = {
        "paris", "london", "new york", "chicago", "boston", "seattle", 
        "denver", "miami", "atlanta", "austin", "san francisco", "los angeles"
    }
    
    # Words that are definitely not cities
    non_cities = {
        "what", "where", "how", "when", "why", "who", "which", "the", "our", "at", 
        "tell", "about", "me", "weather", "average", "revenue", "office", "offices",
        "employees", "most", "like", "show", "temperature", "climate", "is", "are",
        "has", "have", "and", "or", "but", "this", "that", "these", "those", "with"
    }
    
    for txt in texts:
        txt_lower = txt.lower()
        
        # First, check for known cities
        for city in known_cities:
            if city in txt_lower:
                return city.title()
        
        # Then look for city-like patterns with context
        words = txt.split()
        for i, word in enumerate(words):
            punctuation = '.,!?\'\"'
            clean_word = word.strip(punctuation).lower()
            
            # Skip common non-cities
            if clean_word in non_cities or len(clean_word) <= 2:
                continue
            
            # Look for words after location prepositions
            prev_word = words[i-1].lower() if i > 0 else ""
            if prev_word in ["in", "at", "about", "to", "from"]:
                # Handle two-word cities like "New York"
                if (i+1 < len(words) and 
                    len(words[i+1].strip(punctuation)) > 2 and
                    words[i+1].strip(punctuation).isalpha()):
                    next_word_clean = words[i+1].strip(punctuation).lower()
                    two_word = f"{clean_word} {next_word_clean}"
                    if two_word not in non_cities:
                        return two_word.title()
                
                # Single word city
                if clean_word.isalpha():
                    return clean_word.title()
                    
    return None

def geocode(name: str) -> Optional[Tuple[float, float]]:
    """Geocode city name to coordinates."""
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
    if "," in name:
        return _lookup(name.split(",", 1)[0].strip())
    return None

async def get_model_from_server() -> str:
    """Get the recommended model from MCP server resource."""
    try:
        async with Client(MCP_ENDPOINT) as mcp:
            model_result = await mcp.get_resource("mcp://config/model")
            model = unwrap(model_result)
            
            # Handle different response formats
            if isinstance(model, dict):
                model = model.get('text', model.get('content', DEFAULT_MODEL))
            elif not isinstance(model, str):
                model = str(model)
            
            return model.strip() if model else DEFAULT_MODEL
    except Exception as e:
        print(f"⚠️ Could not get model from server: {e}, using default: {DEFAULT_MODEL}")
        return DEFAULT_MODEL

def unwrap(obj):
    """Unwrap FastMCP result objects, but preserve dict structure when possible."""
    if hasattr(obj, "structured_content") and obj.structured_content:
        return unwrap(obj.structured_content)
    if hasattr(obj, "data") and obj.data:
        return unwrap(obj.data)
    if isinstance(obj, list) and len(obj) == 1:
        return unwrap(obj[0])
    
    # Only unwrap to numeric if it's clearly a single numeric value
    if isinstance(obj, dict):
        # If it's a dict with one numeric value AND no other meaningful keys, unwrap it
        numeric_vals = [v for v in obj.values() if isinstance(v, (int, float))]
        if (len(obj) == 1 and len(numeric_vals) == 1 and 
            list(obj.keys())[0] in ['value', 'result', 'data']):
            return numeric_vals[0]
        # Otherwise preserve the dict structure
        return obj
    
    return obj

# ╔══════════════════════════════════════════════════════════════════╗
# 4. Classification-Based Canonical Query Handler                    ║
# ╚══════════════════════════════════════════════════════════════════╝
async def handle_canonical_query_with_classification(user_query: str) -> str:
    """
    Use MCP server classification and templates for canonical query processing.
    
    Process:
    1. Classify canonical query from user input
    2. Get prompt template for the query
    3. Retrieve required data
    4. Execute LLM with template + data
    """
    async with Client(MCP_ENDPOINT) as mcp:
        try:
            # Step 1: Classify canonical query from user input
            print("🔍 Classifying canonical query...")
            classify_result = await mcp.call_tool("classify_canonical_query", {"user_query": user_query})
            classification = unwrap(classify_result)
            
            # Debug: Check what we got back
            if not isinstance(classification, dict):
                return f"Classification error: Expected dict, got {type(classification)}: {classification}"
            
            if not classification.get("suggested_query"):
                return f"Sorry, I couldn't determine how to analyze: '{user_query}'"
            
            suggested_query = classification["suggested_query"]
            confidence = classification["confidence"]
            
            print(f"📋 Suggested query: {suggested_query} (confidence: {confidence:.2f})")
            
            # Step 2: Extract parameters if needed
            parameters = {}
            
            # Handle parameterized queries
            if suggested_query == "growth_analysis":
                # Extract year from user query
                year_match = re.search(r'\b(19|20)\d{2}\b', user_query)
                if year_match:
                    parameters["year_threshold"] = int(year_match.group())
                else:
                    parameters["year_threshold"] = 2014  # default
            
            elif suggested_query == "office_profile":
                # Extract city name
                user_lower = user_query.lower()
                # Improved city extraction - avoid question words
                question_words = {"which", "what", "where", "when", "how", "why", "who", "whose"}
                
                for word in user_query.split():
                    clean_word = word.strip('.,!?').title()
                    clean_word_lower = clean_word.lower()
                    
                    # Skip question words, common words, and short words
                    if (len(clean_word) > 2 and 
                        clean_word_lower not in question_words and
                        clean_word not in ["Office", "Tell", "About", "The", "Has", "Have", "Revenue", "Highest", "Lowest"]):
                        
                        # Look for context that suggests this is a city name
                        word_index = user_query.split().index(word)
                        prev_word = user_query.split()[word_index - 1].lower() if word_index > 0 else ""
                        
                        # More likely to be a city if preceded by location words
                        if prev_word in ["in", "at", "about", "to", "from"] or word_index == len(user_query.split()) - 1:
                            parameters["city"] = clean_word
                            break
                        # Or if it's a capitalized word in the middle/end of the sentence
                        elif word_index > 0 and clean_word[0].isupper():
                            parameters["city"] = clean_word
                            break
                
                if "city" not in parameters:
                    return "Please specify which office you'd like to know about."
            
            # Step 3: Validate parameters
            if parameters:
                print(f"🔧 Using parameters: {parameters}")
                validation_result = await mcp.call_tool("validate_query_parameters", {
                    "query_name": suggested_query,
                    "parameters": parameters
                })
                validation = unwrap(validation_result)
                
                if not validation.get("valid"):
                    missing = validation.get("missing", [])
                    if missing:
                        return f"Missing required parameters: {', '.join(missing)}"
            
            # Step 4: Get prompt template
            print("📝 Getting prompt template...")
            template_args = {"query_name": suggested_query}
            if "city" in parameters:
                template_args["city"] = parameters["city"]
            if "year_threshold" in parameters:
                template_args["year_threshold"] = parameters["year_threshold"]
                
            template_result = await mcp.call_tool("get_query_template", template_args)
            template_info = unwrap(template_result)
            
            if "error" in template_info:
                return f"Template error: {template_info['error']}"
            
            template = template_info["template"]
            data_requirements = template_info["data_requirements"]
            
            # Step 5: Get required data
            print(f"📊 Fetching data: {data_requirements}")
            data_result = await mcp.call_tool("get_filtered_office_data", {
                "columns": data_requirements
            })
            data_info = unwrap(data_result)
            
            if "error" in data_info:
                return f"Data error: {data_info['error']}"
            
            office_data = data_info["data"]
            
            # Step 6: Execute LLM with template and data
            print("🤖 Executing LLM with template...")
            
            # Get recommended model from server
            model_name = await get_model_from_server()
            llm = ChatOllama(model=model_name, temperature=0.2)
            
            # Format template with data
            formatted_prompt = template.format(data=json.dumps(office_data, indent=2))
            
            response = llm.invoke([{"role": "user", "content": formatted_prompt}])
            return response.content.strip()
            
        except ToolError as e:
            return f"MCP error: {e}"
        except Exception as e:
            return f"Unexpected error: {e}"

# ╔══════════════════════════════════════════════════════════════════╗
# 5. Weather workflow (unchanged)                                    ║
# ╚══════════════════════════════════════════════════════════════════╝
async def handle_weather_query(prompt: str) -> str:
    """Original weather workflow using RAG + MCP."""
    embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    coll = open_collection()

    # Vector search
    rag_hits = rag_search(prompt, embed_model, coll)
    top_hit = rag_hits[0] if rag_hits else ""
    if top_hit:
        print(f"\nTop RAG hit: {top_hit[:100]}...\n")

    # Extract coordinates
    coords = find_coords([top_hit, prompt])
    if not coords:
        city_str = (
            find_city_state([top_hit, prompt])
            or find_city_country([top_hit, prompt])
            or guess_city([top_hit, prompt])
        )
        if city_str:
            print(f"Geocoding '{city_str}'...")
            coords = geocode(city_str)

    if not coords:
        return "Could not determine location for weather lookup."

    lat, lon = coords
    print(f"Using coordinates: {lat:.4f}, {lon:.4f}")

    # Get weather via MCP
    async with Client(MCP_ENDPOINT) as mcp:
        try:
            w_raw = await mcp.call_tool("get_weather", {"lat": lat, "lon": lon})
            weather = unwrap(w_raw)
            
            # Handle case where weather might be unwrapped too much
            if isinstance(weather, (int, float)):
                return f"Invalid weather data format received: {weather}"
            
            if not isinstance(weather, dict):
                return f"Weather data is not in expected format: {type(weather)}"
            
            temp_c = weather.get("temperature")
            cond = weather.get("conditions", "Unknown")
            
            if temp_c is None:
                return "Temperature data not available from weather service."
            
            tf_raw = await mcp.call_tool("convert_c_to_f", {"c": temp_c})
            temp_f = float(unwrap(tf_raw))
            
            # Generate summary
            safe_line = re.sub(r"\d+\s+\S+(?:\s+\S+)*,?\s*", "", top_hit, count=1).strip()
            city_part = ", ".join(top_hit.split(",", 2)[1:]).strip() or "N/A"
            
            # Get recommended model from server  
            model_name = await get_model_from_server()
            llm = ChatOllama(model=model_name, temperature=0.2)
            
            system_msg = (
                "You are a helpful business assistant. Provide a concise weather summary."
            )
            
            user_msg = (
                f"Create a weather summary:\n"
                f"• Office: {safe_line}\n"
                f"• Location: {city_part}\n"
                f"• Weather: {cond}, {temp_f:.1f} °F\n\n"
                "Format: Office name + location, current weather, interesting fact about the city."
            )
            
            summary = llm.invoke([
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg}
            ]).content.strip()
            
            return summary
            
        except ToolError as e:
            return f"Weather error: {e}"

# ╔══════════════════════════════════════════════════════════════════╗
# 6. Main query router                                               ║
# ╚══════════════════════════════════════════════════════════════════╝
async def process_query(user_query: str) -> str:
    """
    Route query to appropriate handler based on content.
    
    Uses simple heuristics to determine if query is:
    - Weather-related (use RAG workflow)
    - Data analysis (use classification workflow)
    """
    user_lower = user_query.lower()
    
    # Weather-related keywords
    weather_keywords = ["weather", "temperature", "forecast", "conditions", "climate"]
    if any(keyword in user_lower for keyword in weather_keywords):
        print("🌤️ Detected weather query, using RAG workflow...")
        return await handle_weather_query(user_query)
    
    # Data analysis keywords
    data_keywords = ["office", "revenue", "employee", "analyze", "statistics", "compare", "average", "most"]
    if any(keyword in user_lower for keyword in data_keywords):
        print("📊 Detected data analysis query, using classification workflow...")
        return await handle_canonical_query_with_classification(user_query)
    
    # Default to classification for ambiguous queries
    print("❓ Ambiguous query, trying classification workflow...")
    return await handle_canonical_query_with_classification(user_query)

# ╔══════════════════════════════════════════════════════════════════╗
# 7. Command-line interface                                          ║
# ╚══════════════════════════════════════════════════════════════════╝
async def demo_classification_workflow():
    """Demonstrate the classification workflow with sample queries."""
    print("🚀 Canonical Query Classification Demo")
    print("=" * 50)
    
    sample_queries = [
        "What's the average revenue across our offices?",
        "Which office has the most employees?", 
        "Tell me about the Chicago office",
        "What offices opened after 2014?",
        "Which office is most efficient?",
        "What's the weather at HQ?",
        "Weather at our West Coast Hub",
        "How's the temperature at headquarters?"
    ]
    
    for query in sample_queries:
        print(f"\n👤 User: {query}")
        print("-" * 40)
        result = await process_query(query)
        print(f"🤖 Agent: {result}")
        print()

if __name__ == "__main__":
    print("RAG Agent with MCP Elicitation & Prompt Templates")
    print("Make sure mcp_server_elicitation.py is running first!")
    print("Type 'exit' to quit, 'demo' for sample queries.\n")
    
    while True:
        user_input = input("Query: ").strip()
        if user_input.lower() == "exit":
            break
        elif user_input.lower() == "demo":
            asyncio.run(demo_classification_workflow())
        elif user_input:
            result = asyncio.run(process_query(user_input))
            print(f"\n{result}\n")