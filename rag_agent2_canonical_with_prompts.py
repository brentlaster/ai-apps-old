#!/usr/bin/env python3
# rag_agent2_canonical_with_prompts.py — RAG agent using MCP prompt resources & classification
#
# CANONICAL QUERY CLASSIFICATION WITH PROMPT RESOURCES ARCHITECTURE
# -----------------------------------------------------------------
# This agent uses a sophisticated 4-step process:
#
# 1. CLASSIFICATION: Ask MCP server to determine user intent → canonical query
# 2. PROMPT RESOURCE: Get prompt template directly from MCP prompt resources
# 3. DATA: Retrieve required data from MCP server
# 4. EXECUTION: Run LLM locally with template + data
#
# Benefits:
# - Consistent query interpretation via server-side classification
# - Direct access to prompt templates via MCP prompt resources (more semantic)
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
# 2. Vector Search & PDF Integration (from Lab 5)                    ║
# ╚══════════════════════════════════════════════════════════════════╝

def setup_vector_db() -> chromadb.Collection:
    """Setup ChromaDB collection with office PDF data if needed."""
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
        populate_vector_db(collection)
    
    return collection

def populate_vector_db(collection: chromadb.Collection):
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

def vector_search_offices(query: str, collection: chromadb.Collection) -> List[str]:
    """Search vector database for office information."""
    try:
        embed_model = SentenceTransformer(EMBED_MODEL_NAME)
        query_embedding = embed_model.encode(query).tolist()
        
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=TOP_K,
            include=["documents"]
        )
        
        return results["documents"][0] if results["documents"] else []
    except Exception as e:
        print(f"⚠️ Vector search error: {e}")
        return []

# ╔══════════════════════════════════════════════════════════════════╗
# 3. Utility Functions                                               ║
# ╚══════════════════════════════════════════════════════════════════╝
def geocode(name: str) -> Optional[Tuple[float, float]]:
    """Convert location name to coordinates using Nominatim."""
    url = "https://nominatim.openstreetmap.org/search"
    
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

def unwrap(obj):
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
# 3. Classification-Based Canonical Query Handler (with Prompts)     ║
# ╚══════════════════════════════════════════════════════════════════╝
async def handle_canonical_query_with_prompt_resources(user_query: str) -> str:
    """
    Use MCP server classification and prompt resources for canonical query processing.
    
    Process:
    1. Classify canonical query from user input
    2. Get prompt template from MCP prompt resources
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
                        context_words = user_query.split()[max(0, word_index-2):word_index+3]
                        context = " ".join(context_words).lower()
                        
                        # City indicators
                        if any(indicator in context for indicator in ["office", "location", "city", "about"]):
                            parameters["city"] = clean_word
                            break
                
                if not parameters.get("city"):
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
            
            # Step 4: Get prompt template from MCP prompt resource
            print("📝 Getting prompt template from resource...")
            
            # Map query names to prompt resource names
            prompt_resource_map = {
                "revenue_stats": "revenue_stats_prompt",
                "employee_analysis": "employee_analysis_prompt", 
                "office_profile": "office_profile_prompt",
                "efficiency_analysis": "efficiency_analysis_prompt",
                "growth_analysis": "growth_analysis_prompt",
                "location_analysis": "location_analysis_prompt",
                "comparative_analysis": "comparative_analysis_prompt"
            }
            
            prompt_name = prompt_resource_map.get(suggested_query)
            if not prompt_name:
                return f"No prompt resource found for query type: {suggested_query}"
            
            # Get prompt from MCP prompt resource
            try:
                prompt_result = await mcp.get_prompt(prompt_name, parameters)
                prompt_messages = unwrap(prompt_result)
                
                if not isinstance(prompt_messages, list) or not prompt_messages:
                    return f"Invalid prompt format received from {prompt_name}"
                
                # Extract the template content
                template = prompt_messages[0].get("content", "")
                if not template:
                    return f"Empty prompt template from {prompt_name}"
                
            except Exception as e:
                return f"Error getting prompt resource {prompt_name}: {e}"
            
            # Step 5: Get data requirements from classification
            # (We need to get this from the query info since prompts don't include it)
            query_info_result = await mcp.call_tool("list_canonical_queries", {})
            query_info = unwrap(query_info_result)
            
            # Find data requirements for our query type
            data_requirements = []
            for query in query_info.get("queries", []):
                if query["name"] == suggested_query:
                    data_requirements = query["data_requirements"]
                    break
            
            if not data_requirements:
                return f"No data requirements found for query: {suggested_query}"
            
            # Step 6: Get required data
            print(f"📊 Fetching data: {data_requirements}")
            data_result = await mcp.call_tool("get_filtered_office_data", {
                "columns": data_requirements
            })
            data_info = unwrap(data_result)
            
            if "error" in data_info:
                return f"Data error: {data_info['error']}"
            
            office_data = data_info["data"]
            
            # Step 7: Execute LLM with template and data
            print("🤖 Executing LLM with template...")
            
            # Get recommended model from server
            model_name = await get_model_from_server()
            
            # Substitute data into template
            formatted_prompt = template.format(data=json.dumps(office_data, indent=2))
            
            llm = ChatOllama(model=model_name, temperature=0.2)
            response = llm.invoke(formatted_prompt)
            
            return response.content
            
        except Exception as e:
            return f"Error processing canonical query: {e}"

# ╔══════════════════════════════════════════════════════════════════╗
# 4. Weather Query Handler (unchanged)                               ║
# ╚══════════════════════════════════════════════════════════════════╝
async def handle_weather_query(user_query: str) -> str:
    """Handle weather-related queries using RAG workflow with vector search."""
    
    # Setup vector database
    collection = setup_vector_db()
    
    # Search for office information
    rag_hits = vector_search_offices(user_query, collection)
    top_hit = rag_hits[0] if rag_hits else ""
    
    if top_hit:
        print(f"🏢 Found office info: {top_hit[:100]}...")
    
    # Extract location from query and vector search results
    locations_to_check = [user_query]
    if top_hit:
        locations_to_check.append(top_hit)
    
    # Try to find coordinates or location
    for pattern in [COORD_RE, CITY_STATE_RE, CITY_COUNTRY_RE]:
        for text in locations_to_check:
            match = pattern.search(text)
            if match:
                if pattern == COORD_RE:
                    lat, lon = float(match.group(1)), float(match.group(2))
                    break
                else:
                    location = match.group(0)
                    coords = geocode(location)
                    if coords:
                        lat, lon = coords
                        break
        else:
            continue
        break
    else:
        # Try simpler city extraction
        for text in locations_to_check:
            words = text.split()
            for word in words:
                word_clean = word.strip('.,!?').title()
                if (word_clean.title() not in STOPWORDS and 
                    len(word_clean) > 2 and
                    word_clean.isalpha()):
                    coords = geocode(word_clean)
                    if coords:
                        lat, lon = coords
                        break
            else:
                continue
            break
        else:
            return "Please specify a location for the weather query."
    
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
            
            # Generate summary with LLM using office context
            model_name = await get_model_from_server()
            llm = ChatOllama(model=model_name, temperature=0.2)
            
            # Clean office info for context (remove addresses for privacy)
            safe_line = re.sub(r"\d+\s+\S+(?:\s+\S+)*,?\s*", "", top_hit, count=1).strip() if top_hit else ""
            city_part = ", ".join(top_hit.split(",", 2)[1:]).strip() if top_hit and "," in top_hit else ""
            
            system_msg = (
                "You are a helpful business assistant. Provide a concise weather summary."
            )
            
            user_msg = f"""
            Weather query: {user_query}
            Office context: {safe_line if safe_line else 'Location'}
            Location: {city_part if city_part else 'Specified location'}
            Current conditions: {cond}
            Temperature: {temp_c}°C ({temp_f:.1f}°F)
            
            Provide a brief, professional weather summary mentioning the office if relevant.
            """
            
            response = llm.invoke([
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_msg}
            ])
            
            return response.content
            
        except Exception as e:
            return f"Weather query error: {e}"

# ╔══════════════════════════════════════════════════════════════════╗
# 5. Main Query Processing                                           ║
# ╚══════════════════════════════════════════════════════════════════╝
async def process_query(user_query: str) -> str:
    """
    Route query to appropriate handler based on content.
    
    Uses simple heuristics to determine if query is:
    - Weather-related (use RAG workflow)
    - Data analysis (use classification workflow with prompt resources)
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
        print("📊 Detected data analysis query, using classification workflow with prompt resources...")
        return await handle_canonical_query_with_prompt_resources(user_query)
    
    # Default to classification for ambiguous queries
    print("❓ Ambiguous query, trying classification workflow with prompt resources...")
    return await handle_canonical_query_with_prompt_resources(user_query)

# ╔══════════════════════════════════════════════════════════════════╗
# 6. Command-line interface                                          ║
# ╚══════════════════════════════════════════════════════════════════╝
async def demo_classification_workflow():
    """Demonstrate the classification workflow with sample queries."""
    print("🚀 Canonical Query Classification with Prompt Resources Demo")
    print("=" * 60)
    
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
        print(f"\n🔍 Query: {query}")
        print("-" * 40)
        try:
            result = await process_query(query)
            print(f"✅ Result: {result[:200]}...")
        except Exception as e:
            print(f"❌ Error: {e}")
        print()

if __name__ == "__main__":
    print("🤖 Canonical Query Classification Agent with Prompt Resources")
    print("🔗 Using MCP server at:", MCP_ENDPOINT)
    print("\nCommands:")
    print("  • Type any question about office data or weather")
    print("  • Type 'demo' to see sample queries")
    print("  • Type 'exit' to quit")
    print()
    
    while True:
        user_input = input("Query: ").strip()
        if user_input.lower() == "exit":
            break
        elif user_input.lower() == "demo":
            asyncio.run(demo_classification_workflow())
        elif user_input:
            result = asyncio.run(process_query(user_input))
            print(f"\n{result}\n")
        else:
            print("Please enter a query, 'demo', or 'exit'.")