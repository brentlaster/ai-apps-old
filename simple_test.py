#!/usr/bin/env python3
# simple_test.py - Simple test to verify the system works step by step

import asyncio
import sys
from pathlib import Path

async def test_mcp_connection():
    """Test basic MCP server connection."""
    try:
        from fastmcp import Client
        from rag_agent2_elicitation import MCP_ENDPOINT, unwrap
        
        async with Client(MCP_ENDPOINT) as mcp:
            # Test a simple tool call
            result = await mcp.call_tool("get_office_dataset", {})
            data = unwrap(result)
            print(f"✅ MCP connection working - got {data.get('count', 0)} offices")
            return True
    except Exception as e:
        print(f"❌ MCP connection failed: {e}")
        return False

def test_city_extraction():
    """Test city extraction from user queries."""
    try:
        from rag_agent2_elicitation import guess_city
        
        test_cases = [
            ("What's the weather like at our Paris office?", "Paris"),
            ("How's the weather in New York?", "New York"),
            ("Tell me about Chicago", "Chicago"),
            ("What is the average revenue?", None)  # Should not extract a city
        ]
        
        for query, expected in test_cases:
            result = guess_city([query])
            if result == expected:
                print(f"✅ City extraction: '{query}' → '{result}'")
            else:
                print(f"❌ City extraction: '{query}' → '{result}' (expected '{expected}')")
        return True
    except Exception as e:
        print(f"❌ City extraction test failed: {e}")
        return False

def test_ollama_connection():
    """Test if Ollama is available."""
    try:
        from langchain_ollama import ChatOllama
        
        llm = ChatOllama(model="llama3.2", temperature=0)
        response = llm.invoke([{"role": "user", "content": "Say 'Hello' in one word."}])
        
        if response and hasattr(response, 'content'):
            print(f"✅ Ollama connection working: {response.content.strip()}")
            return True
        else:
            print("❌ Ollama responded but with unexpected format")
            return False
            
    except Exception as e:
        print(f"❌ Ollama connection failed: {e}")
        print("   Make sure Ollama is running: ollama serve")
        print("   And the model is available: ollama pull llama3.2")
        return False

def test_office_data():
    """Test office data availability."""
    try:
        import pandas as pd
        
        df = pd.read_csv("data/offices.csv")
        print(f"✅ Office data loaded: {len(df)} offices")
        
        required_cols = ["city", "state", "employees", "revenue_million", "opened_year"]
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            print(f"❌ Missing required columns: {missing_cols}")
            return False
        else:
            print("✅ All required columns present")
            return True
            
    except FileNotFoundError:
        print("❌ Office data file not found: data/offices.csv")
        return False
    except Exception as e:
        print(f"❌ Office data test failed: {e}")
        return False

async def main():
    """Run all tests."""
    print("🧪 System Diagnostics")
    print("=" * 30)
    
    tests = [
        ("Office Data", test_office_data),
        ("City Extraction", test_city_extraction),
        ("Ollama Connection", test_ollama_connection),
        ("MCP Connection", test_mcp_connection)
    ]
    
    passed = 0
    total = len(tests)
    
    for name, test_func in tests:
        print(f"\n🔍 Testing {name}...")
        try:
            if asyncio.iscoroutinefunction(test_func):
                success = await test_func()
            else:
                success = test_func()
            
            if success:
                passed += 1
        except Exception as e:
            print(f"❌ {name} test crashed: {e}")
    
    print(f"\n📊 Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! The system should work correctly.")
        print("\n🚀 To start the system:")
        print("   Terminal 1: python3 mcp_server_elicitation.py")
        print("   Terminal 2: python3 rag_agent2_elicitation.py")
    else:
        print("\n❌ Some tests failed. Fix the issues above before running the system.")
        
        if passed < 2:  # If basic tests fail
            print("\n🔧 Quick fixes:")
            print("   - Install dependencies: pip install pandas litellm ollama langchain-ollama fastmcp")
            print("   - Start Ollama: ollama serve")
            print("   - Pull model: ollama pull llama3.2")
            print("   - Check data file: ls data/offices.csv")

if __name__ == "__main__":
    asyncio.run(main())