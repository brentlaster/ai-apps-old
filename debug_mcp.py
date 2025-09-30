#!/usr/bin/env python3
# debug_mcp.py - Debug MCP communication issues

import asyncio
from fastmcp import Client
from rag_agent2_elicitation import MCP_ENDPOINT

async def test_mcp_elicitation():
    """Test actual MCP elicitation call."""
    try:
        async with Client(MCP_ENDPOINT) as mcp:
            print("🔍 Testing MCP elicitation call...")
            
            # Test the actual MCP call
            raw_result = await mcp.call_tool("elicit_canonical_query", {
                "user_query": "What is the highest revenue per office?"
            })
            
            print(f"Raw result type: {type(raw_result)}")
            print(f"Raw result: {raw_result}")
            
            # Check if it has the expected attributes
            if hasattr(raw_result, "structured_content"):
                print(f"Structured content: {raw_result.structured_content}")
            if hasattr(raw_result, "data"):
                print(f"Data: {raw_result.data}")
            
            # Test our unwrap function
            from rag_agent2_elicitation import unwrap
            unwrapped = unwrap(raw_result)
            
            print(f"Unwrapped type: {type(unwrapped)}")
            print(f"Unwrapped: {unwrapped}")
            
            if isinstance(unwrapped, dict):
                print("✅ Unwrapping preserves dict structure")
                if "suggested_query" in unwrapped:
                    print("✅ Has suggested_query key")
                else:
                    print("❌ Missing suggested_query key")
            else:
                print("❌ Unwrapping converts to non-dict")
                
    except Exception as e:
        print(f"❌ MCP test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(test_mcp_elicitation())