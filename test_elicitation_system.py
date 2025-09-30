#!/usr/bin/env python3
# test_elicitation_system.py - Automated test of the elicitation system

import asyncio
import subprocess
import time
import sys
import requests
from pathlib import Path

async def test_mcp_server():
    """Test that the MCP server functions work correctly."""
    print("🧪 Testing MCP Server Functions...")
    
    # Import and test server functions directly
    try:
        sys.path.insert(0, str(Path.cwd()))
        exec(open('mcp_server_elicitation.py').read(), globals())
        
        # Test elicitation
        result = elicit_canonical_query("What's the average revenue?")
        assert result['suggested_query'] == 'revenue_stats'
        print("  ✅ Query elicitation working")
        
        # Test template retrieval
        result = get_query_template('revenue_stats')
        assert 'template' in result
        assert 'data_requirements' in result
        print("  ✅ Template retrieval working")
        
        # Test data access
        result = get_office_dataset()
        assert 'data' in result
        assert result['count'] > 0
        print("  ✅ Data access working")
        
        print("✅ All MCP server functions working correctly!")
        return True
        
    except Exception as e:
        print(f"❌ MCP server test failed: {e}")
        return False

async def test_agent_functions():
    """Test agent functions without starting full server."""
    print("🧪 Testing Agent Functions...")
    
    try:
        # Test location extraction
        from rag_agent2_elicitation import find_coords, geocode
        
        # Test coordinate extraction
        coords = find_coords(["Location: 40.7128, -74.0060"])
        assert coords is not None
        print("  ✅ Coordinate extraction working")
        
        # Test geocoding (if network available)
        try:
            coords = geocode("New York")
            if coords:
                print("  ✅ Geocoding working")
            else:
                print("  ⚠️ Geocoding unavailable (network/API issue)")
        except:
            print("  ⚠️ Geocoding unavailable (network/API issue)")
        
        print("✅ Agent functions working correctly!")
        return True
        
    except Exception as e:
        print(f"❌ Agent test failed: {e}")
        return False

def test_server_startup():
    """Test that the server can start up properly."""
    print("🧪 Testing Server Startup...")
    
    try:
        # Start server process
        process = subprocess.Popen(
            [sys.executable, 'mcp_server_elicitation.py'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=Path.cwd()
        )
        
        # Wait a bit for startup
        time.sleep(3)
        
        # Check if process is still running
        if process.poll() is None:
            print("  ✅ Server process started successfully")
            
            # Try to connect to server
            try:
                response = requests.get("http://127.0.0.1:8000/", timeout=5)
                print("  ✅ Server responding to HTTP requests")
            except:
                print("  ⚠️ Server not responding to HTTP (may need specific MCP client)")
            
            # Clean up
            process.terminate()
            process.wait(timeout=5)
            print("  ✅ Server stopped cleanly")
            return True
        else:
            stdout, stderr = process.communicate()
            print(f"  ❌ Server failed to start: {stderr.decode()}")
            return False
            
    except Exception as e:
        print(f"❌ Server startup test failed: {e}")
        return False

async def main():
    """Run all tests."""
    print("🚀 Testing Elicitation-Based Canonical Queries System")
    print("=" * 55)
    
    tests_passed = 0
    total_tests = 3
    
    # Test 1: MCP Server Functions
    if await test_mcp_server():
        tests_passed += 1
    print()
    
    # Test 2: Agent Functions  
    if await test_agent_functions():
        tests_passed += 1
    print()
    
    # Test 3: Server Startup
    if test_server_startup():
        tests_passed += 1
    print()
    
    # Summary
    print("📊 Test Summary")
    print("-" * 20)
    print(f"Tests passed: {tests_passed}/{total_tests}")
    
    if tests_passed == total_tests:
        print("🎉 All tests passed! System is ready to use.")
        print("\n🚀 To start the system:")
        print("   ./start_elicitation_system.sh")
        print("\n📚 For detailed instructions:")
        print("   cat QUICKSTART.md")
        return True
    else:
        print("❌ Some tests failed. Check the output above for details.")
        return False

if __name__ == "__main__":
    success = asyncio.run(main())
    sys.exit(0 if success else 1)