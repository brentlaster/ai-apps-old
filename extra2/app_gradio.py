#!/usr/bin/env python3
"""
Gradio Web Application for AI Office Assistant
==============================================

This version uses Gradio instead of Streamlit for Hugging Face Spaces deployment.
"""

import gradio as gr
import asyncio
import pandas as pd
import subprocess
import threading
import time
import signal
import sys
import os
from pathlib import Path

# Import embedded logic from the existing app
sys.path.insert(0, str(Path(__file__).parent))

# Embedded canonical query system
CANONICAL_QUERIES = {
    "revenue_stats": {
        "description": "Calculate revenue statistics across all offices",
        "keywords": ["revenue", "highest", "lowest", "most", "average", "total", "statistics"],
        "pattern_boost": lambda q: 0.7 if any(word in q.lower() for word in ["highest", "lowest", "most"]) and "revenue" in q.lower() else 0
    },
    "employee_analysis": {
        "description": "Analyze employee distribution across offices", 
        "keywords": ["employee", "employees", "staff", "workforce", "distribution", "most"],
        "pattern_boost": lambda q: 0.5 if "employee" in q.lower() else 0
    },
    "office_profile": {
        "description": "Detailed profile of a specific office",
        "keywords": ["profile", "about", "tell", "details", "information", "office"],
        "pattern_boost": lambda q: 0.8 if any(word in q.lower() for word in ["profile", "about", "tell"]) else 0
    },
    "efficiency_analysis": {
        "description": "Calculate revenue efficiency (revenue per employee)",
        "keywords": ["efficiency", "efficient", "revenue per employee", "productivity"],
        "pattern_boost": lambda q: 0.6 if "efficiency" in q.lower() else 0
    }
}

SAMPLE_OFFICE_DATA = [
    {"city": "New York", "state": "NY", "employees": 150, "revenue_million": 85.5, "opened_year": 2010},
    {"city": "Chicago", "state": "IL", "employees": 120, "revenue_million": 67.2, "opened_year": 2012},
    {"city": "San Francisco", "state": "CA", "employees": 95, "revenue_million": 78.9, "opened_year": 2014},
    {"city": "Austin", "state": "TX", "employees": 80, "revenue_million": 52.3, "opened_year": 2015},
    {"city": "Atlanta", "state": "GA", "employees": 75, "revenue_million": 48.7, "opened_year": 2013},
    {"city": "Boston", "state": "MA", "employees": 65, "revenue_million": 45.1, "opened_year": 2011},
    {"city": "Denver", "state": "CO", "employees": 55, "revenue_million": 38.9, "opened_year": 2016},
    {"city": "Seattle", "state": "WA", "employees": 70, "revenue_million": 51.8, "opened_year": 2014},
    {"city": "Miami", "state": "FL", "employees": 45, "revenue_million": 32.1, "opened_year": 2017},
    {"city": "Los Angeles", "state": "CA", "employees": 85, "revenue_million": 59.4, "opened_year": 2013}
]

# Global variables for process management
mcp_process = None
mcp_available = False

def start_mcp_server():
    """Start MCP server in background."""
    global mcp_process, mcp_available
    
    try:
        mcp_process = subprocess.Popen(
            [sys.executable, "mcp_server_canonical.py"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=1,
            universal_newlines=True
        )
        
        # Wait a moment for server to start
        time.sleep(3)
        
        # Check if server is responding
        import requests
        try:
            response = requests.get("http://127.0.0.1:8000/", timeout=2)
            mcp_available = response.status_code in [200, 404, 405]
        except:
            mcp_available = False
            
        return mcp_available
    except Exception as e:
        print(f"Failed to start MCP server: {e}")
        mcp_available = False
        return False

def embedded_classify_query(user_query: str):
    """Embedded classification logic."""
    user_lower = user_query.lower()
    scores = {}
    
    for query_name, config in CANONICAL_QUERIES.items():
        score = 0
        
        # Keyword matching
        for keyword in config["keywords"]:
            if keyword in user_lower:
                score += 0.3
        
        # Pattern boost
        pattern_score = config["pattern_boost"](user_query)
        score += pattern_score
        
        scores[query_name] = score
    
    if not scores or max(scores.values()) == 0:
        return {
            "suggested_query": "revenue_stats",
            "confidence": 0.5,
            "method": "embedded_fallback"
        }
    
    best_query = max(scores, key=scores.get)
    confidence = min(scores[best_query], 1.0)
    
    return {
        "suggested_query": best_query,
        "confidence": confidence,
        "method": "embedded_classification"
    }

def process_query(user_query: str):
    """Process query using embedded logic."""
    classification = embedded_classify_query(user_query)
    query_type = classification["suggested_query"]
    
    df = pd.DataFrame(SAMPLE_OFFICE_DATA)
    
    if query_type == "revenue_stats":
        avg_revenue = df['revenue_million'].mean()
        max_revenue = df['revenue_million'].max()
        min_revenue = df['revenue_million'].min()
        max_office = df.loc[df['revenue_million'].idxmax(), 'city']
        min_office = df.loc[df['revenue_million'].idxmin(), 'city']
        total_revenue = df['revenue_million'].sum()
        
        return f"""**Revenue Analysis Summary**

📊 **Key Statistics:**
- **Average Revenue:** ${avg_revenue:.1f} million
- **Total Revenue:** ${total_revenue:.1f} million  
- **Number of Offices:** {len(df)}

🏆 **Top Performer:** {max_office} (${max_revenue:.1f} million)
📉 **Lowest Revenue:** {min_office} (${min_revenue:.1f} million)

💡 **Insight:** {max_office} generates {max_revenue/avg_revenue:.1f}x the average revenue, indicating strong market performance in that location.
"""

    elif query_type == "employee_analysis":
        max_employees = df['employees'].max()
        max_emp_office = df.loc[df['employees'].idxmax(), 'city']
        total_employees = df['employees'].sum()
        avg_employees = df['employees'].mean()
        
        return f"""**Employee Distribution Analysis**

👥 **Key Statistics:**
- **Total Employees:** {total_employees:,}
- **Average per Office:** {avg_employees:.0f}

🏆 **Largest Office:** {max_emp_office} ({max_employees} employees)

📊 **Distribution:** Our workforce is distributed across {len(df)} offices, with {max_emp_office} being our largest operational center.
"""

    elif query_type == "office_profile":
        # Try to extract city name
        cities = df['city'].str.lower().tolist()
        user_lower = user_query.lower()
        
        matched_city = None
        for city in cities:
            if city in user_lower:
                matched_city = city
                break
        
        if matched_city:
            office = df[df['city'].str.lower() == matched_city].iloc[0]
            return f"""**{office['city']} Office Profile**

📍 **Location:** {office['city']}, {office['state']}
👥 **Team Size:** {office['employees']} employees
💰 **Revenue:** ${office['revenue_million']:.1f} million
📅 **Established:** {office['opened_year']}

📊 **Performance Metrics:**
- Revenue per Employee: ${office['revenue_million']*1000/office['employees']:.0f}K
- Years in Operation: {2024 - office['opened_year']} years

This office represents {office['revenue_million']/df['revenue_million'].sum()*100:.1f}% of our total revenue.
"""
        else:
            return "Please specify which office you'd like to know about (e.g., 'Tell me about the Chicago office')."
    
    elif query_type == "efficiency_analysis":
        df['efficiency'] = df['revenue_million'] / df['employees'] * 1000
        most_efficient = df.loc[df['efficiency'].idxmax()]
        avg_efficiency = df['efficiency'].mean()
        
        return f"""**Office Efficiency Analysis**

⚡ **Most Efficient Office:** {most_efficient['city']}
- Revenue per Employee: ${most_efficient['efficiency']:.0f}K
- Total Revenue: ${most_efficient['revenue_million']:.1f}M
- Team Size: {most_efficient['employees']} people

📊 **Average Efficiency:** ${avg_efficiency:.0f}K per employee

💡 **Insight:** {most_efficient['city']} demonstrates {most_efficient['efficiency']/avg_efficiency:.1f}x the average efficiency, suggesting optimized operations or high-value market positioning.
"""
    
    return "I understand you're asking about our office data. Could you rephrase your question to be more specific?"

def get_system_status():
    """Get current system status."""
    global mcp_available
    
    status = "🔄 **System Status:**\n\n"
    
    if os.environ.get("SPACE_ID"):
        status += "☁️ **Environment:** Hugging Face Spaces\n"
        status += f"🆔 **Space ID:** {os.environ.get('SPACE_ID', 'unknown')}\n"
    else:
        status += "🖥️ **Environment:** Local Development\n"
    
    if mcp_available:
        status += "✅ **MCP Server:** Connected\n"
        status += "⚡ **Mode:** Full MCP Mode\n"
    else:
        status += "⚠️ **MCP Server:** Offline\n"
        status += "🔄 **Mode:** Embedded Fallback Mode\n"
        status += "ℹ️ This is normal for Hugging Face Spaces\n"
    
    status += f"\n📊 **Data:** {len(SAMPLE_OFFICE_DATA)} offices available"
    
    return status

def process_user_query(query, history):
    """Process user query and return response."""
    if not query.strip():
        return history + [("", "Please enter a question about office data!")], ""
    
    try:
        # Add user message to history
        history = history + [(query, None)]
        
        # Process the query
        result = process_query(query)
        
        # Add bot response to history
        history[-1] = (query, result)
        
        return history, ""
        
    except Exception as e:
        error_msg = f"Error processing query: {str(e)}\n\nPlease try rephrasing your question or use one of the example queries."
        history[-1] = (query, error_msg)
        return history, ""

# Example queries for quick testing
EXAMPLE_QUERIES = [
    "Which office has the highest revenue?",
    "Tell me about the Chicago office",
    "Which office has the most employees?",
    "Show me efficiency analysis",
    "What's the average revenue?"
]

def create_interface():
    """Create the Gradio interface."""
    
    # Try to start MCP server
    start_mcp_server()
    
    with gr.Blocks(title="🏢 AI Office Assistant", theme=gr.themes.Soft()) as app:
        
        gr.Markdown("""
        # 🏢 AI Office Assistant
        
        Ask questions about office data using natural language. Get insights about revenue, employees, efficiency, and office profiles.
        """)
        
        with gr.Row():
            with gr.Column(scale=2):
                chatbot = gr.Chatbot(
                    height=400,
                    show_label=False,
                    avatar_images=("👤", "🤖")
                )
                
                with gr.Row():
                    query_input = gr.Textbox(
                        placeholder="e.g., Which office has the highest revenue?",
                        show_label=False,
                        scale=4
                    )
                    submit_btn = gr.Button("Ask 🚀", scale=1, variant="primary")
                
                with gr.Row():
                    gr.Examples(
                        examples=EXAMPLE_QUERIES,
                        inputs=query_input,
                        label="💡 Example Questions"
                    )
            
            with gr.Column(scale=1):
                status_display = gr.Markdown(
                    value=get_system_status(),
                    label="System Status"
                )
                
                gr.Markdown("""
                ### 📊 Available Data
                - **Offices:** 10 locations
                - **Cities:** New York, Chicago, San Francisco, etc.
                - **Metrics:** Revenue, employees, opening year
                
                ### 💡 Query Types
                - **Revenue Analysis:** "Which office has highest revenue?"
                - **Employee Analysis:** "Which office has most employees?"
                - **Office Profiles:** "Tell me about Chicago office"
                - **Efficiency:** "Show me efficiency analysis"
                """)
                
                refresh_btn = gr.Button("🔄 Refresh Status", variant="secondary")
        
        # Event handlers
        submit_btn.click(
            process_user_query,
            inputs=[query_input, chatbot],
            outputs=[chatbot, query_input]
        )
        
        query_input.submit(
            process_user_query,
            inputs=[query_input, chatbot],
            outputs=[chatbot, query_input]
        )
        
        refresh_btn.click(
            lambda: get_system_status(),
            outputs=status_display
        )
    
    return app

if __name__ == "__main__":
    # Set up signal handling for graceful shutdown
    def signal_handler(signum, frame):
        print(f"\nShutting down...")
        if mcp_process:
            mcp_process.terminate()
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Create and launch the app
    app = create_interface()
    
    # Launch with appropriate settings for HF Spaces
    app.launch(
        server_name="0.0.0.0",
        server_port=int(os.environ.get("PORT", 7860)),
        share=False
    )