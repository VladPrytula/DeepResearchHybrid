from fastmcp import FastMCP
from pydantic import BaseModel, Field
from datetime import datetime
import os

from research import run_deep_research

# Create the MCP server
mcp = FastMCP("DeepResearchMCP")

class Report(BaseModel):
    report_markdown: str = Field(description="Full research report in Markdown")
    metadata: dict = Field(description="Research metadata")

class HealthResponse(BaseModel):
    status: str = Field(description="Health status")
    timestamp: str = Field(description="Health check timestamp")
    service: str = Field(description="Service name")

@mcp.tool()
async def deep_research(query: str, output_style: str = "summary") -> Report:
    """
    Multi-hop web research. Returns Markdown report.
    
    Args:
        query: Research question or topic
        output_style: 'summary' | 'detailed' | 'progress'
    
    Returns:
        Research report in Markdown format with metadata
    """
    try:
        md = await run_deep_research(query, output_style)
        return Report(
            report_markdown=md,
            metadata={
                "query": query,
                "output_style": output_style,
                "timestamp": datetime.now().isoformat(),
                "server": "deep-research-mcp",
                "pod_name": os.getenv("HOSTNAME", "unknown")
            }
        )
    except Exception as e:
        error_report = f"""# Research Error

**Query:** {query}
**Error:** {str(e)}
**Timestamp:** {datetime.now().isoformat()}

This error might be due to:
- Missing API keys (OPENAI_API_KEY)
- Network connectivity issues
- Invalid query format

Please check the server logs for more details."""

        return Report(
            report_markdown=error_report,
            metadata={
                "query": query,
                "output_style": output_style,
                "timestamp": datetime.now().isoformat(),
                "server": "deep-research-mcp",
                "pod_name": os.getenv("HOSTNAME", "unknown"),
                "error": str(e)
            }
        )

@mcp.tool()
async def health_check() -> HealthResponse:
    """Health check endpoint for Kubernetes probes"""
    return HealthResponse(
        status="healthy",
        timestamp=datetime.now().isoformat(),
        service="deep-research-mcp"
    )

if __name__ == "__main__":
    # Debug startup information
    try:
        from debug_startup import check_environment, check_imports
        check_environment()
        check_imports()
    except Exception as e:
        print(f"Debug check failed: {e}")
    
    # Check if running under mcpo (proxy) or standalone
    transport_mode = os.getenv("MCP_TRANSPORT", "auto")
    
    if transport_mode == "stdio" or (transport_mode == "auto" and "mcpo" in " ".join(os.environ.get("_", "").split())):
        print("🔬 Starting DeepResearch MCP Server in stdio mode (for proxy)")
        mcp.run(transport="stdio") 
    else:
        port = int(os.getenv("PORT", "8080"))
        print(f"🔬 Starting DeepResearch MCP Server in HTTP mode on port {port}")
        mcp.run(transport="streamable-http", host="0.0.0.0", port=port)