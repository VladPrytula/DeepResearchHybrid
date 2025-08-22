FROM python:3.13-slim

WORKDIR /app

# Install system dependencies and uv
RUN apt-get update && apt-get install -y \
    gcc \
    g++ \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && curl -LsSf https://astral.sh/uv/install.sh | sh \
    && mv /root/.local/bin/uv /usr/local/bin/

# Copy project configuration
COPY pyproject.toml ./

# Create lock file and install dependencies
RUN uv lock && uv sync --frozen --no-dev

# Copy application code
COPY . .

# Expose the MCP server port
EXPOSE 8080

# Install mcpo (MCP proxy) for OpenWebUI compatibility  
RUN uv tool install mcpo

# Add uv tools to PATH
ENV PATH="/root/.local/bin:$PATH"

# Set MCP transport mode for proxy
ENV MCP_TRANSPORT=stdio

# Run the DeepResearch MCP server through mcpo proxy using stdio
CMD ["mcpo", "--port", "8080", "--", "uv", "run", "python", "server.py"]

# Health check for mcpo proxy (check proxy endpoint, not MCP server)
HEALTHCHECK --interval=30s --timeout=10s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:8080/openapi.json || exit 1