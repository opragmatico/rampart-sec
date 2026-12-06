"""The REST API (FastAPI) over the guarded agent, and the tools over MCP."""

from .app import create_app

__all__ = ["create_app"]
