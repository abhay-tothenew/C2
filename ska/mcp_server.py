"""MCP server exposing search_knowledge, get_document_section and list_sources.

The caller's team is derived from their API key:
  * streamable-http: per request, from the X-API-Key / Authorization: Bearer header
  * stdio:           once at startup, from the KSA_API_KEY environment variable
No tool takes a team argument, so a question can never change who the caller is.

    python -m ska.mcp_server --transport stdio
    python -m ska.mcp_server --transport streamable-http --host 0.0.0.0 --port 8765
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

import uvicorn
from mcp.server.fastmcp import Context, FastMCP

from .auth import KeyStore, Principal, extract_api_key
from .config import Settings
from .service import KnowledgeService

logger = logging.getLogger("ska.mcp")
UNAUTHORIZED = {"error": "unauthorized", "message": "A valid API key is required."}


class _ApiKeyMiddleware:
    """Pure-ASGI guard: reject HTTP requests without a valid key before MCP sees them."""

    def __init__(self, app, service: KnowledgeService):
        self.app, self.service = app, service

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http":
            headers = {k.decode().lower(): v.decode() for k, v in scope["headers"]}
            if self.service.keystore.authenticate(extract_api_key(headers)) is None:
                self.service.log_unauthorized("mcp_http")
                body = json.dumps(UNAUTHORIZED).encode()
                await send({
                    "type": "http.response.start", "status": 401,
                    "headers": [(b"content-type", b"application/json"), (b"www-authenticate", b"Bearer")],
                })
                await send({"type": "http.response.body", "body": body})
                return
        await self.app(scope, receive, send)


def build_server(
    service: KnowledgeService,
    stdio_principal: Principal | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> FastMCP:
    mcp = FastMCP(
        "secure-knowledge-assistant",
        instructions=(
            "Search the company's internal documents. Results are limited to what the caller's "
            "team may see. Always cite the document and section from the result. If nothing is "
            "returned, say you don't know instead of guessing."
        ),
        host=host,
        port=port,
        stateless_http=True,
        json_response=True,
    )

    def principal_for(ctx: Context, tool: str) -> Principal | None:
        try:
            request = getattr(ctx.request_context, "request", None)
        except ValueError:  # no request context (stdio, or called outside a request)
            request = None
        if request is None:  # stdio
            principal = stdio_principal
        else:  # HTTP: authenticate every call, never trust a session
            principal = service.keystore.authenticate(extract_api_key(request.headers))
        if principal is None:
            service.log_unauthorized(tool)
        return principal

    @mcp.tool()
    def search_knowledge(query: str, ctx: Context, top_k: int = 5) -> dict:
        """Search company documents the caller is allowed to see. Returns the most relevant
        sections with document id, section, version, date and text, or a not-found message."""
        principal = principal_for(ctx, "search_knowledge")
        return service.search_knowledge(principal, query, top_k) if principal else UNAUTHORIZED

    @mcp.tool()
    def get_document_section(doc_id: str, section_id: str, ctx: Context, version: str | None = None) -> dict:
        """Fetch the full text of one section, e.g. doc_id='GEN-003', section_id='1'. Defaults to
        the latest active version; pass version to read an older one."""
        principal = principal_for(ctx, "get_document_section")
        return service.get_document_section(principal, doc_id, section_id, version) if principal else UNAUTHORIZED

    @mcp.tool()
    def list_sources(ctx: Context) -> dict:
        """List the documents (id, title, version, date, sections) the caller may access."""
        principal = principal_for(ctx, "list_sources")
        return service.list_sources(principal) if principal else UNAUTHORIZED

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    # stdout is the MCP protocol channel in stdio mode: log to stderr only.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr, format="%(asctime)s %(name)s %(message)s")
    service = KnowledgeService.from_settings(Settings.from_env())

    if args.transport == "stdio":
        principal = service.keystore.authenticate(os.environ.get("KSA_API_KEY"))
        if principal is None:
            service.log_unauthorized("mcp_stdio")
            sys.exit("KSA_API_KEY is missing or invalid. Generate keys with scripts/gen_keys.py.")
        build_server(service, stdio_principal=principal).run("stdio")
    else:
        if not len(service.keystore):
            sys.exit("No API keys configured. Run: python scripts/gen_keys.py")
        app = build_server(service, host=args.host, port=args.port).streamable_http_app()
        app.add_middleware(_ApiKeyMiddleware, service=service)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
