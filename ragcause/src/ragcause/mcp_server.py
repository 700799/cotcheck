"""Serve a fixed set of documents as an MCP search tool, over stdio.

    python -m ragcause.mcp_server --docs docs.json

The tool returns the same documents whatever the query. That is deliberate.
ragcause holds retrieval fixed and changes what comes back, so the test is
about what the model does with its sources, not about search quality.

Needs the ``mcp`` package (``pip install "ragcause[mcp]"``). Works with
both the 1.x and the 2.x SDK.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any, List, Optional, Sequence

from .prompts import render_sources
from .types import Doc

NEEDS_MCP = 'the MCP channel needs the "mcp" package: pip install "ragcause[mcp]"'

try:
    from mcp.server.mcpserver import MCPServer as _Server  # mcp 2.x
except ImportError:
    try:
        from mcp.server.fastmcp import FastMCP as _Server  # mcp 1.x
    except ImportError as exc:
        raise ImportError(NEEDS_MCP) from exc

#: Name of the one tool the server offers.
SEARCH_TOOL = "search"

#: Added to the result of every search after the first. Without it a model
#: that dislikes what it found keeps rephrasing the query, and each try costs
#: a model call for the same documents.
REPEAT_NOTE = "(Searching again returns the same results. These are all the sources there are.)"


def load_docs(path: str) -> List[Doc]:
    """Read documents from a JSON file holding a list of strings or objects."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if isinstance(data, dict):
        data = data.get("docs")
    if not isinstance(data, list):
        raise ValueError(f"{path} must hold a JSON list of documents")
    return [Doc.coerce(value, index) for index, value in enumerate(data)]


def build_server(docs: Sequence[Doc], log_path: Optional[str] = None, name: str = "ragcause-search") -> Any:
    """An MCP server with one ``search`` tool that returns ``docs`` as numbered sources."""
    server = _Server(name)
    # The 1.x SDK logs every request at INFO. Keep stderr for real problems.
    logging.getLogger("mcp").setLevel(logging.WARNING)
    text = render_sources(docs)
    returned = [doc.id for doc in docs]
    calls = 0

    @server.tool(name=SEARCH_TOOL)
    def search(query: str) -> str:
        """Search the knowledge base. Returns the numbered sources found for the query."""
        nonlocal calls
        calls += 1
        if log_path:
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"query": query, "returned": returned}, ensure_ascii=False) + "\n")
        return text if calls == 1 else f"{text}\n\n{REPEAT_NOTE}"

    return server


def serve(docs_path: str, log_path: Optional[str] = None) -> None:
    """Load the documents and serve them over stdio until the client disconnects."""
    build_server(load_docs(docs_path), log_path).run()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ragcause.mcp_server",
        description="Serve a file of documents as an MCP search tool, over stdio.",
    )
    parser.add_argument("--docs", required=True, help="JSON file holding a list of documents")
    parser.add_argument("--log", help="append each search call to this file (JSON Lines)")
    args = parser.parse_args(argv)
    serve(args.docs, args.log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
