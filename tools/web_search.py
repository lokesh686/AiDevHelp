"""
DevCopilot Agent — Web Search Tool
Free web search using DuckDuckGo + URL fetcher + Stack Overflow API.
No API keys required.
"""

from __future__ import annotations

import re
from typing import Any

import httpx
from loguru import logger
from mcp import MCPTool

try:
    from duckduckgo_search import DDGS
    DDGS_AVAILABLE = True
except ImportError:
    DDGS_AVAILABLE = False


async def web_search(query: str, max_results: int = 5) -> dict[str, Any]:
    """Search the web using DuckDuckGo (no API key required)."""
    if not DDGS_AVAILABLE:
        return {"error": "duckduckgo-search not installed. Run: pip install duckduckgo-search"}

    try:
        results = []
        with DDGS() as ddgs:
            for r in ddgs.text(query, max_results=max_results):
                results.append({
                    "title": r.get("title", ""),
                    "url": r.get("href", ""),
                    "snippet": r.get("body", "")[:400],
                })
        logger.info(f"[WebSearch] '{query}' → {len(results)} results")
        return {"query": query, "results": results, "count": len(results)}
    except Exception as e:
        logger.error(f"[WebSearch] Error: {e}")
        return {"query": query, "results": [], "error": str(e)}


async def fetch_url(url: str, max_chars: int = 6000) -> dict[str, Any]:
    """Fetch and extract readable text content from any URL."""
    try:
        async with httpx.AsyncClient(timeout=15, follow_redirects=True) as client:
            headers = {"User-Agent": "Mozilla/5.0 (DevCopilot Agent)"}
            r = await client.get(url, headers=headers)
            r.raise_for_status()
            html = r.text

        # Try BeautifulSoup for clean extraction
        try:
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(html, "html.parser")
            for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
                tag.decompose()
            text = soup.get_text(separator="\n", strip=True)
        except ImportError:
            # Fallback: simple regex HTML stripper
            text = re.sub(r"<[^>]+>", " ", html)
            text = re.sub(r"\s+", " ", text).strip()

        text = text[:max_chars]
        return {
            "url": url,
            "content": text,
            "length": len(text),
            "truncated": len(text) >= max_chars,
        }
    except Exception as e:
        logger.error(f"[FetchURL] Error fetching {url}: {e}")
        return {"url": url, "content": "", "error": str(e)}


async def search_stackoverflow(query: str, max_results: int = 5) -> dict[str, Any]:
    """Search Stack Overflow for questions related to a programming query."""
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            r = await client.get(
                "https://api.stackexchange.com/2.3/search/advanced",
                params={
                    "order": "desc",
                    "sort": "relevance",
                    "q": query,
                    "site": "stackoverflow",
                    "pagesize": max_results,
                    "filter": "withbody",
                },
            )
            r.raise_for_status()
            data = r.json()

        items = data.get("items", [])
        results = [
            {
                "question_id": item["question_id"],
                "title": item["title"],
                "score": item["score"],
                "is_answered": item["is_answered"],
                "answer_count": item["answer_count"],
                "tags": item.get("tags", []),
                "link": item["link"],
                "excerpt": re.sub(r"<[^>]+>", " ", item.get("body", ""))[:300].strip(),
            }
            for item in items
        ]
        logger.info(f"[StackOverflow] '{query}' → {len(results)} results")
        return {"query": query, "results": results, "count": len(results)}
    except Exception as e:
        logger.error(f"[StackOverflow] Error: {e}")
        return {"query": query, "results": [], "error": str(e)}


# ── MCP Tool definitions ──────────────────────────────────────────────────────

WEB_SEARCH_TOOLS: list[MCPTool] = [
    MCPTool(
        name="web_search",
        description="Search the web using DuckDuckGo (completely free, no API key needed). Use this to find documentation, tutorials, or solutions to problems.",
        parameters={"type": "object", "properties": {"query": {"type": "string", "description": "Search query"}, "max_results": {"type": "integer", "description": "Number of results (1-10)"}}, "required": ["query"]},
        handler=web_search,
        category="search",
        examples=["Search for Python async/await best practices", "Find FastAPI documentation"],
    ),
    MCPTool(
        name="fetch_url",
        description="Fetch and extract plain text content from any URL. Use to read documentation pages, blog posts, or GitHub READMEs.",
        parameters={"type": "object", "properties": {"url": {"type": "string", "description": "URL to fetch"}, "max_chars": {"type": "integer", "description": "Max characters to return"}}, "required": ["url"]},
        handler=fetch_url,
        category="search",
    ),
    MCPTool(
        name="search_stackoverflow",
        description="Search Stack Overflow for developer questions and answers. Returns scored, curated results with answer counts.",
        parameters={"type": "object", "properties": {"query": {"type": "string", "description": "Programming question or error message"}, "max_results": {"type": "integer"}}, "required": ["query"]},
        handler=search_stackoverflow,
        category="search",
    ),
]
