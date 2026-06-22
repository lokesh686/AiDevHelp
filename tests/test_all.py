"""
DevCopilot Agent — Test Suite
Tests for tools, agents, and API endpoints.
No API key required for unit tests.
"""

from __future__ import annotations

import json
import pytest


# ── Code Analyzer Tests ───────────────────────────────────────────────────────

class TestCodeAnalyzer:
    @pytest.mark.asyncio
    async def test_valid_python(self):
        from tools.code_analyzer import analyze_code
        result = await analyze_code("def hello(name: str):\n    return f'Hello, {name}!'", language="python")
        assert result["language"] == "python"
        assert result["metrics"]["syntax_valid"] is True
        assert result["metrics"]["functions"] == 1

    @pytest.mark.asyncio
    async def test_syntax_error(self):
        from tools.code_analyzer import analyze_code
        result = await analyze_code("def broken(\n    pass", language="python")
        assert result.get("syntax_valid") is False or any(
            f["severity"] == "error" for f in result.get("findings", [])
        )

    @pytest.mark.asyncio
    async def test_explain_error(self):
        from tools.code_analyzer import explain_error
        result = await explain_error("AttributeError: 'NoneType' object has no attribute 'split'\n  File 'main.py', line 12")
        assert result["error_type"] == "AttributeError"
        assert result["line_number"] == 12
        assert len(result["suggestions"]) > 0

    @pytest.mark.asyncio
    async def test_extract_deps(self):
        from tools.code_analyzer import extract_dependencies
        code = "import os\nimport httpx\nfrom pathlib import Path\nfrom .utils import helper"
        result = await extract_dependencies(code, language="python")
        assert "httpx" in result["dependencies"]["third_party"]
        assert "os" in result["dependencies"]["stdlib"]
        assert "pathlib" in result["dependencies"]["stdlib"]

    @pytest.mark.asyncio
    async def test_complexity_warning(self):
        code = "\n".join(
            ["def complex_func(x):"]
            + [f"    if x == {i}:\n        return {i}" for i in range(20)]
        )
        from tools.code_analyzer import analyze_code
        result = await analyze_code(code, language="python")
        warnings = [f for f in result["findings"] if "complexity" in f["message"].lower()]
        assert len(warnings) > 0


# ── Doc Generator Tests ───────────────────────────────────────────────────────

class TestDocGenerator:
    @pytest.mark.asyncio
    async def test_readme_generation(self):
        from tools.doc_generator import generate_readme
        result = await generate_readme(
            project_name="TestProject",
            description="A test project",
            tech_stack=["Python", "FastAPI"],
            features=["Feature A", "Feature B"],
        )
        assert "TestProject" in result["readme"]
        assert "FastAPI" in result["readme"]
        assert result["word_count"] > 50

    @pytest.mark.asyncio
    async def test_docstring_generation(self):
        from tools.doc_generator import generate_docstrings
        code = "def add(a, b):\n    return a + b\n\ndef subtract(a, b):\n    return a - b\n"
        result = await generate_docstrings(code, style="google")
        assert result["undocumented_count"] == 2
        assert any(s["name"] == "add" for s in result["stubs"])

    @pytest.mark.asyncio
    async def test_changelog_categorisation(self):
        from tools.doc_generator import generate_changelog
        commits = [
            {"sha": "abc1234", "message": "feat: add user auth", "author": "Alice", "date": "2024-01-01"},
            {"sha": "def5678", "message": "fix: correct null pointer", "author": "Bob", "date": "2024-01-02"},
            {"sha": "ghi9012", "message": "docs: update README", "author": "Carol", "date": "2024-01-03"},
        ]
        result = await generate_changelog(commits)
        assert result["categorized"]["feat"] == 1
        assert result["categorized"]["fix"] == 1
        assert result["categorized"]["docs"] == 1
        assert "Features" in result["changelog"]


# ── Memory Tests ──────────────────────────────────────────────────────────────

class TestMemory:
    @pytest.mark.asyncio
    async def test_inmemory_store(self):
        from memory.vector_store import InMemoryStore, MemoryEntry
        store = InMemoryStore()
        entry = MemoryEntry.from_text("Python async/await tutorial", entry_type="research")
        await store.add(entry)
        assert await store.count() == 1
        results = await store.search("async python", k=3)
        assert len(results) == 1
        assert "async" in results[0].content.lower()

    @pytest.mark.asyncio
    async def test_inmemory_delete(self):
        from memory.vector_store import InMemoryStore, MemoryEntry
        store = InMemoryStore()
        e = MemoryEntry.from_text("to delete")
        await store.add(e)
        assert await store.count() == 1
        await store.delete(e.id)
        assert await store.count() == 0


# ── MCP Client Tests ──────────────────────────────────────────────────────────

class TestMCPClient:
    @pytest.mark.asyncio
    async def test_tool_registration(self):
        from mcp import MCPClient, MCPTool

        async def dummy(**kwargs):
            return {"ok": True}

        client = MCPClient()
        tool = MCPTool(name="test_tool", description="A test tool", parameters={"type": "object", "properties": {}, "required": []}, handler=dummy)
        client.register(tool)
        assert client.get_tool("test_tool") is not None
        assert len(client.list_tools()) == 1

    @pytest.mark.asyncio
    async def test_tool_execution(self):
        from mcp import MCPClient, MCPTool

        async def echo(message: str = ""):
            return {"echo": message}

        client = MCPClient()
        client.register(MCPTool(name="echo", description="Echo tool", parameters={"type": "object", "properties": {"message": {"type": "string"}}, "required": []}, handler=echo))
        result = await client.call("echo", message="hello")
        assert result["success"] is True
        assert result["result"]["echo"] == "hello"

    @pytest.mark.asyncio
    async def test_unknown_tool(self):
        from mcp import MCPClient
        client = MCPClient()
        result = await client.call("nonexistent_tool")
        assert result["success"] is False
        assert "Unknown tool" in result["error"]

    @pytest.mark.asyncio
    async def test_all_tools_load(self):
        """Verify all 13 tools can be registered without errors."""
        from mcp import MCPClient
        from tools import ALL_TOOLS
        client = MCPClient()
        client.register_many(ALL_TOOLS)
        assert len(client.list_tools()) == len(ALL_TOOLS)
        assert len(ALL_TOOLS) >= 10


# ── Integration tests (require running API) ───────────────────────────────────

@pytest.mark.integration
class TestAPIEndpoints:
    """Requires a running API server. Run with: pytest -m integration"""

    def test_health(self):
        import httpx
        r = httpx.get("http://localhost:8000/api/health", timeout=5)
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_tools_list(self):
        import httpx
        r = httpx.get("http://localhost:8000/api/tools", timeout=5)
        assert r.status_code == 200
        assert r.json()["count"] > 0

    def test_code_analysis_endpoint(self):
        import httpx
        r = httpx.post("http://localhost:8000/api/analyze/code", json={"code": "def hello():\n    print('hi')", "language": "python"}, timeout=30)
        assert r.status_code == 200
        result = r.json()
        assert result["metrics"]["functions"] == 1
