"""
DevCopilot Agent — MCP Client
Manages tool registration, discovery, and execution via
the Model Context Protocol (MCP) SDK.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Callable, Coroutine

from loguru import logger


@dataclass
class MCPTool:
    """Represents a single callable MCP tool."""

    name: str
    description: str
    parameters: dict[str, Any]          # JSON-Schema for input
    handler: Callable[..., Coroutine]   # async function
    category: str = "general"
    examples: list[str] = field(default_factory=list)

    def to_llm_schema(self) -> dict:
        """Serialise this tool to the schema expected by LLM tool-calling APIs."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.parameters,
        }


class MCPClient:
    """
    Lightweight MCP client that:
      1. Registers tools (local or remote via SSE/stdio).
      2. Dispatches tool calls from the LLM agent.
      3. Returns structured ToolResult objects.
    """

    def __init__(self) -> None:
        self._tools: dict[str, MCPTool] = {}
        self._call_history: list[dict] = []

    # ── Registration ────────────────────────────────────────────────────────

    def register(self, tool: MCPTool) -> None:
        self._tools[tool.name] = tool
        logger.info(f"[MCP] Registered tool: {tool.name} ({tool.category})")

    def register_many(self, tools: list[MCPTool]) -> None:
        for t in tools:
            self.register(t)

    # ── Discovery ───────────────────────────────────────────────────────────

    def list_tools(self) -> list[MCPTool]:
        return list(self._tools.values())

    def get_tool(self, name: str) -> MCPTool | None:
        return self._tools.get(name)

    def tools_for_llm(self) -> list[dict]:
        """Return all tool schemas in the format expected by Claude / OpenAI."""
        return [t.to_llm_schema() for t in self._tools.values()]

    # ── Execution ───────────────────────────────────────────────────────────

    async def call(self, tool_name: str, **kwargs: Any) -> dict:
        """
        Execute a tool by name and return a standardised result dict:
          { "tool": str, "success": bool, "result": Any, "error": str | None }
        """
        tool = self.get_tool(tool_name)
        if tool is None:
            return {
                "tool": tool_name,
                "success": False,
                "result": None,
                "error": f"Unknown tool: '{tool_name}'",
            }

        entry = {"tool": tool_name, "input": kwargs}
        try:
            logger.debug(f"[MCP] Calling {tool_name} with {json.dumps(kwargs, default=str)[:200]}")
            result = await tool.handler(**kwargs)
            entry["output"] = result
            record = {"tool": tool_name, "success": True, "result": result, "error": None}
        except Exception as exc:
            logger.error(f"[MCP] {tool_name} failed: {exc}")
            entry["error"] = str(exc)
            record = {"tool": tool_name, "success": False, "result": None, "error": str(exc)}

        self._call_history.append(entry)
        return record

    async def call_from_llm_response(self, tool_use_block: dict) -> dict:
        """
        Convenience method to dispatch a tool call that came directly
        from a Claude / OpenAI tool_use response block.
        """
        name = tool_use_block.get("name", "")
        inputs = tool_use_block.get("input", {})
        return await self.call(name, **inputs)

    # ── History ─────────────────────────────────────────────────────────────

    def history(self) -> list[dict]:
        return list(self._call_history)

    def clear_history(self) -> None:
        self._call_history.clear()

    # ── Utilities ───────────────────────────────────────────────────────────

    def summary(self) -> str:
        lines = [f"MCPClient — {len(self._tools)} tools registered"]
        for category in sorted({t.category for t in self._tools.values()}):
            tools = [t.name for t in self._tools.values() if t.category == category]
            lines.append(f"  [{category}] {', '.join(tools)}")
        return "\n".join(lines)
