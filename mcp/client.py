"""
DevCopilot Agent — MCP Client
Manages tool registration, discovery, and execution via
the Model Context Protocol (MCP) SDK.
"""

from __future__ import annotations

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
            "input_schema": self.parameters,   # Anthropic / Gemini style
        }

    def to_gemini_schema(self) -> dict:
        """
        Convert to Gemini function declaration format.
        Gemini only accepts: STRING, NUMBER, INTEGER, BOOLEAN, OBJECT, ARRAY.
        Arrays must have an 'items' field with a primitive type.
        We simplify complex/nested types to STRING with an updated description.
        """
        _VALID_GEMINI_TYPES = {"string", "number", "integer", "boolean", "object", "array"}

        props = self.parameters.get("properties", {})
        required = self.parameters.get("required", [])

        gemini_props = {}
        for pname, pval in props.items():
            raw_type = pval.get("type", "string").lower()
            desc = pval.get("description", "")

            if raw_type == "array":
                items = pval.get("items", {})
                item_type = items.get("type", "string").lower() if isinstance(items, dict) else "string"
                if item_type in ("object", "array") or item_type not in _VALID_GEMINI_TYPES:
                    # Complex array (array of objects) → serialize as a JSON string
                    gemini_props[pname] = {
                        "type": "string",
                        "description": f"{desc} (Pass as a JSON-encoded string array or JSON array)".strip(),
                    }
                else:
                    # Simple array of primitives
                    gemini_props[pname] = {
                        "type": "array",
                        "description": desc,
                        "items": {"type": item_type},
                    }
            elif raw_type == "object":
                # Nested object → serialize as JSON string
                gemini_props[pname] = {
                    "type": "string",
                    "description": f"{desc} (Pass as a JSON-encoded object)".strip(),
                }
            elif raw_type in _VALID_GEMINI_TYPES:
                gemini_props[pname] = {"type": raw_type, "description": desc}
            else:
                gemini_props[pname] = {"type": "string", "description": desc}

        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": gemini_props,
                "required": required,
            },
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

    def tools_for_gemini(self) -> list[dict]:
        """Return all tool schemas in the Gemini function declaration format."""
        return [t.to_gemini_schema() for t in self._tools.values()]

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
        from a Claude / OpenAI / Gemini tool_use response block.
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
