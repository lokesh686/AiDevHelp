"""
DevCopilot Agent — Coding Agent
The primary agent that drives tool-augmented conversations.
Implements the ReAct loop: Reason → Act (tool call) → Observe → repeat.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import anthropic
from loguru import logger

from config import get_settings
from mcp import MCPClient
from memory.vector_store import MemoryEntry, MemoryStore

settings = get_settings()

SYSTEM_PROMPT = """You are DevCopilot, an expert AI developer assistant.

You have access to powerful tools for:
  • Analysing GitHub repositories
  • Reviewing and debugging code
  • Generating documentation (README, docstrings, changelogs)
  • Searching the web for solutions and research

## Guidelines
- Always use tools to gather information before answering — don't guess.
- When analysing a repository, start with `github_analyze_repo` to understand the structure.
- For debugging, use `explain_error` and then `analyze_code` for context.
- When generating documentation, read relevant source files first.
- For research questions, search the web and summarise the key findings.
- Be concise and developer-focused in your responses.
- Format code with proper markdown code blocks specifying the language.
- If a task requires multiple steps, work through them systematically.

## Output Format
- Lead with the most important information.
- Use bullet points for lists of items or findings.
- Use headers (## / ###) to structure long responses.
- Always end with actionable next steps when relevant.
"""


@dataclass
class Message:
    role: str   # user | assistant
    content: str | list[dict]


@dataclass
class AgentResult:
    response: str
    tool_calls: list[dict] = field(default_factory=list)
    tokens_used: int = 0
    iterations: int = 0


class CodingAgent:
    """
    Agentic loop powered by Claude + MCP tools.
    Maintains conversation history and integrates with vector memory.
    """

    def __init__(self, mcp_client: MCPClient, memory: MemoryStore | None = None) -> None:
        self.mcp = mcp_client
        self.memory = memory
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self._history: list[dict] = []

    # ── Public interface ──────────────────────────────────────────────────────

    async def run(self, user_message: str, session_id: str = "default") -> AgentResult:
        """
        Run the agent on a user message and return the final response.
        Handles the full ReAct loop internally.
        """
        logger.info(f"[CodingAgent] Processing: {user_message[:80]!r}")

        # Optionally inject relevant memories
        memory_context = await self._recall(user_message) if self.memory else ""

        # Build user content with optional memory context
        content = user_message
        if memory_context:
            content = f"[Relevant context from memory]\n{memory_context}\n\n---\n\n{user_message}"

        self._history.append({"role": "user", "content": content})

        result = await self._agent_loop()

        # Store this interaction in memory
        if self.memory:
            await self.memory.add(MemoryEntry.from_text(
                f"Q: {user_message}\nA: {result.response}",
                entry_type="conversation",
                session_id=session_id,
            ))

        return result

    def reset(self) -> None:
        """Clear conversation history (start a new session)."""
        self._history.clear()

    # ── Internal agent loop ───────────────────────────────────────────────────

    async def _agent_loop(self) -> AgentResult:
        tools = self.mcp.tools_for_llm()
        tool_calls_made: list[dict] = []
        total_tokens = 0
        iteration = 0

        while iteration < settings.agent_max_iterations:
            iteration += 1
            logger.debug(f"[CodingAgent] Iteration {iteration}")

            response = self._client.messages.create(
                model=settings.get_llm_model(),
                max_tokens=settings.max_tokens,
                system=SYSTEM_PROMPT,
                tools=tools,
                messages=self._history,
            )

            total_tokens += response.usage.input_tokens + response.usage.output_tokens

            # Check for tool use
            has_tool_use = any(b.type == "tool_use" for b in response.content)

            # Append assistant message to history
            self._history.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn" or not has_tool_use:
                # Extract final text response
                text = " ".join(
                    b.text for b in response.content if hasattr(b, "text") and b.text
                ).strip()
                return AgentResult(
                    response=text,
                    tool_calls=tool_calls_made,
                    tokens_used=total_tokens,
                    iterations=iteration,
                )

            # Execute all tool calls
            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue

                logger.info(f"[CodingAgent] Tool call: {block.name}")
                tool_calls_made.append({"name": block.name, "input": block.input})

                call_result = await self.mcp.call(block.name, **block.input)

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": json.dumps(call_result.get("result", call_result), default=str),
                })

            self._history.append({"role": "user", "content": tool_results})

        # Max iterations reached
        return AgentResult(
            response="I reached the maximum number of reasoning steps. Please rephrase your request.",
            tool_calls=tool_calls_made,
            tokens_used=total_tokens,
            iterations=iteration,
        )

    # ── Memory helpers ────────────────────────────────────────────────────────

    async def _recall(self, query: str, k: int = 3) -> str:
        if not self.memory:
            return ""
        entries = await self.memory.search(query, k=k)
        if not entries:
            return ""
        snippets = [f"- {e.content[:200]}" for e in entries]
        return "\n".join(snippets)
