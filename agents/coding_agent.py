"""
DevCopilot Agent — Coding Agent (Gemini-powered)
The primary agent that drives tool-augmented conversations.
Implements the ReAct loop: Reason → Act (tool call) → Observe → repeat.

Uses Google Gemini by default (free API key at https://aistudio.google.com/apikey).
Falls back to OpenAI or Anthropic based on LLM_PROVIDER setting.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any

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
    Agentic loop powered by Google Gemini (or OpenAI/Anthropic) + MCP tools.
    Maintains conversation history and integrates with vector memory.
    """

    def __init__(self, mcp_client: MCPClient, memory: MemoryStore | None = None) -> None:
        self.mcp = mcp_client
        self.memory = memory
        self._history: list[dict] = []
        self._provider = settings.llm_provider

    # ── Public interface ──────────────────────────────────────────────────────

    async def run(self, user_message: str, session_id: str = "default") -> AgentResult:
        """Run the agent on a user message and return the final response."""
        logger.info(f"[CodingAgent] Processing: {user_message[:80]!r} (provider={self._provider})")

        memory_context = await self._recall(user_message) if self.memory else ""
        content = user_message
        if memory_context:
            content = f"[Relevant context from memory]\n{memory_context}\n\n---\n\n{user_message}"

        self._history.append({"role": "user", "content": content})

        # Retry with back-off for rate-limit (429) errors
        max_retries = 3
        for attempt in range(max_retries):
            try:
                if self._provider == "gemini":
                    result = await self._agent_loop_gemini()
                elif self._provider == "openai":
                    result = await self._agent_loop_openai()
                else:
                    result = await self._agent_loop_anthropic()
                break  # success
            except Exception as exc:
                err_str = str(exc)
                is_rate_limit = "429" in err_str or "quota" in err_str.lower() or "rate" in err_str.lower()
                if is_rate_limit and attempt < max_retries - 1:
                    wait = 30 * (attempt + 1)  # 30s, 60s
                    logger.warning(f"[CodingAgent] Rate limited (429). Retrying in {wait}s (attempt {attempt+1}/{max_retries})")
                    # Pop the last user message so it doesn't duplicate on retry
                    if self._history and self._history[-1]["role"] == "user":
                        self._history.pop()
                    await asyncio.sleep(wait)
                    self._history.append({"role": "user", "content": content})
                    continue
                if is_rate_limit:
                    # Final attempt still rate-limited → friendly message instead of 500
                    logger.warning(f"[CodingAgent] Quota exceeded after {max_retries} attempts.")
                    result = AgentResult(
                        response=(
                            "⚠️ **Gemini API quota exceeded.** The free tier has limited requests per minute/day.\n\n"
                            "**Options:**\n"
                            "- Wait 1–2 minutes and try again\n"
                            "- Get a paid Gemini API key at [aistudio.google.com](https://aistudio.google.com/apikey)\n"
                            "- Use a different provider: set `LLM_PROVIDER=openai` or `LLM_PROVIDER=anthropic` in `.env`"
                        ),
                        tool_calls=[],
                        tokens_used=0,
                        iterations=0,
                    )
                    break
                raise  # re-raise for non-rate-limit errors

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

    # ── Gemini Loop ───────────────────────────────────────────────────────────

    async def _agent_loop_gemini(self) -> AgentResult:
        import google.generativeai as genai

        genai.configure(api_key=settings.gemini_api_key)

        # Build Gemini tools using the stable dict-based format
        # Each tool schema from mcp.tools_for_gemini() is already a function declaration dict
        tool_schemas = self.mcp.tools_for_gemini()
        # Convert type strings to lowercase as Gemini dict API expects lowercase
        def _clean_schema(schema: dict) -> dict:
            """Recursively lowercase 'type' values in a schema dict."""
            out = {}
            for k, v in schema.items():
                if k == "type" and isinstance(v, str):
                    out[k] = v.lower()
                elif isinstance(v, dict):
                    out[k] = _clean_schema(v)
                elif isinstance(v, list):
                    out[k] = [_clean_schema(i) if isinstance(i, dict) else i for i in v]
                else:
                    out[k] = v
            return out

        function_declarations = [_clean_schema(s) for s in tool_schemas]
        gemini_tools = [{"function_declarations": function_declarations}] if function_declarations else []

        model = genai.GenerativeModel(
            model_name=settings.get_llm_model(),
            system_instruction=SYSTEM_PROMPT,
            tools=gemini_tools,
        )

        tool_calls_made: list[dict] = []
        total_tokens = 0
        iteration = 0

        # Convert prior history to Gemini format (skip the last user message — sent via chat)
        gemini_history = []
        for msg in self._history[:-1]:
            role = "user" if msg["role"] == "user" else "model"
            content = msg["content"]
            if isinstance(content, str):
                gemini_history.append({"role": role, "parts": [{"text": content}]})

        chat = model.start_chat(history=gemini_history)
        current_message = self._history[-1]["content"]

        while iteration < settings.agent_max_iterations:
            iteration += 1
            logger.debug(f"[CodingAgent:Gemini] Iteration {iteration}")

            response = chat.send_message(current_message)
            candidate = response.candidates[0]

            if hasattr(response, "usage_metadata") and response.usage_metadata:
                total_tokens += getattr(response.usage_metadata, "total_token_count", 0)

            # Collect function calls and text from all parts
            function_calls = []
            final_text = ""
            for part in candidate.content.parts:
                if hasattr(part, "function_call") and part.function_call.name:
                    function_calls.append(part.function_call)
                if hasattr(part, "text") and part.text:
                    final_text += part.text

            if not function_calls:
                self._history.append({"role": "assistant", "content": final_text})
                return AgentResult(
                    response=final_text,
                    tool_calls=tool_calls_made,
                    tokens_used=total_tokens,
                    iterations=iteration,
                )

            # Execute all tool calls and collect responses
            tool_response_parts = []
            for fc in function_calls:
                name = fc.name
                args = dict(fc.args)
                logger.info(f"[CodingAgent:Gemini] Tool call: {name}({list(args.keys())})")
                tool_calls_made.append({"name": name, "input": args})
                call_result = await self.mcp.call(name, **args)
                result_data = call_result.get("result", call_result)
                result_str = json.dumps(result_data, default=str)
                tool_response_parts.append(
                    genai.protos.Part(
                        function_response=genai.protos.FunctionResponse(
                            name=name,
                            response={"result": result_str},
                        )
                    )
                )

            # Feed tool results back into the conversation
            current_message = tool_response_parts

        return AgentResult(
            response="I reached the maximum number of reasoning steps. Please rephrase your request.",
            tool_calls=tool_calls_made,
            tokens_used=total_tokens,
            iterations=iteration,
        )

    # ── OpenAI Loop ───────────────────────────────────────────────────────────

    async def _agent_loop_openai(self) -> AgentResult:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=settings.openai_api_key)
        tools = [
            {
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            }
            for t in self.mcp.list_tools()
        ]
        messages = [{"role": "system", "content": SYSTEM_PROMPT}] + self._history
        tool_calls_made: list[dict] = []
        total_tokens = 0

        for iteration in range(1, settings.agent_max_iterations + 1):
            response = await client.chat.completions.create(
                model=settings.get_llm_model(),
                messages=messages,
                tools=tools or None,
                max_tokens=settings.max_tokens,
            )
            msg = response.choices[0].message
            total_tokens += response.usage.total_tokens if response.usage else 0
            messages.append(msg.model_dump())

            if not msg.tool_calls:
                self._history.append({"role": "assistant", "content": msg.content or ""})
                return AgentResult(response=msg.content or "", tool_calls=tool_calls_made, tokens_used=total_tokens, iterations=iteration)

            for tc in msg.tool_calls:
                name = tc.function.name
                args = json.loads(tc.function.arguments)
                tool_calls_made.append({"name": name, "input": args})
                result = await self.mcp.call(name, **args)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps(result.get("result", result), default=str)})

        return AgentResult(response="Max iterations reached.", tool_calls=tool_calls_made, tokens_used=total_tokens, iterations=settings.agent_max_iterations)

    # ── Anthropic Loop ────────────────────────────────────────────────────────

    async def _agent_loop_anthropic(self) -> AgentResult:
        import anthropic

        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        tools = self.mcp.tools_for_llm()
        tool_calls_made: list[dict] = []
        total_tokens = 0
        iteration = 0

        while iteration < settings.agent_max_iterations:
            iteration += 1
            response = client.messages.create(
                model=settings.get_llm_model(),
                max_tokens=settings.max_tokens,
                system=SYSTEM_PROMPT,
                tools=tools,
                messages=self._history,
            )
            total_tokens += response.usage.input_tokens + response.usage.output_tokens
            has_tool_use = any(b.type == "tool_use" for b in response.content)
            self._history.append({"role": "assistant", "content": response.content})

            if response.stop_reason == "end_turn" or not has_tool_use:
                text = " ".join(b.text for b in response.content if hasattr(b, "text") and b.text).strip()
                return AgentResult(response=text, tool_calls=tool_calls_made, tokens_used=total_tokens, iterations=iteration)

            tool_results = []
            for block in response.content:
                if block.type != "tool_use":
                    continue
                tool_calls_made.append({"name": block.name, "input": block.input})
                call_result = await self.mcp.call(block.name, **block.input)
                tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(call_result.get("result", call_result), default=str)})

            self._history.append({"role": "user", "content": tool_results})

        return AgentResult(response="Max iterations reached.", tool_calls=tool_calls_made, tokens_used=total_tokens, iterations=iteration)

    # ── Memory helpers ────────────────────────────────────────────────────────

    async def _recall(self, query: str, k: int = 3) -> str:
        if not self.memory:
            return ""
        entries = await self.memory.search(query, k=k)
        if not entries:
            return ""
        return "\n".join(f"- {e.content[:200]}" for e in entries)
