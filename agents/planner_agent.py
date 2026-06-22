"""
DevCopilot Agent — Planner Agent
Decomposes complex multi-step developer tasks before passing to CodingAgent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from agents.coding_agent import AgentResult, CodingAgent


@dataclass
class Plan:
    original_request: str
    steps: list[str]
    reasoning: str = ""


class PlannerAgent:
    """
    Simple rule-based planner that decomposes developer tasks into steps.
    For complex tasks, chains multiple CodingAgent calls.
    """

    def __init__(self, coding_agent: "CodingAgent") -> None:
        self.agent = coding_agent

    async def run(self, request: str, session_id: str = "planner") -> "AgentResult":
        """Auto-detect if planning is needed and execute accordingly."""
        plan = self._make_plan(request)

        if len(plan.steps) <= 1:
            # Simple request — go directly to coding agent
            return await self.agent.run(request, session_id=session_id)

        logger.info(f"[PlannerAgent] {len(plan.steps)}-step plan for: {request[:60]!r}")

        # Execute steps sequentially, feeding context forward
        last_result = None
        for i, step in enumerate(plan.steps, 1):
            logger.info(f"[PlannerAgent] Step {i}/{len(plan.steps)}: {step}")
            step_msg = step if i == 1 else f"Previous context noted. Now: {step}"
            last_result = await self.agent.run(step_msg, session_id=f"{session_id}-step{i}")

        return last_result

    def _make_plan(self, request: str) -> Plan:
        req_lower = request.lower()

        # Repository analysis → multi-step
        if re.search(r"github\.com|analyze.+repo|explain.+repo", req_lower):
            repo_match = re.search(r"(https?://github\.com/[^\s]+|[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+)", request)
            repo = repo_match.group(1) if repo_match else request
            return Plan(
                original_request=request,
                steps=[
                    f"Analyze the GitHub repository {repo} — get its metadata, language, topics, and file tree",
                    f"Read the README of {repo} and explain what this project does",
                    f"Summarize the architecture and main components of {repo} based on the file structure",
                ],
                reasoning="Multi-step repo analysis: metadata → README → architecture",
            )

        # Generate docs + explain
        if re.search(r"generate.+readme|create.+documentation|write.+docs", req_lower):
            return Plan(
                original_request=request,
                steps=[request],
                reasoning="Single-step doc generation",
            )

        # Debug request
        if re.search(r"debug|traceback|error|exception|fix this", req_lower):
            return Plan(
                original_request=request,
                steps=[
                    request,
                    "Based on the above error analysis, search the web for the best solutions and provide a final recommendation",
                ],
                reasoning="Debug: analyze error → web search for solutions",
            )

        # Default: single step
        return Plan(original_request=request, steps=[request], reasoning="Simple single-step request")
