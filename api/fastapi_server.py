"""
DevCopilot Agent — FastAPI Server
REST + WebSocket endpoints for the agent.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from loguru import logger
from pydantic import BaseModel, Field

from agents import CodingAgent, PlannerAgent
from config import get_settings
from mcp import MCPClient
from memory.vector_store import create_memory_store
from tools import ALL_TOOLS

settings = get_settings()

# ── Application state ─────────────────────────────────────────────────────────

mcp_client: MCPClient | None = None
memory_store = None
sessions: dict[str, CodingAgent] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global mcp_client, memory_store
    logger.info("[API] Starting DevCopilot Agent")

    mcp_client = MCPClient()
    mcp_client.register_many(ALL_TOOLS)
    logger.info(mcp_client.summary())

    memory_store = create_memory_store(settings.vector_store)
    logger.info(f"[API] Memory store: {settings.vector_store} ({await memory_store.count()} entries)")

    # Validate LLM key
    if settings.llm_provider == "gemini" and not settings.gemini_api_key:
        logger.warning("[API] ⚠️  GEMINI_API_KEY not set! Agent will fail on LLM calls.")
    elif settings.llm_provider == "openai" and not settings.openai_api_key:
        logger.warning("[API] ⚠️  OPENAI_API_KEY not set!")
    elif settings.llm_provider == "anthropic" and not settings.anthropic_api_key:
        logger.warning("[API] ⚠️  ANTHROPIC_API_KEY not set!")

    yield
    logger.info("[API] Shutdown complete")


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="DevCopilot Agent API",
    description="MCP-powered AI developer assistant",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / Response models ─────────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., description="User's message or question")
    session_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    reset_session: bool = Field(False, description="Clear conversation history before responding")


class ChatResponse(BaseModel):
    session_id: str
    response: str
    tool_calls: list[dict] = []
    tokens_used: int = 0
    iterations: int = 0


class RepoAnalysisRequest(BaseModel):
    repo_url: str
    analysis_type: str = "full"


class CodeAnalysisRequest(BaseModel):
    code: str
    language: str = ""
    filename: str = ""


class ReadmeRequest(BaseModel):
    project_name: str
    description: str
    repo_url: str = ""
    tech_stack: list[str] = []
    features: list[str] = []


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_agent(session_id: str) -> CodingAgent:
    if session_id not in sessions:
        sessions[session_id] = CodingAgent(mcp_client, memory_store)
    return sessions[session_id]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return HTMLResponse("""
    <html><head><title>DevCopilot API</title></head>
    <body style="font-family:sans-serif;padding:40px;background:#0d1117;color:#e6edf3">
    <h1>🤖 DevCopilot Agent API</h1>
    <p>MCP-powered AI developer assistant is running.</p>
    <ul>
      <li><a href="/docs" style="color:#58a6ff">📚 API Docs (Swagger)</a></li>
      <li><a href="/api/health" style="color:#58a6ff">❤️ Health Check</a></li>
      <li><a href="/api/tools" style="color:#58a6ff">🛠 Available Tools</a></li>
    </ul>
    <p style="color:#8b949e">Start the UI: <code>streamlit run frontend/streamlit_app.py</code></p>
    </body></html>
    """)


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "provider": settings.llm_provider,
        "model": settings.get_llm_model(),
        "tools": len(mcp_client.list_tools()) if mcp_client else 0,
        "memory_entries": await memory_store.count() if memory_store else 0,
        "active_sessions": len(sessions),
    }


@app.get("/api/tools")
async def list_tools():
    if not mcp_client:
        raise HTTPException(503, "Agent not initialised")
    tools = mcp_client.list_tools()
    return {
        "count": len(tools),
        "tools": [{"name": t.name, "description": t.description, "category": t.category, "examples": t.examples} for t in tools],
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not mcp_client:
        raise HTTPException(503, "Agent not initialised")

    agent = _get_agent(req.session_id)
    if req.reset_session:
        agent.reset()

    try:
        result = await agent.run(req.message, session_id=req.session_id)
    except Exception as e:
        logger.error(f"[API] Agent error: {e}")
        raise HTTPException(500, f"Agent error: {e}")

    return ChatResponse(
        session_id=req.session_id,
        response=result.response,
        tool_calls=result.tool_calls,
        tokens_used=result.tokens_used,
        iterations=result.iterations,
    )


@app.post("/api/analyze/repo")
async def analyze_repo(req: RepoAnalysisRequest):
    if not mcp_client:
        raise HTTPException(503, "Agent not initialised")

    query_map = {
        "full": f"Analyze {req.repo_url}. Describe the architecture, main components, tech stack, and purpose. Be thorough.",
        "structure": f"Show me the file structure and explain the organization of {req.repo_url}",
        "readme": f"Read the README of {req.repo_url} and summarise what this project does.",
        "issues": f"List the open issues in {req.repo_url} and identify the most critical ones.",
    }
    query = query_map.get(req.analysis_type, query_map["full"])
    session_id = f"repo-{uuid.uuid4().hex[:8]}"
    agent = _get_agent(session_id)

    try:
        result = await agent.run(query, session_id=session_id)
    except Exception as e:
        raise HTTPException(500, f"Agent error: {e}")

    return {"repo_url": req.repo_url, "analysis_type": req.analysis_type, "analysis": result.response, "tool_calls": result.tool_calls}


@app.post("/api/analyze/code")
async def analyze_code_endpoint(req: CodeAnalysisRequest):
    if not mcp_client:
        raise HTTPException(503, "Agent not initialised")
    call = await mcp_client.call("analyze_code", code=req.code, language=req.language, filename=req.filename)
    return call.get("result", call)


@app.post("/api/docs/readme")
async def generate_readme(req: ReadmeRequest):
    if not mcp_client:
        raise HTTPException(503, "Agent not initialised")
    call = await mcp_client.call("generate_readme", project_name=req.project_name, description=req.description, repo_url=req.repo_url, tech_stack=req.tech_stack, features=req.features)
    return call.get("result", call)


# ── WebSocket streaming chat ──────────────────────────────────────────────────

@app.websocket("/ws/chat")
async def websocket_chat(ws: WebSocket):
    await ws.accept()
    session_id = str(uuid.uuid4())
    agent = _get_agent(session_id)
    logger.info(f"[WS] New session: {session_id}")

    try:
        await ws.send_json({"type": "connected", "session_id": session_id})
        while True:
            data = await ws.receive_json()
            message = data.get("message", "")
            if not message:
                continue
            await ws.send_json({"type": "thinking", "session_id": session_id})
            try:
                result = await agent.run(message, session_id=session_id)
                await ws.send_json({"type": "response", "session_id": session_id, "response": result.response, "tool_calls": result.tool_calls, "tokens_used": result.tokens_used, "iterations": result.iterations})
            except Exception as e:
                await ws.send_json({"type": "error", "message": str(e)})
    except WebSocketDisconnect:
        logger.info(f"[WS] Session disconnected: {session_id}")
        sessions.pop(session_id, None)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.fastapi_server:app", host=settings.api_host, port=settings.api_port, reload=True, log_level=settings.log_level.lower())
