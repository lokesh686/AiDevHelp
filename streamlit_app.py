"""
DevCopilot Agent — Streamlit Frontend
A clean, developer-focused UI for interacting with the agent.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

import httpx
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="DevCopilot Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE = "http://localhost:8000"

# ── Custom CSS ────────────────────────────────────────────────────────────────

st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Inter:wght@400;500;600;700&display=swap');

  :root {
    --bg: #0d1117;
    --surface: #161b22;
    --border: #30363d;
    --accent: #58a6ff;
    --accent2: #3fb950;
    --text: #e6edf3;
    --muted: #8b949e;
    --warning: #d29922;
    --error: #f85149;
  }

  .stApp { background: var(--bg); color: var(--text); font-family: 'Inter', sans-serif; }
  .stSidebar { background: var(--surface) !important; border-right: 1px solid var(--border); }

  .agent-header {
    background: linear-gradient(135deg, #1f2937 0%, #111827 100%);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 20px;
  }
  .agent-header h1 { font-size: 1.6rem; font-weight: 700; margin: 0; color: var(--accent); }
  .agent-header p { color: var(--muted); margin: 4px 0 0; font-size: 0.9rem; }

  .chat-msg-user {
    background: #1c2128;
    border: 1px solid var(--border);
    border-radius: 12px 12px 4px 12px;
    padding: 14px 18px;
    margin: 10px 0;
    margin-left: 15%;
    font-size: 0.95rem;
  }
  .chat-msg-assistant {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 4px 12px 12px 12px;
    padding: 14px 18px;
    margin: 10px 0;
    margin-right: 5%;
    font-size: 0.95rem;
  }
  .tool-badge {
    display: inline-block;
    background: #1a2332;
    border: 1px solid #264a7c;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 0.75rem;
    font-family: 'JetBrains Mono', monospace;
    color: var(--accent);
    margin: 2px;
  }
  .meta-chip {
    display: inline-block;
    background: #161b22;
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 0.75rem;
    color: var(--muted);
    margin-right: 6px;
  }
  .stButton > button {
    background: var(--accent) !important;
    color: #0d1117 !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.2rem !important;
  }
  .stButton > button:hover { opacity: 0.85 !important; }
  .stTextInput > div > div > input, .stTextArea textarea {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
  }
  .stSelectbox > div > div {
    background: var(--surface) !important;
    border-color: var(--border) !important;
  }
  .stTabs [data-baseweb="tab"] { color: var(--muted); }
  .stTabs [aria-selected="true"] { color: var(--accent) !important; }
</style>
""", unsafe_allow_html=True)


# ── State ─────────────────────────────────────────────────────────────────────

def _init_state():
    defaults = {
        "session_id": str(uuid.uuid4()),
        "messages": [],
        "total_tokens": 0,
        "total_tool_calls": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ── API helpers ───────────────────────────────────────────────────────────────

def _api_chat(message: str) -> dict:
    try:
        r = httpx.post(
            f"{API_BASE}/api/chat",
            json={"message": message, "session_id": st.session_state.session_id},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"response": f"⚠️ API error: {e}", "tool_calls": [], "tokens_used": 0, "iterations": 0}


def _api_health() -> dict:
    try:
        r = httpx.get(f"{API_BASE}/api/health", timeout=5)
        return r.json()
    except Exception:
        return None


def _api_tools() -> list:
    try:
        r = httpx.get(f"{API_BASE}/api/tools", timeout=5)
        return r.json().get("tools", [])
    except Exception:
        return []


def _api_analyze_repo(url: str, analysis_type: str) -> dict:
    try:
        r = httpx.post(
            f"{API_BASE}/api/analyze/repo",
            json={"repo_url": url, "analysis_type": analysis_type},
            timeout=120,
        )
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"analysis": f"Error: {e}"}


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### 🤖 DevCopilot")
    st.markdown("---")

    health = _api_health()
    if health:
        st.success("🟢 Agent Online")
        st.caption(f"Tools: {health.get('tools', 0)} | Memory: {health.get('memory_entries', 0)} entries")
    else:
        st.error("🔴 Agent Offline")
        st.caption(f"Make sure the API is running:\n```\nuvicorn api.fastapi_server:app --reload\n```")

    st.markdown("---")

    # Session stats
    st.markdown("**Session Stats**")
    col1, col2 = st.columns(2)
    col1.metric("Tokens", f"{st.session_state.total_tokens:,}")
    col2.metric("Tool Calls", st.session_state.total_tool_calls)

    if st.button("🔄 New Session", use_container_width=True):
        st.session_state.session_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.total_tokens = 0
        st.session_state.total_tool_calls = 0
        st.rerun()

    st.markdown("---")

    # Quick actions
    st.markdown("**Quick Prompts**")
    quick = [
        "Analyze https://github.com/tiangolo/fastapi",
        "Explain how RAG systems work",
        "Generate a README for my Python CLI tool",
        "What are the best practices for async Python?",
        "Debug: AttributeError: 'NoneType' object has no attribute 'split'",
    ]
    for q in quick:
        if st.button(q[:45] + ("…" if len(q) > 45 else ""), use_container_width=True, key=f"q_{q[:10]}"):
            st.session_state._pending_message = q

    st.markdown("---")

    # Tools list
    with st.expander("🛠 Available Tools"):
        tools = _api_tools()
        for t in tools:
            st.markdown(f"**`{t['name']}`** _{t['category']}_")
            st.caption(t['description'][:80] + "…")


# ── Main layout ───────────────────────────────────────────────────────────────

st.markdown("""
<div class="agent-header">
  <h1>🤖 DevCopilot Agent</h1>
  <p>MCP-powered AI developer assistant · GitHub · Code Analysis · Documentation · Web Search</p>
</div>
""", unsafe_allow_html=True)

tab_chat, tab_repo, tab_code = st.tabs(["💬 Chat", "🔍 Repo Analyzer", "🧬 Code Inspector"])


# ── Chat tab ──────────────────────────────────────────────────────────────────

with tab_chat:
    # Display history
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(f'<div class="chat-msg-user">👤 {msg["content"]}</div>', unsafe_allow_html=True)
            else:
                tool_badges = ""
                for tc in msg.get("tool_calls", []):
                    tool_badges += f'<span class="tool-badge">⚡ {tc["name"]}</span>'
                meta = ""
                if msg.get("tokens"):
                    meta += f'<span class="meta-chip">🔢 {msg["tokens"]:,} tokens</span>'
                if msg.get("iterations"):
                    meta += f'<span class="meta-chip">🔄 {msg["iterations"]} steps</span>'
                extra = f"<div style='margin-top:8px'>{tool_badges}</div><div style='margin-top:4px'>{meta}</div>" if (tool_badges or meta) else ""
                st.markdown(
                    f'<div class="chat-msg-assistant">🤖 {msg["content"]}{extra}</div>',
                    unsafe_allow_html=True,
                )

    # Input
    st.markdown("<br>", unsafe_allow_html=True)
    col_input, col_send = st.columns([5, 1])
    with col_input:
        pending = st.session_state.pop("_pending_message", None) if hasattr(st.session_state, "_pending_message") else None
        user_input = st.text_input(
            "Message",
            value=pending or "",
            placeholder="Ask about code, repos, errors, documentation…",
            label_visibility="collapsed",
            key="chat_input",
        )
    with col_send:
        send = st.button("Send →", use_container_width=True)

    if (send or pending) and user_input.strip():
        st.session_state.messages.append({"role": "user", "content": user_input})

        with st.spinner("🔍 Agent thinking…"):
            result = _api_chat(user_input)

        st.session_state.total_tokens += result.get("tokens_used", 0)
        st.session_state.total_tool_calls += len(result.get("tool_calls", []))
        st.session_state.messages.append({
            "role": "assistant",
            "content": result["response"],
            "tool_calls": result.get("tool_calls", []),
            "tokens": result.get("tokens_used", 0),
            "iterations": result.get("iterations", 0),
        })
        st.rerun()


# ── Repo Analyzer tab ─────────────────────────────────────────────────────────

with tab_repo:
    st.markdown("### GitHub Repository Analyzer")
    st.caption("Enter a GitHub URL to get a full architecture analysis powered by the agent.")

    repo_url = st.text_input("Repository URL", placeholder="https://github.com/owner/repo")
    analysis_type = st.selectbox(
        "Analysis Type",
        ["full", "structure", "readme", "issues"],
        format_func=lambda x: {
            "full": "🔭 Full Architecture Analysis",
            "structure": "🗂 File Structure",
            "readme": "📄 README Summary",
            "issues": "🐛 Open Issues",
        }[x],
    )

    if st.button("🔍 Analyze Repository", disabled=not repo_url.strip()):
        with st.spinner(f"Analysing {repo_url}…"):
            result = _api_analyze_repo(repo_url, analysis_type)
        st.markdown("---")
        st.markdown("#### Analysis Result")
        st.markdown(result.get("analysis", "No analysis returned."))
        if result.get("tool_calls"):
            with st.expander("🛠 Tools Used"):
                for tc in result["tool_calls"]:
                    st.code(json.dumps(tc, indent=2), language="json")


# ── Code Inspector tab ────────────────────────────────────────────────────────

with tab_code:
    st.markdown("### Code Inspector")
    st.caption("Paste any code snippet for instant static analysis.")

    lang = st.selectbox("Language", ["python", "javascript", "typescript", "java", "go", "rust", "other"])
    code_input = st.text_area("Paste your code here", height=280, placeholder="def my_function():\n    pass")

    col_analyze, col_debug = st.columns(2)

    with col_analyze:
        if st.button("🧬 Analyze Code", disabled=not code_input.strip()):
            try:
                r = httpx.post(
                    f"{API_BASE}/api/analyze/code",
                    json={"code": code_input, "language": lang},
                    timeout=30,
                )
                result = r.json()
                st.markdown("#### Static Analysis")
                if result.get("syntax_valid") is False:
                    st.error(f"❌ Syntax Error: {result.get('syntax_error', {}).get('message', 'Unknown')}")
                elif result.get("syntax_valid"):
                    st.success("✅ Syntax Valid")

                metrics = result.get("metrics", {})
                if metrics:
                    m_cols = st.columns(4)
                    m_cols[0].metric("Functions", metrics.get("functions", "-"))
                    m_cols[1].metric("Classes", metrics.get("classes", "-"))
                    m_cols[2].metric("Complexity", metrics.get("cyclomatic_complexity", "-"))
                    m_cols[3].metric("Imports", metrics.get("imports", "-"))

                findings = result.get("findings", [])
                if findings:
                    st.markdown("#### Findings")
                    for f in findings:
                        icon = {"error": "🔴", "warning": "🟡", "info": "🔵"}.get(f.get("severity", "info"), "⚪")
                        st.markdown(f"{icon} {f.get('message', '')}")
                else:
                    st.info("No issues found!")
            except Exception as e:
                st.error(f"Error: {e}")

    with col_debug:
        error_msg = st.text_area("Paste error/traceback", height=120, placeholder="Traceback (most recent call last):\n  ...")
        if st.button("🐛 Explain Error", disabled=not error_msg.strip()):
            try:
                r = httpx.post(
                    f"{API_BASE}/api/chat",
                    json={
                        "message": f"Explain this error and how to fix it:\n\n```\n{error_msg}\n```\n\nCode context:\n```{lang}\n{code_input}\n```",
                        "session_id": f"debug-{uuid.uuid4().hex[:8]}",
                    },
                    timeout=120,
                )
                result = r.json()
                st.markdown("#### Explanation")
                st.markdown(result.get("response", "No response"))
            except Exception as e:
                st.error(f"Error: {e}")
