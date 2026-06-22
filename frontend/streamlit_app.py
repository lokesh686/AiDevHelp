"""
DevCopilot Agent — Streamlit Frontend
A clean, developer-focused UI for interacting with the agent.
"""

from __future__ import annotations

import json
import uuid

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
    --accent-gem: #4285f4;
    --text: #e6edf3;
    --muted: #8b949e;
    --warning: #d29922;
    --error: #f85149;
  }

  .stApp { background: var(--bg); color: var(--text); font-family: 'Inter', sans-serif; }
  .stSidebar { background: var(--surface) !important; border-right: 1px solid var(--border); }

  .agent-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%);
    border: 1px solid #3730a3;
    border-radius: 16px;
    padding: 24px 28px;
    margin-bottom: 20px;
    position: relative;
    overflow: hidden;
  }
  .agent-header::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(ellipse at center, rgba(67,56,202,0.15) 0%, transparent 70%);
    pointer-events: none;
  }
  .agent-header h1 { font-size: 1.8rem; font-weight: 800; margin: 0; background: linear-gradient(90deg, #818cf8, #60a5fa); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
  .agent-header p { color: var(--muted); margin: 6px 0 0; font-size: 0.9rem; }
  .provider-badge {
    display: inline-block;
    background: rgba(66,133,244,0.2);
    border: 1px solid rgba(66,133,244,0.4);
    border-radius: 20px;
    padding: 3px 12px;
    font-size: 0.75rem;
    color: #60a5fa;
    margin-top: 8px;
  }

  .chat-msg-user {
    background: linear-gradient(135deg, #1e293b, #1c2128);
    border: 1px solid var(--border);
    border-radius: 16px 16px 4px 16px;
    padding: 14px 18px;
    margin: 12px 0;
    margin-left: 12%;
    font-size: 0.95rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.3);
  }
  .chat-msg-assistant {
    background: var(--surface);
    border: 1px solid var(--border);
    border-left: 3px solid #818cf8;
    border-radius: 4px 16px 16px 16px;
    padding: 14px 18px;
    margin: 12px 0;
    margin-right: 5%;
    font-size: 0.95rem;
    box-shadow: 0 2px 8px rgba(0,0,0,0.3);
  }
  .tool-badge {
    display: inline-block;
    background: #1a2332;
    border: 1px solid #264a7c;
    border-radius: 6px;
    padding: 2px 8px;
    font-size: 0.72rem;
    font-family: 'JetBrains Mono', monospace;
    color: var(--accent);
    margin: 2px;
    transition: all 0.2s;
  }
  .tool-badge:hover { background: #1f3044; }
  .meta-chip {
    display: inline-block;
    background: #161b22;
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 0.72rem;
    color: var(--muted);
    margin-right: 6px;
  }
  .stButton > button {
    background: linear-gradient(135deg, #4f46e5, #6366f1) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.2rem !important;
    transition: opacity 0.2s !important;
  }
  .stButton > button:hover { opacity: 0.85 !important; transform: translateY(-1px); }
  .stTextInput > div > div > input, .stTextArea textarea {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    color: var(--text) !important;
    border-radius: 10px !important;
    font-family: 'Inter', sans-serif !important;
  }
  .stTextInput > div > div > input:focus, .stTextArea textarea:focus {
    border-color: #4f46e5 !important;
    box-shadow: 0 0 0 2px rgba(79,70,229,0.2) !important;
  }
  .stSelectbox > div > div { background: var(--surface) !important; border-color: var(--border) !important; }
  .stTabs [data-baseweb="tab"] { color: var(--muted); font-weight: 500; }
  .stTabs [aria-selected="true"] { color: #818cf8 !important; }

  /* Scrollbar */
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: var(--bg); }
  ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
  ::-webkit-scrollbar-thumb:hover { background: var(--muted); }
</style>
""", unsafe_allow_html=True)


# ── State ─────────────────────────────────────────────────────────────────────

def _init_state():
    defaults = {
        "session_id": str(uuid.uuid4()),
        "messages": [],
        "total_tokens": 0,
        "total_tool_calls": 0,
        "_pending_message": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ── API helpers ───────────────────────────────────────────────────────────────

def _api_chat(message: str) -> dict:
    try:
        r = httpx.post(f"{API_BASE}/api/chat", json={"message": message, "session_id": st.session_state.session_id}, timeout=180)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"response": f"⚠️ API error: {e}", "tool_calls": [], "tokens_used": 0, "iterations": 0}

def _api_health() -> dict | None:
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
        r = httpx.post(f"{API_BASE}/api/analyze/repo", json={"repo_url": url, "analysis_type": analysis_type}, timeout=180)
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
        provider = health.get("provider", "gemini")
        model = health.get("model", "")
        st.caption(f"**{provider.upper()}** · `{model}`")
        st.caption(f"Tools: {health.get('tools', 0)} | Memory: {health.get('memory_entries', 0)} entries")
    else:
        st.error("🔴 Agent Offline")
        st.caption("Start the API first:\n```\nuvicorn api.fastapi_server:app --reload\n```")

    st.markdown("---")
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
    st.markdown("**💡 Quick Prompts**")
    quick = [
        "Analyze https://github.com/tiangolo/fastapi",
        "Explain how RAG systems work",
        "Generate a README for my Python CLI tool",
        "What are the best practices for async Python?",
        "Debug: AttributeError: 'NoneType' has no attribute 'split'",
        "Search for FastAPI JWT authentication tutorial",
    ]
    for q in quick:
        if st.button(q[:48] + ("…" if len(q) > 48 else ""), use_container_width=True, key=f"q_{q[:10]}"):
            st.session_state._pending_message = q

    st.markdown("---")
    with st.expander("🛠 Available Tools"):
        tools = _api_tools()
        by_cat: dict[str, list] = {}
        for t in tools:
            by_cat.setdefault(t["category"], []).append(t)
        for cat, tlist in sorted(by_cat.items()):
            st.markdown(f"**{cat.upper()}**")
            for t in tlist:
                st.markdown(f"- `{t['name']}`")


# ── Main layout ───────────────────────────────────────────────────────────────

health_data = _api_health()
provider_label = f"Powered by {health_data.get('provider', 'Gemini').upper()} · {health_data.get('model', '')}" if health_data else "⚠️ API Offline"

st.markdown(f"""
<div class="agent-header">
  <h1>🤖 DevCopilot Agent</h1>
  <p>MCP-powered AI developer assistant · GitHub · Code Analysis · Documentation · Web Search</p>
  <span class="provider-badge">🔮 {provider_label}</span>
</div>
""", unsafe_allow_html=True)

tab_chat, tab_repo, tab_code, tab_docs = st.tabs(["💬 Chat", "🔍 Repo Analyzer", "🧬 Code Inspector", "📚 Doc Generator"])


# ── Chat tab ──────────────────────────────────────────────────────────────────

with tab_chat:
    chat_container = st.container()
    with chat_container:
        if not st.session_state.messages:
            st.markdown("""
            <div style="text-align:center;padding:40px;color:#8b949e">
              <div style="font-size:3rem;margin-bottom:12px">🤖</div>
              <p style="font-size:1.1rem;font-weight:500;color:#e6edf3">DevCopilot is ready!</p>
              <p>Ask me to analyze a GitHub repo, debug code, generate docs, or search the web.</p>
            </div>
            """, unsafe_allow_html=True)

        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(f'<div class="chat-msg-user">👤 {msg["content"]}</div>', unsafe_allow_html=True)
            else:
                tool_badges = "".join(f'<span class="tool-badge">⚡ {tc["name"]}</span>' for tc in msg.get("tool_calls", []))
                meta = ""
                if msg.get("tokens"):
                    meta += f'<span class="meta-chip">🔢 {msg["tokens"]:,} tokens</span>'
                if msg.get("iterations"):
                    meta += f'<span class="meta-chip">🔄 {msg["iterations"]} steps</span>'
                extra = f"<div style='margin-top:8px'>{tool_badges}</div><div style='margin-top:4px'>{meta}</div>" if (tool_badges or meta) else ""
                content = msg["content"].replace("\n", "<br>") if not "```" in msg["content"] else msg["content"]
                st.markdown(f'<div class="chat-msg-assistant">🤖 {msg["content"]}{extra}</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col_input, col_send = st.columns([5, 1])

    with col_input:
        pending = st.session_state._pending_message
        if pending:
            st.session_state._pending_message = None
        user_input = st.text_input(
            "Message",
            value=pending or "",
            placeholder="Ask about code, repos, errors, documentation…",
            label_visibility="collapsed",
            key="chat_input",
        )
    with col_send:
        send = st.button("Send →", use_container_width=True)

    if (send or pending) and (user_input or pending):
        message_to_send = user_input or pending
        st.session_state.messages.append({"role": "user", "content": message_to_send})

        with st.spinner("🔍 Agent thinking… (this may take 10–30s)"):
            result = _api_chat(message_to_send)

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
    st.markdown("### 🔍 GitHub Repository Analyzer")
    st.caption("Enter a GitHub URL to get a full architecture analysis powered by the agent.")

    repo_url = st.text_input("Repository URL", placeholder="https://github.com/owner/repo", key="repo_url_input")
    analysis_type = st.selectbox(
        "Analysis Type",
        ["full", "structure", "readme", "issues"],
        format_func=lambda x: {"full": "🔭 Full Architecture Analysis", "structure": "🗂 File Structure", "readme": "📄 README Summary", "issues": "🐛 Open Issues"}[x],
    )

    if st.button("🔍 Analyze Repository", disabled=not (repo_url.strip() if repo_url else False)):
        with st.spinner(f"Analysing {repo_url}… (may take 30–60s)"):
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
    st.markdown("### 🧬 Code Inspector")
    st.caption("Paste any code snippet for instant static analysis.")

    lang = st.selectbox("Language", ["python", "javascript", "typescript", "java", "go", "rust", "other"], key="code_lang")
    code_input = st.text_area("Paste your code here", height=260, placeholder="def my_function():\n    pass", key="code_input")

    col_analyze, col_debug = st.columns(2)

    with col_analyze:
        if st.button("🧬 Analyze Code", disabled=not (code_input.strip() if code_input else False)):
            try:
                r = httpx.post(f"{API_BASE}/api/analyze/code", json={"code": code_input, "language": lang}, timeout=30)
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
                    st.info("✅ No issues found!")
            except Exception as e:
                st.error(f"Error: {e}")

    with col_debug:
        error_msg = st.text_area("Paste error/traceback", height=120, placeholder="Traceback (most recent call last):\n  ...", key="error_input")
        if st.button("🐛 Explain Error", disabled=not (error_msg.strip() if error_msg else False)):
            try:
                r = httpx.post(
                    f"{API_BASE}/api/chat",
                    json={"message": f"Explain this error and how to fix it:\n\n```\n{error_msg}\n```\n\nCode context:\n```{lang}\n{code_input}\n```", "session_id": f"debug-{uuid.uuid4().hex[:8]}"},
                    timeout=120,
                )
                result = r.json()
                st.markdown("#### Explanation")
                st.markdown(result.get("response", "No response"))
            except Exception as e:
                st.error(f"Error: {e}")


# ── Doc Generator tab ─────────────────────────────────────────────────────────

with tab_docs:
    st.markdown("### 📚 Documentation Generator")
    st.caption("Generate professional docs without needing an LLM call.")

    doc_type = st.selectbox("Document Type", ["README", "Docstrings", "Changelog"], key="doc_type")

    if doc_type == "README":
        proj_name = st.text_input("Project Name", placeholder="My Awesome Project")
        proj_desc = st.text_area("Description", placeholder="What does your project do?", height=80)
        proj_url = st.text_input("GitHub URL (optional)", placeholder="https://github.com/you/repo")
        proj_tech = st.text_input("Tech Stack (comma-separated)", placeholder="Python, FastAPI, PostgreSQL, Docker")
        proj_feats = st.text_area("Key Features (one per line)", placeholder="User authentication\nREST API\nDocker support", height=100)

        if st.button("📄 Generate README"):
            tech_list = [t.strip() for t in proj_tech.split(",") if t.strip()]
            feat_list = [f.strip() for f in proj_feats.splitlines() if f.strip()]
            try:
                r = httpx.post(f"{API_BASE}/api/docs/readme", json={"project_name": proj_name or "My Project", "description": proj_desc or "A great project.", "repo_url": proj_url, "tech_stack": tech_list, "features": feat_list}, timeout=30)
                result = r.json()
                st.markdown("#### Generated README")
                st.code(result.get("readme", ""), language="markdown")
                st.caption(f"Word count: {result.get('word_count', 0)}")
            except Exception as e:
                st.error(f"Error: {e}")

    elif doc_type == "Docstrings":
        ds_code = st.text_area("Paste Python code", height=260, placeholder="def my_func(x, y):\n    return x + y", key="ds_code")
        ds_style = st.selectbox("Docstring Style", ["google", "numpy", "sphinx"])
        if st.button("📝 Generate Docstrings"):
            try:
                r = httpx.post(f"{API_BASE}/api/chat", json={"message": f"Generate {ds_style}-style docstring stubs for all undocumented functions in this code:\n\n```python\n{ds_code}\n```\n\nAlso use the generate_docstrings tool.", "session_id": f"docs-{uuid.uuid4().hex[:8]}"}, timeout=120)
                result = r.json()
                st.markdown("#### Generated Docstrings")
                st.markdown(result.get("response", ""))
            except Exception as e:
                st.error(f"Error: {e}")

    else:  # Changelog
        commits_raw = st.text_area("Paste commits (one per line: 'sha message')", height=150, placeholder="abc1234 feat: add user authentication\ndef5678 fix: correct null pointer bug\nghi9012 docs: update README")
        version = st.text_input("Version", value="Unreleased")
        if st.button("📋 Generate Changelog"):
            commits = []
            for line in commits_raw.splitlines():
                parts = line.strip().split(" ", 1)
                if len(parts) == 2:
                    commits.append({"sha": parts[0], "message": parts[1], "author": "Dev", "date": ""})
            try:
                r = httpx.post(f"{API_BASE}/api/chat", json={"message": f"Generate a changelog for version '{version}' from these commits: {json.dumps(commits)}", "session_id": f"cl-{uuid.uuid4().hex[:8]}"}, timeout=120)
                result = r.json()
                st.markdown("#### Generated Changelog")
                st.markdown(result.get("response", ""))
            except Exception as e:
                st.error(f"Error: {e}")
