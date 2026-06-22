# 🤖 DevCopilot Agent

> **MCP-powered AI developer assistant** — Analyze GitHub repos, debug code, generate documentation, and search the web through an autonomous agent that calls tools via the Model Context Protocol.

```
Built an MCP-powered AI agent system capable of tool execution,
GitHub repository analysis, and automated documentation using
LLMs, FastAPI, and LangChain.
```

---

## ✨ What It Does

DevCopilot is not a chatbot — it's an **autonomous agent** that reasons about your request, selects the right tools, executes them, and synthesizes the results into a developer-grade response.

| Capability | How it works |
|---|---|
| 🔭 **Repo Analysis** | Fetches file tree, reads source files, explains architecture |
| 🐛 **Code Debugging** | Static analysis + error parsing + web search for solutions |
| 📚 **Documentation** | Generates README, docstrings (Google/NumPy/Sphinx), changelogs |
| 🔍 **Web Research** | Searches DuckDuckGo + scrapes Stack Overflow + fetches pages |
| 🧠 **Memory** | Remembers past queries via Chroma or FAISS vector store |
| 🤝 **Multi-Agent** | Planner decomposes tasks → Coding Agent executes |

---

## 🏗 Architecture

```
┌─────────────────────────────────────────────────────────┐
│                     User Interface                       │
│          Streamlit UI  ·  REST API  ·  WebSocket        │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                   Agent Layer                            │
│  ┌─────────────────┐    ┌────────────────────────────┐  │
│  │  Planner Agent  │───▶│      Coding Agent          │  │
│  │  (task decomp.) │    │  (ReAct loop + tool use)   │  │
│  └─────────────────┘    └────────────────────────────┘  │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                    MCP Client                            │
│   Tool registry · Dispatch · Result normalization        │
└──┬──────────┬──────────┬──────────┬─────────────────────┘
   │          │          │          │
   ▼          ▼          ▼          ▼
GitHub    Code        Web       Doc
Tool      Analyzer   Search    Generator
   │          │          │          │
   └──────────┴──────────┴──────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                  Memory Layer                            │
│     Chroma (default)  ·  FAISS  ·  In-Memory fallback   │
└─────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone https://github.com/yourusername/mcp-devcopilot-agent
cd mcp-devcopilot-agent

python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
```

Edit `.env` — the only required key is `ANTHROPIC_API_KEY`:

```env
ANTHROPIC_API_KEY=sk-ant-...
GITHUB_TOKEN=ghp_...          # optional but recommended
```

### 3. Run

```bash
# Terminal 1: Start the API server
uvicorn api.fastapi_server:app --reload

# Terminal 2: Start the UI
streamlit run frontend/streamlit_app.py
```

Open **http://localhost:8501** for the UI, or use the API directly at **http://localhost:8000**.

---

## 🛠 MCP Tools

### GitHub Tools (`category: github`)

| Tool | Description |
|------|-------------|
| `github_analyze_repo` | Fetch repo metadata, file tree, stars, topics |
| `github_read_file` | Read any file by path from a repository |
| `github_list_issues` | List open/closed issues |
| `github_list_pull_requests` | List pull requests |
| `github_get_commits` | Fetch recent commits |

### Code Analysis Tools (`category: code`)

| Tool | Description |
|------|-------------|
| `analyze_code` | Syntax check, cyclomatic complexity, smell detection |
| `explain_error` | Parse tracebacks, suggest fixes |
| `extract_dependencies` | Extract imports / npm requires |

### Web Search Tools (`category: search`)

| Tool | Description |
|------|-------------|
| `web_search` | DuckDuckGo search (no API key needed) |
| `fetch_url` | Extract text content from any URL |
| `search_stackoverflow` | Stack Exchange API search |

### Documentation Tools (`category: docs`)

| Tool | Description |
|------|-------------|
| `generate_readme` | Full README.md with install, features, structure |
| `generate_docstrings` | Google / NumPy / Sphinx docstring stubs |
| `generate_changelog` | Structured CHANGELOG from commit list |

---

## 📡 REST API

```bash
# Health check
GET  /api/health

# List all tools
GET  /api/tools

# Chat with the agent
POST /api/chat
{ "message": "Analyze https://github.com/fastapi/fastapi", "session_id": "..." }

# Analyze a GitHub repo
POST /api/analyze/repo
{ "repo_url": "...", "analysis_type": "full|structure|readme|issues" }

# Static code analysis
POST /api/analyze/code
{ "code": "...", "language": "python" }

# Generate README
POST /api/docs/readme
{ "project_name": "...", "description": "...", "tech_stack": [...] }

# Streaming WebSocket chat
WS   /ws/chat
```

---

## 📁 Project Structure

```
mcp-devcopilot-agent/
│
├── agents/
│   ├── planner_agent.py      # Task decomposition (multi-agent)
│   └── coding_agent.py       # ReAct loop + tool use
│
├── tools/
│   ├── github_tool.py        # GitHub REST API tools
│   ├── code_analyzer.py      # Static analysis tools
│   ├── web_search.py         # Search + URL fetch tools
│   └── doc_generator.py      # README, docstrings, changelog
│
├── mcp/
│   └── mcp_client.py         # Tool registry + dispatcher
│
├── memory/
│   └── vector_store.py       # Chroma / FAISS / in-memory
│
├── api/
│   └── fastapi_server.py     # REST + WebSocket endpoints
│
├── frontend/
│   └── streamlit_app.py      # Streamlit chat UI
│
├── tests/
│   └── test_all.py           # Unit + integration tests
│
├── config.py                 # Pydantic settings
├── requirements.txt
└── .env.example
```

---

## 🧪 Testing

```bash
# Run unit tests (no API keys required)
pytest tests/ -v

# Run including integration tests (requires running API)
pytest tests/ -v -m integration
```

---

## ⚙️ Configuration Reference

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `anthropic` | `anthropic` \| `openai` \| `local` |
| `ANTHROPIC_API_KEY` | — | **Required** for Anthropic provider |
| `GITHUB_TOKEN` | — | GitHub PAT (increases rate limit from 60→5000 req/hr) |
| `VECTOR_STORE` | `chroma` | `chroma` \| `faiss` \| `memory` |
| `AGENT_MAX_ITERATIONS` | `10` | Max ReAct loop steps per query |
| `SEARCH_PROVIDER` | `duckduckgo` | `duckduckgo` (free) \| `serpapi` |

---

## 🎯 Example Queries

```
# Architecture analysis
"Analyze https://github.com/langchain-ai/langchain and explain how it works"

# Debugging
"Why does this error happen: TypeError: 'NoneType' object is not subscriptable"

# Documentation
"Generate a README for my FastAPI authentication microservice"

# Research
"What are the best practices for implementing RAG with vector databases in 2024?"

# Code review
"Review this Python function for issues: def process(data): return [x for x in data if x > 0]"
```

---

## 🤝 Contributing

PRs welcome! Please open an issue first to discuss major changes.

## 📄 License

MIT License — see [LICENSE](LICENSE).

---

**Keywords:** `AI Agents` · `Model Context Protocol` · `LLM Tools` · `Autonomous Agents` · `RAG System` · `FastAPI` · `Claude API`
