"""
DevCopilot Agent — GitHub Tool
Provides MCP tools for analyzing GitHub repositories via the GitHub REST API.
"""

from __future__ import annotations

import re
from typing import Any

import httpx
from loguru import logger
from mcp import MCPTool


def _github_headers(token: str = "") -> dict:
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _parse_repo(repo_url: str) -> tuple[str, str]:
    """Extract owner/repo from a GitHub URL or 'owner/repo' string."""
    match = re.search(r"github\.com/([^/]+)/([^/?\s#]+)", repo_url)
    if match:
        return match.group(1), match.group(2).rstrip(".git")
    parts = repo_url.strip("/").split("/")
    if len(parts) >= 2:
        return parts[-2], parts[-1]
    raise ValueError(f"Cannot parse GitHub repo from: {repo_url!r}")


async def github_analyze_repo(repo_url: str, token: str = "") -> dict[str, Any]:
    """Fetch repo metadata, file tree, stars, topics, and languages."""
    try:
        from config import get_settings
        if not token:
            token = get_settings().github_token
    except Exception:
        pass

    owner, repo = _parse_repo(repo_url)
    headers = _github_headers(token)
    base = f"https://api.github.com/repos/{owner}/{repo}"

    async with httpx.AsyncClient(timeout=30) as client:
        # Fetch main repo info
        r = await client.get(base, headers=headers)
        if r.status_code == 404:
            return {"error": f"Repository not found: {owner}/{repo}"}
        if r.status_code == 403:
            return {"error": "GitHub rate limit exceeded. Set GITHUB_TOKEN to increase limit."}
        r.raise_for_status()
        info = r.json()

        # Fetch languages
        lang_r = await client.get(f"{base}/languages", headers=headers)
        languages = lang_r.json() if lang_r.status_code == 200 else {}

        # Fetch top-level file tree
        tree_r = await client.get(f"{base}/git/trees/HEAD", headers=headers, params={"recursive": "1"})
        tree = []
        if tree_r.status_code == 200:
            items = tree_r.json().get("tree", [])
            tree = [item["path"] for item in items if item["type"] == "blob"][:80]

    return {
        "owner": owner,
        "repo": repo,
        "full_name": info.get("full_name"),
        "description": info.get("description"),
        "stars": info.get("stargazers_count"),
        "forks": info.get("forks_count"),
        "open_issues": info.get("open_issues_count"),
        "default_branch": info.get("default_branch"),
        "language": info.get("language"),
        "languages": languages,
        "topics": info.get("topics", []),
        "license": (info.get("license") or {}).get("name"),
        "created_at": info.get("created_at"),
        "updated_at": info.get("updated_at"),
        "homepage": info.get("homepage"),
        "file_tree": tree,
    }


async def github_read_file(repo_url: str, file_path: str, token: str = "") -> dict[str, Any]:
    """Read a specific file from a GitHub repository."""
    try:
        from config import get_settings
        if not token:
            token = get_settings().github_token
    except Exception:
        pass

    owner, repo = _parse_repo(repo_url)
    headers = _github_headers(token)
    url = f"https://api.github.com/repos/{owner}/{repo}/contents/{file_path.lstrip('/')}"

    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(url, headers=headers)
        if r.status_code == 404:
            return {"error": f"File not found: {file_path}"}
        r.raise_for_status()
        data = r.json()

    import base64
    content_b64 = data.get("content", "")
    try:
        content = base64.b64decode(content_b64).decode("utf-8", errors="replace")
    except Exception:
        content = "[Binary file — cannot display]"

    return {
        "path": file_path,
        "size": data.get("size"),
        "content": content[:8000],  # Cap at 8k chars
        "truncated": len(content) > 8000,
    }


async def github_list_issues(repo_url: str, state: str = "open", token: str = "") -> dict[str, Any]:
    """List issues for a repository."""
    try:
        from config import get_settings
        if not token:
            token = get_settings().github_token
    except Exception:
        pass

    owner, repo = _parse_repo(repo_url)
    headers = _github_headers(token)
    url = f"https://api.github.com/repos/{owner}/{repo}/issues"

    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(url, headers=headers, params={"state": state, "per_page": 20})
        if r.status_code != 200:
            return {"error": f"Could not fetch issues: {r.status_code}"}
        issues = r.json()

    return {
        "repo": f"{owner}/{repo}",
        "state": state,
        "count": len(issues),
        "issues": [
            {"number": i["number"], "title": i["title"], "state": i["state"], "labels": [l["name"] for l in i.get("labels", [])], "created_at": i["created_at"], "url": i["html_url"]}
            for i in issues
            if not i.get("pull_request")  # exclude PRs
        ],
    }


async def github_get_commits(repo_url: str, limit: int = 15, token: str = "") -> dict[str, Any]:
    """Fetch recent commits for a repository."""
    try:
        from config import get_settings
        if not token:
            token = get_settings().github_token
    except Exception:
        pass

    owner, repo = _parse_repo(repo_url)
    headers = _github_headers(token)
    url = f"https://api.github.com/repos/{owner}/{repo}/commits"

    async with httpx.AsyncClient(timeout=20) as client:
        r = await client.get(url, headers=headers, params={"per_page": min(limit, 30)})
        if r.status_code != 200:
            return {"error": f"Could not fetch commits: {r.status_code}"}
        commits = r.json()

    return {
        "repo": f"{owner}/{repo}",
        "commits": [
            {
                "sha": c["sha"][:7],
                "message": c["commit"]["message"].split("\n")[0][:100],
                "author": c["commit"]["author"]["name"],
                "date": c["commit"]["author"]["date"],
            }
            for c in commits
        ],
    }


# ── MCP Tool definitions ──────────────────────────────────────────────────────

GITHUB_TOOLS: list[MCPTool] = [
    MCPTool(
        name="github_analyze_repo",
        description="Analyze a GitHub repository: fetch metadata, file tree, languages, stars, topics, and issues count. Required first step for any repo analysis.",
        parameters={"type": "object", "properties": {"repo_url": {"type": "string", "description": "GitHub repo URL or 'owner/repo'"}}, "required": ["repo_url"]},
        handler=github_analyze_repo,
        category="github",
        examples=["Analyze https://github.com/fastapi/fastapi"],
    ),
    MCPTool(
        name="github_read_file",
        description="Read the content of a specific file from a GitHub repository by its path.",
        parameters={"type": "object", "properties": {"repo_url": {"type": "string"}, "file_path": {"type": "string", "description": "File path within the repo, e.g. 'src/main.py'"}}, "required": ["repo_url", "file_path"]},
        handler=github_read_file,
        category="github",
    ),
    MCPTool(
        name="github_list_issues",
        description="List open or closed issues for a GitHub repository.",
        parameters={"type": "object", "properties": {"repo_url": {"type": "string"}, "state": {"type": "string", "description": "open | closed | all"}}, "required": ["repo_url"]},
        handler=github_list_issues,
        category="github",
    ),
    MCPTool(
        name="github_get_commits",
        description="Fetch recent commit history for a GitHub repository.",
        parameters={"type": "object", "properties": {"repo_url": {"type": "string"}, "limit": {"type": "integer", "description": "Number of commits to fetch (max 30)"}}, "required": ["repo_url"]},
        handler=github_get_commits,
        category="github",
    ),
]
