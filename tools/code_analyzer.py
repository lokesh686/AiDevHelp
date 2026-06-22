"""
DevCopilot Agent — Code Analyzer Tool
Static analysis helpers exposed as MCP tools:
  • Syntax checking (Python / JS / TS)
  • Complexity metrics
  • Error explanation
  • Code smell detection
  • Dependency extraction
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path
from typing import Any

from loguru import logger
from mcp import MCPTool


# ── Helpers ───────────────────────────────────────────────────────────────────

def _detect_language(code: str, filename: str = "") -> str:
    ext = Path(filename).suffix.lower() if filename else ""
    ext_map = {
        ".py": "python", ".js": "javascript", ".ts": "typescript",
        ".jsx": "javascript", ".tsx": "typescript", ".java": "java",
        ".go": "go", ".rs": "rust", ".cpp": "cpp", ".c": "c",
        ".rb": "ruby", ".php": "php", ".cs": "csharp",
    }
    if ext in ext_map:
        return ext_map[ext]
    if re.search(r"^\s*def |^\s*import |^\s*class ", code, re.MULTILINE):
        return "python"
    if re.search(r"(const|let|var|function|=>)", code):
        return "javascript"
    return "unknown"


# ── Handler functions ─────────────────────────────────────────────────────────

async def analyze_code(code: str, filename: str = "", language: str = "") -> dict:
    """Run static analysis on a code snippet and return metrics & findings."""
    lang = language or _detect_language(code, filename)
    logger.info(f"[CodeAnalyzer] Analysing {lang} snippet ({len(code)} chars)")

    result: dict[str, Any] = {
        "language": lang,
        "lines": code.count("\n") + 1,
        "characters": len(code),
        "findings": [],
        "metrics": {},
    }

    if lang == "python":
        result.update(_analyze_python(code))
    else:
        result.update(_analyze_generic(code, lang))

    return result


def _analyze_python(code: str) -> dict:
    findings = []
    metrics = {}

    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return {
            "syntax_valid": False,
            "syntax_error": {"message": str(e.msg), "line": e.lineno, "offset": e.offset, "text": e.text},
            "findings": [{"severity": "error", "message": f"SyntaxError on line {e.lineno}: {e.msg}"}],
            "metrics": {"syntax_valid": False},
        }

    metrics["syntax_valid"] = True
    counts: dict[str, int] = {}
    for node in ast.walk(tree):
        name = type(node).__name__
        counts[name] = counts.get(name, 0) + 1

    metrics["functions"] = counts.get("FunctionDef", 0) + counts.get("AsyncFunctionDef", 0)
    metrics["classes"] = counts.get("ClassDef", 0)
    metrics["imports"] = counts.get("Import", 0) + counts.get("ImportFrom", 0)
    metrics["loops"] = counts.get("For", 0) + counts.get("While", 0) + counts.get("AsyncFor", 0)
    metrics["comprehensions"] = (
        counts.get("ListComp", 0) + counts.get("DictComp", 0) + counts.get("SetComp", 0)
    )

    branch_nodes = {"If", "For", "While", "ExceptHandler", "With", "AsyncFor", "AsyncWith", "BoolOp"}
    complexity = 1 + sum(counts.get(n, 0) for n in branch_nodes)
    metrics["cyclomatic_complexity"] = complexity
    if complexity > 15:
        findings.append({"severity": "warning", "message": f"High cyclomatic complexity: {complexity}. Consider refactoring."})

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            func_lines = (node.end_lineno or node.lineno) - node.lineno
            if func_lines > 50:
                findings.append({"severity": "warning", "message": f"Function '{node.name}' is {func_lines} lines long. Consider splitting."})

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            findings.append({"severity": "warning", "message": "Bare 'except:' clause detected — consider catching specific exceptions."})

    for i, line in enumerate(code.splitlines(), 1):
        match = re.search(r"\b(TODO|FIXME|HACK|XXX)\b", line, re.IGNORECASE)
        if match:
            findings.append({"severity": "info", "message": f"Line {i}: {match.group(1)} comment found.", "line": i})

    return {"syntax_valid": True, "findings": findings, "metrics": metrics}


def _analyze_generic(code: str, lang: str) -> dict:
    findings = []
    metrics = {"syntax_valid": None}
    lines = code.splitlines()
    metrics["functions"] = sum(1 for l in lines if re.search(r"\bfunction\b|\bdef\b|\bfunc\b", l))
    metrics["classes"] = sum(1 for l in lines if re.search(r"\bclass\b", l))
    for i, line in enumerate(lines, 1):
        if re.search(r"\b(TODO|FIXME|HACK|XXX)\b", line, re.IGNORECASE):
            findings.append({"severity": "info", "message": f"Line {i}: TODO/FIXME found.", "line": i})
        if len(line) > 120:
            findings.append({"severity": "info", "message": f"Line {i} is {len(line)} chars long.", "line": i})
    return {"findings": findings, "metrics": metrics}


async def explain_error(error_message: str, code: str = "", language: str = "python") -> dict:
    """Parse a Python traceback or error message and provide a structured explanation."""
    explanation: dict[str, Any] = {
        "error_type": None,
        "error_message": None,
        "line_number": None,
        "likely_cause": None,
        "suggestions": [],
        "code_context": None,
    }

    type_match = re.search(r"(\w+Error|\w+Exception|SyntaxError|TypeError)\s*:\s*(.+)", error_message)
    if type_match:
        explanation["error_type"] = type_match.group(1)
        explanation["error_message"] = type_match.group(2).strip()

    line_match = re.search(r"line (\d+)", error_message, re.IGNORECASE)
    if line_match:
        lineno = int(line_match.group(1))
        explanation["line_number"] = lineno
        if code:
            lines = code.splitlines()
            start = max(0, lineno - 3)
            end = min(len(lines), lineno + 2)
            explanation["code_context"] = "\n".join(
                f"{'>>>' if i + 1 == lineno else '   '} {i+1}: {lines[i]}"
                for i in range(start, end)
            )

    error_kb = {
        "NameError": {"cause": "Variable or function used before it was defined or imported.", "suggestions": ["Check for typos in the variable name.", "Ensure the variable is defined before use.", "Check if the required import is missing."]},
        "TypeError": {"cause": "Operation applied to an incompatible type.", "suggestions": ["Check the types of all variables involved.", "Use isinstance() to guard against unexpected types.", "Review function signatures for expected argument types."]},
        "AttributeError": {"cause": "Accessing an attribute or method that doesn't exist on the object.", "suggestions": ["Use dir(obj) or help(obj) to see available attributes.", "Check if the object is None.", "Verify the attribute name for typos."]},
        "IndexError": {"cause": "Accessing a list/tuple index that is out of range.", "suggestions": ["Print len(container) to see the actual size.", "Use negative indexing carefully (-1 is last element).", "Add a bounds check before accessing."]},
        "KeyError": {"cause": "Dictionary key does not exist.", "suggestions": ["Use dict.get(key, default) to avoid KeyError.", "Check available keys with dict.keys().", "Use 'key in dict' before accessing."]},
        "ImportError": {"cause": "Module not found or cannot be imported.", "suggestions": ["Run: pip install <package-name>", "Check for typos in the module name.", "Ensure the virtual environment is activated."]},
        "SyntaxError": {"cause": "Invalid Python syntax.", "suggestions": ["Check for missing colons after if/for/def/class.", "Ensure parentheses, brackets, and quotes are balanced.", "Look for unexpected indentation."]},
        "IndentationError": {"cause": "Inconsistent indentation detected.", "suggestions": ["Use 4 spaces per indent level consistently.", "Don't mix tabs and spaces.", "Re-indent the affected block."]},
    }

    err_type = explanation.get("error_type")
    if err_type in error_kb:
        explanation["likely_cause"] = error_kb[err_type]["cause"]
        explanation["suggestions"] = error_kb[err_type]["suggestions"]
    else:
        explanation["likely_cause"] = "Unknown error — see message for details."
        explanation["suggestions"] = ["Search the error message on Stack Overflow.", "Read the full traceback carefully from bottom to top."]

    return explanation


async def extract_dependencies(code: str, language: str = "python") -> dict:
    """Extract all import statements / dependencies from a code snippet."""
    if language == "python":
        deps = _extract_python_deps(code)
    elif language in ("javascript", "typescript"):
        deps = _extract_js_deps(code)
    else:
        deps = {"raw": re.findall(r"(?:import|require|include|using)\s+['\"]?(\S+)['\"]?", code)}
    return {"language": language, "dependencies": deps}


def _extract_python_deps(code: str) -> dict:
    stdlib = {"os", "sys", "re", "json", "math", "time", "datetime", "pathlib", "typing", "collections", "itertools", "functools", "io", "abc", "copy", "logging", "unittest", "threading", "asyncio", "dataclasses"}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"error": "SyntaxError — cannot parse imports"}
    third_party, standard, local = [], [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                root = a.name.split(".")[0]
                (standard if root in stdlib else third_party).append(a.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                target = local if node.level and node.level > 0 else (standard if root in stdlib else third_party)
                target.append(node.module)
    return {"third_party": sorted(set(third_party)), "stdlib": sorted(set(standard)), "local": sorted(set(local))}


def _extract_js_deps(code: str) -> dict:
    esm = re.findall(r'import\s+.*?\s+from\s+[\'"]([^\'"]+)[\'"]', code)
    cjs = re.findall(r'require\s*\(\s*[\'"]([^\'"]+)[\'"]\s*\)', code)
    all_deps = list(set(esm + cjs))
    return {"external": sorted(d for d in all_deps if not d.startswith(".")), "local": sorted(d for d in all_deps if d.startswith("."))}


# ── MCP Tool definitions ──────────────────────────────────────────────────────

CODE_ANALYZER_TOOLS: list[MCPTool] = [
    MCPTool(
        name="analyze_code",
        description="Run static analysis on a code snippet. Returns syntax validity, complexity metrics, and actionable findings (warnings, smells, TODOs).",
        parameters={"type": "object", "properties": {"code": {"type": "string", "description": "The source code to analyse"}, "filename": {"type": "string", "description": "Optional filename for language detection"}, "language": {"type": "string", "description": "Language hint (python/javascript/etc.)"}}, "required": ["code"]},
        handler=analyze_code,
        category="code",
        examples=["Check if this Python function has any issues", "Analyse the complexity of my code"],
    ),
    MCPTool(
        name="explain_error",
        description="Parse a Python error or traceback and return a structured explanation with likely causes and concrete fix suggestions.",
        parameters={"type": "object", "properties": {"error_message": {"type": "string", "description": "The full error or traceback text"}, "code": {"type": "string", "description": "Optional source code where the error occurred"}, "language": {"type": "string"}}, "required": ["error_message"]},
        handler=explain_error,
        category="code",
        examples=["Why does my code throw AttributeError: 'NoneType' object has no attribute 'split'?"],
    ),
    MCPTool(
        name="extract_dependencies",
        description="Extract all import statements and third-party dependencies from a code snippet.",
        parameters={"type": "object", "properties": {"code": {"type": "string"}, "language": {"type": "string"}}, "required": ["code"]},
        handler=extract_dependencies,
        category="code",
    ),
]
