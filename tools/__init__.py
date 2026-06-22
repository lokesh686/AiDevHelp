"""
DevCopilot Agent — Tools Package
Registers all MCP tools and exports ALL_TOOLS list.
"""

from .code_analyzer import CODE_ANALYZER_TOOLS
from .github_tool import GITHUB_TOOLS
from .web_search import WEB_SEARCH_TOOLS
from .doc_generator import DOC_GENERATOR_TOOLS

ALL_TOOLS = CODE_ANALYZER_TOOLS + GITHUB_TOOLS + WEB_SEARCH_TOOLS + DOC_GENERATOR_TOOLS

__all__ = ["ALL_TOOLS", "CODE_ANALYZER_TOOLS", "GITHUB_TOOLS", "WEB_SEARCH_TOOLS", "DOC_GENERATOR_TOOLS"]
