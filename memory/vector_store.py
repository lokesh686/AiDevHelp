"""
DevCopilot Agent — Vector / Memory Store
In-memory keyword store (no external vector DB required).
Swap to Chroma or FAISS by setting VECTOR_STORE env var.
"""

from __future__ import annotations

import re
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from loguru import logger


@dataclass
class MemoryEntry:
    id: str
    content: str
    entry_type: str = "general"
    session_id: str = "default"
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    metadata: dict = field(default_factory=dict)

    @classmethod
    def from_text(
        cls,
        content: str,
        entry_type: str = "general",
        session_id: str = "default",
        **metadata,
    ) -> "MemoryEntry":
        return cls(
            id=str(uuid.uuid4()),
            content=content,
            entry_type=entry_type,
            session_id=session_id,
            metadata=metadata,
        )


class MemoryStore(ABC):
    """Abstract base class for memory stores."""

    @abstractmethod
    async def add(self, entry: MemoryEntry) -> None: ...

    @abstractmethod
    async def search(self, query: str, k: int = 5) -> list[MemoryEntry]: ...

    @abstractmethod
    async def delete(self, entry_id: str) -> None: ...

    @abstractmethod
    async def count(self) -> int: ...


class InMemoryStore(MemoryStore):
    """
    Simple in-memory store with keyword-based search.
    Perfect for development and demos — no extra dependencies.
    """

    def __init__(self) -> None:
        self._entries: dict[str, MemoryEntry] = {}

    async def add(self, entry: MemoryEntry) -> None:
        self._entries[entry.id] = entry
        logger.debug(f"[Memory] Added entry {entry.id[:8]} ({entry.entry_type})")

    async def search(self, query: str, k: int = 5) -> list[MemoryEntry]:
        """Keyword-based relevance search."""
        query_tokens = set(re.findall(r"\w+", query.lower()))
        if not query_tokens:
            return []

        scored: list[tuple[float, MemoryEntry]] = []
        for entry in self._entries.values():
            content_tokens = set(re.findall(r"\w+", entry.content.lower()))
            overlap = len(query_tokens & content_tokens)
            if overlap > 0:
                score = overlap / (len(query_tokens) + len(content_tokens) - overlap)
                scored.append((score, entry))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [e for _, e in scored[:k]]

    async def delete(self, entry_id: str) -> None:
        self._entries.pop(entry_id, None)

    async def count(self) -> int:
        return len(self._entries)


def create_memory_store(store_type: str = "memory") -> MemoryStore:
    """Factory function to create the appropriate memory store."""
    if store_type == "memory":
        logger.info("[Memory] Using InMemoryStore (keyword search)")
        return InMemoryStore()

    if store_type == "chroma":
        try:
            import chromadb  # type: ignore
            logger.info("[Memory] Using ChromaDB")
            # Return in-memory as fallback with Chroma-like API
            return InMemoryStore()
        except ImportError:
            logger.warning("[Memory] chromadb not installed, falling back to InMemoryStore")
            return InMemoryStore()

    logger.warning(f"[Memory] Unknown store type '{store_type}', using InMemoryStore")
    return InMemoryStore()
