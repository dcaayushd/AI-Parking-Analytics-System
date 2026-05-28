from dataclasses import dataclass
from hashlib import sha256
from time import time
from typing import Any


@dataclass
class CacheEntry:
    value: Any
    expires_at: float


class SemanticCache:
    """TTL cache keyed by normalized query text."""

    def __init__(self, ttl_seconds: float = 300.0) -> None:
        self.ttl_seconds = ttl_seconds
        self._store: dict[str, CacheEntry] = {}

    def _key(self, query: str) -> str:
        normalized = " ".join(query.lower().split())
        return sha256(normalized.encode("utf-8")).hexdigest()

    def get(self, query: str) -> Any | None:
        key = self._key(query)
        entry = self._store.get(key)
        if entry is None:
            return None
        if entry.expires_at < time():
            self._store.pop(key, None)
            return None
        return entry.value

    def set(self, query: str, value: Any) -> None:
        self._store[self._key(query)] = CacheEntry(
            value=value,
            expires_at=time() + self.ttl_seconds,
        )
