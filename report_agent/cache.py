"""Small thread-safe TTL/LRU response cache used by LLM and web retrieval."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any


class TTLResponseCache:
    """Thread-safe bounded LRU cache with per-entry TTL."""

    def __init__(self, max_entries: int = 256, ttl_s: int = 3600) -> None:
        self._lock = threading.Lock()
        self._entries: OrderedDict[Any, tuple[float, Any]] = OrderedDict()
        self.configure(max_entries=max_entries, ttl_s=ttl_s)

    def configure(self, *, max_entries: int | None = None, ttl_s: int | None = None) -> None:
        with self._lock:
            if max_entries is not None:
                self._max_entries = max(1, int(max_entries))
            if ttl_s is not None:
                self._ttl_s = max(1, int(ttl_s))
            self._prune()

    def get(self, key: Any) -> Any | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if expires_at <= time.time():
                self._entries.pop(key, None)
                return None
            self._entries.move_to_end(key)
            return value

    def set(self, key: Any, value: Any, *, ttl_s: int | None = None) -> None:
        ttl = max(1, int(self._ttl_s if ttl_s is None else ttl_s))
        with self._lock:
            self._entries[key] = (time.time() + ttl, value)
            self._entries.move_to_end(key)
            self._prune()

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def size(self) -> int:
        with self._lock:
            return len(self._entries)

    def _prune(self) -> None:
        while len(self._entries) > getattr(self, "_max_entries", 256):
            self._entries.popitem(last=False)
