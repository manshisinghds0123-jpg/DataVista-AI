"""Thread-safe bounded TTL cache for analytical computations."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from typing import Any, Optional


class AnalyticsCache:
    """Thread-safe LRU + TTL cache keyed by dataset and computation signature."""

    def __init__(self, max_entries: int = 256, ttl_seconds: int = 900) -> None:
        self._max_entries = max(16, max_entries)
        self._ttl_seconds = max(1, ttl_seconds)
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.RLock()

    def get(self, key: str) -> Optional[Any]:
        now = time.monotonic()
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            expires_at, value = entry
            if now > expires_at:
                self._store.pop(key, None)
                return None
            self._store.move_to_end(key)
            return value

    def set(self, key: str, value: Any, ttl_seconds: Optional[int] = None) -> None:
        ttl = ttl_seconds if ttl_seconds is not None else self._ttl_seconds
        expires_at = time.monotonic() + max(1, ttl)
        with self._lock:
            self._store[key] = (expires_at, value)
            self._store.move_to_end(key)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)

    def invalidate_prefix(self, prefix: str) -> int:
        removed = 0
        with self._lock:
            keys_to_remove = [k for k in self._store if k.startswith(prefix)]
            for key in keys_to_remove:
                self._store.pop(key, None)
                removed += 1
        return removed

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
