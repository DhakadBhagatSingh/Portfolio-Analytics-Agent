"""A small in-memory cache with a size limit (least recently used entries are
dropped first) and an expiry time. Thread-safe, so Streamlit sessions can share it."""

import copy
import threading
import time
from collections import OrderedDict


class TTLCache:
    def __init__(self, max_entries: int = 256, ttl_seconds: float = 3600, clock=time.monotonic):
        self.max_entries, self.ttl_seconds, self._clock = max_entries, ttl_seconds, clock
        self._items = OrderedDict()          # key -> (expires_at, value)
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    @property
    def enabled(self) -> bool:
        return self.max_entries > 0

    def get(self, key):
        """Return a copy of the cached value, or None."""
        if not self.enabled:
            return None
        with self._lock:
            item = self._items.get(key)
            if item is None or item[0] <= self._clock():
                self._items.pop(key, None)
                self.misses += 1
                return None
            self._items.move_to_end(key)
            self.hits += 1
            return copy.deepcopy(item[1])

    def set(self, key, value) -> None:
        if not self.enabled:
            return
        with self._lock:
            self._items[key] = (self._clock() + self.ttl_seconds, copy.deepcopy(value))
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
            self.hits = self.misses = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)
