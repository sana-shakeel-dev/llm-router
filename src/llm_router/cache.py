"""A response cache, and the stampede it would otherwise cause.

Caching LLM responses is unusually worthwhile: the same prompts recur
far more than people expect (retries, repeated classification, a popular
document summarised by fifty users), and a cache hit costs nothing and
returns in microseconds instead of seconds.

The part that needs care is what happens on a *miss* for a popular key.
Fifty requests arriving together all miss, all call the model, and all
write the same answer -- fifty times the cost and fifty times the load,
at exactly the moment the key is hottest. That is a cache stampede, and
single-flight is the fix: the first caller does the work and the rest
wait for its result.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

_WHITESPACE = re.compile(r"\s+")


def normalise(prompt: str) -> str:
    """Collapse differences that cannot change the answer.

    Only whitespace and surrounding blanks. Case is deliberately
    preserved: "python" and "Python" may well deserve different answers,
    and a cache that merges them is wrong in a way nobody will debug.
    """
    return _WHITESPACE.sub(" ", prompt).strip()


def cache_key(prompt: str, model: str, *, extra: str = "") -> str:
    """The model is part of the key.

    An answer from a small model must not be served to a request that
    asked for a large one -- that is a silent quality regression, which
    is the worst kind.
    """
    material = f"{model}\x00{normalise(prompt)}\x00{extra}"
    return hashlib.sha256(material.encode()).hexdigest()


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    stores: int = 0
    evictions: int = 0
    expired: int = 0
    coalesced: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


@dataclass
class _Entry:
    value: Any
    stored_at: float
    hits: int = 0


class ResponseCache:
    """TTL cache with LRU eviction and single-flight on misses."""

    def __init__(self, max_entries: int = 10_000, ttl: float = 3_600.0, *,
                 clock: Callable[[], float] = time.time) -> None:
        self.max_entries = max_entries
        self.ttl = ttl
        self._clock = clock
        self._entries: dict[str, _Entry] = {}
        self._order: list[str] = []
        self._lock = threading.Lock()
        self._inflight: dict[str, threading.Event] = {}
        self.stats = CacheStats()

    def get(self, key: str) -> Any | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.stats.misses += 1
                return None
            if self._clock() - entry.stored_at > self.ttl:
                self._drop(key)
                self.stats.expired += 1
                self.stats.misses += 1
                return None
            entry.hits += 1
            self._touch(key)
            self.stats.hits += 1
            return entry.value

    def put(self, key: str, value: Any) -> None:
        with self._lock:
            self._entries[key] = _Entry(value, self._clock())
            self._touch(key)
            self.stats.stores += 1
            while len(self._entries) > self.max_entries:
                self._drop(self._order[0])
                self.stats.evictions += 1

    def get_or_call(self, key: str, produce: Callable[[], Any]) -> tuple[Any, bool]:
        """Return (value, was_cached), calling ``produce`` at most once.

        Concurrent callers for the same missing key do not each call the
        model. The first proceeds; the others wait on an event and read
        the result it stores.
        """
        hit = self.get(key)
        if hit is not None:
            return hit, True

        with self._lock:
            waiter = self._inflight.get(key)
            if waiter is None:
                waiter = self._inflight[key] = threading.Event()
                leader = True
            else:
                leader = False
                self.stats.coalesced += 1

        if not leader:
            waiter.wait(timeout=30)
            cached = self.get(key)
            if cached is not None:
                return cached, True
            # The leader failed. Falling through to call ourselves is
            # better than failing: a stampede is a cost problem, a
            # refused request is a correctness problem.
            return produce(), False

        try:
            value = produce()
            self.put(key, value)
            return value, False
        finally:
            with self._lock:
                self._inflight.pop(key, None)
            waiter.set()

    # -- internals ---------------------------------------------------
    def _touch(self, key: str) -> None:
        if key in self._order:
            self._order.remove(key)
        self._order.append(key)

    def _drop(self, key: str) -> None:
        self._entries.pop(key, None)
        if key in self._order:
            self._order.remove(key)

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._order.clear()
