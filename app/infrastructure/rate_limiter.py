# Token-bucket rate limiters.
#
# * ``AsyncTokenBucket`` – waits for a token; used to stay under the LLM
#   provider's requests-per-minute limit instead of collecting 429s.
# * ``KeyedRateLimiter`` – non-blocking per-client limiter for the public API.
# * ``DailyQuota`` – per-client count of requests in the current UTC day.

from __future__ import annotations

import asyncio
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from typing import Callable


class AsyncTokenBucket:
    def __init__(self, rate_per_minute: float, burst: int | None = None, clock: Callable[[], float] = time.monotonic):
        if rate_per_minute <= 0:
            raise ValueError("rate_per_minute must be positive")
        self.rate_per_s = rate_per_minute / 60.0
        self.capacity = float(burst if burst is not None else max(1, int(rate_per_minute // 6)))
        self._tokens = self.capacity
        self._clock = clock
        self._updated = clock()
        self._lock = asyncio.Lock()

    def _refill(self) -> None:
        now = self._clock()
        self._tokens = min(self.capacity, self._tokens + (now - self._updated) * self.rate_per_s)
        self._updated = now

    async def acquire(self, max_wait_s: float = 60.0) -> float:
        # Take one token, sleeping if needed. Returns seconds waited.
        waited = 0.0
        async with self._lock:
            while True:
                self._refill()
                if self._tokens >= 1:
                    self._tokens -= 1
                    return waited
                delay = (1 - self._tokens) / self.rate_per_s
                if waited + delay > max_wait_s:
                    raise TimeoutError("rate limiter wait exceeded")
                await asyncio.sleep(delay)
                waited += delay


class KeyedRateLimiter:
    def __init__(self, rate_per_minute: float, burst: int | None = None, max_keys: int = 10_000):
        self.rate_per_s = rate_per_minute / 60.0
        self.capacity = float(burst if burst is not None else max(1, int(rate_per_minute)))
        self.max_keys = max_keys
        self._buckets: OrderedDict[str, tuple[float, float]] = OrderedDict()
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            tokens, updated = self._buckets.pop(key, (self.capacity, now))
            tokens = min(self.capacity, tokens + (now - updated) * self.rate_per_s)
            allowed = tokens >= 1
            if allowed:
                tokens -= 1
            self._buckets[key] = (tokens, now)
            while len(self._buckets) > self.max_keys:
                self._buckets.popitem(last=False)
            return allowed


def _utc_day() -> str:
    return datetime.now(timezone.utc).date().isoformat()


class DailyQuota:
    # Counts requests per key for the current UTC day; every count resets at midnight UTC.
    #
    # In-process (one worker per replica, see the Dockerfile). Several replicas would each keep their own
    # count; move it to Redis INCR + EXPIRE for a shared limit.

    def __init__(self, day: Callable[[], str] = _utc_day) -> None:
        self._day_fn = day
        self._day = day()
        self._counts: dict[str, int] = {}
        self._lock = threading.Lock()

    def _roll(self) -> None:
        today = self._day_fn()
        if today != self._day:
            self._day, self._counts = today, {}

    def used(self, key: str) -> int:
        with self._lock:
            self._roll()
            return self._counts.get(key, 0)

    def take(self, key: str, limit: int) -> bool:
        # Count one request; False (and nothing counted) once ``limit`` is reached. limit <= 0 = unlimited.
        with self._lock:
            self._roll()
            used = self._counts.get(key, 0)
            if limit > 0 and used >= limit:
                return False
            self._counts[key] = used + 1
            return True
