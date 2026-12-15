# Async circuit breaker.
#
# CLOSED --(N consecutive failures)--> OPEN --(recovery period)--> HALF_OPEN
#    ^                                                        |
#    +--------------(trial call succeeds)---------------------+
#                    (trial call fails → OPEN again)

from __future__ import annotations

import asyncio
import time
from enum import Enum
from typing import Awaitable, Callable, TypeVar

from app.infrastructure.errors import CircuitOpenError, is_transient_error

T = TypeVar("T")


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout_s: float = 30.0,
        counts_as_failure: Callable[[BaseException], bool] = is_transient_error,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self.counts_as_failure = counts_as_failure
        self._clock = clock
        self._state = CircuitState.CLOSED
        self._failures = 0
        self._opened_at = 0.0
        self._trial_in_flight = False
        self._lock = asyncio.Lock()

    @property
    def state(self) -> CircuitState:
        if self._state == CircuitState.OPEN and self._clock() - self._opened_at >= self.recovery_timeout_s:
            return CircuitState.HALF_OPEN
        return self._state

    async def _before(self) -> None:
        async with self._lock:
            state = self.state
            if state == CircuitState.OPEN:
                remaining = self.recovery_timeout_s - (self._clock() - self._opened_at)
                raise CircuitOpenError(f"circuit '{self.name}' is open; retry in {remaining:.0f}s")
            if state == CircuitState.HALF_OPEN:
                if self._trial_in_flight:
                    raise CircuitOpenError(f"circuit '{self.name}' is half-open; trial call in progress")
                self._state = CircuitState.HALF_OPEN
                self._trial_in_flight = True

    async def _on_success(self) -> None:
        async with self._lock:
            self._state = CircuitState.CLOSED
            self._failures = 0
            self._trial_in_flight = False

    async def _on_failure(self, exc: BaseException) -> None:
        async with self._lock:
            was_trial = self._trial_in_flight
            self._trial_in_flight = False
            if not self.counts_as_failure(exc):
                if was_trial:  # a non-transient error still proves the provider is reachable
                    self._state = CircuitState.CLOSED
                    self._failures = 0
                return
            self._failures += 1
            if was_trial or self._failures >= self.failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = self._clock()

    async def call(self, fn: Callable[[], Awaitable[T]]) -> T:
        await self._before()
        try:
            result = await fn()
        except BaseException as exc:
            await self._on_failure(exc)
            raise
        await self._on_success()
        return result

    def snapshot(self) -> dict:
        return {"name": self.name, "state": self.state.value, "consecutive_failures": self._failures}
