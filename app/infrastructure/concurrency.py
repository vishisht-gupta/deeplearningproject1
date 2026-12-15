from __future__ import annotations

import asyncio
from typing import Awaitable, Iterable, TypeVar

T = TypeVar("T")


class TrackedSemaphore:
    # asyncio.Semaphore that exposes in-flight / waiting counts for metrics.

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._sem = asyncio.Semaphore(limit)
        self.in_flight = 0
        self.waiting = 0

    async def __aenter__(self) -> "TrackedSemaphore":
        self.waiting += 1
        try:
            await self._sem.acquire()
        finally:
            self.waiting -= 1
        self.in_flight += 1
        return self

    async def __aexit__(self, *exc) -> None:
        self.in_flight -= 1
        self._sem.release()

    def snapshot(self) -> dict:
        return {"limit": self.limit, "in_flight": self.in_flight, "waiting": self.waiting}


async def gather_bounded(coros: Iterable[Awaitable[T]], limit: int) -> list[T | BaseException]:
    # Run awaitables with at most ``limit`` concurrently; exceptions are returned, not raised.
    sem = asyncio.Semaphore(limit)

    async def run(coro: Awaitable[T]) -> T:
        async with sem:
            return await coro

    return await asyncio.gather(*(run(c) for c in coros), return_exceptions=True)
