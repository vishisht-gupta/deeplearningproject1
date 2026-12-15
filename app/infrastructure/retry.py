# Retry with exponential backoff + jitter (tenacity), honouring Retry-After.

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass
from typing import Awaitable, Callable, TypeVar

from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt

from app.infrastructure.errors import is_transient_error, retry_after_seconds

T = TypeVar("T")


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 2  # retries after the first attempt
    base_delay_s: float = 1.0  # 1s, 2s, 4s ...
    max_delay_s: float = 10.0
    jitter: float = 0.25  # +0..25% random jitter to avoid synchronized retry bursts

    def delay(self, attempt_number: int, exc: BaseException | None = None) -> float:
        hinted = retry_after_seconds(exc) if exc else None
        if hinted is not None:
            return min(hinted, self.max_delay_s)
        delay = min(self.base_delay_s * (2 ** (attempt_number - 1)), self.max_delay_s)
        return delay * (1 + random.uniform(0, self.jitter))


async def retry_async(
    fn: Callable[[], Awaitable[T]],
    policy: RetryPolicy,
    *,
    is_retryable: Callable[[BaseException], bool] = is_transient_error,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    on_retry: Callable[[int, BaseException], None] | None = None,
) -> tuple[T, int]:
    # Run ``fn`` with retries. Returns (result, attempts_used).

    def wait(state) -> float:
        exc = state.outcome.exception() if state.outcome else None
        if on_retry and exc is not None:
            on_retry(state.attempt_number, exc)
        return policy.delay(state.attempt_number, exc)

    attempts = 0
    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(policy.max_retries + 1),
        wait=wait,
        retry=retry_if_exception(is_retryable),
        sleep=sleep,
        reraise=True,
    ):
        with attempt:
            attempts = attempt.retry_state.attempt_number
            result = await fn()
    return result, attempts
