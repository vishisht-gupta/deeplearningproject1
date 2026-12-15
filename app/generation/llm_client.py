# Async LLM access with production reliability.
#
# v1 declared ``async def generate_answer`` but called the *synchronous* Groq
# client inside it, blocking FastAPI's event loop for the whole LLM call, and
# hard-coded the API key in source. This module:
#
# * uses ``AsyncGroq`` (true non-blocking I/O), key from settings,
# * wraps every call in: circuit breaker → retry(backoff+jitter) →
#   concurrency semaphore → provider rate limiter → timeout,
# * never retries auth/validation errors,
# * tracks token usage and latency, and supports streaming,
# * falls back to cheaper/other models (``LLM_FALLBACK_MODELS``) when the primary
#   model is rate-limited, out of daily quota or failing, so a free-tier limit
#   degrades quality instead of failing the request. The model that answered is
#   recorded on every response.

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Protocol

from app.infrastructure.circuit_breaker import CircuitBreaker
from app.infrastructure.concurrency import TrackedSemaphore
from app.infrastructure.errors import CircuitOpenError, ProviderNotConfiguredError, is_quota_exhausted, is_transient_error
from app.infrastructure.rate_limiter import AsyncTokenBucket
from app.infrastructure.retry import RetryPolicy, retry_async
from app.observability.logger import get_logger
from app.observability.metrics import metrics

log = get_logger(__name__)


@dataclass
class LLMUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, other: "LLMUsage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens


@dataclass
class LLMResponse:
    text: str
    model: str
    usage: LLMUsage = field(default_factory=LLMUsage)
    latency_ms: float = 0.0
    attempts: int = 1
    fallback_used: bool = False
    truncated: bool = False  # the model hit max_tokens (reasoning models spend part of it on hidden reasoning)


def should_fall_back(exc: BaseException) -> bool:
    # Try another model for rate limits, used-up quotas, outages and an open circuit; not for auth/validation errors.
    if isinstance(exc, ProviderNotConfiguredError):
        return False
    return isinstance(exc, CircuitOpenError) or is_quota_exhausted(exc) or is_transient_error(exc)


class ChatProvider(Protocol):
    async def complete(self, messages: list[dict], *, model: str, temperature: float, max_tokens: int) -> LLMResponse: ...

    def stream(
        self, messages: list[dict], *, model: str, temperature: float, max_tokens: int, usage: LLMUsage
    ) -> AsyncIterator[str]: ...


class GroqProvider:
    def __init__(self, api_key: str, timeout_s: float, reasoning_effort: str = "") -> None:
        from groq import AsyncGroq

        # retries are handled by our policy, not the SDK, so they are observable
        self._client = AsyncGroq(api_key=api_key, timeout=timeout_s, max_retries=0)
        self.reasoning_effort = reasoning_effort

    def _extra(self, model: str) -> dict:
        # gpt-oss models accept low/medium/high; other models reject these values, so send it only to gpt-oss
        if self.reasoning_effort and model.startswith("openai/gpt-oss"):
            return {"extra_body": {"reasoning_effort": self.reasoning_effort}}
        return {}

    async def complete(self, messages, *, model, temperature, max_tokens) -> LLMResponse:
        response = await self._client.chat.completions.create(
            model=model, messages=messages, temperature=temperature, max_tokens=max_tokens, **self._extra(model)
        )
        usage = getattr(response, "usage", None)
        return LLMResponse(
            text=response.choices[0].message.content or "",
            truncated=getattr(response.choices[0], "finish_reason", None) == "length",
            model=model,
            usage=LLMUsage(
                prompt_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                completion_tokens=getattr(usage, "completion_tokens", 0) or 0,
            ),
        )

    async def stream(self, messages, *, model, temperature, max_tokens, usage: LLMUsage):
        stream = await self._client.chat.completions.create(
            model=model, messages=messages, temperature=temperature, max_tokens=max_tokens, stream=True,
            **self._extra(model)
        )
        async for chunk in stream:
            if chunk.choices:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield delta
            # Groq reports usage on the final chunk under ``x_groq.usage``
            final_usage = getattr(getattr(chunk, "x_groq", None), "usage", None) or getattr(chunk, "usage", None)
            if final_usage:
                usage.prompt_tokens = getattr(final_usage, "prompt_tokens", 0) or 0
                usage.completion_tokens = getattr(final_usage, "completion_tokens", 0) or 0


class UnconfiguredProvider:
    # Used when GROQ_API_KEY is missing: retrieval still works, generation degrades.

    async def complete(self, messages, **_):
        raise ProviderNotConfiguredError("GROQ_API_KEY is not set")

    async def stream(self, messages, **_):
        raise ProviderNotConfiguredError("GROQ_API_KEY is not set")
        yield ""  # pragma: no cover - makes this an async generator


class ResilientLLMClient:
    def __init__(
        self,
        provider: ChatProvider,
        *,
        model: str,
        temperature: float = 0.2,
        max_tokens: int = 1000,
        timeout_s: float = 30.0,
        retry_policy: RetryPolicy | None = None,
        breaker: CircuitBreaker | None = None,
        limiter: AsyncTokenBucket | None = None,
        semaphore: TrackedSemaphore | None = None,
        name: str = "llm",
        fallback_models: list[str] | None = None,
        breaker_factory=None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.retry_policy = retry_policy or RetryPolicy()
        self.breaker = breaker or CircuitBreaker(name)
        self.limiter = limiter
        self.semaphore = semaphore or TrackedSemaphore(5)
        self.name = name
        self.fallback_models = [m for m in (fallback_models or []) if m and m != model]
        # each fallback model gets its own breaker: the primary's open circuit must not block them
        make_breaker = breaker_factory or (lambda n: CircuitBreaker(n))
        self._breakers = {model: self.breaker, **{m: make_breaker(f"{name}:{m}") for m in self.fallback_models}}
        self.last_model: str = model  # the model that produced the most recent response or stream

    @property
    def configured(self) -> bool:
        return not isinstance(self.provider, UnconfiguredProvider)

    def _breaker(self, model: str) -> CircuitBreaker:
        return self._breakers.get(model, self.breaker)

    async def _attempt(self, messages, model, temperature, max_tokens) -> LLMResponse:
        async def call() -> LLMResponse:
            async with self.semaphore:
                if self.limiter:
                    await self.limiter.acquire()
                return await asyncio.wait_for(
                    self.provider.complete(messages, model=model, temperature=temperature, max_tokens=max_tokens),
                    timeout=self.timeout_s,
                )

        return await self._breaker(model).call(call)

    async def complete(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        # an explicitly requested model (e.g. an evaluation judge) is never swapped for another one
        chain = [model] if model else [self.model, *self.fallback_models]
        temperature = self.temperature if temperature is None else temperature
        max_tokens = max_tokens or self.max_tokens
        start = time.perf_counter()

        def on_retry(attempt: int, exc: BaseException) -> None:
            metrics.inc("llm_retries_total", client=self.name)
            log.warning("llm_retry", extra={"fields": {"client": self.name, "attempt": attempt, "error": type(exc).__name__}})

        for index, current in enumerate(chain):
            try:
                response, attempts = await retry_async(
                    lambda: self._attempt(messages, current, temperature, max_tokens), self.retry_policy, on_retry=on_retry
                )
                break
            except Exception as exc:
                if index + 1 < len(chain) and should_fall_back(exc):
                    metrics.inc("llm_fallbacks_total", client=self.name, model=chain[index + 1])
                    log.warning("llm_fallback", extra={"fields": {"client": self.name, "from": current,
                                                                  "to": chain[index + 1], "error": type(exc).__name__}})
                    continue
                metrics.inc("llm_requests_total", client=self.name, status="error")
                log.error("llm_failed", extra={"fields": {"client": self.name, "error": type(exc).__name__}})
                raise
        response.model = current
        response.fallback_used = current != chain[0]
        self.last_model = current
        response.latency_ms = round((time.perf_counter() - start) * 1000, 1)
        response.attempts = attempts
        metrics.inc("llm_requests_total", client=self.name, status="ok")
        metrics.observe("llm_latency_ms", response.latency_ms, client=self.name)
        metrics.inc("llm_tokens_total", response.usage.total_tokens, client=self.name)
        return response

    async def stream(self, messages: list[dict], usage: LLMUsage, info: dict | None = None) -> AsyncIterator[str]:
        # Stream tokens. Retries, circuit breaker and model fallback apply only until the first token arrives.
        def opener(model: str):
            async def open_stream():
                if self.limiter:
                    await self.limiter.acquire()
                generator = self.provider.stream(
                    messages, model=model, temperature=self.temperature, max_tokens=self.max_tokens, usage=usage
                )
                try:
                    first = await asyncio.wait_for(generator.__anext__(), timeout=self.timeout_s)
                except StopAsyncIteration:
                    first = None
                return generator, first
            return open_stream

        chain = [self.model, *self.fallback_models]
        async with self.semaphore:  # the whole stream counts against the concurrency limit
            for index, current in enumerate(chain):
                try:
                    (generator, first), _ = await retry_async(
                        lambda: self._breaker(current).call(opener(current)), self.retry_policy
                    )
                    break
                except Exception as exc:
                    if index + 1 < len(chain) and should_fall_back(exc):
                        metrics.inc("llm_fallbacks_total", client=self.name, model=chain[index + 1])
                        log.warning("llm_fallback", extra={"fields": {"client": self.name, "from": current,
                                                                      "to": chain[index + 1], "error": type(exc).__name__}})
                        continue
                    metrics.inc("llm_requests_total", client=self.name, status="error")
                    raise
            self.last_model = current
            if info is not None:  # per-call record of which model answered (safe under concurrency)
                info.update(model=current, fallback_used=current != chain[0])
            if first is None:
                return
            yield first
            async for token in generator:
                yield token
        metrics.inc("llm_requests_total", client=self.name, status="ok")
        metrics.inc("llm_tokens_total", usage.total_tokens, client=self.name)
