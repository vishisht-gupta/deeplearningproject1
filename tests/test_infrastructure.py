from __future__ import annotations

import asyncio

import pytest

from app.generation.llm_client import ResilientLLMClient
from app.infrastructure.circuit_breaker import CircuitBreaker, CircuitState
from app.infrastructure.concurrency import TrackedSemaphore, gather_bounded
from app.infrastructure.errors import CircuitOpenError, is_transient_error
from app.infrastructure.rate_limiter import AsyncTokenBucket, KeyedRateLimiter
from app.infrastructure.retry import RetryPolicy, retry_async
from app.memory.cache import AnswerCache
from app.memory.conversation import ConversationMemory
from app.memory.store import InMemoryKeyValueStore
from tests.conftest import AuthError, FakeChatProvider, TransientError

FAST = RetryPolicy(max_retries=2, base_delay_s=0.001)


def test_transient_classification():
    assert is_transient_error(TransientError()) and is_transient_error(asyncio.TimeoutError())
    assert not is_transient_error(AuthError()) and not is_transient_error(ValueError())


async def test_retry_recovers_from_transient_errors():
    calls = []

    async def flaky():
        calls.append(1)
        if len(calls) < 3:
            raise TransientError()
        return "ok"

    result, attempts = await retry_async(flaky, FAST)
    assert result == "ok" and attempts == 3


async def test_retry_never_retries_auth_errors():
    calls = []

    async def unauthorized():
        calls.append(1)
        raise AuthError()

    with pytest.raises(AuthError):
        await retry_async(unauthorized, FAST)
    assert len(calls) == 1


def test_backoff_grows_and_respects_retry_after():
    policy = RetryPolicy(base_delay_s=1.0, jitter=0.0, max_delay_s=10)
    assert [policy.delay(n) for n in (1, 2, 3)] == [1.0, 2.0, 4.0]

    class Limited(Exception):
        class response:  # noqa: N801
            headers = {"retry-after": "7"}

    assert policy.delay(1, Limited()) == 7.0


async def test_circuit_breaker_opens_half_opens_and_closes():
    now = [0.0]
    breaker = CircuitBreaker("t", failure_threshold=2, recovery_timeout_s=10, clock=lambda: now[0])

    async def fail():
        raise TransientError()

    async def ok():
        return "ok"

    for _ in range(2):
        with pytest.raises(TransientError):
            await breaker.call(fail)
    assert breaker.state == CircuitState.OPEN
    with pytest.raises(CircuitOpenError):
        await breaker.call(ok)

    now[0] = 11  # recovery period elapsed -> one trial call allowed
    assert breaker.state == CircuitState.HALF_OPEN
    assert await breaker.call(ok) == "ok"
    assert breaker.state == CircuitState.CLOSED


async def test_failed_trial_reopens_circuit_and_client_errors_do_not_count():
    now = [0.0]
    breaker = CircuitBreaker("t", failure_threshold=1, recovery_timeout_s=5, clock=lambda: now[0])

    async def bad_request():
        raise AuthError()

    for _ in range(3):
        with pytest.raises(AuthError):
            await breaker.call(bad_request)
    assert breaker.state == CircuitState.CLOSED

    async def fail():
        raise TransientError()

    with pytest.raises(TransientError):
        await breaker.call(fail)
    now[0] = 6
    with pytest.raises(TransientError):
        await breaker.call(fail)
    assert breaker.state == CircuitState.OPEN


async def test_token_bucket_and_keyed_limiter():
    bucket = AsyncTokenBucket(rate_per_minute=6000, burst=2)
    waits = [await bucket.acquire() for _ in range(3)]
    assert waits[0] == 0 and waits[1] == 0 and waits[2] > 0
    limiter = KeyedRateLimiter(rate_per_minute=60, burst=2)
    assert [limiter.allow("ip") for _ in range(3)] == [True, True, False]
    assert limiter.allow("other-ip")


async def test_semaphore_bounds_concurrency():
    sem = TrackedSemaphore(2)
    peak = 0

    async def work():
        nonlocal peak
        async with sem:
            peak = max(peak, sem.in_flight)
            await asyncio.sleep(0.01)

    await asyncio.gather(*(work() for _ in range(6)))
    assert peak == 2
    results = await gather_bounded([asyncio.sleep(0, result=i) for i in range(5)], limit=2)
    assert results == [0, 1, 2, 3, 4]


async def test_resilient_client_retries_then_succeeds_and_counts_tokens():
    provider = FakeChatProvider(script=[TransientError(), "Answer [S1]"])
    client = ResilientLLMClient(provider, model="m", retry_policy=FAST)
    response = await client.complete([{"role": "user", "content": "hi"}])
    assert response.text == "Answer [S1]" and response.attempts == 2 and response.usage.total_tokens == 120


async def test_resilient_client_times_out():
    class Slow:
        async def complete(self, *a, **k):
            await asyncio.sleep(1)

    client = ResilientLLMClient(Slow(), model="m", timeout_s=0.01, retry_policy=RetryPolicy(max_retries=1, base_delay_s=0.001))
    with pytest.raises(asyncio.TimeoutError):
        await client.complete([{"role": "user", "content": "hi"}])


async def test_streaming_yields_tokens_and_usage():
    from app.generation.llm_client import LLMUsage

    client = ResilientLLMClient(FakeChatProvider(script=["one two three"]), model="m", retry_policy=FAST)
    usage = LLMUsage()
    tokens = [t async for t in client.stream([{"role": "user", "content": "x"}], usage)]
    assert "".join(tokens).split() == ["one", "two", "three"] and usage.total_tokens == 120


async def test_conversation_memory_is_bounded_and_isolated():
    memory = ConversationMemory(InMemoryKeyValueStore(), max_turns=2, max_answer_chars=20)
    for i in range(4):
        await memory.append("t1", "s1", f"question {i}", "a" * 50)
    turns, summary = await memory.get_history("t1", "s1")
    assert [t["query"] for t in turns] == ["question 2", "question 3"]
    assert summary == ["question 0", "question 1"]
    assert len(turns[0]["answer"]) <= 22
    assert (await memory.get_history("t2", "s1")) == ([], [])


async def test_cache_key_changes_with_corpus_version_and_tenant():
    key = AnswerCache.make_key("t", "What is variance?", None, 1, "m", "v2")
    assert key == AnswerCache.make_key("t", "  what is VARIANCE ", None, 1, "m", "v2")
    assert key != AnswerCache.make_key("t", "What is variance?", None, 2, "m", "v2")
    assert key != AnswerCache.make_key("other", "What is variance?", None, 1, "m", "v2")
    cache = AnswerCache(InMemoryKeyValueStore(), ttl_s=60)
    await cache.set(key, {"answer": "x"})
    assert (await cache.get(key)) == {"answer": "x"}


async def test_in_memory_store_ttl():
    kv = InMemoryKeyValueStore()
    await kv.set("k", "v", ttl_s=1)
    assert await kv.get("k") == "v"
    kv._data["k"] = ("v", 0.0)  # force expiry
    assert await kv.get("k") is None


def test_daily_quota_is_not_retried_and_error_text_is_log_safe():
    from app.infrastructure.errors import describe_error, is_quota_exhausted, retry_hint

    class RateLimitError(Exception):
        status_code = 429

    daily = RateLimitError(
        "Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` in organization "
        "`org_01abcDEF` service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199500, Requested 1800. "
        + "x" * 300 + " Please try again in 9m43.2s. Need more tokens?'}}")
    minute = RateLimitError("Rate limit reached ... on tokens per minute (TPM): Limit 8000. Please try again in 1.2s.")
    assert is_quota_exhausted(daily) and not is_transient_error(daily)
    assert not is_quota_exhausted(minute) and is_transient_error(minute)
    text = describe_error(daily)
    assert "org_01abcDEF" not in text and "try again in 9m43.2s" in text and len(text) < 340
    assert retry_hint(text) == "9m43.2s" and retry_hint("no hint") is None


class ModelAwareProvider:
    # Fails for the listed models with the given error; answers for others. Records which models were called.

    def __init__(self, failing: dict) -> None:
        self.failing, self.calls = failing, []

    async def complete(self, messages, *, model, temperature, max_tokens):
        from app.generation.llm_client import LLMResponse, LLMUsage

        self.calls.append(model)
        if model in self.failing:
            raise self.failing[model]
        return LLMResponse(text=f"answer from {model} [S1]", model=model, usage=LLMUsage(10, 5))

    async def stream(self, messages, *, model, temperature, max_tokens, usage):
        self.calls.append(model)
        if model in self.failing:
            raise self.failing[model]
        yield f"streamed by {model}"


class QuotaError(Exception):
    status_code = 429

    def __init__(self):
        super().__init__("Rate limit reached ... on tokens per day (TPD): Limit 200000. Please try again in 9m1s.")


async def test_fallback_model_answers_when_primary_is_out_of_quota():
    provider = ModelAwareProvider({"big": QuotaError()})
    client = ResilientLLMClient(provider, model="big", fallback_models=["small"], retry_policy=FAST)
    response = await client.complete([{"role": "user", "content": "q"}])
    assert response.text == "answer from small [S1]" and response.model == "small" and response.fallback_used
    assert provider.calls == ["big", "small"]  # a used-up daily quota is not retried on the same model


async def test_fallback_after_retries_on_transient_errors_and_not_on_auth_errors():
    provider = ModelAwareProvider({"big": TransientError()})
    client = ResilientLLMClient(provider, model="big", fallback_models=["small"], retry_policy=FAST)
    response = await client.complete([{"role": "user", "content": "q"}])
    assert provider.calls == ["big", "big", "big", "small"] and response.model == "small"

    provider = ModelAwareProvider({"big": AuthError()})
    client = ResilientLLMClient(provider, model="big", fallback_models=["small"], retry_policy=FAST)
    with pytest.raises(AuthError):  # a bad key fails on every model: do not mask it
        await client.complete([{"role": "user", "content": "q"}])
    assert provider.calls == ["big"]


async def test_explicit_model_is_never_swapped_and_all_failing_raises():
    provider = ModelAwareProvider({"judge": QuotaError()})
    client = ResilientLLMClient(provider, model="big", fallback_models=["small"], retry_policy=FAST)
    with pytest.raises(QuotaError):  # an evaluation judge must not silently become another model
        await client.complete([{"role": "user", "content": "q"}], model="judge")
    provider = ModelAwareProvider({"big": QuotaError(), "small": QuotaError()})
    client = ResilientLLMClient(provider, model="big", fallback_models=["small"], retry_policy=FAST)
    with pytest.raises(QuotaError):
        await client.complete([{"role": "user", "content": "q"}])
    ok = await ResilientLLMClient(ModelAwareProvider({}), model="big", fallback_models=["small"], retry_policy=FAST).complete(
        [{"role": "user", "content": "q"}])
    assert ok.model == "big" and not ok.fallback_used


async def test_open_primary_circuit_does_not_block_the_fallback_and_streaming_falls_back():
    from app.generation.llm_client import LLMUsage

    provider = ModelAwareProvider({"big": TransientError()})
    client = ResilientLLMClient(provider, model="big", fallback_models=["small"], retry_policy=RetryPolicy(max_retries=0),
                                breaker=CircuitBreaker("big", failure_threshold=1))
    await client.complete([{"role": "user", "content": "q"}])  # opens the primary circuit
    provider.calls.clear()
    response = await client.complete([{"role": "user", "content": "q"}])
    assert provider.calls == ["small"] and response.model == "small"  # primary skipped instantly (circuit open)

    info: dict = {}
    tokens = [t async for t in client.stream([{"role": "user", "content": "q"}], LLMUsage(), info)]
    assert tokens == ["streamed by small"] and info == {"model": "small", "fallback_used": True}
