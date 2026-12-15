# Key-value backends: Redis (async) with an in-memory fallback for local dev/tests.

from __future__ import annotations

import asyncio
import time
from typing import Protocol

from app.observability.logger import get_logger

log = get_logger(__name__)


class KeyValueStore(Protocol):
    backend: str

    async def get(self, key: str) -> str | None: ...

    async def set(self, key: str, value: str, ttl_s: int | None = None) -> None: ...

    async def delete(self, key: str) -> None: ...

    async def ping(self) -> bool: ...

    async def close(self) -> None: ...


class InMemoryKeyValueStore:
    backend = "memory"

    def __init__(self, max_items: int = 10_000) -> None:
        self._data: dict[str, tuple[str, float | None]] = {}
        self._lock = asyncio.Lock()
        self.max_items = max_items

    async def get(self, key: str) -> str | None:
        async with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            value, expires = item
            if expires is not None and expires < time.monotonic():
                del self._data[key]
                return None
            return value

    async def set(self, key: str, value: str, ttl_s: int | None = None) -> None:
        async with self._lock:
            if len(self._data) >= self.max_items and key not in self._data:
                self._data.pop(next(iter(self._data)))
            self._data[key] = (value, time.monotonic() + ttl_s if ttl_s else None)

    async def delete(self, key: str) -> None:
        async with self._lock:
            self._data.pop(key, None)

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        return None


class RedisKeyValueStore:
    backend = "redis"

    def __init__(self, url: str) -> None:
        import redis.asyncio as redis

        self._client = redis.from_url(url, decode_responses=True, socket_timeout=2, socket_connect_timeout=2)

    async def get(self, key):
        return await self._client.get(key)

    async def set(self, key, value, ttl_s=None):
        if ttl_s:
            await self._client.setex(key, ttl_s, value)
        else:
            await self._client.set(key, value)

    async def delete(self, key):
        await self._client.delete(key)

    async def ping(self) -> bool:
        try:
            return bool(await self._client.ping())
        except Exception:
            return False

    async def close(self) -> None:
        await self._client.aclose()


async def create_kv_store(url: str, required: bool = False) -> KeyValueStore:
    store = RedisKeyValueStore(url)
    if await store.ping():
        log.info("kv_store_ready", extra={"fields": {"backend": "redis"}})
        return store
    await store.close()
    if required:
        raise RuntimeError(f"Redis is required but not reachable at {url}")
    log.warning("redis_unavailable_using_memory", extra={"fields": {"backend": "memory"}})
    return InMemoryKeyValueStore()
