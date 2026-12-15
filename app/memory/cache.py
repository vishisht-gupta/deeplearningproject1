from __future__ import annotations

import hashlib
import json
import re
from typing import Sequence

from app.memory.store import KeyValueStore
from app.observability.metrics import metrics


def normalize_query(query: str) -> str:
    return re.sub(r"\s+", " ", query.strip().lower()).rstrip("?.! ")


class AnswerCache:
    def __init__(self, kv: KeyValueStore, ttl_s: int = 3600, enabled: bool = True) -> None:
        self.kv = kv
        self.ttl_s = ttl_s
        self.enabled = enabled

    @staticmethod
    def make_key(
        tenant: str,
        query: str,
        document_ids: Sequence[str] | None,
        corpus_version: int,
        model: str,
        prompt_version: str,
    ) -> str:
        scope = ",".join(sorted(document_ids)) if document_ids else "*"
        material = "|".join([tenant, normalize_query(query), scope, str(corpus_version), model, prompt_version])
        return "cache:answer:" + hashlib.sha256(material.encode()).hexdigest()

    async def get(self, key: str) -> dict | None:
        if not self.enabled:
            return None
        raw = await self.kv.get(key)
        metrics.inc("cache_lookups_total", result="hit" if raw else "miss")
        return json.loads(raw) if raw else None

    async def set(self, key: str, value: dict) -> None:
        if self.enabled:
            await self.kv.set(key, json.dumps(value, default=str), self.ttl_s)
