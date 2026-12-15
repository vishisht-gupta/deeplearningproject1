# Session-isolated, bounded conversation memory.
#
# Key: ``conv:{tenant}:{session_id}`` with a sliding TTL. Only the last N turns
# are stored; older turns are compressed into a short "earlier topics" list
# (deterministic summarisation – no extra LLM call), and stored answers are
# truncated so history can never blow up the prompt.

from __future__ import annotations

import json

from app.memory.store import KeyValueStore


class ConversationMemory:
    def __init__(
        self,
        kv: KeyValueStore,
        ttl_s: int = 86400,
        max_turns: int = 10,
        max_answer_chars: int = 1200,
        max_summary_items: int = 6,
    ) -> None:
        self.kv = kv
        self.ttl_s = ttl_s
        self.max_turns = max_turns
        self.max_answer_chars = max_answer_chars
        self.max_summary_items = max_summary_items

    @staticmethod
    def _key(tenant: str, session_id: str) -> str:
        return f"conv:{tenant}:{session_id}"

    async def load(self, tenant: str, session_id: str) -> dict:
        raw = await self.kv.get(self._key(tenant, session_id))
        if not raw:
            return {"summary": [], "turns": []}
        data = json.loads(raw)
        if isinstance(data, list):  # v1 format: plain list of turns
            data = {"summary": [], "turns": data}
        return data

    async def get_history(self, tenant: str, session_id: str) -> tuple[list[dict], list[str]]:
        data = await self.load(tenant, session_id)
        return data.get("turns", []), data.get("summary", [])

    async def append(self, tenant: str, session_id: str, query: str, answer: str) -> None:
        data = await self.load(tenant, session_id)
        if len(answer) > self.max_answer_chars:
            answer = answer[: self.max_answer_chars].rsplit(" ", 1)[0] + " …"
        turns = data["turns"] + [{"query": query, "answer": answer}]
        summary = data.get("summary", [])
        while len(turns) > self.max_turns:
            dropped = turns.pop(0)
            summary = (summary + [dropped["query"][:120]])[-self.max_summary_items :]
        await self.kv.set(
            self._key(tenant, session_id), json.dumps({"summary": summary, "turns": turns}), self.ttl_s
        )

    async def clear(self, tenant: str, session_id: str) -> None:
        await self.kv.delete(self._key(tenant, session_id))
