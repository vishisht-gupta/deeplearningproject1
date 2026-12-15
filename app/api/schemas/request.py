from __future__ import annotations

from pydantic import BaseModel, Field

SESSION_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
DOCUMENT_ID_PATTERN = r"^[a-f0-9]{16}$"


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    conversation_id: str = Field(..., pattern=SESSION_PATTERN)
    document_ids: list[str] | None = Field(
        default=None, max_length=20, description="Restrict retrieval to these documents (default: all)."
    )
