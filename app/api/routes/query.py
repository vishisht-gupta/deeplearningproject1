from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Path as PathParam, status
from fastapi.responses import StreamingResponse

from app.api.deps import get_container, get_tenant, query_quota, rate_limit
from app.api.schemas.request import SESSION_PATTERN, QueryRequest
from app.api.schemas.response import QueryResponse
from app.container import Container
from app.services.query_service import UnknownDocumentError

router = APIRouter(tags=["query"])


@router.post("/query", response_model=QueryResponse, dependencies=[Depends(rate_limit), Depends(query_quota)])
async def query(body: QueryRequest, container: Container = Depends(get_container), tenant: str = Depends(get_tenant)):
    try:
        return await container.query_service.answer(body.query, body.conversation_id, body.document_ids, tenant)
    except UnknownDocumentError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc


@router.post("/query/stream", dependencies=[Depends(rate_limit), Depends(query_quota)])
async def query_stream(
    body: QueryRequest, container: Container = Depends(get_container), tenant: str = Depends(get_tenant)
):
    # Server-sent events: `meta`, then `token` events, then `done` with citations + verification.
    try:
        events = container.query_service.stream(body.query, body.conversation_id, body.document_ids, tenant)
    except UnknownDocumentError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    return StreamingResponse(
        events,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.delete("/conversations/{conversation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def clear_conversation(
    conversation_id: str = PathParam(..., pattern=SESSION_PATTERN),
    container: Container = Depends(get_container),
    tenant: str = Depends(get_tenant),
):
    await container.query_service.clear_conversation(conversation_id, tenant)
