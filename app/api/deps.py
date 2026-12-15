from __future__ import annotations

import hashlib
import hmac
import re

from fastapi import Depends, HTTPException, Request, status

from app.config import SHARED_OWNER
from app.container import Container

# A browser's private space: a random id the frontend creates once and keeps in localStorage.
SESSION_HEADER = "x-session-id"
_SESSION_ID = re.compile(r"^[A-Za-z0-9_-]{16,64}$")


def get_container(request: Request) -> Container:
    return request.app.state.container


def client_ip(request: Request, trust_proxy_headers: bool = False) -> str:
    # The caller's IP. Behind a proxy (HF Spaces, Render, Fly) the socket address is the proxy's own,
    # so with ``trust_proxy_headers`` the first X-Forwarded-For entry is used instead.
    if trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        if forwarded:
            return forwarded[:64]
    return request.client.host if request.client else "unknown"


def get_tenant(request: Request, container: Container = Depends(get_container)) -> str:
    # Who is calling, which decides whose documents they see.
    #
    # * X-API-Key matching API_KEYS → that key's tenant (wins in every mode).
    # * PUBLIC_MODE → a private tenant per browser, from X-Session-ID.
    # * Neither (local development) → the single "default" tenant.
    settings = container.settings
    supplied = request.headers.get("x-api-key", "")
    for key in settings.api_keys:
        secret = key.get_secret_value()
        if supplied and hmac.compare_digest(supplied, secret):
            return "key_" + hashlib.sha256(secret.encode()).hexdigest()[:10]
    if supplied or (settings.api_keys and not settings.public_mode):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid X-API-Key")
    if settings.public_mode:
        session = request.headers.get(SESSION_HEADER, "")
        if not _SESSION_ID.match(session):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "missing or invalid X-Session-ID (reload the page)")
        return "anon_" + hashlib.sha256(session.encode()).hexdigest()[:16]
    return SHARED_OWNER


def shared_owner(container: Container) -> str | None:
    # Owner whose documents every tenant may read: the seed/demo documents, in public mode only.
    return SHARED_OWNER if container.settings.public_mode else None


def rate_limit(
    request: Request, container: Container = Depends(get_container), tenant: str = Depends(get_tenant)
) -> None:
    ip = client_ip(request, container.settings.trust_proxy_headers)
    allowed = container.api_limiter.allow(tenant if tenant != SHARED_OWNER else ip)
    if allowed and container.ip_limiter is not None and container.settings.public_mode:
        allowed = container.ip_limiter.allow(ip)
    if not allowed:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "rate limit exceeded", headers={"Retry-After": "10"})


def query_quota(
    request: Request, container: Container = Depends(get_container), tenant: str = Depends(get_tenant)
) -> None:
    # Daily question limits, so one visitor cannot spend the whole LLM quota for everyone.
    s = container.settings
    checks = [(f"tenant:{tenant}", s.daily_queries_per_user, "you")]
    if s.daily_queries_per_ip > 0:
        checks.append((f"ip:{client_ip(request, s.trust_proxy_headers)}", s.daily_queries_per_ip, "your network"))
    for key, limit, who in checks:
        if limit > 0 and container.quota.used(key) >= limit:
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                f"daily limit reached: {who} can ask {limit} questions per day; it resets at 00:00 UTC",
                headers={"Retry-After": "3600"},
            )
    for key, limit, _ in checks:
        container.quota.take(key, limit)


def queries_left(container: Container, tenant: str) -> int | None:
    limit = container.settings.daily_queries_per_user
    return None if limit <= 0 else max(0, limit - container.quota.used(f"tenant:{tenant}"))
