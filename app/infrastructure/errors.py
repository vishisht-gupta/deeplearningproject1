from __future__ import annotations

import asyncio
import re

TRANSIENT_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
_TRANSIENT_NAMES = {
    "APIConnectionError",
    "APITimeoutError",
    "RateLimitError",
    "InternalServerError",
    "ServiceUnavailableError",
    "ConnectError",
    "ReadTimeout",
    "ConnectTimeout",
    "RemoteProtocolError",
}


class DocuMindError(Exception):
    # Base class for errors raised by this application.
    pass


class ProviderNotConfiguredError(DocuMindError):
    # A required external provider (e.g. GROQ_API_KEY) is not configured.
    pass


class CircuitOpenError(DocuMindError):
    # The circuit breaker is open; the call was not attempted.
    pass


class IngestionError(DocuMindError):
    pass


def status_code_of(exc: BaseException) -> int | None:
    code = getattr(exc, "status_code", None)
    if code is None:
        response = getattr(exc, "response", None)
        code = getattr(response, "status_code", None)
    return code if isinstance(code, int) else None


_DAILY_QUOTA = re.compile(r"per day|\(TPD\)|\(RPD\)", re.I)
_RETRY_HINT = re.compile(r"try again in ((?:\d+(?:\.\d+)?(?:ms|[hms]))+)", re.I)
_ORG_ID = re.compile(r"org_[A-Za-z0-9]+")


def is_quota_exhausted(exc: BaseException) -> bool:
    # A daily quota (tokens or requests per day) is used up: retrying within seconds cannot help.
    return bool(_DAILY_QUOTA.search(str(exc)))


def describe_error(exc: BaseException, limit: int = 300) -> str:
    # Short, log-safe error text: provider organisation ids removed, the "try again in" hint kept.
    text = _ORG_ID.sub("org_…", " ".join(str(exc).split()))
    hint = _RETRY_HINT.search(text)
    if len(text) > limit:
        text = text[:limit].rstrip() + " …"
        if hint and hint.group(0) not in text:
            text += f" {hint.group(0)}"
    return text


def retry_hint(text: str | None) -> str | None:
    # The provider's suggested wait ("7m12.5s") from an error text, if it gives one.
    match = _RETRY_HINT.search(text or "")
    return match.group(1) if match else None


def is_transient_error(exc: BaseException) -> bool:
    # Retry timeouts, connection problems, 429 and 5xx. Never retry 400/401/403/404 or a used-up daily quota.
    if isinstance(exc, (CircuitOpenError, ProviderNotConfiguredError)):
        return False
    if is_quota_exhausted(exc):
        return False
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError, ConnectionError)):
        return True
    code = status_code_of(exc)
    if code is not None:
        return code in TRANSIENT_STATUS
    return any(cls.__name__ in _TRANSIENT_NAMES for cls in type(exc).__mro__)


def retry_after_seconds(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    value = headers.get("retry-after")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None
