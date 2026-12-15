"""Structured error types for the Nuva Platform API client."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any

API_KEYS_URL = "https://platform.nuvalab.ai/dashboard/keys"
BILLING_URL = "https://platform.nuvalab.ai/dashboard/billing"


class NuvaError(Exception):
    """Base exception for ComfyUI-Nuva."""


class NuvaInterruptedError(NuvaError):
    """Raised when ComfyUI processing is interrupted and active jobs are cancelled."""


class NuvaApiError(NuvaError):
    """Structured HTTP/API error returned by the Nuva Platform."""

    def __init__(
        self,
        message: str,
        *,
        status: int | None = None,
        code: str | None = None,
        retryable: bool = False,
        request_id: str | None = None,
        details: list[dict[str, Any]] | None = None,
        retry_after_s: float | None = None,
        idempotency_key: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status, self.code, self.retryable = status, code, retryable
        self.request_id, self.details = request_id, details or []
        self.retry_after_s = retry_after_s
        self.idempotency_key = idempotency_key


class NuvaAuthError(NuvaApiError):
    """Missing, invalid, or under-scoped API key."""


class NuvaInsufficientCreditsError(NuvaApiError):
    """HTTP 402 insufficient account credits."""


class NuvaValidationError(NuvaApiError):
    """HTTP 422 or client-side validation error."""


class NuvaRateLimitError(NuvaApiError):
    """HTTP 429 rate-limit error with optional Retry-After delay."""

    def __init__(self, message: str, *, retry_after_s: float | None = None, **kw: Any) -> None:
        super().__init__(message, retryable=True, retry_after_s=retry_after_s, **kw)


class NuvaJobFailedError(NuvaError):
    """Job entered a non-completed terminal state."""

    def __init__(
        self, job_id: str, status: str, *, code: str | None = None, detail: str | None = None
    ) -> None:
        tag = f" [{code}]" if code else ""
        suffix = f": {detail}" if detail else ""
        super().__init__(f"Nuva job {job_id} ended with status '{status}'{tag}{suffix}")
        self.job_id, self.status, self.code, self.detail = job_id, status, code, detail


class NuvaTimeoutError(NuvaError):
    """Polling a Nuva job exceeded the configured timeout."""

    def __init__(self, job_id: str, timeout_s: float, *, detail: str | None = None) -> None:
        extra = f" {detail}" if detail else ""
        super().__init__(f"Nuva job {job_id} did not finish within {timeout_s:.0f}s.{extra}")
        self.job_id, self.timeout_s = job_id, timeout_s


def _parse_retry_after(header: str | None) -> float | None:
    if not header:
        return None
    cleaned = header.strip()
    try:
        val = float(cleaned)
        return val if (math.isfinite(val) and val >= 0) else None
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return None


def parse_api_error(
    status: int, payload: Any, *, retry_after_header: str | None = None
) -> NuvaApiError:
    """Convert an api.nuvalab.ai HTTP error response into a typed NuvaApiError."""
    err = payload.get("error") if isinstance(payload, dict) else None
    req_id = payload.get("request_id") if isinstance(payload, dict) else None
    code = err.get("code") if isinstance(err, dict) else None
    msg = (err.get("message") if isinstance(err, dict) else None) or (
        str(payload) if payload else f"HTTP {status}"
    )
    retryable = bool(
        err.get("retryable", status in (429, 502, 503, 504))
        if isinstance(err, dict)
        else status in (429, 502, 503, 504)
    )
    details = (
        err.get("details") if isinstance(err, dict) and isinstance(err.get("details"), list) else []
    )
    retry_after_s = _parse_retry_after(retry_after_header)
    kw: dict[str, Any] = {"status": status, "request_id": req_id, "details": details}

    if status == 401:
        return NuvaAuthError(
            f"Nuva API authentication failed ({msg}). "
            f"Configure NUVA_API_KEY or ComfyUI Settings -> Nuva ({API_KEYS_URL}).",
            code=code or "UNAUTHORIZED",
            **kw,
        )
    if status == 402:
        return NuvaInsufficientCreditsError(
            f"Insufficient Nuva account credits ({msg}). Add credits at {BILLING_URL}.",
            code=code or "INSUFFICIENT_CREDITS",
            **kw,
        )
    if status == 422:
        lines = [
            f"{d.get('path', '?')}: {d.get('message', '')}"
            for d in details
            if isinstance(d, dict)
        ]
        suffix = f" ({'; '.join(lines)})" if lines else ""
        return NuvaValidationError(
            f"Nuva API validation error: {msg}{suffix}", code=code or "INVALID_INPUT", **kw
        )
    if status == 429:
        return NuvaRateLimitError(
            f"Nuva API rate limit reached: {msg}",
            retry_after_s=retry_after_s,
            code=code or "RATE_LIMITED",
            **kw,
        )
    return NuvaApiError(
        f"Nuva API error (HTTP {status}): {msg}",
        code=code,
        retryable=retryable,
        retry_after_s=retry_after_s,
        **kw,
    )
