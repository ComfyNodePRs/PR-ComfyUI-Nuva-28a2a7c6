"""Pure aiohttp asynchronous client for the Nuva Platform API."""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import aiohttp

from .auth import get_base_url, resolve_api_key
from .errors import (
    API_KEYS_URL,
    NuvaApiError,
    NuvaAuthError,
    NuvaInterruptedError,
    NuvaJobFailedError,
    NuvaRateLimitError,
    NuvaTimeoutError,
    NuvaValidationError,
    parse_api_error,
)

logger = logging.getLogger(__name__)
CLIENT_USER_AGENT = "ComfyUI-Nuva/1.0.0"
TERMINAL_JOB_STATUSES = frozenset({"completed", "failed", "cancelled", "expired"})
NON_VIDEO_ROLES = frozenset({"poster", "thumbnail", "audio"})
INTERRUPT_SLICE_S = 0.25


def _is_video_output(item: dict[str, Any]) -> bool:
    if item.get("expired") or not item.get("download_url"):
        return False
    role = str(item.get("role") or "").lower()
    if role in NON_VIDEO_ROLES:
        return False
    kind = item.get("kind")
    if kind is not None and str(kind).lower() != "video":
        return False
    mime = item.get("mime")
    if mime is not None and not str(mime).lower().startswith("video/"):
        return False
    return role == "primary" or kind == "video" or str(mime or "").lower().startswith("video/")


def extract_primary_download_url(job: dict[str, Any]) -> str | None:
    """Return an available primary video download_url from JobOut (never a poster/thumbnail)."""
    outputs = job.get("outputs")
    if not isinstance(outputs, list):
        return None
    for primary_only in (True, False):
        for item in outputs:
            if not isinstance(item, dict) or not _is_video_output(item):
                continue
            if not primary_only or str(item.get("role") or "").lower() == "primary":
                return str(item["download_url"])
    return None


def extract_job_cost_usd(job: dict[str, Any]) -> float:
    """Extract numeric USD cost from JobOut.billing."""
    billing = job.get("billing")
    if not isinstance(billing, dict):
        return 0.0
    if isinstance(micros := billing.get("cost_micros"), (int, float)):
        return float(micros) / 1_000_000.0
    try:
        return float(billing.get("cost_usd", 0.0))
    except (TypeError, ValueError):
        return 0.0


async def _sleep_with_interrupt(
    seconds: float, is_interrupted: Callable[[], bool] | None
) -> bool:
    if seconds <= 0:
        return bool(is_interrupted and is_interrupted())
    deadline = time.monotonic() + seconds
    while True:
        if is_interrupted and is_interrupted():
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        await asyncio.sleep(min(INTERRUPT_SLICE_S, remaining))


class NuvaClient:
    """Asynchronous Nuva Platform REST API client using aiohttp."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        key_file: Path | None = None,
        session: aiohttp.ClientSession | None = None,
        poll_interval_s: float = 4.0,
        max_poll_seconds: float = 900.0,
        request_timeout_s: float = 60.0,
        max_submit_retries: int = 2,
        cancel_retry_delays: tuple[float, ...] = (0.25, 0.5, 1.0),
    ) -> None:
        self.api_key, _ = resolve_api_key(explicit=api_key, key_file=key_file)
        self.base_url = get_base_url(base_url)
        self._external_session = session
        self._owned_session: aiohttp.ClientSession | None = None
        self.poll_interval_s = max(0.01, float(poll_interval_s))
        self.max_poll_seconds = max(0.1, float(max_poll_seconds))
        self.request_timeout_s = max(1.0, float(request_timeout_s))
        self.max_submit_retries = max(0, int(max_submit_retries))
        self.cancel_retry_delays = tuple(max(0.0, float(d)) for d in cancel_retry_delays)

    async def __aenter__(self) -> NuvaClient:  # noqa: PYI034
        self._ensure_session()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._external_session is not None:
            return self._external_session
        if self._owned_session is None or self._owned_session.closed:
            timeout = aiohttp.ClientTimeout(total=self.request_timeout_s)
            self._owned_session = aiohttp.ClientSession(timeout=timeout)
        return self._owned_session

    async def close(self) -> None:
        if self._owned_session is not None and not self._owned_session.closed:
            await self._owned_session.close()
        self._owned_session = None

    def _headers(self, *, idempotency_key: str | None = None) -> dict[str, str]:
        if not self.api_key:
            raise NuvaAuthError(
                f"Nuva API key missing. Set NUVA_API_KEY or ComfyUI Settings -> Nuva ({API_KEYS_URL}).",
                status=401,
                code="MISSING_API_KEY",
            )
        headers = {
            "Accept": "application/json",
            "User-Agent": CLIENT_USER_AGENT,
            "Authorization": f"Bearer {self.api_key}",
        }
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        return headers

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        json_body: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        headers = self._headers(idempotency_key=idempotency_key)
        async with self._ensure_session().request(
            method, f"{self.base_url}{path}", json=json_body, headers=headers
        ) as resp:
            try:
                payload = await resp.json(content_type=None)
            except (ValueError, json.JSONDecodeError, aiohttp.ContentTypeError):
                payload = await resp.text()
            if resp.status >= 400:
                raise parse_api_error(
                    resp.status, payload, retry_after_header=resp.headers.get("Retry-After")
                )
            if not isinstance(payload, dict):
                raise NuvaApiError(f"Non-object JSON from {method} {path}.", status=resp.status)
            return payload

    async def upload_bytes(
        self, data: bytes, *, kind: str, content_type: str, idempotency_key: str | None = None
    ) -> dict[str, Any]:
        """Upload raw reference media bytes via the 3-step Nuva Files API."""
        slot = await self._request_json("POST", "/v1/files/uploads", json_body={"kind": kind})
        upload_id, upload_url, max_bytes = (
            slot.get("upload_id"),
            slot.get("upload_url"),
            slot.get("max_bytes"),
        )
        if not upload_id or not upload_url:
            raise NuvaApiError("Invalid upload slot response from /v1/files/uploads.")
        if isinstance(max_bytes, int) and len(data) > max_bytes:
            raise NuvaValidationError(
                f"Reference {kind} payload ({len(data)} bytes) exceeds Nuva limit ({max_bytes} bytes).",
                status=422,
                code="FILE_TOO_LARGE",
            )
        upload_timeout = aiohttp.ClientTimeout(
            total=max(600.0, self.request_timeout_s),
            connect=30.0,
            sock_connect=30.0,
            sock_read=self.request_timeout_s,
        )
        async with self._ensure_session().put(
            str(upload_url),
            data=data,
            headers={"Content-Type": content_type},
            timeout=upload_timeout,
        ) as put_resp:
            if put_resp.status >= 400:
                text = await put_resp.text()
                raise NuvaApiError(
                    f"Upload PUT failed (HTTP {put_resp.status}): {text[:200]}",
                    status=put_resp.status,
                    retryable=put_resp.status in (429, 500, 502, 503, 504),
                )
        return await self._request_json(
            "POST",
            "/v1/files",
            json_body={"upload_id": str(upload_id)},
            idempotency_key=idempotency_key or str(uuid.uuid4()),
        )

    async def submit_video(
        self,
        *,
        model: str,
        prompt: str,
        seconds: int = 5,
        resolution: str = "768p",
        aspect_ratio: str = "16:9",
        audio: bool = True,
        seed: int | None = None,
        image_file_ids: list[str] | None = None,
        video_file_ids: list[str] | None = None,
        audio_file_ids: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Submit an async video generation job via POST /v1/videos with idempotent recovery."""
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "seconds": int(seconds),
            "resolution": resolution,
            "aspect_ratio": aspect_ratio,
            "audio": bool(audio),
        }
        for k, v in (
            ("image_file_ids", list(image_file_ids) if image_file_ids else None),
            ("video_file_ids", list(video_file_ids) if video_file_ids else None),
            ("audio_file_ids", list(audio_file_ids) if audio_file_ids else None),
            ("seed", int(seed) if seed is not None else None),
            ("metadata", dict(metadata) if metadata else None),
        ):
            if v is not None:
                payload[k] = val if (val := v) is not None else None

        idem = idempotency_key or str(uuid.uuid4())
        for attempt in range(self.max_submit_retries + 1):
            if is_interrupted and is_interrupted():
                raise NuvaInterruptedError("Generation interrupted before submission.")
            try:
                return await self._request_json(
                    "POST", "/v1/videos", json_body=payload, idempotency_key=idem
                )
            except NuvaRateLimitError as exc:
                if attempt >= self.max_submit_retries:
                    exc.idempotency_key = idem
                    raise
                delay = (
                    exc.retry_after_s
                    if exc.retry_after_s is not None
                    else min(self.poll_interval_s, 2.0 * (attempt + 1))
                )
            except NuvaApiError as exc:
                is_idemp_in_progress = exc.status == 409 and exc.code == "IDEMPOTENCY_IN_PROGRESS"
                is_ambiguous = exc.status in (502, 503, 504) or is_idemp_in_progress
                if not is_ambiguous or attempt >= self.max_submit_retries:
                    if is_ambiguous:
                        raise NuvaApiError(
                            f"{exc} (idempotency_key={idem}; retry with this key to avoid double charge)",
                            status=exc.status,
                            code=exc.code,
                            retryable=True,
                            request_id=exc.request_id,
                            idempotency_key=idem,
                        ) from exc
                    raise
                delay = (
                    exc.retry_after_s
                    if exc.retry_after_s is not None
                    else min(self.poll_interval_s, 1.0 * (attempt + 1))
                )
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                if attempt >= self.max_submit_retries:
                    raise NuvaApiError(
                        f"Ambiguous transport failure submitting video ({exc}); "
                        f"idempotency_key={idem} (reuse key to recover without double charge).",
                        code="SUBMIT_TRANSPORT_ERROR",
                        retryable=True,
                        idempotency_key=idem,
                    ) from exc
                delay = min(self.poll_interval_s, 1.0 * (attempt + 1))
            if await _sleep_with_interrupt(delay, is_interrupted):
                raise NuvaInterruptedError(
                    f"Generation interrupted during retry backoff (idempotency_key={idem})."
                )
        raise NuvaApiError("Video submission failed after retries.", idempotency_key=idem)

    async def get_job(self, job_id: str) -> dict[str, Any]:
        return await self._request_json("GET", f"/v1/jobs/{job_id}")

    async def cancel_job(self, job_id: str) -> dict[str, Any] | None:
        try:
            return await self._request_json("POST", f"/v1/jobs/{job_id}/cancel")
        except NuvaApiError as exc:
            if exc.status == 409:
                return None
            raise

    async def cancel_job_with_confirmation(self, job_id: str) -> tuple[bool, str | None]:
        """Cancel a job and confirm terminal 'cancelled' status with bounded retries."""
        last_err: str | None = None
        max_retry_delay = max(self.cancel_retry_delays, default=1.0)
        for attempt in range(len(self.cancel_retry_delays) + 1):
            try:
                job = await self.cancel_job(job_id)
                if job is None:
                    # HTTP 409: resolve current status via get_job() and apply unified handling.
                    job = await self.get_job(job_id)
                status = str(job.get("status", "")).lower()
                if status == "cancelled":
                    return True, None
                if status in TERMINAL_JOB_STATUSES:
                    last_err = f"job already finished with status '{status}'"
                    break
                last_err = f"cancellation still pending (status={status or 'unknown'})"
                if attempt >= len(self.cancel_retry_delays):
                    break
                delay = self.cancel_retry_delays[attempt]
            except NuvaApiError as exc:
                last_err = str(exc)
                if exc.status not in (429, 502, 503, 504) or attempt >= len(
                    self.cancel_retry_delays
                ):
                    break
                delay = (
                    min(exc.retry_after_s, max_retry_delay)
                    if exc.retry_after_s is not None
                    else self.cancel_retry_delays[attempt]
                )
            except (aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                last_err = str(exc)
                if attempt >= len(self.cancel_retry_delays):
                    break
                delay = self.cancel_retry_delays[attempt]
            await asyncio.sleep(delay)
        logger.warning("Nuva job %s cancellation could not be confirmed: %s", job_id, last_err)
        return False, last_err

    async def _raise_interrupted(
        self, job_id: str, cause: BaseException | None = None
    ) -> None:
        confirmed, detail = await self.cancel_job_with_confirmation(job_id)
        if confirmed:
            msg = f"Nuva job {job_id} cancelled on user interrupt."
            logger.info("Nuva job %s cancelled on user interrupt.", job_id)
        else:
            msg = (
                f"Interrupted, but cancellation could NOT be confirmed for Nuva job {job_id} "
                f"({detail}). Check job status in your Nuva Platform dashboard."
            )
            logger.warning("%s", msg)
        raise NuvaInterruptedError(msg) from cause

    async def poll_job(
        self,
        job_id: str,
        *,
        poll_interval_s: float | None = None,
        max_poll_seconds: float | None = None,
        is_interrupted: Callable[[], bool] | None = None,
        on_progress: Callable[[float, dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Poll GET /v1/jobs/{job_id} until terminal; confirms cancel on interrupt/timeout."""
        interval = self.poll_interval_s if poll_interval_s is None else max(0.01, poll_interval_s)
        timeout = self.max_poll_seconds if max_poll_seconds is None else max(0.1, max_poll_seconds)
        deadline = time.monotonic() + timeout
        last_pct: float | None = None

        async def _timeout_with_cancel(cause: BaseException | None = None) -> None:
            confirmed, detail = await self.cancel_job_with_confirmation(job_id)
            note = (
                "Job was cancelled."
                if confirmed
                else f"WARNING: cancellation could not be confirmed ({detail}); check dashboard."
            )
            raise NuvaTimeoutError(job_id, timeout, detail=note) from cause

        while True:
            if is_interrupted and is_interrupted():
                await self._raise_interrupted(job_id)
            try:
                job = await self.get_job(job_id)
            except NuvaRateLimitError as exc:
                wait_s = exc.retry_after_s if exc.retry_after_s is not None else interval
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    await _timeout_with_cancel(exc)
                if await _sleep_with_interrupt(min(wait_s, remaining), is_interrupted):
                    await self._raise_interrupted(job_id, exc)
                continue
            except (NuvaApiError, aiohttp.ClientError, asyncio.TimeoutError) as exc:
                is_transient = isinstance(exc, (aiohttp.ClientError, asyncio.TimeoutError)) or (
                    isinstance(exc, NuvaApiError) and exc.status in (502, 503, 504)
                )
                if not is_transient:
                    await self.cancel_job_with_confirmation(job_id)
                    raise
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    await _timeout_with_cancel(exc)
                if await _sleep_with_interrupt(min(interval, remaining), is_interrupted):
                    await self._raise_interrupted(job_id, exc)
                continue

            if on_progress is not None and isinstance(raw := job.get("progress"), (int, float)):
                pct = max(
                    0.0,
                    min(100.0, float(raw) * 100.0 if 0.0 <= float(raw) <= 1.0 else float(raw)),
                )
                if last_pct is None or abs(pct - last_pct) >= 0.5:
                    last_pct = pct
                    try:
                        on_progress(pct, job)
                    except BaseException as exc:
                        if (
                            isinstance(exc, NuvaInterruptedError)
                            or type(exc).__name__ == "InterruptProcessingException"
                        ):
                            await self._raise_interrupted(job_id, exc)
                        raise

            status = str(job.get("status", "")).lower()
            if status == "completed":
                if on_progress is not None and last_pct != 100.0:
                    try:
                        on_progress(100.0, job)
                    except BaseException as exc:
                        if (
                            isinstance(exc, NuvaInterruptedError)
                            or type(exc).__name__ == "InterruptProcessingException"
                        ):
                            raise NuvaInterruptedError(
                                f"Interrupted after Nuva job {job_id} completed."
                            ) from exc
                        raise
                return job
            if status in TERMINAL_JOB_STATUSES:
                err = job.get("error") if isinstance(job.get("error"), dict) else {}
                raise NuvaJobFailedError(
                    job_id, status, code=err.get("code"), detail=err.get("message")
                )

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                await _timeout_with_cancel()
            if await _sleep_with_interrupt(min(interval, remaining), is_interrupted):
                await self._raise_interrupted(job_id)

    async def download_file(
        self,
        url: str,
        dest_path: Path | None = None,
        *,
        is_interrupted: Callable[[], bool] | None = None,
    ) -> Path:
        """Stream-download a presigned output video URL to a local file."""
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise NuvaValidationError(
                f"Unsupported download URL scheme: {url!r}. Expected http(s)://.",
                status=422,
                code="INVALID_URL",
            )
        if dest_path is None:
            dest_dir = Path(tempfile.gettempdir()) / "comfyui_nuva"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / f"nuva_{uuid.uuid4().hex}.mp4"
        else:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
        download_timeout = aiohttp.ClientTimeout(
            total=None, connect=30.0, sock_connect=30.0, sock_read=self.request_timeout_s
        )
        try:
            async with self._ensure_session().get(url, timeout=download_timeout) as resp:
                if resp.status >= 400:
                    raise NuvaApiError(
                        f"Download failed (HTTP {resp.status}): {(await resp.text())[:200]}",
                        status=resp.status,
                    )
                with dest_path.open("wb") as handle:
                    async for chunk in resp.content.iter_chunked(65536):
                        if is_interrupted and is_interrupted():
                            raise NuvaInterruptedError("Download interrupted by user.")
                        handle.write(chunk)
        except BaseException:
            dest_path.unlink(missing_ok=True)
            raise
        return dest_path
