"""Async integration tests for NuvaClient against the hermetic fake Nuva server."""

from __future__ import annotations

import asyncio

import pytest
from comfyui_nuva.nuva_client.api import NuvaClient, extract_primary_download_url
from comfyui_nuva.nuva_client.errors import (
    API_KEYS_URL,
    BILLING_URL,
    NuvaApiError,
    NuvaAuthError,
    NuvaInsufficientCreditsError,
    NuvaInterruptedError,
    NuvaJobFailedError,
    NuvaRateLimitError,
    NuvaTimeoutError,
    NuvaValidationError,
    parse_api_error,
)


@pytest.mark.asyncio
async def test_upload_three_step_without_auth_on_presigned_put(nuva_env):
    base_url, state = nuva_env
    async with NuvaClient(
        api_key=state.expected_api_key, base_url=base_url, poll_interval_s=0.01
    ) as client:
        file_out = await client.upload_bytes(
            b"\x89PNG\r\n\x1a\nFAKE_PNG", kind="image", content_type="image/png"
        )
        assert file_out["id"] in state.files
        assert file_out["kind"] == "image"
        assert len(state.put_headers_seen) == 1
        assert "Authorization" not in state.put_headers_seen[0]
        assert state.put_headers_seen[0]["Content-Type"] == "image/png"

        vid_out = await client.upload_bytes(
            state.video_bytes, kind="video", content_type="video/mp4"
        )
        assert vid_out["id"] in state.files
        assert vid_out["kind"] == "video"
        assert state.put_headers_seen[1]["Content-Type"] == "video/mp4"
        assert "Authorization" not in state.put_headers_seen[1]


@pytest.mark.asyncio
async def test_upload_rejects_oversized_payload_before_put(nuva_env):
    base_url, state = nuva_env
    state.max_upload_bytes = 8
    async with NuvaClient(api_key=state.expected_api_key, base_url=base_url) as client:
        with pytest.raises(NuvaValidationError, match="exceeds Nuva limit"):
            await client.upload_bytes(b"0123456789", kind="image", content_type="image/png")
    assert len(state.put_headers_seen) == 0


@pytest.mark.asyncio
async def test_submit_recovers_502_409_in_progress_429_with_same_idempotency_key(nuva_env, tmp_path):
    base_url, state = nuva_env
    state.fault_submit_statuses = [502, 409, 429]
    state.fault_poll_429_once = True
    progress_events: list[float] = []

    async with NuvaClient(
        api_key=state.expected_api_key,
        base_url=base_url,
        poll_interval_s=0.01,
        max_submit_retries=3,
    ) as client:
        submitted = await client.submit_video(
            model="minimax-h3", prompt="Ocean waves", seconds=5, seed=42
        )
        assert len(state.submit_requests) == 4
        idem_keys = {req["idempotency_key"] for req in state.submit_requests}
        assert len(idem_keys) == 1 and next(iter(idem_keys)) is not None

        job = await client.poll_job(
            submitted["id"], on_progress=lambda pct, _j: progress_events.append(pct)
        )
        assert job["status"] == "completed"
        assert 100.0 in progress_events
        url = extract_primary_download_url(job)
        assert url is not None

        dest = tmp_path / "clip.mp4"
        out_path = await client.download_file(url, dest_path=dest)
        assert out_path == dest
        assert dest.read_bytes() == state.video_bytes


@pytest.mark.asyncio
async def test_submit_exhausted_ambiguous_error_retains_idempotency_key(nuva_env):
    base_url, state = nuva_env
    state.fault_submit_statuses = [504, 409]
    async with NuvaClient(
        api_key=state.expected_api_key,
        base_url=base_url,
        poll_interval_s=0.01,
        max_submit_retries=1,
    ) as client:
        with pytest.raises(NuvaApiError) as exc_info:
            await client.submit_video(
                model="minimax-h3", prompt="Ambiguous fail", idempotency_key="idem-fixed-123"
            )
    assert exc_info.value.idempotency_key == "idem-fixed-123"
    assert "idem-fixed-123" in str(exc_info.value)


@pytest.mark.asyncio
async def test_poll_cancels_on_interrupt_and_surfaces_unconfirmed_cancel(nuva_env):
    base_url, state = nuva_env
    state.polls_before_complete = 20

    # Confirmed cancel succeeds cleanly.
    checks = 0

    def interrupt_after_first() -> bool:
        nonlocal checks
        checks += 1
        return checks >= 2

    async with NuvaClient(
        api_key=state.expected_api_key,
        base_url=base_url,
        poll_interval_s=0.02,
        cancel_retry_delays=(0.01,),
    ) as client:
        sub1 = await client.submit_video(model="minimax-h3", prompt="Cancel confirmed")
        with pytest.raises(NuvaInterruptedError, match="cancelled on user interrupt"):
            await client.poll_job(sub1["id"], is_interrupted=interrupt_after_first)
        assert sub1["id"] in state.cancelled_jobs

        # Unconfirmed cancel (403 denied) surfaces job ID + failure instead of falsely claiming refund!
        state.fault_cancel_statuses = [403]
        sub2 = await client.submit_video(model="minimax-h3", prompt="Cancel denied")
        with pytest.raises(NuvaInterruptedError) as exc_unconfirmed:
            await client.poll_job(sub2["id"], is_interrupted=lambda: True)
        msg = str(exc_unconfirmed.value)
        assert sub2["id"] in msg
        assert "could NOT be confirmed" in msg


@pytest.mark.asyncio
async def test_poll_progress_hook_interrupt_exception_cancels_job(nuva_env):
    base_url, state = nuva_env
    state.polls_before_complete = 5

    class InterruptProcessingException(Exception):
        pass

    def hostile_progress_hook(_pct: float, _job: dict) -> None:
        raise InterruptProcessingException("ComfyUI progress hook interrupt")

    async with NuvaClient(
        api_key=state.expected_api_key, base_url=base_url, poll_interval_s=0.01
    ) as client:
        sub = await client.submit_video(model="minimax-h3", prompt="Progress interrupt")
        with pytest.raises(NuvaInterruptedError, match="cancelled on user interrupt"):
            await client.poll_job(sub["id"], on_progress=hostile_progress_hook)
        assert sub["id"] in state.cancelled_jobs
        assert state.jobs[sub["id"]]["status"] == "cancelled"


@pytest.mark.asyncio
async def test_poll_transient_503_timeout_recovery_and_timeout_fatal_cancels(nuva_env):
    base_url, state = nuva_env
    async with NuvaClient(
        api_key=state.expected_api_key,
        base_url=base_url,
        poll_interval_s=0.01,
        cancel_retry_delays=(0.01,),
    ) as client:
        # Transient 503 + transient asyncio.TimeoutError recover within poll deadline.
        state.fault_poll_statuses = [503]
        sub1 = await client.submit_video(model="minimax-h3", prompt="transient recovery")
        real_get_job = client.get_job
        timed_out_once = False

        async def flaky_get_job(job_id: str):
            nonlocal timed_out_once
            if not timed_out_once:
                timed_out_once = True
                raise asyncio.TimeoutError("simulated 60s request timeout")
            return await real_get_job(job_id)

        client.get_job = flaky_get_job  # type: ignore[method-assign]
        job1 = await client.poll_job(sub1["id"])
        assert job1["status"] == "completed"
        client.get_job = real_get_job  # type: ignore[method-assign]

        # Poll timeout cancels upstream job.
        state.polls_before_complete = 100
        sub2 = await client.submit_video(model="minimax-h3", prompt="timeout cancel")
        with pytest.raises(NuvaTimeoutError):
            await client.poll_job(sub2["id"], max_poll_seconds=0.1)
        assert sub2["id"] in state.cancelled_jobs

        # Fatal non-retryable poll error (403) cancels upstream job before re-raising.
        state.fault_poll_statuses = [403]
        sub3 = await client.submit_video(model="minimax-h3", prompt="fatal poll cancel")
        with pytest.raises(NuvaApiError) as exc_403:
            await client.poll_job(sub3["id"])
        assert exc_403.value.status == 403
        assert sub3["id"] in state.cancelled_jobs

        # download_file rejects non-http(s) URL schemes.
        with pytest.raises(NuvaValidationError, match="Unsupported download URL scheme"):
            await client.download_file("file:///etc/passwd")


@pytest.mark.asyncio
async def test_structured_errors_401_402_422_and_failed_job(nuva_env):
    base_url, state = nuva_env

    async with NuvaClient(api_key="wrong_key", base_url=base_url) as bad_client:
        with pytest.raises(NuvaAuthError) as exc_401:
            await bad_client.submit_video(model="minimax-h3", prompt="hello")
        assert API_KEYS_URL in str(exc_401.value)
        assert "/dashboard/keys" in str(exc_401.value)

    async with NuvaClient(
        api_key=state.expected_api_key, base_url=base_url, poll_interval_s=0.01
    ) as client:
        state.fault_submit_statuses = [402]
        with pytest.raises(NuvaInsufficientCreditsError) as exc_402:
            await client.submit_video(model="minimax-h3", prompt="hello")
        assert BILLING_URL in str(exc_402.value)

        state.fault_submit_statuses = [422]
        with pytest.raises(NuvaValidationError, match="seconds: must be between 5 and 15"):
            await client.submit_video(model="minimax-h3", prompt="hello")

        state.fail_seeds = {77}
        submitted = await client.submit_video(model="minimax-h3", prompt="hello", seed=77)
        with pytest.raises(NuvaJobFailedError, match="RENDER_ERROR"):
            await client.poll_job(submitted["id"])


def test_extract_primary_download_url_ignores_poster_and_expired_outputs():
    job_poster_only = {
        "outputs": [
            {"role": "primary", "kind": "video", "mime": "video/mp4", "download_url": None},
            {
                "role": "poster",
                "kind": "image",
                "mime": "image/webp",
                "download_url": "https://cdn.example.com/poster.webp",
            },
        ]
    }
    assert extract_primary_download_url(job_poster_only) is None

    job_expired_primary = {
        "outputs": [
            {
                "role": "primary",
                "kind": "video",
                "mime": "video/mp4",
                "expired": True,
                "download_url": "https://cdn.example.com/expired.mp4",
            }
        ]
    }
    assert extract_primary_download_url(job_expired_primary) is None


def test_retry_after_rejects_non_finite_and_parses_http_date():
    err_nan = parse_api_error(429, {"error": {"message": "slow"}}, retry_after_header="nan")
    assert isinstance(err_nan, NuvaRateLimitError) and err_nan.retry_after_s is None

    err_inf = parse_api_error(429, {"error": {"message": "slow"}}, retry_after_header="inf")
    assert isinstance(err_inf, NuvaRateLimitError) and err_inf.retry_after_s is None

    err_date = parse_api_error(
        429,
        {"error": {"message": "slow"}},
        retry_after_header="Wed, 21 Oct 2099 07:28:00 GMT",
    )
    assert isinstance(err_date, NuvaRateLimitError)
    assert err_date.retry_after_s is not None and err_date.retry_after_s > 0.0


@pytest.mark.asyncio
async def test_download_file_uses_unbounded_total_timeout_with_sock_read(nuva_env, tmp_path):
    base_url, state = nuva_env
    captured_timeouts = []

    async with NuvaClient(
        api_key=state.expected_api_key, base_url=base_url, request_timeout_s=45.0
    ) as client:
        session = client._ensure_session()
        orig_get = session.get

        def spy_get(url, *args, **kwargs):
            captured_timeouts.append(kwargs.get("timeout"))
            return orig_get(url, *args, **kwargs)

        session.get = spy_get  # type: ignore[method-assign]
        dest = tmp_path / "stream.mp4"
        await client.download_file(f"{base_url}/download/stream.mp4", dest_path=dest)
        assert dest.read_bytes() == state.video_bytes

    assert len(captured_timeouts) == 1
    timeout = captured_timeouts[0]
    assert timeout is not None
    assert timeout.total is None
    assert timeout.connect == 30.0
    assert timeout.sock_connect == 30.0
    assert timeout.sock_read == 45.0


@pytest.mark.asyncio
async def test_upload_bytes_uses_transfer_timeout_on_presigned_put(nuva_env):
    base_url, state = nuva_env
    captured_timeouts = []

    async with NuvaClient(
        api_key=state.expected_api_key, base_url=base_url, request_timeout_s=45.0
    ) as client:
        session = client._ensure_session()
        orig_put = session.put

        def spy_put(url, *args, **kwargs):
            captured_timeouts.append(kwargs.get("timeout"))
            return orig_put(url, *args, **kwargs)

        session.put = spy_put  # type: ignore[method-assign]
        await client.upload_bytes(state.video_bytes, kind="video", content_type="video/mp4")

    assert len(captured_timeouts) == 1
    timeout = captured_timeouts[0]
    assert timeout is not None
    assert timeout.total == 600.0
    assert timeout.connect == 30.0
    assert timeout.sock_connect == 30.0
    assert timeout.sock_read == 45.0


@pytest.mark.asyncio
async def test_cancel_job_with_confirmation_handles_pending_and_409_terminal_states(nuva_env):
    base_url, state = nuva_env
    state.polls_before_complete = 10

    async with NuvaClient(
        api_key=state.expected_api_key,
        base_url=base_url,
        poll_interval_s=0.01,
        cancel_retry_delays=(0.01, 0.01),
    ) as client:
        # 1. Pending 200 (status=running) once, then terminal 'cancelled' on retry -> confirmed.
        sub1 = await client.submit_video(model="minimax-h3", prompt="pending then cancelled")
        state.cancel_pending_responses = 1
        ok1, detail1 = await client.cancel_job_with_confirmation(sub1["id"])
        assert ok1 is True and detail1 is None

        # 2. Stays pending (status=running) past retries -> unconfirmed (does NOT claim cancelled!).
        sub2 = await client.submit_video(model="minimax-h3", prompt="stays pending")
        state.cancel_pending_responses = 10
        ok2, detail2 = await client.cancel_job_with_confirmation(sub2["id"])
        assert ok2 is False
        assert detail2 is not None and "cancellation still pending" in detail2
        state.cancel_pending_responses = 0

        # 3. 409 because job already completed -> lookup resolves 'completed' and returns unconfirmed.
        sub3 = await client.submit_video(model="minimax-h3", prompt="already completed")
        state.jobs[sub3["id"]]["status"] = "completed"
        ok3, detail3 = await client.cancel_job_with_confirmation(sub3["id"])
        assert ok3 is False
        assert detail3 == "job already finished with status 'completed'"

        # 4. 409 because job already cancelled -> lookup resolves 'cancelled' and confirms.
        sub4 = await client.submit_video(model="minimax-h3", prompt="already cancelled")
        state.jobs[sub4["id"]]["status"] = "cancelled"
        ok4, detail4 = await client.cancel_job_with_confirmation(sub4["id"])
        assert ok4 is True and detail4 is None

        # 5. 409 during transient read-lag ('cancelling') retries and confirms once 'cancelled'.
        sub5 = await client.submit_video(model="minimax-h3", prompt="409 transient cancelling")
        orig_cancel = client.cancel_job
        orig_get = client.get_job
        cancel_attempts = 0

        async def _flaky_409_then_ok(jid: str):
            nonlocal cancel_attempts
            cancel_attempts += 1
            if cancel_attempts == 1:
                return None  # simulate HTTP 409 during transition
            return await orig_cancel(jid)

        async def _lagged_get(jid: str):
            return {"id": jid, "status": "cancelling"}

        client.cancel_job = _flaky_409_then_ok  # type: ignore[method-assign]
        client.get_job = _lagged_get  # type: ignore[method-assign]
        ok5, detail5 = await client.cancel_job_with_confirmation(sub5["id"])
        assert ok5 is True and detail5 is None
        assert cancel_attempts == 2
        client.cancel_job = orig_cancel  # type: ignore[method-assign]
        client.get_job = orig_get  # type: ignore[method-assign]

        # 6. HTTP 429 with huge Retry-After is capped to max(cancel_retry_delays).
        sub6 = await client.submit_video(model="minimax-h3", prompt="429 capped retry_after")
        slept: list[float] = []
        orig_sleep = asyncio.sleep

        async def _record_sleep(delay: float) -> None:
            slept.append(delay)
            await orig_sleep(0)

        rate_limited_once = False

        async def _cancel_429_huge(jid: str):
            nonlocal rate_limited_once
            if not rate_limited_once:
                rate_limited_once = True
                raise NuvaRateLimitError("slow down", status=429, retry_after_s=3600.0)
            return await orig_cancel(jid)

        client.cancel_job = _cancel_429_huge  # type: ignore[method-assign]
        asyncio.sleep = _record_sleep  # type: ignore[assignment]
        try:
            ok6, detail6 = await client.cancel_job_with_confirmation(sub6["id"])
        finally:
            asyncio.sleep = orig_sleep  # type: ignore[assignment]
            client.cancel_job = orig_cancel  # type: ignore[method-assign]
        assert ok6 is True and detail6 is None
        assert slept == [0.01]
