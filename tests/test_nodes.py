"""End-to-end node tests for NuvaMiniMaxH3Video and NuvaMiniMaxH3TurboVideo."""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import posixpath
import re
import sys
import types
from pathlib import Path
from typing import Any

import comfyui_nuva
import numpy as np
import pytest
from comfyui_nuva.nodes import (
    MAX_SEED,
    make_prompt_interrupt_checker,
    run_video_generate,
)
from comfyui_nuva.nuva_client.api import NuvaClient
from comfyui_nuva.nuva_client.errors import NuvaApiError, NuvaInterruptedError, NuvaValidationError

PACK_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.asyncio
async def test_comfy_entrypoint_and_web_directory_import_resolution():
    ext = await comfyui_nuva.comfy_entrypoint()
    node_list = await ext.get_node_list()
    assert [cls.__name__ for cls in node_list] == [
        "NuvaMiniMaxH3Video",
        "NuvaMiniMaxH3TurboVideo",
    ]
    assert comfyui_nuva.WEB_DIRECTORY == "./web/js"

    # Verify JS import paths resolve from /extensions/<pack>/<relpath> -> /scripts/{app,api}.js
    web_dir = (PACK_ROOT / comfyui_nuva.WEB_DIRECTORY).resolve()
    settings_js = web_dir / "nuva_settings.js"
    assert settings_js.exists()
    js_text = settings_js.read_text(encoding="utf-8")
    imports = re.findall(r'from\s+"([^"]+)"', js_text)
    served_url = f"/extensions/comfyui-nuva/{settings_js.relative_to(web_dir).as_posix()}"
    resolved_imports = [
        posixpath.normpath(posixpath.join(posixpath.dirname(served_url), imp))
        for imp in imports
    ]
    assert resolved_imports == ["/scripts/app.js", "/scripts/api.js"]
    assert 'api.fetchApi("/nuva/api-key"' in js_text
    assert 'fetch("/api/' not in js_text
    assert "nodeCreated(node)" in js_text
    assert "NuvaMiniMaxH3Video" in js_text
    assert "NuvaMiniMaxH3TurboVideo" in js_text
    assert "Set up Nuva API Key →" in js_text
    assert "serialize: false" in js_text


@pytest.mark.asyncio
async def test_generate_batch_4_staggered_seeds_uploads_image_audio_and_video_refs_once(
    nuva_env, tmp_path
):
    base_url, state = nuva_env
    ref_img = np.full((1, 16, 16, 3), 0.4, dtype=np.float32)
    ref_audio = {"waveform": np.zeros((1, 1, 8000), dtype=np.float32), "sample_rate": 16000}

    class _FakeComfyVideo:
        def save_to(self, dest: Any) -> None:
            dest.write(state.video_bytes)

    progress_seen: list[float] = []

    async with NuvaClient(
        api_key=state.expected_api_key, base_url=base_url, poll_interval_s=0.01
    ) as client:
        primary_path, urls_json, ids_json, total_cost, summary = await run_video_generate(
            model="minimax-h3",
            prompt="Cinematic studio shot with multimodal refs",
            resolution="768p",
            aspect_ratio="16:9",
            seconds=5,
            audio=True,
            seed=MAX_SEED - 1,
            batch_size=4,
            ref_images={"ref_image_1": ref_img},
            ref_audios={"ref_audio_1": ref_audio},
            ref_videos={"ref_video_1": _FakeComfyVideo()},
            client=client,
            output_dir=tmp_path,
            on_progress=progress_seen.append,
        )

    assert primary_path.exists()
    assert primary_path.read_bytes() == state.video_bytes
    assert len(state.files) == 3
    uploaded_kinds = sorted(f["kind"] for f in state.files.values())
    assert uploaded_kinds == ["audio", "image", "video"]
    video_fid = next(fid for fid, rec in state.files.items() if rec["kind"] == "video")
    assert len(state.submit_requests) == 4
    assert len({r["idempotency_key"] for r in state.submit_requests}) == 4
    assert sorted(r["body"]["seed"] for r in state.submit_requests) == [
        0,
        1,
        MAX_SEED - 1,
        MAX_SEED,
    ]
    assert all(r["body"]["model"] == "minimax-h3" for r in state.submit_requests)
    assert all(r["body"]["video_file_ids"] == [video_fid] for r in state.submit_requests)
    assert len(json.loads(urls_json)) == 4
    assert len(json.loads(ids_json)) == 4
    assert total_cost == pytest.approx(1.6)
    assert "4/4 downloaded" in summary
    assert "$1.600000" in summary
    assert max(progress_seen) == pytest.approx(100.0)


@pytest.mark.asyncio
async def test_generate_batch_partial_failure_and_download_failure_preserves_billing(
    nuva_env, tmp_path
):
    base_url, state = nuva_env
    state.fail_seeds = {101}
    state.fail_download_seeds = {102}

    async with NuvaClient(
        api_key=state.expected_api_key, base_url=base_url, poll_interval_s=0.01
    ) as client:
        primary_path, urls_json, ids_json, total_cost, summary = await run_video_generate(
            model="minimax-h3-turbo",
            prompt="Partial and download failure resilience check",
            resolution="480p",
            seed=100,
            batch_size=3,
            client=client,
            output_dir=tmp_path,
        )

    assert primary_path.exists()
    # Both take 0 (completed) and take 2 (download_failed) were billed $0.20 each = $0.40!
    assert total_cost == pytest.approx(0.4)
    assert len(json.loads(urls_json)) == 2
    assert len(json.loads(ids_json)) == 2
    assert "1/3 downloaded | total $0.400000" in summary
    assert "[seed=100] completed ($0.200000)" in summary
    assert "[seed=101] failed ($0.000000)" in summary
    assert "[seed=102] download_failed ($0.200000)" in summary
    assert "Simulated storage transfer error" in summary
    assert "http://" in summary


@pytest.mark.asyncio
async def test_interrupt_cancels_in_flight_reference_upload(nuva_env, tmp_path):
    base_url, state = nuva_env
    ref_img = np.full((1, 8, 8, 3), 0.3, dtype=np.float32)
    interrupted = False
    upload_started = asyncio.Event()
    upload_cancelled = False

    async with NuvaClient(
        api_key=state.expected_api_key, base_url=base_url, poll_interval_s=0.01
    ) as client:
        async def _slow_upload(*_args, **_kwargs):
            nonlocal upload_cancelled
            upload_started.set()
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                upload_cancelled = True
                raise

        client.upload_bytes = _slow_upload  # type: ignore[method-assign]

        async def _flip_interrupt() -> None:
            nonlocal interrupted
            await upload_started.wait()
            interrupted = True

        flipper = asyncio.create_task(_flip_interrupt())
        try:
            with pytest.raises(NuvaInterruptedError, match="uploading reference media"):
                await run_video_generate(
                    model="minimax-h3",
                    prompt="Upload interrupt <Picture 1>",
                    ref_images={"ref_image_1": ref_img},
                    client=client,
                    output_dir=tmp_path,
                    is_interrupted=lambda: interrupted,
                )
        finally:
            await flipper

    assert upload_cancelled is True
    assert len(state.submit_requests) == 0


@pytest.mark.asyncio
async def test_generate_batch_interrupt_recovers_and_cancels_delayed_sibling_submit(
    nuva_env, tmp_path
):
    base_url, state = nuva_env
    state.polls_before_complete = 30
    # Seed 51's POST /v1/videos response arrives AFTER seed 50 interrupts!
    state.submit_delay_by_seed = {51: 0.12}

    def interrupt_once_first_job_polled() -> bool:
        return sum(state.poll_counts.values()) >= 1

    async with NuvaClient(
        api_key=state.expected_api_key, base_url=base_url, poll_interval_s=0.02
    ) as client:
        with pytest.raises(NuvaInterruptedError):
            await run_video_generate(
                model="minimax-h3",
                prompt="Delayed sibling submit recovery",
                seed=50,
                batch_size=2,
                client=client,
                output_dir=tmp_path,
                is_interrupted=interrupt_once_first_job_polled,
                submit_cancel_grace_s=2.0,
            )

    assert len(state.jobs) == 2
    assert set(state.cancelled_jobs) == set(state.jobs.keys())
    assert all(j["status"] == "cancelled" for j in state.jobs.values())


@pytest.mark.asyncio
async def test_generate_batch_outer_task_cancel_cancels_all_sibling_jobs(nuva_env, tmp_path):
    base_url, state = nuva_env
    state.polls_before_complete = 50

    async with NuvaClient(
        api_key=state.expected_api_key, base_url=base_url, poll_interval_s=0.02
    ) as client:
        task = asyncio.create_task(
            run_video_generate(
                model="minimax-h3",
                prompt="Outer task cancel test",
                seed=10,
                batch_size=2,
                client=client,
                output_dir=tmp_path,
            )
        )
        for _ in range(100):
            if len(state.jobs) >= 2:
                break
            await asyncio.sleep(0.01)
        assert len(state.jobs) == 2

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert set(state.cancelled_jobs) == set(state.jobs.keys())
    assert all(job["status"] == "cancelled" for job in state.jobs.values())


@pytest.mark.asyncio
async def test_generate_batch_interrupt_surfaces_unconfirmed_503_sibling_cancel(nuva_env, tmp_path):
    base_url, state = nuva_env
    state.polls_before_complete = 50
    interrupted_once = False

    def interrupt_take_zero_only() -> bool:
        nonlocal interrupted_once
        if not interrupted_once and len(state.jobs) == 2 and sum(state.poll_counts.values()) >= 2:
            interrupted_once = True
            return True
        return False

    async with NuvaClient(
        api_key=state.expected_api_key,
        base_url=base_url,
        poll_interval_s=0.02,
        cancel_retry_delays=(0.01,),
    ) as client:
        orig_cancel_job = client.cancel_job
        first_cancelled_job: str | None = None

        async def cancel_first_ok_sibling_503(job_id: str):
            nonlocal first_cancelled_job
            if first_cancelled_job is None:
                first_cancelled_job = job_id
                return await orig_cancel_job(job_id)
            state.fault_cancel_statuses.append(503)
            return await orig_cancel_job(job_id)

        client.cancel_job = cancel_first_ok_sibling_503  # type: ignore[method-assign]
        with pytest.raises(NuvaInterruptedError) as exc_info:
            await run_video_generate(
                model="minimax-h3",
                prompt="Sibling 503 unconfirmed cancel",
                seed=20,
                batch_size=2,
                client=client,
                output_dir=tmp_path,
                is_interrupted=interrupt_take_zero_only,
            )

    assert first_cancelled_job is not None
    sibling_job = next(jid for jid in state.jobs if jid != first_cancelled_job)
    msg = str(exc_info.value)
    assert "Unconfirmed sibling cancellations:" in msg
    assert sibling_job in msg
    assert "503" in msg


@pytest.mark.asyncio
async def test_generate_batch_collects_all_simultaneous_interrupted_errors(nuva_env, tmp_path):
    base_url, state = nuva_env
    state.polls_before_complete = 50

    async with NuvaClient(
        api_key=state.expected_api_key,
        base_url=base_url,
        poll_interval_s=0.02,
        cancel_retry_delays=(0.01,),
    ) as client:
        poll_calls = 0
        both_polling = asyncio.Event()

        async def simultaneous_interrupt_poll(job_id: str, **_kwargs):
            nonlocal poll_calls
            poll_calls += 1
            idx = poll_calls
            if idx == 1:
                await both_polling.wait()
                raise NuvaInterruptedError(f"Nuva job {job_id} cancelled on user interrupt.")
            both_polling.set()
            raise NuvaInterruptedError(
                f"Interrupted, but cancellation could NOT be confirmed for Nuva job {job_id} (HTTP 403)."
            )

        client.poll_job = simultaneous_interrupt_poll  # type: ignore[method-assign]
        with pytest.raises(NuvaInterruptedError) as exc_info:
            await run_video_generate(
                model="minimax-h3",
                prompt="Simultaneous interrupt errors",
                seed=30,
                batch_size=2,
                client=client,
                output_dir=tmp_path,
            )

    msg = str(exc_info.value)
    assert "could NOT be confirmed" in msg
    assert all(jid in msg for jid in state.jobs)


@pytest.mark.asyncio
async def test_generate_batch_interrupt_reports_undone_submit_idempotency_key(nuva_env, tmp_path):
    base_url, state = nuva_env
    state.polls_before_complete = 50
    state.submit_delay_by_seed = {61: 0.4}

    def interrupt_once_first_polled() -> bool:
        return sum(state.poll_counts.values()) >= 1

    async with NuvaClient(
        api_key=state.expected_api_key, base_url=base_url, poll_interval_s=0.02
    ) as client:
        with pytest.raises(NuvaInterruptedError) as exc_info:
            await run_video_generate(
                model="minimax-h3",
                prompt="Undone submit grace timeout",
                seed=60,
                batch_size=2,
                client=client,
                output_dir=tmp_path,
                is_interrupted=interrupt_once_first_polled,
                submit_cancel_grace_s=0.05,
            )

    msg = str(exc_info.value)
    assert "take 2 (in-flight submit, idempotency_key=" in msg
    assert len(state.submit_requests) == 2
    take2_idem = next(
        req["idempotency_key"] for req in state.submit_requests if req["body"]["seed"] == 61
    )
    assert take2_idem in msg


@pytest.mark.asyncio
async def test_generate_batch_interrupt_reports_ambiguous_retry_backoff_submit_within_grace(
    nuva_env, tmp_path
):
    base_url, state = nuva_env
    state.polls_before_complete = 50
    interrupted = False

    def interrupt_once_first_polled() -> bool:
        nonlocal interrupted
        if sum(state.poll_counts.values()) >= 1:
            interrupted = True
        return interrupted

    async with NuvaClient(
        api_key=state.expected_api_key,
        base_url=base_url,
        poll_interval_s=0.05,
        max_submit_retries=2,
    ) as client:
        orig_request_json = client._request_json
        take2_idem: str | None = None

        async def flaky_submit_request(method: str, path: str, **kwargs):
            nonlocal take2_idem
            body = kwargs.get("json_body")
            if method == "POST" and path == "/v1/videos" and body and body.get("seed") == 66:
                take2_idem = kwargs.get("idempotency_key")
                await asyncio.sleep(0.02)
                raise NuvaApiError(
                    "Temporary gateway error", status=503, code="UPSTREAM_UNAVAILABLE", retryable=True
                )
            return await orig_request_json(method, path, **kwargs)

        client._request_json = flaky_submit_request  # type: ignore[method-assign]
        with pytest.raises(NuvaInterruptedError) as exc_info:
            await run_video_generate(
                model="minimax-h3",
                prompt="Ambiguous retry backoff submit during grace period",
                seed=65,
                batch_size=2,
                client=client,
                output_dir=tmp_path,
                is_interrupted=interrupt_once_first_polled,
                submit_cancel_grace_s=2.0,
            )

    assert take2_idem is not None
    msg = str(exc_info.value)
    assert f"take 2 (in-flight submit, idempotency_key={take2_idem})" in msg


@pytest.mark.asyncio
async def test_generate_batch_outer_cancel_logs_unconfirmed_warning(nuva_env, tmp_path, caplog):
    base_url, state = nuva_env
    state.polls_before_complete = 50
    state.fault_cancel_statuses = [403, 403]

    async with NuvaClient(
        api_key=state.expected_api_key,
        base_url=base_url,
        poll_interval_s=0.02,
        cancel_retry_delays=(0.01,),
    ) as client:
        task = asyncio.create_task(
            run_video_generate(
                model="minimax-h3",
                prompt="Outer cancel unconfirmed log",
                seed=70,
                batch_size=2,
                client=client,
                output_dir=tmp_path,
            )
        )
        for _ in range(100):
            if len(state.jobs) >= 2:
                break
            await asyncio.sleep(0.01)
        assert len(state.jobs) == 2

        with caplog.at_level(logging.WARNING, logger="comfyui_nuva.nodes"):
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    assert any(
        "Outer task cancelled with unconfirmed Nuva job cancellations" in rec.message
        and any(jid in rec.message for jid in state.jobs)
        for rec in caplog.records
    )


def test_prompt_scoped_interrupt_checker_isolates_concurrent_prompts(monkeypatch):
    run_a = types.SimpleNamespace(interrupted=False)
    run_b = types.SimpleNamespace(interrupted=False)

    fake_ctx_mod = types.ModuleType("comfy_execution.utils")
    fake_ctx_mod.get_executing_context = lambda: types.SimpleNamespace(prompt_id="prompt-A")  # type: ignore[attr-defined]
    fake_exec_pkg = types.ModuleType("comfy_execution")
    fake_exec_pkg.utils = fake_ctx_mod  # type: ignore[attr-defined]

    fake_server_inst = types.SimpleNamespace(
        last_prompt_id="prompt-B",
        runs={"prompt-A": run_a, "prompt-B": run_b},
    )
    fake_server_mod = types.ModuleType("server")
    fake_server_mod.PromptServer = types.SimpleNamespace(instance=fake_server_inst)  # type: ignore[attr-defined]

    fake_mm = types.ModuleType("comfy.model_management")
    fake_mm.processing_interrupted = lambda: True  # type: ignore[attr-defined]
    fake_comfy = types.ModuleType("comfy")
    fake_comfy.model_management = fake_mm  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "comfy_execution", fake_exec_pkg)
    monkeypatch.setitem(sys.modules, "comfy_execution.utils", fake_ctx_mod)
    monkeypatch.setitem(sys.modules, "server", fake_server_mod)
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_mm)

    checker_a = make_prompt_interrupt_checker()
    assert checker_a() is False

    run_a.interrupted = True
    assert checker_a() is True


@pytest.mark.asyncio
async def test_comfy_048_async_turn_interrupt_cancels_nuva_job_and_logs(
    nuva_env, tmp_path, monkeypatch, caplog
):
    """Reproduce real ComfyUI 0.48.0 PromptExecutor.runs (list via interrupt_prompt.__self__)."""
    from typing import NamedTuple

    base_url, state = nuva_env
    state.polls_before_complete = 50

    class _ExecutionContext(NamedTuple):
        prompt_id: str
        node_id: str
        list_index: int | None = None

    class _FakePromptExecutor:
        def __init__(self) -> None:
            self.runs = [
                types.SimpleNamespace(prompt_id="prompt-other", interrupted=False),
                types.SimpleNamespace(prompt_id="prompt-048", interrupted=False),
            ]

        def interrupt_prompt(self, prompt_id: str) -> None:
            for run in self.runs:
                if run.prompt_id == prompt_id:
                    run.interrupted = True

    executor = _FakePromptExecutor()

    fake_ctx_mod = types.ModuleType("comfy_execution.utils")
    fake_ctx_mod.get_executing_context = lambda: _ExecutionContext("prompt-048", "1", None)  # type: ignore[attr-defined]
    fake_exec_pkg = types.ModuleType("comfy_execution")
    fake_exec_pkg.utils = fake_ctx_mod  # type: ignore[attr-defined]

    # Exact ComfyUI 0.48.0 wiring: runs lives ONLY on PromptExecutor via interrupt_prompt.__self__
    fake_queue = types.SimpleNamespace(interrupt_prompt=executor.interrupt_prompt)
    fake_server_inst = types.SimpleNamespace(prompt_queue=fake_queue, last_prompt_id="prompt-048")
    fake_server_mod = types.ModuleType("server")
    fake_server_mod.PromptServer = types.SimpleNamespace(instance=fake_server_inst)  # type: ignore[attr-defined]

    # Global processing_interrupted() stays False while an async V3 node awaits I/O!
    fake_mm = types.ModuleType("comfy.model_management")
    fake_mm.processing_interrupted = lambda: False  # type: ignore[attr-defined]
    fake_comfy = types.ModuleType("comfy")
    fake_comfy.model_management = fake_mm  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "comfy_execution", fake_exec_pkg)
    monkeypatch.setitem(sys.modules, "comfy_execution.utils", fake_ctx_mod)
    monkeypatch.setitem(sys.modules, "server", fake_server_mod)
    monkeypatch.setitem(sys.modules, "comfy", fake_comfy)
    monkeypatch.setitem(sys.modules, "comfy.model_management", fake_mm)

    async def _trigger_comfy_048_interrupt() -> None:
        for _ in range(100):
            if sum(state.poll_counts.values()) >= 1:
                executor.interrupt_prompt("prompt-048")
                return
            await asyncio.sleep(0.01)
        raise AssertionError("Job was never polled before interrupt trigger.")

    with caplog.at_level(logging.INFO, logger="comfyui_nuva.nuva_client.api"):
        async with NuvaClient(
            api_key=state.expected_api_key, base_url=base_url, poll_interval_s=0.05
        ) as client:
            interrupter = asyncio.create_task(_trigger_comfy_048_interrupt())
            try:
                with pytest.raises(NuvaInterruptedError, match="cancelled on user interrupt"):
                    await run_video_generate(
                        model="minimax-h3-turbo",
                        prompt="ComfyUI 0.48 async-turn interrupt cancel test",
                        resolution="480p",
                        seconds=5,
                        seed=721402,
                        batch_size=1,
                        client=client,
                        output_dir=tmp_path,
                    )
            finally:
                await interrupter

    assert len(state.jobs) == 1
    job_id = next(iter(state.jobs))
    assert job_id in state.cancelled_jobs
    assert state.jobs[job_id]["status"] == "cancelled"
    assert any(
        f"Nuva job {job_id} cancelled on user interrupt." in rec.message
        for rec in caplog.records
    )


@pytest.mark.asyncio
async def test_generate_rejects_invalid_inputs_and_poster_only_completed_job(nuva_env, tmp_path):
    base_url, state = nuva_env
    ref_img = np.zeros((1, 8, 8, 3), dtype=np.float32)
    async with NuvaClient(
        api_key=state.expected_api_key, base_url=base_url, poll_interval_s=0.01
    ) as client:
        with pytest.raises(NuvaValidationError, match="Prompt must not be empty"):
            await run_video_generate(model="minimax-h3", prompt="   ", client=client)
        host_mp4 = tmp_path / "host_secret.mp4"
        host_mp4.write_bytes(state.video_bytes)
        with pytest.raises(NuvaValidationError, match="Literal file paths are not allowed"):
            await run_video_generate(
                model="minimax-h3",
                prompt="Valid",
                ref_videos={"ref_video_1": str(host_mp4)},
                client=client,
            )
        with pytest.raises(NuvaValidationError, match="Unsupported VIDEO input"):
            await run_video_generate(
                model="minimax-h3",
                prompt="Valid",
                ref_images={"ref_image_1": ref_img},
                ref_videos={"ref_video_1": object()},
                client=client,
            )
        with pytest.raises(NuvaValidationError, match="batch_size"):
            await run_video_generate(
                model="minimax-h3",
                prompt="Valid",
                batch_size=5,
                ref_images={"ref_image_1": ref_img},
                client=client,
            )
        with pytest.raises(NuvaValidationError, match="seconds"):
            await run_video_generate(
                model="minimax-h3",
                prompt="Valid",
                seconds=20,
                ref_images={"ref_image_1": ref_img},
                client=client,
            )
        assert len(state.files) == 0

        state.poster_only_seeds = {88}
        with pytest.raises(RuntimeError, match="no available primary video URL"):
            await run_video_generate(
                model="minimax-h3", prompt="Poster only", seed=88, client=client, output_dir=tmp_path
            )


@pytest.mark.asyncio
async def test_autogrow_reference_caps_up_to_9_images_3_audios_3_videos_12_total(
    nuva_env, tmp_path
):
    base_url, state = nuva_env
    ref_img = np.full((1, 8, 8, 3), 0.2, dtype=np.float32)
    ref_aud = {"waveform": np.zeros((1, 1, 4000), dtype=np.float32), "sample_rate": 16000}

    class _FakeVideo:
        def save_to(self, dest: Any) -> None:
            dest.write(state.video_bytes)

    async with NuvaClient(
        api_key=state.expected_api_key, base_url=base_url, poll_interval_s=0.01
    ) as client:
        # Reject > 9 images, > 3 audios, > 3 videos, and > 12 total BEFORE any upload!
        with pytest.raises(NuvaValidationError, match="maximum 9"):
            await run_video_generate(
                model="minimax-h3",
                prompt="Too many images",
                ref_images={f"ref_image_{i}": ref_img for i in range(1, 11)},
                client=client,
                output_dir=tmp_path,
            )
        with pytest.raises(NuvaValidationError, match="maximum 3"):
            await run_video_generate(
                model="minimax-h3",
                prompt="Too many audios",
                ref_audios={f"ref_audio_{i}": ref_aud for i in range(1, 5)},
                client=client,
                output_dir=tmp_path,
            )
        with pytest.raises(NuvaValidationError, match="maximum 3"):
            await run_video_generate(
                model="minimax-h3",
                prompt="Too many videos",
                ref_videos={f"ref_video_{i}": _FakeVideo() for i in range(1, 5)},
                client=client,
                output_dir=tmp_path,
            )
        with pytest.raises(NuvaValidationError, match=r"Total references \(13\) exceed maximum allowed \(12\)"):
            await run_video_generate(
                model="minimax-h3",
                prompt="Too many combined references",
                ref_images={f"ref_image_{i}": ref_img for i in range(1, 10)},
                ref_audios={f"ref_audio_{i}": ref_aud for i in range(1, 3)},
                ref_videos={f"ref_video_{i}": _FakeVideo() for i in range(1, 3)},
                client=client,
                output_dir=tmp_path,
            )
        assert len(state.files) == 0

        # Exact max total (9 images + 2 audios + 1 video = 12) succeeds!
        await run_video_generate(
            model="minimax-h3",
            prompt="Max 12 combined refs",
            ref_images={f"ref_image_{i}": ref_img for i in range(1, 10)},
            ref_audios={"ref_audio_1": ref_aud, "ref_audio_2": ref_aud},
            ref_videos={"ref_video_1": _FakeVideo()},
            client=client,
            output_dir=tmp_path,
        )
        req1 = state.submit_requests[-1]["body"]
        assert len(req1["image_file_ids"]) == 9
        assert len(req1["audio_file_ids"]) == 2
        assert len(req1["video_file_ids"]) == 1

        # Multiple audios (3) + multiple videos (3) + images (6) = 12 succeeds!
        await run_video_generate(
            model="minimax-h3-turbo",
            prompt="3 audios + 3 videos + 6 images",
            ref_images={f"ref_image_{i}": ref_img for i in range(1, 7)},
            ref_audios={f"ref_audio_{i}": ref_aud for i in range(1, 4)},
            ref_videos={f"ref_video_{i}": _FakeVideo() for i in range(1, 4)},
            client=client,
            output_dir=tmp_path,
        )
        req2 = state.submit_requests[-1]["body"]
        assert len(req2["image_file_ids"]) == 6
        assert len(req2["audio_file_ids"]) == 3
        assert len(req2["video_file_ids"]) == 3


@pytest.mark.asyncio
async def test_comfy_v3_per_model_node_schemas_and_execute(nuva_env, tmp_path, monkeypatch):
    base_url, state = nuva_env

    class _Field:
        def __init__(self, kind: str, name: str | None = None, **kwargs):
            self.kind, self.name, self.kwargs = kind, name, kwargs

    def _make_io_type(kind: str):
        class _IOType:
            @staticmethod
            def Input(name: str, **kwargs):
                return _Field(kind, name, **kwargs)

            @staticmethod
            def Output(**kwargs):
                return _Field(kind, kwargs.get("display_name"), **kwargs)

        return _IOType

    class _Autogrow:
        Type = dict

        @staticmethod
        def TemplateNames(template_input: Any, names: list[str], min: int = 1):
            return types.SimpleNamespace(input=template_input, names=list(names), min=min)

        @staticmethod
        def Input(name: str, *, template: Any, **kwargs: Any):
            return _Field("AUTOGROW", name, template=template, **kwargs)

    fake_io = types.SimpleNamespace(
        ComfyNode=object,
        Schema=lambda **kwargs: types.SimpleNamespace(**kwargs),
        NodeOutput=lambda *args, **kw: (args, kw),
        Combo=_make_io_type("COMBO"),
        String=_make_io_type("STRING"),
        Int=_make_io_type("INT"),
        Float=_make_io_type("FLOAT"),
        Boolean=_make_io_type("BOOLEAN"),
        Image=_make_io_type("IMAGE"),
        Audio=_make_io_type("AUDIO"),
        Video=_make_io_type("VIDEO"),
        Autogrow=_Autogrow,
    )
    fake_latest = types.ModuleType("comfy_api.latest")
    fake_latest.ComfyExtension = object  # type: ignore[attr-defined]
    fake_latest.io = fake_io  # type: ignore[attr-defined]
    fake_latest.ui = types.SimpleNamespace(PreviewText=lambda t: {"text": [t]})  # type: ignore[attr-defined]
    fake_latest.InputImpl = types.SimpleNamespace(VideoFromFile=lambda p: ("VIDEO_FILE", p))  # type: ignore[attr-defined]
    fake_comfy_api = types.ModuleType("comfy_api")
    fake_comfy_api.latest = fake_latest  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "comfy_api", fake_comfy_api)
    monkeypatch.setitem(sys.modules, "comfy_api.latest", fake_latest)

    nodes_path = PACK_ROOT / "nodes.py"
    spec = importlib.util.spec_from_file_location("comfyui_nuva._v3_check_nodes", nodes_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "comfyui_nuva"
    spec.loader.exec_module(mod)

    assert mod.HAS_COMFY_V3 is True
    assert [cls.__name__ for cls in mod.ALL_NODES] == [
        "NuvaMiniMaxH3Video",
        "NuvaMiniMaxH3TurboVideo",
    ]

    expected_meta = {
        "NuvaMiniMaxH3Video": ("MiniMax H3 Video (Nuva)", "minimax-h3"),
        "NuvaMiniMaxH3TurboVideo": ("MiniMax H3 Turbo Video (Nuva)", "minimax-h3-turbo"),
    }
    for cls in mod.ALL_NODES:
        schema = cls.define_schema()
        disp, _model_id = expected_meta[schema.node_id]
        assert schema.display_name == disp
        assert schema.category == "Nuva/Video"
        assert schema.is_output_node is True
        assert "ComfyUI Settings -> Nuva" in schema.description
        assert "platform.nuvalab.ai/dashboard/keys" in schema.description

        input_names = [inp.name for inp in schema.inputs]
        assert not any("key" in (name or "").lower() for name in input_names)
        assert "model" not in input_names
        assert "model_override" not in input_names
        assert "ref_video_file_id" not in input_names
        assert input_names[-3:] == ["ref_images", "ref_audios", "ref_videos"]
        by_name = {inp.name: inp for inp in schema.inputs}
        assert by_name["ref_images"].kind == "AUTOGROW"
        assert by_name["ref_images"].kwargs["optional"] is True
        assert by_name["ref_images"].kwargs["template"].input.kind == "IMAGE"
        assert by_name["ref_images"].kwargs["template"].min == 0
        assert by_name["ref_images"].kwargs["template"].names == [
            f"ref_image_{i}" for i in range(1, 10)
        ]

        assert by_name["ref_audios"].kind == "AUTOGROW"
        assert by_name["ref_audios"].kwargs["optional"] is True
        assert by_name["ref_audios"].kwargs["template"].input.kind == "AUDIO"
        assert by_name["ref_audios"].kwargs["template"].min == 0
        assert by_name["ref_audios"].kwargs["template"].names == [
            f"ref_audio_{i}" for i in range(1, 4)
        ]

        assert by_name["ref_videos"].kind == "AUTOGROW"
        assert by_name["ref_videos"].kwargs["optional"] is True
        assert by_name["ref_videos"].kwargs["template"].input.kind == "VIDEO"
        assert by_name["ref_videos"].kwargs["template"].min == 0
        assert by_name["ref_videos"].kwargs["template"].names == [
            f"ref_video_{i}" for i in range(1, 4)
        ]

        seed_field = next(inp for inp in schema.inputs if inp.name == "seed")
        assert seed_field.kwargs["control_after_generate"] is True
        assert seed_field.kwargs["max"] == MAX_SEED

        assert [(o.name, o.kind) for o in schema.outputs] == [
            ("video", "VIDEO"),
            ("video_urls", "STRING"),
            ("job_ids", "STRING"),
            ("total_cost_usd", "FLOAT"),
        ]

    # Verify each per-model node executes against its exact canonical model ID.
    monkeypatch.setenv("NUVA_API_KEY", state.expected_api_key)
    monkeypatch.setenv("NUVA_API_BASE_URL", base_url)
    for cls, expected_model in (
        (mod.NuvaMiniMaxH3Video, "minimax-h3"),
        (mod.NuvaMiniMaxH3TurboVideo, "minimax-h3-turbo"),
    ):
        async with NuvaClient(
            api_key=state.expected_api_key, base_url=base_url, poll_interval_s=0.01
        ) as client:
            values, kw = await cls.execute(
                prompt=f"Test {expected_model}",
                resolution="480p",
                aspect_ratio="16:9",
                seconds=5,
                audio=True,
                seed=7,
                batch_size=1,
                client=client,
                output_dir=tmp_path,
            )
        assert len(values) == 4
        assert values[0][0] == "VIDEO_FILE"
        assert state.submit_requests[-1]["body"]["model"] == expected_model
        assert expected_model in kw["ui"]["text"][0]
