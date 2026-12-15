"""Shared hermetic fixtures and fake Nuva Platform server for ComfyUI-Nuva tests."""

from __future__ import annotations

import importlib.util
import sys
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer

PACK_ROOT = Path(__file__).resolve().parent.parent


def load_pack_module():
    """Load distribution/comfyui-nuva as a real Python package (matching ComfyUI)."""
    pkg_name = "comfyui_nuva"
    if pkg_name in sys.modules:
        return sys.modules[pkg_name]
    init_path = PACK_ROOT / "__init__.py"
    spec = importlib.util.spec_from_file_location(
        pkg_name,
        init_path,
        submodule_search_locations=[str(PACK_ROOT)],
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[pkg_name] = module
    spec.loader.exec_module(module)
    return module


load_pack_module()


@dataclass
class FakeNuvaState:
    """In-memory state for the hermetic fake Nuva Platform HTTP server."""

    expected_api_key: str = "nuva_test_secret_key_123456"
    uploads: dict[str, dict[str, Any]] = field(default_factory=dict)
    files: dict[str, dict[str, Any]] = field(default_factory=dict)
    jobs: dict[str, dict[str, Any]] = field(default_factory=dict)
    poll_counts: dict[str, int] = field(default_factory=dict)
    cancelled_jobs: list[str] = field(default_factory=list)
    submit_requests: list[dict[str, Any]] = field(default_factory=list)
    put_headers_seen: list[dict[str, str]] = field(default_factory=list)
    # Per-test fault hooks keyed by prompt substring or global toggle
    fault_submit_statuses: list[int] = field(default_factory=list)
    fault_poll_statuses: list[int] = field(default_factory=list)
    fault_cancel_statuses: list[int] = field(default_factory=list)
    cancel_pending_responses: int = 0
    fault_poll_429_once: bool = False
    fail_seeds: set[int] = field(default_factory=set)
    fail_download_seeds: set[int] = field(default_factory=set)
    poster_only_seeds: set[int] = field(default_factory=set)
    submit_delay_by_seed: dict[int, float] = field(default_factory=dict)
    polls_before_complete: int = 2
    max_upload_bytes: int = 10_000_000
    video_bytes: bytes = b"\x00\x00\x00\x18ftypmp42FAKE_MP4_PAYLOAD"

    def reset(self) -> None:
        self.uploads.clear()
        self.files.clear()
        self.jobs.clear()
        self.poll_counts.clear()
        self.cancelled_jobs.clear()
        self.submit_requests.clear()
        self.put_headers_seen.clear()
        self.fault_submit_statuses.clear()
        self.fault_poll_statuses.clear()
        self.fault_cancel_statuses.clear()
        self.cancel_pending_responses = 0
        self.fault_poll_429_once = False
        self.fail_seeds.clear()
        self.fail_download_seeds.clear()
        self.poster_only_seeds.clear()
        self.submit_delay_by_seed.clear()
        self.polls_before_complete = 2
        self.max_upload_bytes = 10_000_000


def build_fake_nuva_app(state: FakeNuvaState) -> web.Application:
    """Build an aiohttp web.Application implementing the Nuva Platform OpenAPI contract."""
    app = web.Application()

    def _check_auth(request: web.Request) -> web.Response | None:
        auth_header = request.headers.get("Authorization", "")
        if auth_header != f"Bearer {state.expected_api_key}":
            return web.json_response(
                {
                    "error": {
                        "code": "UNAUTHORIZED",
                        "message": "Invalid or missing API key.",
                        "retryable": False,
                    },
                    "request_id": "req_auth_fail",
                },
                status=401,
            )
        return None

    async def create_upload_slot(request: web.Request) -> web.Response:
        if err := _check_auth(request):
            return err
        body = await request.json()
        upload_id = str(uuid.uuid4())
        base = f"{request.scheme}://{request.host}"
        state.uploads[upload_id] = {
            "upload_id": upload_id,
            "kind": body["kind"],
            "bytes": None,
            "content_type": None,
        }
        return web.json_response(
            {
                "upload_id": upload_id,
                "kind": body["kind"],
                "upload_url": f"{base}/presigned-put/{upload_id}",
                "expires_at": "2027-01-01T00:00:00Z",
                "max_bytes": state.max_upload_bytes,
            },
            status=201,
        )

    async def presigned_put(request: web.Request) -> web.Response:
        upload_id = request.match_info["upload_id"]
        slot = state.uploads.get(upload_id)
        if slot is None:
            return web.Response(status=404, text="unknown upload")
        state.put_headers_seen.append(dict(request.headers))
        slot["bytes"] = await request.read()
        slot["content_type"] = request.headers.get("Content-Type")
        return web.Response(status=200)

    async def register_file(request: web.Request) -> web.Response:
        if err := _check_auth(request):
            return err
        body = await request.json()
        upload_id = body.get("upload_id")
        slot = state.uploads.get(upload_id)
        if slot is None or slot["bytes"] is None:
            return web.json_response(
                {
                    "error": {
                        "code": "UPLOAD_NOT_FOUND",
                        "message": "Upload slot missing or empty.",
                        "retryable": False,
                    },
                    "request_id": "req_file_err",
                },
                status=404,
            )
        file_id = str(uuid.uuid4())
        record = {
            "id": file_id,
            "kind": slot["kind"],
            "source": "upload",
            "namespace": "platform",
            "mime": slot["content_type"] or "application/octet-stream",
            "size_bytes": len(slot["bytes"]),
            "sha256": "0" * 64,
            "download_url": f"{request.scheme}://{request.host}/download/{file_id}",
            "download_url_expires_at": "2027-01-01T00:00:00Z",
            "created_at": "2026-12-10T00:00:00Z",
        }
        state.files[file_id] = record
        return web.json_response(record, status=201)

    async def create_video(request: web.Request) -> web.Response:
        if err := _check_auth(request):
            return err
        body = await request.json()
        idem_key = request.headers.get("Idempotency-Key")
        state.submit_requests.append({"body": body, "idempotency_key": idem_key})

        if (delay := state.submit_delay_by_seed.get(body.get("seed"))) is not None:
            import asyncio

            await asyncio.sleep(delay)

        if state.fault_submit_statuses:
            status_code = state.fault_submit_statuses.pop(0)
            headers: dict[str, str] = {}
            if status_code == 409:
                headers["Retry-After"] = "0.01"
                return web.json_response(
                    {
                        "error": {
                            "code": "IDEMPOTENCY_IN_PROGRESS",
                            "message": "Request with this Idempotency-Key is still in progress.",
                            "retryable": True,
                        },
                        "request_id": "req_409_idem",
                    },
                    status=409,
                    headers=headers,
                )
            if status_code == 429:
                headers["Retry-After"] = "0.01"
                return web.json_response(
                    {
                        "error": {
                            "code": "RATE_LIMITED",
                            "message": "Slow down",
                            "retryable": True,
                        },
                        "request_id": "req_429",
                    },
                    status=429,
                    headers=headers,
                )
            if status_code == 402:
                return web.json_response(
                    {
                        "error": {
                            "code": "INSUFFICIENT_CREDITS",
                            "message": "Balance too low.",
                            "retryable": False,
                        },
                        "request_id": "req_402",
                    },
                    status=402,
                )
            if status_code == 422:
                return web.json_response(
                    {
                        "error": {
                            "code": "INVALID_INPUT",
                            "message": "Validation failed",
                            "retryable": False,
                            "details": [
                                {"path": "seconds", "message": "must be between 5 and 15"}
                            ],
                        },
                        "request_id": "req_422",
                    },
                    status=422,
                )
            return web.json_response(
                {
                    "error": {
                        "code": "UPSTREAM_UNAVAILABLE",
                        "message": "Temporary gateway error",
                        "retryable": True,
                    },
                    "request_id": "req_503",
                },
                status=status_code,
            )

        job_id = str(uuid.uuid4())
        base = f"{request.scheme}://{request.host}"
        cost_micros = 400_000 if body.get("resolution", "768p") == "768p" else 200_000
        job_record = {
            "id": job_id,
            "kind": "video",
            "model": body["model"],
            "status": "queued",
            "origin": "api",
            "status_url": f"/v1/jobs/{job_id}",
            "outputs": [],
            "billing": {
                "unit": "second",
                "quantity": body.get("seconds", 5),
                "cost_micros": cost_micros,
                "cost_usd": f"{cost_micros / 1_000_000:.6f}",
            },
            "progress": 0.0,
            "error": None,
            "created_at": "2026-12-10T00:00:00Z",
            "_seed": body.get("seed"),
            "_download_url": f"{base}/download/{job_id}.mp4",
        }
        state.jobs[job_id] = job_record
        state.poll_counts[job_id] = 0
        return web.json_response(_public_job(job_record), status=202)

    def _public_job(rec: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in rec.items() if not k.startswith("_")}

    async def get_job(request: web.Request) -> web.Response:
        if err := _check_auth(request):
            return err
        job_id = request.match_info["job_id"]
        rec = state.jobs.get(job_id)
        if rec is None:
            return web.json_response(
                {
                    "error": {"code": "NOT_FOUND", "message": "Job not found", "retryable": False},
                    "request_id": "req_404",
                },
                status=404,
            )

        if state.fault_poll_429_once:
            state.fault_poll_429_once = False
            return web.json_response(
                {
                    "error": {"code": "RATE_LIMITED", "message": "Poll slow down", "retryable": True},
                    "request_id": "req_poll_429",
                },
                status=429,
                headers={"Retry-After": "0.01"},
            )

        if state.fault_poll_statuses:
            sc = state.fault_poll_statuses.pop(0)
            return web.json_response(
                {
                    "error": {
                        "code": "POLL_ERROR",
                        "message": f"Injected poll HTTP {sc}",
                        "retryable": sc in (429, 502, 503, 504),
                    },
                    "request_id": f"req_poll_{sc}",
                },
                status=sc,
            )

        if rec["status"] not in ("completed", "failed", "cancelled"):
            state.poll_counts[job_id] += 1
            count = state.poll_counts[job_id]
            if count < state.polls_before_complete:
                rec["status"] = "running"
                rec["progress"] = round(count / state.polls_before_complete, 2)
            elif rec.get("_seed") in state.fail_seeds:
                rec["status"] = "failed"
                rec["error"] = {"code": "RENDER_ERROR", "message": "Synthetic take failure"}
            elif rec.get("_seed") in state.poster_only_seeds:
                rec["status"] = "completed"
                rec["progress"] = 1.0
                rec["outputs"] = [
                    {
                        "role": "poster",
                        "seq": 0,
                        "kind": "image",
                        "mime": "image/webp",
                        "download_url": rec["_download_url"].replace(".mp4", ".webp"),
                    }
                ]
            else:
                rec["status"] = "completed"
                rec["progress"] = 1.0
                rec["outputs"] = [
                    {
                        "role": "primary",
                        "seq": 0,
                        "kind": "video",
                        "mime": "video/mp4",
                        "download_url": rec["_download_url"],
                    }
                ]
        return web.json_response(_public_job(rec))

    async def cancel_job(request: web.Request) -> web.Response:
        if err := _check_auth(request):
            return err
        if state.fault_cancel_statuses:
            sc = state.fault_cancel_statuses.pop(0)
            return web.json_response(
                {
                    "error": {
                        "code": "CANCEL_DENIED" if sc == 403 else "CANCEL_UNAVAILABLE",
                        "message": f"Injected cancel HTTP {sc}",
                        "retryable": sc in (429, 502, 503, 504),
                    },
                    "request_id": f"req_cancel_{sc}",
                },
                status=sc,
            )
        job_id = request.match_info["job_id"]
        rec = state.jobs.get(job_id)
        if rec is None:
            return web.json_response(
                {
                    "error": {"code": "NOT_FOUND", "message": "Job not found", "retryable": False},
                    "request_id": "req_cancel_404",
                },
                status=404,
            )
        state.cancelled_jobs.append(job_id)
        if rec["status"] in ("completed", "failed", "cancelled"):
            return web.json_response(
                {
                    "error": {
                        "code": "CONFLICT",
                        "message": "Job already terminal",
                        "retryable": False,
                    },
                    "request_id": "req_cancel_409",
                },
                status=409,
            )
        if state.cancel_pending_responses > 0:
            state.cancel_pending_responses -= 1
            rec["status"] = "running"
            return web.json_response(_public_job(rec))
        rec["status"] = "cancelled"
        return web.json_response(_public_job(rec))

    async def download_video(request: web.Request) -> web.Response:
        if "Authorization" in request.headers:
            return web.Response(status=400, text="Unexpected Authorization header on presigned URL")
        fname = request.match_info["filename"]
        job_id = fname.removesuffix(".mp4")
        rec = state.jobs.get(job_id)
        if rec is not None and rec.get("_seed") in state.fail_download_seeds:
            return web.Response(status=500, text="Simulated storage transfer error")
        return web.Response(body=state.video_bytes, content_type="video/mp4")

    app.router.add_post("/v1/files/uploads", create_upload_slot)
    app.router.add_put("/presigned-put/{upload_id}", presigned_put)
    app.router.add_post("/v1/files", register_file)
    app.router.add_post("/v1/videos", create_video)
    app.router.add_get("/v1/jobs/{job_id}", get_job)
    app.router.add_post("/v1/jobs/{job_id}/cancel", cancel_job)
    app.router.add_get("/download/{filename}", download_video)
    return app


@pytest_asyncio.fixture(scope="module")
async def fake_nuva_server():
    """Start one shared fake Nuva Platform server per test module (port 0, hermetic)."""
    state = FakeNuvaState()
    app = build_fake_nuva_app(state)
    server = TestServer(app)
    await server.start_server()
    base_url = f"http://{server.host}:{server.port}"
    yield base_url, state
    await server.close()


@pytest.fixture
def nuva_env(fake_nuva_server):
    """Reset fake server state before each test for clean per-test isolation."""
    base_url, state = fake_nuva_server
    state.reset()
    return base_url, state
