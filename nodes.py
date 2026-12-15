"""ComfyUI V3 async per-model nodes and testable runner for Nuva Platform."""

from __future__ import annotations

import asyncio
import json
import logging
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import aiohttp

from .nuva_client.api import (
    INTERRUPT_SLICE_S,
    NuvaClient,
    extract_job_cost_usd,
    extract_primary_download_url,
)
from .nuva_client.errors import NuvaApiError, NuvaInterruptedError, NuvaValidationError
from .nuva_client.media import (
    encode_audio_dict_to_wav,
    encode_image_tensor_to_png,
    extract_video_bytes,
)

RESOLUTION_OPTIONS = ["768p", "480p"]
ASPECT_RATIO_OPTIONS = ["16:9", "9:16", "1:1", "4:3", "3:4", "21:9"]
MAX_SEED = 2_147_483_647
SEED_MODULUS = MAX_SEED + 1
MAX_IMAGE_REFS = 9
MAX_AUDIO_REFS = 3
MAX_VIDEO_REFS = 3
MAX_TOTAL_REFS = 12
CATEGORY = "Nuva/Video"
API_KEY_HINT = "Configure API key once in ComfyUI Settings -> Nuva (platform.nuvalab.ai/dashboard/keys)."
logger = logging.getLogger(__name__)


def _get_executing_context() -> Any:
    try:
        from comfy_execution.utils import get_executing_context  # type: ignore[import-not-found]

        return get_executing_context()
    except (ImportError, AttributeError):
        return None


def _prompt_run_interrupted(prompt_id: str | None) -> bool | None:
    """Inspect ComfyUI v0.48+ per-prompt run interrupt state when available."""
    ctx = _get_executing_context()
    if ctx is not None:
        if getattr(ctx, "interrupted", False):
            return True
        if (run := getattr(ctx, "run", None)) is not None and hasattr(run, "interrupted"):
            return bool(run.interrupted)
    if not prompt_id:
        return None
    try:
        from server import PromptServer  # type: ignore[import-not-found]
    except ImportError:
        return None
    inst = getattr(PromptServer, "instance", None)
    if inst is None:
        return None
    prompt_queue = getattr(inst, "prompt_queue", None)
    executor = getattr(getattr(prompt_queue, "interrupt_prompt", None), "__self__", None)
    owners = (
        inst,
        prompt_queue,
        executor,
        getattr(inst, "prompt_executor", None),
        getattr(inst, "executor", None),
    )
    seen_ids: set[int] = set()
    for container_owner in owners:
        if container_owner is None or id(container_owner) in seen_ids:
            continue
        seen_ids.add(id(container_owner))
        for attr in ("runs", "_runs", "active_runs"):
            runs = getattr(container_owner, attr, None)
            if isinstance(runs, dict) and prompt_id in runs:
                return bool(getattr(runs[prompt_id], "interrupted", False))
            if isinstance(runs, (list, tuple, set)):
                for run in list(runs):
                    if getattr(run, "prompt_id", None) == prompt_id:
                        return bool(getattr(run, "interrupted", False))
    return None


def make_prompt_interrupt_checker(prompt_id: str | None = None) -> Callable[[], bool]:
    """Bind interrupt detection to the specific executing prompt (async-turn safe)."""
    ctx = _get_executing_context()
    bound_prompt_id = prompt_id or (getattr(ctx, "prompt_id", None) if ctx is not None else None)

    def _is_interrupted() -> bool:
        prompt_state = _prompt_run_interrupted(bound_prompt_id)
        if prompt_state is not None:
            return prompt_state
        try:
            import comfy.model_management as mm  # type: ignore[import-not-found]

            if not mm.processing_interrupted():
                return False
        except (ImportError, AttributeError):
            return False
        if bound_prompt_id is None:
            return True
        try:
            from server import PromptServer  # type: ignore[import-not-found]

            active_pid = getattr(getattr(PromptServer, "instance", None), "last_prompt_id", None)
            return active_pid in (None, bound_prompt_id)
        except ImportError:
            return True

    return _is_interrupted


def _raise_comfy_interrupt(exc: NuvaInterruptedError) -> None:
    try:
        import comfy.model_management as mm  # type: ignore[import-not-found]

        raise mm.InterruptProcessingException(str(exc)) from exc
    except ImportError:
        raise exc from None


def _default_output_dir() -> Path:
    try:
        import folder_paths  # type: ignore[import-not-found]

        if temp_dir := folder_paths.get_temp_directory():
            out = Path(temp_dir) / "nuva"
            out.mkdir(parents=True, exist_ok=True)
            return out
    except (ImportError, AttributeError):
        pass
    out = Path(tempfile.gettempdir()) / "comfyui_nuva"
    out.mkdir(parents=True, exist_ok=True)
    return out


def _wrap_comfy_video(local_path: Path) -> Any:
    try:
        from comfy_api.latest import InputImpl  # type: ignore[import-not-found]

        return InputImpl.VideoFromFile(str(local_path))
    except (ImportError, AttributeError):
        return str(local_path)


def _validate_batch_and_seconds(batch_size: int, seconds: int) -> tuple[int, int]:
    takes_count = int(batch_size)
    if not (1 <= takes_count <= 4):
        raise NuvaValidationError(
            f"batch_size must be between 1 and 4 (got {takes_count}).",
            status=422,
            code="INVALID_BATCH_SIZE",
        )
    dur = int(seconds)
    if not (5 <= dur <= 15):
        raise NuvaValidationError(
            f"seconds must be between 5 and 15 (got {dur}).",
            status=422,
            code="INVALID_SECONDS",
        )
    return takes_count, dur


def _normalize_ref_items(refs: Any) -> list[Any]:
    if refs is None:
        return []
    if isinstance(refs, dict):
        return [val for val in refs.values() if val is not None]
    if isinstance(refs, (list, tuple)):
        return [val for val in refs if val is not None]
    return [refs]


def _validate_reference_counts(
    images: list[Any], audios: list[Any], videos: list[Any]
) -> None:
    if len(images) > MAX_IMAGE_REFS:
        raise NuvaValidationError(
            f"Too many reference images: {len(images)} (maximum {MAX_IMAGE_REFS}).",
            status=422,
            code="TOO_MANY_REFERENCES",
        )
    if len(audios) > MAX_AUDIO_REFS:
        raise NuvaValidationError(
            f"Too many reference audio clips: {len(audios)} (maximum {MAX_AUDIO_REFS}).",
            status=422,
            code="TOO_MANY_REFERENCES",
        )
    if len(videos) > MAX_VIDEO_REFS:
        raise NuvaValidationError(
            f"Too many reference videos: {len(videos)} (maximum {MAX_VIDEO_REFS}).",
            status=422,
            code="TOO_MANY_REFERENCES",
        )
    total = len(images) + len(audios) + len(videos)
    if total > MAX_TOTAL_REFS:
        raise NuvaValidationError(
            f"Total references ({total}) exceed maximum allowed ({MAX_TOTAL_REFS}).",
            status=422,
            code="TOO_MANY_REFERENCES",
        )


async def _upload_references(
    client: NuvaClient,
    images: list[Any],
    audios: list[Any],
    videos: list[Any],
    interrupt_fn: Callable[[], bool],
) -> tuple[list[str], list[str], list[str]]:
    if interrupt_fn():
        raise NuvaInterruptedError("Interrupted before uploading reference media.")

    uploads: list[tuple[bytes, str, str]] = []
    try:
        for img in images:
            png_bytes, _, _ = await asyncio.to_thread(encode_image_tensor_to_png, img)
            uploads.append((png_bytes, "image", "image/png"))
        for aud in audios:
            wav_bytes, _ = await asyncio.to_thread(encode_audio_dict_to_wav, aud)
            uploads.append((wav_bytes, "audio", "audio/wav"))
        for vid in videos:
            mp4_bytes = await asyncio.to_thread(extract_video_bytes, vid)
            uploads.append((mp4_bytes, "video", "video/mp4"))
    except (ValueError, TypeError, FileNotFoundError) as exc:
        raise NuvaValidationError(str(exc), status=422, code="INVALID_REFERENCE_MEDIA") from exc

    if not uploads:
        return [], [], []
    if interrupt_fn():
        raise NuvaInterruptedError("Interrupted before uploading reference media.")

    upload_tasks = [
        asyncio.create_task(client.upload_bytes(data, kind=kind, content_type=content_type))
        for data, kind, content_type in uploads
    ]

    async def _watch_interrupt() -> None:
        while not interrupt_fn():
            await asyncio.sleep(INTERRUPT_SLICE_S)

    watcher = asyncio.create_task(_watch_interrupt())
    all_uploads = asyncio.gather(*upload_tasks)
    try:
        done, _ = await asyncio.wait({all_uploads, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if watcher in done and not all_uploads.done():
            for task in upload_tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*upload_tasks, return_exceptions=True)
            raise NuvaInterruptedError("Interrupted while uploading reference media.")
        results = await all_uploads
    except BaseException:
        for task in upload_tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*upload_tasks, return_exceptions=True)
        raise
    finally:
        if not watcher.done():
            watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)

    by_kind: dict[str, list[str]] = {"image": [], "audio": [], "video": []}
    for (_, kind, _), out in zip(uploads, results, strict=True):
        by_kind[kind].append(str(out["id"]))
    return by_kind["image"], by_kind["audio"], by_kind["video"]


def _format_batch_summary(
    *,
    model: str,
    resolution: str,
    seconds: int,
    batch_size: int,
    succeeded: int,
    total_cost_usd: float,
    takes: list[dict[str, Any]],
) -> str:
    lines = [
        (
            f"Nuva {model} ({resolution}, {seconds}s): "
            f"{succeeded}/{batch_size} downloaded | total ${total_cost_usd:.6f}"
        )
    ]
    for take in takes:
        if take.get("status") == "download_failed":
            err = take.get("error") or "download failed"
            url = take.get("download_url")
            target = f"{err} (url: {url})" if url else err
        else:
            target = take.get("local_path") or take.get("download_url") or take.get("error") or ""
        lines.append(
            f"Take {take['take_index'] + 1} [seed={take['seed']}] {take['status']} "
            f"(${take['cost_usd']:.6f}): {target}"
        )
    return "\n".join(lines)


async def run_video_generate(
    *,
    model: str,
    prompt: str,
    resolution: str = "768p",
    aspect_ratio: str = "16:9",
    seconds: int = 5,
    audio: bool = True,
    seed: int = 0,
    batch_size: int = 1,
    ref_images: dict[str, Any] | list[Any] | tuple[Any, ...] | None = None,
    ref_audios: dict[str, Any] | list[Any] | tuple[Any, ...] | None = None,
    ref_videos: dict[str, Any] | list[Any] | tuple[Any, ...] | None = None,
    client: NuvaClient | None = None,
    output_dir: Path | None = None,
    is_interrupted: Callable[[], bool] | None = None,
    on_progress: Callable[[float], None] | None = None,
    submit_cancel_grace_s: float = 5.0,
) -> tuple[Path, str, str, float, str]:
    """Execute T2V / I2V / Ref2V video generation (1-4 parallel takes with staggered seeds)."""
    cleaned_prompt = (prompt or "").strip()
    if not cleaned_prompt:
        raise NuvaValidationError("Prompt must not be empty.", status=422, code="EMPTY_PROMPT")

    takes_count, valid_seconds = _validate_batch_and_seconds(batch_size, seconds)
    images = _normalize_ref_items(ref_images)
    audios = _normalize_ref_items(ref_audios)
    videos = _normalize_ref_items(ref_videos)
    _validate_reference_counts(images, audios, videos)
    interrupt_fn = is_interrupted or make_prompt_interrupt_checker()
    target_dir = output_dir or _default_output_dir()
    owns_client, active_client = client is None, client or NuvaClient()

    try:
        image_file_ids, audio_file_ids, video_file_ids = await _upload_references(
            active_client, images, audios, videos, interrupt_fn
        )
        base_seed = int(seed) % SEED_MODULUS
        seeds = [(base_seed + i) % SEED_MODULUS for i in range(takes_count)]
        progress_by_take = dict.fromkeys(range(takes_count), 0.0)
        active_jobs: set[str] = set()
        in_flight_submits: dict[int, tuple[asyncio.Task[dict[str, Any]], str]] = {}

        def _update_prog(idx: int, pct: float, _job: dict[str, Any]) -> None:
            progress_by_take[idx] = pct
            if on_progress is not None:
                on_progress(sum(progress_by_take.values()) / takes_count)

        async def _run_take(idx: int, take_seed: int) -> dict[str, Any]:
            idem_key = str(uuid.uuid4())
            submit_task: asyncio.Task[dict[str, Any]] = asyncio.create_task(
                active_client.submit_video(
                    model=model,
                    prompt=cleaned_prompt,
                    seconds=valid_seconds,
                    resolution=resolution,
                    aspect_ratio=aspect_ratio,
                    audio=bool(audio),
                    seed=take_seed,
                    image_file_ids=image_file_ids or None,
                    video_file_ids=video_file_ids or None,
                    audio_file_ids=audio_file_ids or None,
                    metadata={"client": "comfyui-nuva", "take_index": idx},
                    idempotency_key=idem_key,
                    is_interrupted=interrupt_fn,
                )
            )
            in_flight_submits[idx] = (submit_task, idem_key)
            try:
                submitted = await asyncio.shield(submit_task)
            except Exception:
                in_flight_submits.pop(idx, None)
                raise

            job_id = str(submitted["id"])
            active_jobs.add(job_id)
            in_flight_submits.pop(idx, None)
            try:
                job = await active_client.poll_job(
                    job_id,
                    is_interrupted=interrupt_fn,
                    on_progress=lambda p, j: _update_prog(idx, p, j),
                )
            except Exception:
                active_jobs.discard(job_id)
                raise
            active_jobs.discard(job_id)

            cost_usd = extract_job_cost_usd(job)
            url = extract_primary_download_url(job)
            if not url:
                return {
                    "take_index": idx,
                    "seed": take_seed,
                    "job_id": job_id,
                    "status": "download_failed",
                    "download_url": None,
                    "local_path": None,
                    "cost_usd": cost_usd,
                    "error": f"Completed Nuva job {job_id} has no available primary video URL.",
                }

            local_path = target_dir / f"nuva_{job_id}.mp4"
            try:
                await active_client.download_file(
                    url, dest_path=local_path, is_interrupted=interrupt_fn
                )
            except (NuvaInterruptedError, asyncio.CancelledError):
                raise
            except (NuvaApiError, aiohttp.ClientError, asyncio.TimeoutError, OSError) as exc:
                return {
                    "take_index": idx,
                    "seed": take_seed,
                    "job_id": job_id,
                    "status": "download_failed",
                    "download_url": url,
                    "local_path": None,
                    "cost_usd": cost_usd,
                    "error": str(exc),
                }

            return {
                "take_index": idx,
                "seed": take_seed,
                "job_id": job_id,
                "status": "completed",
                "download_url": url,
                "local_path": str(local_path),
                "cost_usd": cost_usd,
                "error": None,
            }

        tasks = [asyncio.create_task(_run_take(i, s)) for i, s in enumerate(seeds)]
        task_to_idx = {t: i for i, t in enumerate(tasks)}
        pending: set[asyncio.Task[dict[str, Any]]] = set(tasks)
        results: list[Any] = [None] * takes_count

        async def _cancel_remaining_tasks() -> list[str]:
            for t in list(pending):
                if not t.done():
                    t.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)

            # Recover any already-dispatched sibling submit responses so their jobs get cancelled.
            unconfirmed: list[str] = []
            task_to_meta: dict[asyncio.Task[dict[str, Any]], tuple[int, str]] = {
                st: (idx, idem_key) for idx, (st, idem_key) in in_flight_submits.items()
            }
            still_submitting = [st for st in task_to_meta if not st.done()]
            if still_submitting:
                _, undone_subs = await asyncio.wait(still_submitting, timeout=submit_cancel_grace_s)
                for st in undone_subs:
                    st.cancel()
                if undone_subs:
                    await asyncio.gather(*undone_subs, return_exceptions=True)

            for st, (idx, idem_key) in sorted(task_to_meta.items(), key=lambda kv: kv[1][0]):
                if st.cancelled():
                    unconfirmed.append(
                        f"take {idx + 1} (in-flight submit, idempotency_key={idem_key})"
                    )
                elif (exc := st.exception()) is not None:
                    is_ambiguous = (
                        (isinstance(exc, NuvaApiError) and exc.idempotency_key is not None)
                        or (isinstance(exc, NuvaInterruptedError) and idem_key in str(exc))
                        or isinstance(exc, (aiohttp.ClientError, asyncio.TimeoutError))
                    )
                    if is_ambiguous:
                        unconfirmed.append(
                            f"take {idx + 1} (in-flight submit, idempotency_key={idem_key})"
                        )
                else:
                    sub_res = st.result()
                    if isinstance(sub_res, dict) and sub_res.get("id"):
                        active_jobs.add(str(sub_res["id"]))
            in_flight_submits.clear()

            if remaining := list(active_jobs):
                outcomes = await asyncio.gather(
                    *(active_client.cancel_job_with_confirmation(jid) for jid in remaining)
                )
                for jid, (ok, detail) in zip(remaining, outcomes, strict=True):
                    if not ok:
                        unconfirmed.append(f"{jid} ({detail})")
                active_jobs.clear()
            return unconfirmed

        try:
            while pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                interrupted_excs: list[NuvaInterruptedError] = []
                for t in done:
                    idx = task_to_idx[t]
                    if t.cancelled():
                        results[idx] = asyncio.CancelledError()
                    elif (exc := t.exception()) is not None:
                        results[idx] = exc
                        if isinstance(exc, NuvaInterruptedError):
                            interrupted_excs.append(exc)
                    else:
                        results[idx] = t.result()
                if interrupted_excs:
                    unconfirmed = await _cancel_remaining_tasks()
                    if len(interrupted_excs) == 1 and not unconfirmed:
                        raise interrupted_excs[0]
                    parts = [str(exc) for exc in interrupted_excs]
                    if unconfirmed:
                        parts.append(
                            f"Unconfirmed sibling cancellations: {', '.join(unconfirmed)}."
                        )
                    raise NuvaInterruptedError(" ".join(parts)) from interrupted_excs[0]
        except asyncio.CancelledError:
            unconfirmed = await _cancel_remaining_tasks()
            if unconfirmed:
                logger.warning(
                    "Outer task cancelled with unconfirmed Nuva job cancellations: %s",
                    ", ".join(unconfirmed),
                )
            raise

        downloaded: list[dict[str, Any]] = []
        billed_takes: list[dict[str, Any]] = []
        takes: list[dict[str, Any]] = []
        first_err: BaseException | None = None
        for idx, res in enumerate(results):
            if isinstance(res, BaseException):
                first_err = first_err or res
                takes.append(
                    {
                        "take_index": idx,
                        "seed": seeds[idx],
                        "job_id": None,
                        "status": "failed",
                        "download_url": None,
                        "local_path": None,
                        "cost_usd": 0.0,
                        "error": str(res),
                    }
                )
            else:
                takes.append(res)
                if res["status"] == "completed":
                    downloaded.append(res)
                    billed_takes.append(res)
                elif res["status"] == "download_failed":
                    billed_takes.append(res)
                    first_err = first_err or RuntimeError(res["error"] or "Download failed")

        if not downloaded:
            if first_err is not None:
                raise first_err
            raise RuntimeError("No video takes succeeded.")

        total_cost = round(sum(float(x["cost_usd"]) for x in billed_takes), 6)
        video_urls = [x["download_url"] for x in billed_takes if x.get("download_url")]
        job_ids = [x["job_id"] for x in billed_takes if x.get("job_id")]
        summary = _format_batch_summary(
            model=model,
            resolution=resolution,
            seconds=valid_seconds,
            batch_size=takes_count,
            succeeded=len(downloaded),
            total_cost_usd=total_cost,
            takes=takes,
        )
        return (
            Path(downloaded[0]["local_path"]),
            json.dumps(video_urls),
            json.dumps(job_ids),
            total_cost,
            summary,
        )
    finally:
        if owns_client:
            await active_client.close()


try:
    from comfy_api.latest import ComfyExtension, io  # type: ignore[import-not-found]

    HAS_COMFY_V3 = True
    _NodeBase: type = io.ComfyNode
except ImportError:
    HAS_COMFY_V3 = False
    ComfyExtension = object  # type: ignore[misc, assignment]
    io = None  # type: ignore[assignment]
    _NodeBase = object


def _make_progress_callback() -> Callable[[float], None]:
    try:
        from comfy.utils import ProgressBar  # type: ignore[import-not-found]

        pbar = ProgressBar(100)
    except (ImportError, AttributeError):
        return lambda _pct: None

    def _update(pct: float) -> None:
        try:
            pbar.update_absolute(round(pct), 100)
        except BaseException as exc:
            if type(exc).__name__ == "InterruptProcessingException":
                raise NuvaInterruptedError("Interrupted during ComfyUI progress update.") from exc
            raise

    return _update


def _preview_text_ui(text: str) -> Any:
    try:
        from comfy_api.latest import ui  # type: ignore[import-not-found]

        if hasattr(ui, "PreviewText"):
            return ui.PreviewText(text)
    except ImportError:
        pass
    return {"text": [text]}


def _node_output(*values: Any, ui_text: str | None = None) -> Any:
    if HAS_COMFY_V3 and io is not None:
        if ui_text is not None:
            return io.NodeOutput(*values, ui=_preview_text_ui(ui_text))
        return io.NodeOutput(*values)
    return values


class _NuvaH3VideoNode(_NodeBase):
    """Shared ComfyUI V3 base for MiniMax H3 family nodes (T2V / I2V / Ref2V)."""

    MODEL_ID: str = ""
    NODE_ID: str = ""
    DISPLAY_NAME: str = ""
    DESCRIPTION: str = ""

    @classmethod
    def define_schema(cls) -> Any:
        assert io is not None
        return io.Schema(
            node_id=cls.NODE_ID,
            display_name=cls.DISPLAY_NAME,
            category=CATEGORY,
            description=cls.DESCRIPTION,
            is_output_node=True,
            inputs=[
                io.String.Input("prompt", multiline=True, default=""),
                io.Combo.Input("resolution", options=RESOLUTION_OPTIONS, default="768p"),
                io.Combo.Input("aspect_ratio", options=ASPECT_RATIO_OPTIONS, default="16:9"),
                io.Int.Input("seconds", default=5, min=5, max=15, step=1),
                io.Boolean.Input("audio", default=True),
                io.Int.Input("seed", default=0, min=0, max=MAX_SEED, control_after_generate=True),
                io.Int.Input("batch_size", default=1, min=1, max=4, step=1),
                io.Autogrow.Input(
                    "ref_images",
                    template=io.Autogrow.TemplateNames(
                        io.Image.Input("ref_image", optional=True),
                        names=[f"ref_image_{i}" for i in range(1, MAX_IMAGE_REFS + 1)],
                        min=0,
                    ),
                    optional=True,
                    tooltip=(
                        f"Up to {MAX_IMAGE_REFS} reference images (reference in prompt as "
                        f"<Picture 1>..<Picture {MAX_IMAGE_REFS}>; {MAX_TOTAL_REFS} total refs max)."
                    ),
                ),
                io.Autogrow.Input(
                    "ref_audios",
                    template=io.Autogrow.TemplateNames(
                        io.Audio.Input("ref_audio", optional=True),
                        names=[f"ref_audio_{i}" for i in range(1, MAX_AUDIO_REFS + 1)],
                        min=0,
                    ),
                    optional=True,
                    tooltip=(
                        f"Up to {MAX_AUDIO_REFS} reference audio clips (reference in prompt as "
                        f"<Audio 1>..<Audio {MAX_AUDIO_REFS}>; {MAX_TOTAL_REFS} total refs max)."
                    ),
                ),
                io.Autogrow.Input(
                    "ref_videos",
                    template=io.Autogrow.TemplateNames(
                        io.Video.Input("ref_video", optional=True),
                        names=[f"ref_video_{i}" for i in range(1, MAX_VIDEO_REFS + 1)],
                        min=0,
                    ),
                    optional=True,
                    tooltip=(
                        f"Up to {MAX_VIDEO_REFS} reference videos (reference in prompt as "
                        f"<Video 1>..<Video {MAX_VIDEO_REFS}>; {MAX_TOTAL_REFS} total refs max)."
                    ),
                ),
            ],
            outputs=[
                io.Video.Output(display_name="video"),
                io.String.Output(display_name="video_urls"),
                io.String.Output(display_name="job_ids"),
                io.Float.Output(display_name="total_cost_usd"),
            ],
        )

    @classmethod
    async def execute(cls, **kwargs: Any) -> Any:
        try:
            path, urls, ids, cost, summary = await run_video_generate(
                model=cls.MODEL_ID, on_progress=_make_progress_callback(), **kwargs
            )
        except NuvaInterruptedError as exc:
            _raise_comfy_interrupt(exc)
        return _node_output(_wrap_comfy_video(path), urls, ids, cost, ui_text=summary)


class NuvaMiniMaxH3Video(_NuvaH3VideoNode):
    """ComfyUI V3 async node for MiniMax H3 video generation on Nuva Platform."""

    MODEL_ID = "minimax-h3"
    NODE_ID = "NuvaMiniMaxH3Video"
    DISPLAY_NAME = "MiniMax H3 Video (Nuva)"
    DESCRIPTION = (
        f"Async T2V/I2V/Ref2V video generation with native audio on MiniMax H3. {API_KEY_HINT}"
    )


class NuvaMiniMaxH3TurboVideo(_NuvaH3VideoNode):
    """ComfyUI V3 async node for MiniMax H3 Turbo video generation on Nuva Platform."""

    MODEL_ID = "minimax-h3-turbo"
    NODE_ID = "NuvaMiniMaxH3TurboVideo"
    DISPLAY_NAME = "MiniMax H3 Turbo Video (Nuva)"
    DESCRIPTION = (
        "Fast, lower-cost async T2V/I2V/Ref2V video generation with native audio on "
        f"MiniMax H3 Turbo. {API_KEY_HINT}"
    )


ALL_NODES = [NuvaMiniMaxH3Video, NuvaMiniMaxH3TurboVideo]
