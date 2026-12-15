"""Pure-Python media serialization helpers for ComfyUI-Nuva (zero subprocess)."""

from __future__ import annotations

import io
import os
import stat
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

MAX_REF_VIDEO_BYTES = 500_000_000


class _VideoSizeLimitError(ValueError):
    """Raised immediately while streaming/writing when a reference VIDEO exceeds max_bytes."""


class _BoundedBytesIO(io.BytesIO):
    """Seekable BytesIO enforcing an upper bound on written bytes during save_to()."""

    def __init__(self, max_bytes: int) -> None:
        super().__init__()
        self._max_bytes = max_bytes
        self.limit_exceeded = False

    def _raise_limit(self) -> None:
        self.limit_exceeded = True
        raise _VideoSizeLimitError(
            f"Reference video exceeds maximum size ({self._max_bytes} bytes)."
        )

    def write(self, b: Any) -> int:
        with memoryview(b) as mv:
            if self.tell() + mv.nbytes > self._max_bytes:
                self._raise_limit()
            return super().write(mv)

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def truncate(self, size: int | None = None) -> int:
        if size is not None and size > self._max_bytes:
            self._raise_limit()
        return super().truncate(size)


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    return np.asarray(value.numpy() if hasattr(value, "numpy") else value)


def encode_image_tensor_to_png(image: Any) -> tuple[bytes, int, int]:
    """Encode a ComfyUI IMAGE tensor ([B,H,W,C] float32 [0,1]) to PNG bytes."""
    arr = _to_numpy(image)
    if arr.ndim == 4:
        if arr.shape[0] < 1:
            raise ValueError("IMAGE tensor batch dimension is empty.")
        arr = arr[0]
    if arr.ndim not in (2, 3):
        raise ValueError(f"Unsupported IMAGE tensor shape: {arr.shape}")

    arr_u8 = (
        np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        if np.issubdtype(arr.dtype, np.floating)
        else (arr if arr.dtype == np.uint8 else np.clip(arr, 0, 255).astype(np.uint8))
    )
    if arr_u8.ndim == 3 and arr_u8.shape[2] == 1:
        arr_u8 = arr_u8[:, :, 0]
    elif arr_u8.ndim == 3 and arr_u8.shape[2] > 4:
        arr_u8 = arr_u8[:, :, :3]

    pil_img = Image.fromarray(arr_u8)
    if pil_img.mode not in ("RGB", "RGBA", "L"):
        pil_img = pil_img.convert("RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return buf.getvalue(), int(pil_img.width), int(pil_img.height)


def _normalize_audio_waveform(audio: dict[str, Any]) -> tuple[np.ndarray, int]:
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise ValueError("AUDIO input must be a dict with 'waveform' and 'sample_rate'.")
    sample_rate = int(audio["sample_rate"])
    if sample_rate <= 0:
        raise ValueError(f"Invalid AUDIO sample_rate: {sample_rate}")
    wave_arr = _to_numpy(audio["waveform"]).astype(np.float32, copy=False)
    if wave_arr.ndim == 3:
        if wave_arr.shape[0] < 1:
            raise ValueError("AUDIO waveform batch dimension is empty.")
        wave_arr = wave_arr[0]
    elif wave_arr.ndim == 1:
        wave_arr = wave_arr[np.newaxis, :]
    elif wave_arr.ndim != 2:
        raise ValueError(f"Unsupported AUDIO waveform shape: {wave_arr.shape}")
    return wave_arr, sample_rate


def encode_audio_dict_to_wav(audio: dict[str, Any]) -> tuple[bytes, int]:
    """Encode a ComfyUI AUDIO dict ({waveform, sample_rate}) into 16-bit PCM WAV bytes."""
    wave_arr, sample_rate = _normalize_audio_waveform(audio)
    num_channels, num_samples = int(wave_arr.shape[0]), int(wave_arr.shape[1])
    if num_channels < 1 or num_samples < 1:
        raise ValueError("AUDIO waveform must contain at least one channel and one sample.")
    pcm16 = np.rint(np.clip(wave_arr.T, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(num_channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue(), max(1, round((num_samples / sample_rate) * 1000.0))


def _resolve_mp4_container_enum() -> Any:
    try:
        from comfy_api.latest import Types  # type: ignore[import-not-found]

        return getattr(getattr(Types, "VideoContainer", None), "MP4", None)
    except ImportError:
        return None


def _save_video_to_target(video: Any, target: Any) -> None:
    mp4_format = _resolve_mp4_container_enum()
    if mp4_format is not None:
        try:
            video.save_to(target, format=mp4_format)
            return
        except TypeError as exc:
            # Retry without `format=` ONLY if the signature itself rejected the kwarg;
            # let destination-type TypeErrors propagate so callers can fall back to path.
            if "format" not in str(exc) and "unexpected keyword" not in str(exc) and "positional" not in str(exc):
                raise
    video.save_to(target)


def _validate_mp4_bytes(data: bytes, *, max_bytes: int) -> bytes:
    if not data:
        raise ValueError("Reference video bytes are empty.")
    if len(data) > max_bytes:
        raise ValueError(
            f"Reference video ({len(data)} bytes) exceeds maximum size ({max_bytes} bytes)."
        )
    if len(data) < 12 or data[4:8] != b"ftyp":
        raise ValueError(
            "Reference video must be a valid MP4 container (missing ISO BMFF 'ftyp' header)."
        )
    return data


def _read_video_path(raw_path: str | Path, *, max_bytes: int = MAX_REF_VIDEO_BYTES) -> bytes:
    raw_str = str(raw_path)
    if "\x00" in raw_str:
        raise ValueError("Invalid reference video path containing null byte.")
    cleaned = raw_str.strip()
    if not cleaned:
        raise ValueError("Reference video path is empty.")
    path = Path(cleaned)
    if ".." in path.parts:
        raise ValueError(f"Refusing reference video path with traversal segment '..': {path}")

    st = path.lstat()
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Refusing symlinked reference video: {path}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Reference video path must be a regular file: {path}")
    if st.st_size == 0:
        raise ValueError(f"Reference video file is empty: {path}")
    if st.st_size > max_bytes:
        raise ValueError(
            f"Reference video file ({st.st_size} bytes) exceeds maximum size ({max_bytes} bytes)."
        )

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    fd = os.open(path, flags)
    try:
        fd_st = os.fstat(fd)
        if not stat.S_ISREG(fd_st.st_mode):
            raise ValueError(f"Reference video path must be a regular file: {path}")
        if fd_st.st_size > max_bytes:
            raise ValueError(
                f"Reference video file ({fd_st.st_size} bytes) exceeds maximum size "
                f"({max_bytes} bytes)."
            )
        with os.fdopen(fd, "rb") as handle:
            fd = -1
            data = handle.read(max_bytes + 1)
    finally:
        if fd >= 0:
            os.close(fd)
    return _validate_mp4_bytes(data, max_bytes=max_bytes)


def extract_video_bytes(video: Any, *, max_bytes: int = MAX_REF_VIDEO_BYTES) -> bytes:
    """Extract validated MP4 bytes from a native ComfyUI VIDEO object (`save_to`/`get_stream_source`)."""
    if video is None:
        raise ValueError("Reference video input is empty.")
    if max_bytes <= 0:
        raise ValueError(f"max_bytes must be positive (got {max_bytes}).")
    if isinstance(video, (str, Path)):
        raise TypeError(
            "Literal file paths are not allowed on VIDEO inputs; connect a ComfyUI VIDEO node."
        )

    if callable(getattr(video, "save_to", None)):
        # Pass a seekable, size-bounded BytesIO so oversized exports abort immediately
        # without filling temporary disk space while preserving trim/crop/codec semantics.
        bounded_buf = _BoundedBytesIO(max_bytes)
        try:
            _save_video_to_target(video, bounded_buf)
        except _VideoSizeLimitError:
            raise
        except (NotImplementedError, TypeError, AttributeError):
            if bounded_buf.limit_exceeded:
                raise _VideoSizeLimitError(
                    f"Reference video exceeds maximum size ({max_bytes} bytes)."
                ) from None
            # Reject unbounded path-only writes; fall through to bounded get_stream_source().
        except Exception as exc:
            if bounded_buf.limit_exceeded:
                raise _VideoSizeLimitError(
                    f"Reference video exceeds maximum size ({max_bytes} bytes)."
                ) from exc
            raise
        else:
            if bounded_buf.limit_exceeded:
                raise _VideoSizeLimitError(
                    f"Reference video exceeds maximum size ({max_bytes} bytes)."
                )
            if bounded_buf.tell() > 0 or bounded_buf.getbuffer().nbytes > 0:
                return _validate_mp4_bytes(bounded_buf.getvalue(), max_bytes=max_bytes)

    if callable(getattr(video, "get_stream_source", None)):
        try:
            source = video.get_stream_source()
        except NotImplementedError:
            source = None
        if isinstance(source, (str, Path)) and str(source).strip():
            return _read_video_path(source, max_bytes=max_bytes)
        if hasattr(source, "getbuffer"):
            with source.getbuffer() as view:
                if len(view) > max_bytes:
                    raise ValueError(
                        f"Reference video ({len(view)} bytes) exceeds maximum size "
                        f"({max_bytes} bytes)."
                    )
        if hasattr(source, "getvalue"):
            return _validate_mp4_bytes(bytes(source.getvalue()), max_bytes=max_bytes)
        if hasattr(source, "read"):
            pos = source.tell() if hasattr(source, "tell") else None
            if hasattr(source, "seek"):
                source.seek(0)
            try:
                data = bytes(source.read(max_bytes + 1))
            finally:
                if pos is not None and hasattr(source, "seek"):
                    source.seek(pos)
            return _validate_mp4_bytes(data, max_bytes=max_bytes)

    raise ValueError(
        "Unsupported VIDEO input: expected a ComfyUI VIDEO object with save_to() or "
        "get_stream_source()."
    )
