"""Unit tests for pure-Python tensor PNG/WAV encoding and ComfyUI VIDEO byte extraction."""

from __future__ import annotations

import io
import sys
import types
import wave

import numpy as np
import pytest
from comfyui_nuva.nuva_client.media import (
    encode_audio_dict_to_wav,
    encode_image_tensor_to_png,
    extract_video_bytes,
)
from PIL import Image

FAKE_MP4 = b"\x00\x00\x00\x18ftypmp42FAKE_REF_VIDEO"


def test_encode_image_tensor_to_png_roundtrip():
    tensor = np.zeros((1, 24, 32, 3), dtype=np.float32)
    tensor[0, :, :, 0] = 1.0
    tensor[0, :, :, 1] = 0.5

    png_bytes, width, height = encode_image_tensor_to_png(tensor)
    assert (width, height) == (32, 24)
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    decoded = Image.open(io.BytesIO(png_bytes))
    assert decoded.size == (32, 24)
    assert decoded.mode == "RGB"
    assert decoded.getpixel((0, 0)) == (255, 128, 0)


def test_encode_audio_dict_to_wav_roundtrip():
    sample_rate = 16000
    num_samples = 8000
    t = np.linspace(0.0, 0.5, num_samples, endpoint=False, dtype=np.float32)
    mono = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    waveform = np.stack([mono, -mono], axis=0)[np.newaxis, :, :]
    audio_dict = {"waveform": waveform, "sample_rate": sample_rate}

    wav_bytes, duration_ms = encode_audio_dict_to_wav(audio_dict)
    assert duration_ms == 500
    assert wav_bytes[:4] == b"RIFF"

    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == sample_rate
        assert wf.getnframes() == num_samples


def test_extract_video_bytes_streams_into_bounded_bytesio_and_aborts_mid_write(monkeypatch):
    seen_formats: list[object] = []
    seen_targets: list[type] = []

    class _NativeComfyVideo:
        def save_to(self, target: io.BytesIO | str, format: object = None) -> None:
            seen_formats.append(format)
            seen_targets.append(type(target))
            assert isinstance(target, io.BytesIO)
            target.write(FAKE_MP4)

    fake_latest = types.ModuleType("comfy_api.latest")
    fake_latest.Types = types.SimpleNamespace(  # type: ignore[attr-defined]
        VideoContainer=types.SimpleNamespace(MP4="MP4_ENUM")
    )
    fake_pkg = types.ModuleType("comfy_api")
    fake_pkg.latest = fake_latest  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "comfy_api", fake_pkg)
    monkeypatch.setitem(sys.modules, "comfy_api.latest", fake_latest)

    assert extract_video_bytes(_NativeComfyVideo()) == FAKE_MP4
    assert seen_formats == ["MP4_ENUM"]
    assert issubclass(seen_targets[0], io.BytesIO)

    # Oversized export aborts immediately during write without writing full payload.
    chunks_written = 0

    class _HugeStreamVideo:
        def save_to(self, target: io.BytesIO, format: object = None) -> None:
            nonlocal chunks_written
            target.write(FAKE_MP4)
            chunks_written += 1
            for _ in range(100):
                target.write(b"X" * 16)
                chunks_written += 1

    with pytest.raises(ValueError, match="exceeds maximum size"):
        extract_video_bytes(_HugeStreamVideo(), max_bytes=40)
    assert chunks_written == 1

    # writelines() must also enforce max_bytes (never bypassing write() into C BytesIO).
    class _WriteLinesVideo:
        def save_to(self, target: io.BytesIO, format: object = None) -> None:
            target.writelines([FAKE_MP4, b"X" * 32])

    with pytest.raises(ValueError, match="exceeds maximum size"):
        extract_video_bytes(_WriteLinesVideo(), max_bytes=40)

    # If save_to wraps/swallows the size-limit error (e.g. Cython/PyAV callback translating
    # to TypeError or RuntimeError, or returning early), extract_video_bytes must NOT fall back
    # to exporting an unbounded temp file.
    save_calls = 0

    class _TranslatingHugeVideo:
        def save_to(self, target: io.BytesIO | str, format: object = None) -> None:
            nonlocal save_calls
            save_calls += 1
            if isinstance(target, io.BytesIO):
                try:
                    target.write(FAKE_MP4 + (b"X" * 64))
                except ValueError as exc:
                    raise TypeError("wrapped callback error") from exc

    with pytest.raises(ValueError, match="exceeds maximum size"):
        extract_video_bytes(_TranslatingHugeVideo(), max_bytes=40)
    assert save_calls == 1

    class _SwallowingHugeVideo:
        def save_to(self, target: io.BytesIO, format: object = None) -> None:
            try:
                target.write(FAKE_MP4 + (b"X" * 64))
            except ValueError:
                return

    with pytest.raises(ValueError, match="exceeds maximum size"):
        extract_video_bytes(_SwallowingHugeVideo(), max_bytes=40)

    # Path-only save_to (rejecting BytesIO) does NOT write an unbounded temp file:
    # it falls through to bounded get_stream_source(), or raises ValueError if none exists.
    class _PathOnlyWithStream:
        def save_to(self, path: str) -> None:
            if not isinstance(path, str):
                raise TypeError("path must be str")
            raise AssertionError("unbounded temp-file path export must not be called")

        def get_stream_source(self) -> io.BytesIO:
            return io.BytesIO(FAKE_MP4)

    assert extract_video_bytes(_PathOnlyWithStream()) == FAKE_MP4

    class _PathOnlyNoStream:
        def save_to(self, path: str) -> None:
            if not isinstance(path, str):
                raise TypeError("path must be str")
            raise AssertionError("unbounded temp-file path export must not be called")

    with pytest.raises(ValueError, match="Unsupported VIDEO input"):
        extract_video_bytes(_PathOnlyNoStream())


def test_extract_video_bytes_rejects_literal_host_paths_and_duck_typed_path_attrs(tmp_path):
    mp4_file = tmp_path / "secret.mp4"
    mp4_file.write_bytes(FAKE_MP4)

    with pytest.raises(TypeError, match="Literal file paths are not allowed"):
        extract_video_bytes(str(mp4_file))
    with pytest.raises(TypeError, match="Literal file paths are not allowed"):
        extract_video_bytes(mp4_file)
    with pytest.raises(ValueError, match="Unsupported VIDEO input"):
        extract_video_bytes(types.SimpleNamespace(path=str(mp4_file)))
    with pytest.raises(ValueError, match="Unsupported VIDEO input"):
        extract_video_bytes(object())


def test_extract_video_bytes_from_get_stream_source_and_safety_checks(tmp_path):
    mp4_file = tmp_path / "clip.mp4"
    mp4_file.write_bytes(FAKE_MP4)

    # 1. get_stream_source() -> file path (internal to ComfyUI VideoFromFile)
    path_video = types.SimpleNamespace(get_stream_source=lambda: str(mp4_file))
    assert extract_video_bytes(path_video) == FAKE_MP4

    # 2. get_stream_source() -> BytesIO (non-destructive)
    buf = io.BytesIO(FAKE_MP4)
    buf.seek(4)
    mem_video = types.SimpleNamespace(get_stream_source=lambda: buf)
    assert extract_video_bytes(mem_video) == FAKE_MP4
    assert buf.tell() == 4

    # 3. Symlink, directory, traversal, null byte, missing file on get_stream_source()
    link_mp4 = tmp_path / "link.mp4"
    link_mp4.symlink_to(mp4_file)
    with pytest.raises(ValueError, match="symlink"):
        extract_video_bytes(types.SimpleNamespace(get_stream_source=lambda: str(link_mp4)))
    with pytest.raises(ValueError, match="regular file"):
        extract_video_bytes(types.SimpleNamespace(get_stream_source=lambda: str(tmp_path)))
    with pytest.raises(ValueError, match="traversal"):
        extract_video_bytes(
            types.SimpleNamespace(get_stream_source=lambda: str(tmp_path / "sub" / ".." / "clip.mp4"))
        )
    with pytest.raises(ValueError, match="null byte"):
        extract_video_bytes(types.SimpleNamespace(get_stream_source=lambda: "bad\x00path.mp4"))
    with pytest.raises(FileNotFoundError):
        extract_video_bytes(
            types.SimpleNamespace(get_stream_source=lambda: str(tmp_path / "missing.mp4"))
        )

    # 4. Non-MP4 header rejected (file, BytesIO, save_to)
    not_mp4 = b'{"secret": "not_an_mp4_container"}'
    not_mp4_file = tmp_path / "fake.webm"
    not_mp4_file.write_bytes(not_mp4)
    with pytest.raises(ValueError, match="ftyp"):
        extract_video_bytes(types.SimpleNamespace(get_stream_source=lambda: str(not_mp4_file)))
    with pytest.raises(ValueError, match="ftyp"):
        extract_video_bytes(types.SimpleNamespace(get_stream_source=lambda: io.BytesIO(not_mp4)))
    with pytest.raises(ValueError, match="ftyp"):
        extract_video_bytes(types.SimpleNamespace(save_to=lambda buf: buf.write(not_mp4)))

    # 5. Size cap enforced on file, BytesIO, and readable stream
    big_mp4 = FAKE_MP4 + (b"X" * 64)
    big_file = tmp_path / "big.mp4"
    big_file.write_bytes(big_mp4)
    with pytest.raises(ValueError, match="exceeds maximum size"):
        extract_video_bytes(
            types.SimpleNamespace(get_stream_source=lambda: str(big_file)), max_bytes=32
        )
    with pytest.raises(ValueError, match="exceeds maximum size"):
        extract_video_bytes(
            types.SimpleNamespace(get_stream_source=lambda: io.BytesIO(big_mp4)), max_bytes=32
        )

    class _ReadOnlyStream:
        def __init__(self, payload: bytes) -> None:
            self._buf = io.BytesIO(payload)

        def tell(self) -> int:
            return self._buf.tell()

        def seek(self, pos: int) -> int:
            return self._buf.seek(pos)

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

    with pytest.raises(ValueError, match="exceeds maximum size"):
        extract_video_bytes(
            types.SimpleNamespace(get_stream_source=lambda: _ReadOnlyStream(big_mp4)), max_bytes=32
        )
    assert (
        extract_video_bytes(
            types.SimpleNamespace(get_stream_source=lambda: _ReadOnlyStream(FAKE_MP4)), max_bytes=64
        )
        == FAKE_MP4
    )
