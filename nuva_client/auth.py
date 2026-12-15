"""Zero-leak API key management and endpoint configuration for ComfyUI-Nuva."""

from __future__ import annotations

import json
import os
import stat
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_BASE_URL = "https://api.nuvalab.ai"
KEY_FILENAME = "nuva_api_key.json"
ENV_API_KEY = "NUVA_API_KEY"
ENV_BASE_URL = "NUVA_API_BASE_URL"
ENV_CONFIG_DIR = "NUVA_CONFIG_DIR"


def get_base_url(override: str | None = None) -> str:
    """Resolve and validate the Nuva Platform API base URL."""
    raw = (override if override is not None else os.environ.get(ENV_BASE_URL, "")).strip()
    url = (raw or DEFAULT_BASE_URL).rstrip("/")
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid Nuva API base URL: {url!r}. Expected http(s)://host.")
    return url


def is_multi_user_mode(override: bool | None = None) -> bool:
    """Detect ComfyUI multi-user mode where shared file-backed BYOK keys must be disabled."""
    if override is not None:
        return bool(override)
    try:
        from comfy.cli_args import args  # type: ignore[import-not-found]

        return bool(getattr(args, "multi_user", False))
    except (ImportError, AttributeError):
        return False


def _resolve_private_key_dir(config_dir: str | Path | None = None) -> Path:
    """Resolve a private directory OUTSIDE ComfyUI's public /userdata tree."""
    if config_dir is not None:
        return Path(config_dir)
    if env_dir := os.environ.get(ENV_CONFIG_DIR, "").strip():
        return Path(env_dir)
    try:
        import folder_paths  # type: ignore[import-not-found]

        if hasattr(folder_paths, "get_system_user_directory") and (
            sys_dir := folder_paths.get_system_user_directory("nuva")
        ):
            return Path(sys_dir)
    except (ImportError, AttributeError, TypeError):
        pass
    return Path.home() / ".config" / "comfyui-nuva"


def _assert_safe_target(path: Path) -> None:
    if path.is_symlink() or path.parent.is_symlink():
        raise ValueError("Refusing to use symlinked Nuva API key storage.")


def get_key_file_path(config_dir: str | Path | None = None) -> Path:
    """Return path-safe private server-side key path outside ComfyUI's public user-data."""
    raw_dir = _resolve_private_key_dir(config_dir)
    if raw_dir.is_symlink():
        raise ValueError("Refusing to use symlinked Nuva API key directory.")
    base_dir = raw_dir.resolve()
    target = base_dir / KEY_FILENAME
    _assert_safe_target(target)
    try:
        target.parent.resolve().relative_to(base_dir)
    except ValueError as exc:
        raise ValueError("Resolved API key path escapes private Nuva config directory.") from exc
    return target


def mask_api_key(api_key: str | None) -> str | None:
    """Return a non-sensitive masked preview of an API key (never the raw key)."""
    cleaned = (api_key or "").strip()
    if not cleaned:
        return None
    if len(cleaned) >= 10:
        return f"{cleaned[:6]}...{cleaned[-4:]}"
    return f"{cleaned[:2]}...{cleaned[-2:]}" if len(cleaned) >= 5 else "***"


def read_stored_api_key(
    *, key_file: Path | None = None, multi_user: bool | None = None
) -> str | None:
    """Read the private server-side API key if present (disabled in multi-user mode)."""
    if is_multi_user_mode(multi_user):
        return None
    path = key_file if key_file is not None else get_key_file_path()
    _assert_safe_target(path)
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    raw = data.get("api_key") if isinstance(data, dict) else None
    return raw.strip() if isinstance(raw, str) and raw.strip() else None


def save_api_key(
    api_key: str, *, key_file: Path | None = None, multi_user: bool | None = None
) -> Path:
    """Persist an API key in private storage with 0o600 perms (atomic write, single-user only)."""
    if is_multi_user_mode(multi_user):
        raise PermissionError(
            "File-backed BYOK key storage is disabled in ComfyUI multi-user mode to prevent "
            "cross-user credential sharing. Configure NUVA_API_KEY in the server environment."
        )
    cleaned = api_key.strip()
    if not cleaned or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError("API key must be a non-empty string without control characters.")

    path = key_file if key_file is not None else get_key_file_path()
    _assert_safe_target(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, stat.S_IRWXU)
    except OSError:
        pass

    payload = (json.dumps({"api_key": cleaned}, indent=2) + "\n").encode("utf-8")
    tmp_path = path.parent / f".{KEY_FILENAME}.{uuid.uuid4().hex}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_path, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
        os.chmod(path, 0o600)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
    return path


def delete_api_key(*, key_file: Path | None = None, multi_user: bool | None = None) -> bool:
    """Remove the stored server-side nuva_api_key.json file if it exists (single-user only)."""
    if is_multi_user_mode(multi_user):
        raise PermissionError(
            "File-backed BYOK key management is disabled in ComfyUI multi-user mode."
        )
    path = key_file if key_file is not None else get_key_file_path()
    _assert_safe_target(path)
    if not path.exists():
        return False
    path.unlink()
    return True


def resolve_api_key(
    *, explicit: str | None = None, key_file: Path | None = None, multi_user: bool | None = None
) -> tuple[str | None, str]:
    """Resolve the active Nuva API key using priority: explicit > env > private file."""
    if explicit and explicit.strip():
        return explicit.strip(), "explicit"
    if env_key := os.environ.get(ENV_API_KEY, "").strip():
        return env_key, "env"
    if stored := read_stored_api_key(key_file=key_file, multi_user=multi_user):
        return stored, "file"
    return None, "none"


def get_api_key_status(
    *, key_file: Path | None = None, multi_user: bool | None = None
) -> dict[str, Any]:
    """Return masked status metadata safe to send to the ComfyUI browser UI."""
    multi = is_multi_user_mode(multi_user)
    env_key = os.environ.get(ENV_API_KEY, "").strip()
    stored_key = None if multi else read_stored_api_key(key_file=key_file, multi_user=False)
    active = env_key or stored_key or None
    return {
        "configured": active is not None,
        "source": "env" if env_key else ("file" if stored_key else "none"),
        "masked_key": mask_api_key(active),
        "env_override": bool(env_key),
        "file_configured": bool(stored_key),
        "multi_user": multi,
        "file_storage_allowed": not multi,
    }
