"""ComfyUI PromptServer aiohttp routes for zero-leak Nuva API key management."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aiohttp import web

from .nuva_client.auth import delete_api_key, get_api_key_status, save_api_key


def build_routes(
    *, key_file: Path | None = None, multi_user: bool | None = None
) -> web.RouteTableDef:
    """Create aiohttp RouteTableDef for both /nuva/api-key and /api/nuva/api-key."""
    routes = web.RouteTableDef()

    async def get_key_status(_request: web.Request) -> web.Response:
        return web.json_response(get_api_key_status(key_file=key_file, multi_user=multi_user))

    async def set_key(request: web.Request) -> web.Response:
        try:
            body: Any = await request.json()
        except (ValueError, json.JSONDecodeError):
            return web.json_response(
                {"error": 'Invalid JSON. Expected {"api_key": "..."}.'}, status=400
            )
        if not isinstance(body, dict) or not isinstance(body.get("api_key"), str):
            return web.json_response({"error": "Field 'api_key' must be a string."}, status=400)
        try:
            save_api_key(body["api_key"], key_file=key_file, multi_user=multi_user)
        except PermissionError as exc:
            return web.json_response({"error": str(exc)}, status=403)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        return web.json_response(get_api_key_status(key_file=key_file, multi_user=multi_user))

    async def clear_key(_request: web.Request) -> web.Response:
        try:
            removed = delete_api_key(key_file=key_file, multi_user=multi_user)
        except PermissionError as exc:
            return web.json_response({"error": str(exc)}, status=403)
        except ValueError as exc:
            return web.json_response({"error": str(exc)}, status=400)
        status = get_api_key_status(key_file=key_file, multi_user=multi_user)
        status["removed"] = removed
        return web.json_response(status)

    for path in ("/nuva/api-key", "/api/nuva/api-key"):
        routes.get(path)(get_key_status)
        routes.post(path)(set_key)
        routes.delete(path)(clear_key)

    return routes


def register_server_routes(
    *, key_file: Path | None = None, multi_user: bool | None = None
) -> bool:
    """Register /nuva/api-key routes on ComfyUI's PromptServer when available."""
    try:
        from server import PromptServer  # type: ignore[import-not-found]
    except ImportError:
        return False
    instance = getattr(PromptServer, "instance", None)
    if instance is None:
        return False
    instance.app.add_routes(build_routes(key_file=key_file, multi_user=multi_user))
    return True
