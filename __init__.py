"""ComfyUI V3 extension entrypoint for ComfyUI-Nuva."""

from __future__ import annotations

WEB_DIRECTORY = "./web/js"

if __package__:
    from .nodes import (
        ALL_NODES,
        HAS_COMFY_V3,
        ComfyExtension,
        NuvaMiniMaxH3TurboVideo,
        NuvaMiniMaxH3Video,
    )
    from .server_routes import register_server_routes

    register_server_routes()

    class NuvaExtension(ComfyExtension):
        """ComfyUI V3 extension providing Nuva Platform video generation nodes."""

        async def get_node_list(self) -> list[type]:
            return list(ALL_NODES)

    async def comfy_entrypoint() -> NuvaExtension:
        """Entrypoint discovered by ComfyUI's V3 extension loader."""
        return NuvaExtension()

    __all__ = [
        "ALL_NODES",
        "HAS_COMFY_V3",
        "WEB_DIRECTORY",
        "NuvaExtension",
        "NuvaMiniMaxH3TurboVideo",
        "NuvaMiniMaxH3Video",
        "comfy_entrypoint",
    ]
