"""Unit and route tests for private zero-leak API key management and PromptServer routes."""

from __future__ import annotations

import json
import stat
import sys
import types

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from comfyui_nuva.nuva_client.auth import (
    delete_api_key,
    get_api_key_status,
    get_base_url,
    get_key_file_path,
    mask_api_key,
    resolve_api_key,
    save_api_key,
)
from comfyui_nuva.server_routes import build_routes


def test_api_key_priority_chain_and_permissions(tmp_path, monkeypatch):
    monkeypatch.delenv("NUVA_API_KEY", raising=False)
    key_file = get_key_file_path(config_dir=tmp_path)
    assert key_file == tmp_path.resolve() / "nuva_api_key.json"
    assert "user/default" not in str(key_file)

    assert resolve_api_key(key_file=key_file) == (None, "none")

    saved_path = save_api_key("nuva_file_key_987654321", key_file=key_file)
    assert saved_path == key_file
    assert stat.S_IMODE(saved_path.stat().st_mode) == 0o600
    assert resolve_api_key(key_file=key_file) == ("nuva_file_key_987654321", "file")

    monkeypatch.setenv("NUVA_API_KEY", "nuva_env_key_abcdef1234")
    assert resolve_api_key(key_file=key_file) == ("nuva_env_key_abcdef1234", "env")

    status = get_api_key_status(key_file=key_file)
    assert status["configured"] is True
    assert status["source"] == "env"
    assert status["env_override"] is True
    assert status["file_configured"] is True
    assert status["file_storage_allowed"] is True
    assert status["masked_key"] == "nuva_e...1234"
    assert "nuva_env_key_abcdef1234" not in json.dumps(status)

    assert resolve_api_key(explicit="nuva_explicit_0000", key_file=key_file) == (
        "nuva_explicit_0000",
        "explicit",
    )

    assert delete_api_key(key_file=key_file) is True
    assert not key_file.exists()
    assert delete_api_key(key_file=key_file) is False


def test_comfy_system_user_directory_keeps_key_outside_public_userdata(tmp_path, monkeypatch):
    monkeypatch.delenv("NUVA_CONFIG_DIR", raising=False)
    public_user_dir = tmp_path / "user" / "default"
    private_sys_dir = tmp_path / "user" / "__nuva"
    fake_fp = types.ModuleType("folder_paths")
    fake_fp.get_user_directory = lambda: str(tmp_path / "user")  # type: ignore[attr-defined]
    fake_fp.get_system_user_directory = lambda name: str(tmp_path / "user" / f"__{name}")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "folder_paths", fake_fp)

    key_path = get_key_file_path()
    assert key_path == private_sys_dir.resolve() / "nuva_api_key.json"
    assert not str(key_path).startswith(str(public_user_dir.resolve()))

    # Incompatible folder_paths.get_system_user_directory signature (TypeError) falls back cleanly.
    fake_fp_bad = types.ModuleType("folder_paths")
    fake_fp_bad.get_system_user_directory = lambda: "unused"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "folder_paths", fake_fp_bad)
    fallback_path = get_key_file_path()
    assert fallback_path.name == "nuva_api_key.json"
    assert ".config" in fallback_path.parts


def test_mask_api_key_never_exposes_raw_secret():
    assert mask_api_key(None) is None
    assert mask_api_key("   ") is None
    assert mask_api_key("abc") == "***"
    assert mask_api_key("abcdef") == "ab...ef"
    secret = "nuva_live_super_secret_token_9999"
    masked = mask_api_key(secret)
    assert masked == "nuva_l...9999"
    assert secret not in masked


def test_symlink_target_rejected(tmp_path):
    private_dir = tmp_path / "private"
    private_dir.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    symlink_key = private_dir / "nuva_api_key.json"
    symlink_key.symlink_to(outside)

    with pytest.raises(ValueError, match="symlink"):
        get_key_file_path(config_dir=private_dir)
    with pytest.raises(ValueError, match="symlink"):
        save_api_key("nuva_should_fail", key_file=symlink_key)


def test_base_url_validation(monkeypatch):
    monkeypatch.delenv("NUVA_API_BASE_URL", raising=False)
    assert get_base_url() == "https://api.nuvalab.ai"
    monkeypatch.setenv("NUVA_API_BASE_URL", "https://custom.example.com/")
    assert get_base_url() == "https://custom.example.com"
    with pytest.raises(ValueError, match="Invalid Nuva API base URL"):
        get_base_url("ftp://bad-scheme.example.com")


@pytest.mark.asyncio
@pytest.mark.parametrize("endpoint", ["/nuva/api-key", "/api/nuva/api-key"])
async def test_prompt_server_routes_return_masked_status_only(tmp_path, monkeypatch, endpoint):
    monkeypatch.delenv("NUVA_API_KEY", raising=False)
    key_file = tmp_path / "nuva_api_key.json"
    app = web.Application()
    app.add_routes(build_routes(key_file=key_file, multi_user=False))

    async with TestClient(TestServer(app)) as client:
        r0 = await client.get(endpoint)
        assert r0.status == 200
        d0 = await r0.json()
        assert d0["configured"] is False
        assert d0["source"] == "none"

        r_bad = await client.post(endpoint, json={"api_key": "   "})
        assert r_bad.status == 400

        raw_secret = "nuva_saved_via_settings_ui_7788"
        r_save = await client.post(endpoint, json={"api_key": raw_secret})
        assert r_save.status == 200
        text_save = await r_save.text()
        assert raw_secret not in text_save
        d_save = json.loads(text_save)
        assert d_save["configured"] is True
        assert d_save["source"] == "file"
        assert d_save["masked_key"] == "nuva_s...7788"
        assert stat.S_IMODE(key_file.stat().st_mode) == 0o600

        r_get = await client.get(endpoint)
        text_get = await r_get.text()
        assert raw_secret not in text_get
        assert json.loads(text_get)["masked_key"] == "nuva_s...7788"

        r_del = await client.delete(endpoint)
        assert r_del.status == 200
        d_del = await r_del.json()
        assert d_del["removed"] is True
        assert d_del["configured"] is False


@pytest.mark.asyncio
async def test_multi_user_mode_disables_shared_file_byok(tmp_path, monkeypatch):
    monkeypatch.delenv("NUVA_API_KEY", raising=False)
    key_file = tmp_path / "nuva_api_key.json"
    # Pre-populate a file key in single-user mode, then verify multi-user mode ignores & blocks it.
    save_api_key("nuva_single_user_only_key", key_file=key_file, multi_user=False)
    assert resolve_api_key(key_file=key_file, multi_user=True) == (None, "none")

    app = web.Application()
    app.add_routes(build_routes(key_file=key_file, multi_user=True))
    async with TestClient(TestServer(app)) as client:
        r_get = await client.get("/api/nuva/api-key")
        assert r_get.status == 200
        status = await r_get.json()
        assert status["multi_user"] is True
        assert status["file_storage_allowed"] is False
        assert status["configured"] is False

        r_post = await client.post("/api/nuva/api-key", json={"api_key": "nuva_user_b_key"})
        assert r_post.status == 403

        r_del = await client.delete("/api/nuva/api-key")
        assert r_del.status == 403
