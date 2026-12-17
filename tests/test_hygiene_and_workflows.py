"""Static security-scan, public-distribution hygiene, packaging, and workflow tests."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import sys
import types
from pathlib import Path
from typing import Any

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

PACK_ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS_DIR = PACK_ROOT / "workflows"


_IGNORED_DIRS = frozenset(
    {"__pycache__", ".pytest_cache", ".ruff_cache", ".venv", "venv", ".git", "dist", "build"}
)


def _iter_pack_files(suffixes: tuple[str, ...]) -> list[Path]:
    found: list[Path] = []
    for path in sorted(PACK_ROOT.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(PACK_ROOT).parts
        if any(part in _IGNORED_DIRS or part.endswith(".egg-info") for part in rel_parts):
            continue
        if path.suffix.lower() in suffixes:
            found.append(path)
    return found


def test_comfy_registry_static_security_scan():
    """Enforce zero banned dynamic-execution, shell, or runtime installer patterns."""
    banned_builtins = {
        "ev" + "al",
        "ex" + "ec",
        "com" + "pile",
        "__imp" + "ort__",
    }
    banned_modules = {
        "sub" + "process",
        "p" + "ty",
        "com" + "mands",
        "p" + "ip",
    }
    banned_os_attrs = {
        "sys" + "tem",
        "po" + "pen",
        "ex" + "ecl",
        "ex" + "ecv",
        "ex" + "ecvp",
        "sp" + "awnl",
        "sp" + "awnv",
    }
    banned_substrings = [
        "p" + "ip " + "install",
    ]

    py_files = _iter_pack_files((".py",))
    assert len(py_files) >= 6

    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(py_file))

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    assert root_mod not in banned_modules, (
                        f"Forbidden module import {alias.name!r} in {py_file}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                root_mod = node.module.split(".")[0]
                assert root_mod not in banned_modules, (
                    f"Forbidden from-import {node.module!r} in {py_file}"
                )
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    assert node.func.id not in banned_builtins, (
                        f"Forbidden call {node.func.id}() in {py_file}"
                    )
                elif isinstance(node.func, ast.Attribute):
                    if (
                        isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "os"
                        and node.func.attr in banned_os_attrs
                    ):
                        raise AssertionError(f"Forbidden os.{node.func.attr}() in {py_file}")
                    if (
                        isinstance(node.func.value, ast.Name)
                        and node.func.value.id == "builtins"
                        and node.func.attr in banned_builtins
                    ):
                        raise AssertionError(f"Forbidden builtins.{node.func.attr}() in {py_file}")
                    banned_any_attr = {"ev" + "al", "ex" + "ec", "__imp" + "ort__"}
                    assert node.func.attr not in banned_any_attr, (
                        f"Forbidden attr call .{node.func.attr}() in {py_file}"
                    )

        # Skip this test file's own string construction; check all production Python files
        # for runtime installer strings.
        if "tests" not in py_file.parts:
            lowered = source.lower()
            for token in banned_substrings:
                assert token not in lowered, f"Forbidden token {token!r} in {py_file}"


def test_public_distribution_hygiene_zero_internal_or_zdr_leaks():
    """Verify zero internal infrastructure terms or false retention claims across the pack."""
    forbidden_terms = [
        "t" + "pu",
        "tril" + "lium",
        "pj" + "rt",
        "gvi" + "sor",
        "mod" + "al",
        "what" + "if",
        "vid" + "muse",
        "sta" + "ging",
        "co" + "gs",
        "internal_" + "jwt",
        "workers." + "dev",
        "ads-" + "mcp",
        "zero data " + "retention",
        "z" + "dr",
    ]
    pattern = re.compile(
        r"(?<![a-z0-9_])(" + "|".join(re.escape(t) for t in forbidden_terms) + r")(?![a-z0-9_])",
        re.IGNORECASE,
    )

    all_files = _iter_pack_files((".py", ".js", ".md", ".toml", ".json", ".txt"))
    assert len(all_files) >= 12
    for file_path in all_files:
        text = file_path.read_text(encoding="utf-8")
        match = pattern.search(text)
        assert match is None, (
            f"Public-hygiene leak {match.group(0)!r} found in {file_path.relative_to(PACK_ROOT)}"
        )

    readme = (PACK_ROOT / "README.md").read_text(encoding="utf-8")
    assert "No Foundation-Model Training by Default (Paid API)" in readme
    assert "Nuva Lab, Inc." in readme
    assert "US Delaware C-Corp" not in readme
    assert "https://platform.nuvalab.ai/dashboard/keys" in readme
    assert "/dashboard/api-keys" not in readme
    assert "https://platform.nuvalab.ai/pricing" in readme
    assert "https://status.nuvalab.ai" in readme

    retired_nodes = ("NuvaVideoGenerate", "NuvaQuoteEstimate", "NuvaVideoToVHSBridge")
    for file_path in all_files:
        if "tests" in file_path.relative_to(PACK_ROOT).parts:
            continue
        text = file_path.read_text(encoding="utf-8")
        for retired in retired_nodes:
            assert retired not in text, (
                f"Retired node reference {retired!r} found in {file_path.relative_to(PACK_ROOT)}"
            )


def test_pyproject_and_registry_metadata():
    pyproject = tomllib.loads((PACK_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    assert project["name"] == "comfyui-nuva"
    assert project["version"] == "1.0.0"
    assert "Repository" in project["urls"]
    assert "Issues" in project["urls"]

    comfy = pyproject["tool"]["comfy"]
    assert comfy["PublisherId"] == "nuva-lab"
    assert comfy["DisplayName"] == "ComfyUI-Nuva"
    assert comfy["Icon"].startswith("https://")
    assert "includes" in comfy

    assert (PACK_ROOT / "LICENSE").exists()
    assert "MIT License" in (PACK_ROOT / "LICENSE").read_text(encoding="utf-8")
    comfyignore = (PACK_ROOT / ".comfyignore").read_text(encoding="utf-8")
    assert "tests/" in comfyignore


def test_workflows_are_valid_comfy_json_with_zero_api_keys():
    expected = {
        "01_t2v_minimax_h3.json",
        "02_i2v_reference_image.json",
        "03_ref2v_multimodal.json",
        "04_batch_4takes_comparison.json",
    }
    actual = {p.name for p in WORKFLOWS_DIR.glob("*.json")}
    assert actual == expected

    secret_patterns = [
        re.compile(r"api[_-]?key", re.IGNORECASE),
        re.compile(r"nuva_(?:live|test|sk)_[a-zA-Z0-9_-]{8,}"),
        re.compile(r"\bnk_[a-zA-Z0-9_-]{12,}"),
        re.compile(r"Bearer\s+\S+", re.IGNORECASE),
        re.compile(r"sk-[a-zA-Z0-9]{10,}"),
    ]

    for wf_path in sorted(WORKFLOWS_DIR.glob("*.json")):
        raw = wf_path.read_text(encoding="utf-8")
        for pat in secret_patterns:
            assert pat.search(raw) is None, f"Possible API key pattern in {wf_path.name}"

        graph = json.loads(raw)
        assert isinstance(graph["nodes"], list) and len(graph["nodes"]) >= 2
        assert isinstance(graph["links"], list) and len(graph["links"]) >= 1

        node_ids = {n["id"] for n in graph["nodes"]}
        nuva_node_types = {"NuvaMiniMaxH3Video", "NuvaMiniMaxH3TurboVideo"}
        assert any(n["type"] in nuva_node_types for n in graph["nodes"])
        for link in graph["links"]:
            assert len(link) == 6
            _link_id, src_node, _src_slot, dst_node, _dst_slot, _link_type = link
            assert src_node in node_ids, f"Broken link src {src_node} in {wf_path.name}"
            assert dst_node in node_ids, f"Broken link dst {dst_node} in {wf_path.name}"

    wf1 = json.loads((WORKFLOWS_DIR / "01_t2v_minimax_h3.json").read_text(encoding="utf-8"))
    assert [n["type"] for n in wf1["nodes"]] == ["NuvaMiniMaxH3Video", "SaveVideo"]
    assert all(n["mode"] == 0 for n in wf1["nodes"])

    wf3 = json.loads((WORKFLOWS_DIR / "03_ref2v_multimodal.json").read_text(encoding="utf-8"))
    wf3_types = {n["type"] for n in wf3["nodes"]}
    assert {"LoadImage", "LoadAudio", "LoadVideo", "NuvaMiniMaxH3Video", "GetVideoComponents", "SaveVideo"} <= wf3_types

    wf4 = json.loads((WORKFLOWS_DIR / "04_batch_4takes_comparison.json").read_text(encoding="utf-8"))
    assert [n["type"] for n in wf4["nodes"]] == ["NuvaMiniMaxH3TurboVideo", "SaveVideo"]


def _load_nuva_v3_schemas() -> dict[str, Any]:
    class _Field:
        def __init__(self, kind: str, name: str | None = None, **kwargs: Any):
            self.kind, self.name, self.kwargs = kind, name, kwargs

    def _mk(kind: str) -> type:
        return type(
            f"_{kind}",
            (),
            {
                "Input": staticmethod(lambda name, **kw: _Field(kind, name, **kw)),
                "Output": staticmethod(lambda **kw: _Field(kind, kw.get("display_name"), **kw)),
            },
        )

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
        Schema=lambda **kw: types.SimpleNamespace(**kw),
        NodeOutput=lambda *a, **kw: (a, kw),
        Autogrow=_Autogrow,
        **{
            k: _mk(k.upper())
            for k in ("Combo", "String", "Int", "Float", "Boolean", "Image", "Audio", "Video")
        },
    )
    fake_latest = types.ModuleType("comfy_api.latest")
    fake_latest.ComfyExtension, fake_latest.io = object, fake_io  # type: ignore[attr-defined]
    fake_pkg = types.ModuleType("comfy_api")
    fake_pkg.latest = fake_latest  # type: ignore[attr-defined]
    saved = {k: sys.modules.get(k) for k in ("comfy_api", "comfy_api.latest")}
    sys.modules.update({"comfy_api": fake_pkg, "comfy_api.latest": fake_latest})
    try:
        spec = importlib.util.spec_from_file_location("comfyui_nuva._wf_schema", PACK_ROOT / "nodes.py")
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        mod.__package__ = "comfyui_nuva"
        spec.loader.exec_module(mod)
        return {cls.define_schema().node_id: cls.define_schema() for cls in mod.ALL_NODES}
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_workflows_satisfy_static_graph_to_prompt_invariants():
    """Verify ComfyUI graphToPrompt invariants across workflows 01-04 without needing a GUI."""
    schemas = _load_nuva_v3_schemas()
    widget_kinds = frozenset({"COMBO", "STRING", "INT", "FLOAT", "BOOLEAN"})
    builtin_output_nodes = {"SaveVideo"}
    output_node_types = builtin_output_nodes | {
        nid for nid, sc in schemas.items() if getattr(sc, "is_output_node", False)
    }
    builtin_required_inputs = {"SaveVideo": {"video"}, "GetVideoComponents": {"video"}}

    def _resolve_active_producer(
        nodes_by_id: dict[int, dict[str, Any]],
        links_by_id: dict[int, list[Any]],
        node_id: int,
        expected_type: str,
        seen: set[int],
    ) -> dict[str, Any] | None:
        if node_id in seen:
            return None
        seen.add(node_id)
        node = nodes_by_id[node_id]
        mode = node.get("mode", 0)
        if mode == 0:
            return node
        if mode == 4:  # Bypass only passes through when a matching typed input is linked.
            for inp in node.get("inputs", []):
                if inp.get("type") == expected_type and inp.get("link") is not None:
                    upstream = links_by_id[inp["link"]]
                    return _resolve_active_producer(
                        nodes_by_id, links_by_id, upstream[1], expected_type, seen
                    )
        return None  # Mode 2 (Mute) or unmatched bypass produces nothing.

    for wf_path in sorted(WORKFLOWS_DIR.glob("*.json")):
        graph = json.loads(wf_path.read_text(encoding="utf-8"))
        nodes_by_id = {n["id"]: n for n in graph["nodes"]}
        links_by_id = {lnk[0]: lnk for lnk in graph["links"]}

        # 1) Every link matches source output slot/type and destination input slot/type.
        for link_id, src_id, src_slot, dst_id, dst_slot, link_type in graph["links"]:
            src_out = nodes_by_id[src_id]["outputs"][src_slot]
            dst_in = nodes_by_id[dst_id]["inputs"][dst_slot]
            assert src_out["type"] == link_type and link_id in (src_out.get("links") or []), (
                f"{wf_path.name}: src slot mismatch on link {link_id}"
            )
            assert dst_in["type"] == link_type and dst_in.get("link") == link_id, (
                f"{wf_path.name}: dst slot mismatch on link {link_id}"
            )

        active_nodes = [n for n in graph["nodes"] if n.get("mode", 0) == 0]
        assert any(n["type"] in output_node_types for n in active_nodes), (
            f"{wf_path.name}: must contain at least one active output node"
        )

        for node in active_nodes:
            required_names = builtin_required_inputs.get(node["type"], set())
            inputs_by_name = {inp["name"]: inp for inp in node.get("inputs", [])}
            for req in required_names:
                assert req in inputs_by_name and inputs_by_name[req].get("link") is not None, (
                    f"{wf_path.name}: active node {node['type']}#{node['id']} missing required input {req!r}"
                )
            for inp in node.get("inputs", []):
                if (link_id := inp.get("link")) is not None:
                    _, src_id, _, _, _, link_type = links_by_id[link_id]
                    assert (
                        _resolve_active_producer(nodes_by_id, links_by_id, src_id, link_type, set())
                        is not None
                    ), (
                        f"{wf_path.name}: active node {node['type']}#{node['id']} input "
                        f"{inp['name']!r} resolves to inactive/unbypassable producer #{src_id}"
                    )

        # 2) Every Nuva node's widgets_values length and Autogrow input slot names match define_schema().
        for node in graph["nodes"]:
            if (schema := schemas.get(node["type"])) is not None:
                expected_widgets = sum(
                    2 if inp.kwargs.get("control_after_generate") else 1
                    for inp in schema.inputs
                    if inp.kind in widget_kinds
                )
                actual_widgets = len(node.get("widgets_values", []))
                assert actual_widgets == expected_widgets, (
                    f"{wf_path.name}: {node['type']}#{node['id']} has {actual_widgets} "
                    f"widgets_values, expected {expected_widgets} from define_schema()"
                )
                valid_slot_types: dict[str, str] = {}
                for inp in schema.inputs:
                    if inp.kind == "AUTOGROW":
                        tmpl = inp.kwargs["template"]
                        for slot_name in tmpl.names:
                            valid_slot_types[f"{inp.name}.{slot_name}"] = tmpl.input.kind
                    elif inp.kind not in widget_kinds:
                        valid_slot_types[inp.name] = inp.kind
                for inp in node.get("inputs", []):
                    assert inp["name"] in valid_slot_types, (
                        f"{wf_path.name}: {node['type']}#{node['id']} has unknown input "
                        f"slot {inp['name']!r}"
                    )
                    assert inp["type"] == valid_slot_types[inp["name"]], (
                        f"{wf_path.name}: {node['type']}#{node['id']} slot {inp['name']!r} "
                        f"type {inp['type']!r} != expected {valid_slot_types[inp['name']]!r}"
                    )
                # 3) Prompt <Picture N>/<Video N>/<Audio N> tags must match connected sockets
                # (matching Nuva Platform POST /v1/videos reference-tag validation).
                prompt_text = str((node.get("widgets_values") or [""])[0])
                linked_by_kind = {
                    "Picture": sum(
                        1
                        for inp in node.get("inputs", [])
                        if inp["name"].startswith("ref_images.") and inp.get("link") is not None
                    ),
                    "Audio": sum(
                        1
                        for inp in node.get("inputs", [])
                        if inp["name"].startswith("ref_audios.") and inp.get("link") is not None
                    ),
                    "Video": sum(
                        1
                        for inp in node.get("inputs", [])
                        if inp["name"].startswith("ref_videos.") and inp.get("link") is not None
                    ),
                }
                for tag, expected_count in linked_by_kind.items():
                    referenced = {int(m) for m in re.findall(rf"<{tag}\s+(\d+)>", prompt_text)}
                    expected = set(range(1, expected_count + 1))
                    assert referenced == expected, (
                        f"{wf_path.name}: {node['type']}#{node['id']} prompt <{tag} N> tags "
                        f"{sorted(referenced)} != connected count {expected_count} ({sorted(expected)})"
                    )
