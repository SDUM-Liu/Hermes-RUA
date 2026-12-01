"""USD utilities that RoboWild imports from Isaac Lab 3, on Isaac Sim 4.5."""

from functools import cache
from hashlib import sha256
import os
import re
from tempfile import NamedTemporaryFile
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import ModuleType


# Capture only prim declarations, path literals and asset literals. Texture
# filenames and Blender metadata strings may legitimately contain Unicode.
_USDA_REFERENCES = re.compile(
    r'(?m)^(?P<declaration>[ \t]*(?:def|over|class)(?:[ \t]+[A-Za-z_]\w*)?[ \t]+)"(?P<name>[^"\n]+)"'
    r'|<(?P<target>[^<>\n]+)>|@(?P<asset>[^@\n]+)@'
)


# USD 22 also restricts the namespaced identifier of an authored primvar.
# These expressions only match its declaration and a shader's primvar binding.
_PRIMVAR_DECL = re.compile(
    r"(?m)^(?P<prefix>[ \t]*(?:(?:custom|uniform|varying)[ \t]+)*"
    r"[a-zA-Z][a-zA-Z0-9_]*(?:\[\])?[ \t]+primvars:)(?P<name>[\w:]+)"
)
_PRIMVAR_READER = re.compile(
    r'(?m)^(?P<prefix>[ \t]*(?:uniform[ \t]+)?(?:token|string)[ \t]+'
    r'inputs:(?:varname|geomprop)[ \t]*=[ \t]*)"(?P<name>[^"\n]+)"'
)


def legacy_prim_path(path: str) -> str:
    """Return an ASCII Sdf path, preserving names already accepted by USD 22."""
    return "".join(ch if ch.isascii() else f"_u{ord(ch):04X}_" for ch in path)


@cache
def _convert_asset(asset_id: str, source: str) -> str | None:
    """Write an isolated USDA layer, keeping geometry and texture resources intact."""
    path = Path(source)
    raw = path.read_bytes()
    # Absolute asset references in the generated layer depend on its source directory.
    texture_base = path.parent.resolve()
    digest = sha256(b"robowild-usd22-v3\0" + os.fsencode(texture_base / path.name) + b"\0" + raw).hexdigest()
    cache_dir = Path(os.environ.get("ROBOWILD45_ASSET_CACHE", Path(__file__).with_name("usd22-assets")))
    # Native asset IDs can also be absolute. Use the hashed source identity and
    # its file name so every derived layer stays under the selected cache.
    output = cache_dir.resolve() / digest / path.name
    if output.is_file():
        return str(output)

    changed_name = False
    def encode_identifier(name):
        nonlocal changed_name
        result = legacy_prim_path(name)
        changed_name |= result != name
        return result

    def replace(match):
        if match["name"] is not None:
            return f'{match["declaration"]}"{encode_identifier(match["name"])}"'
        if match["target"] is not None:
            return f'<{encode_identifier(match["target"])}>'
        # With the USD layer in a separate cache, resolve its native relative assets.
        target = match["asset"]
        if target.startswith("./") or target.startswith("../"):
            return f"@{(path.parent / target).resolve()}@"
        return match.group()

    converted = _USDA_REFERENCES.sub(replace, raw.decode("utf-8"))
    renamed_vars = {}

    def primvar(match):
        name = match["name"]
        # The optional :indices attribute belongs to the same indexed primvar.
        base = name.removesuffix(":indices")
        if not base.isascii():
            renamed_vars[base] = encode_identifier(base)
        return match["prefix"] + renamed_vars.get(base, base) + name[len(base):]

    converted = _PRIMVAR_DECL.sub(primvar, converted)
    if not changed_name:
        return None
    if renamed_vars:
        def binding(match):
            return match["prefix"] + '"' + renamed_vars.get(match["name"], match["name"]) + '"'
        converted = _PRIMVAR_READER.sub(binding, converted)
    output.parent.mkdir(parents=True, exist_ok=True)
    handle = NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=output.parent, delete=False)
    tmp = Path(handle.name)
    try:
        with handle:
            handle.write(converted)
        os.replace(tmp, output)
    finally:
        tmp.unlink(missing_ok=True)
    return str(output)


@cache
def compatible_asset_file(asset_id: str, path: str) -> str:
    if not path.lower().endswith(".usda"):
        return path
    from pxr import Sdf, Tf
    try:
        if not Sdf.Layer.FindOrOpen(path):
            raise ValueError(f"Could not open USD layer: {path}")
    except Tf.ErrorException:
        # The old C++ parser may quote one byte of a UTF-8 identifier in an
        # error. Formatting that diagnostic as Python text would itself fail.
        mapped = _convert_asset(asset_id, path)
        if mapped is None:
            raise
        # Unsupported syntax beyond an identifier must still surface.
        if not Sdf.Layer.FindOrOpen(mapped):
            raise ValueError(f"Could not open converted USD layer: {mapped}")
        return mapped
    return path


def _install_asset_paths():
    from robowild.utils import asset_loader

    native_find = asset_loader.find_asset_file

    @cache
    def find_asset_file(asset_id: str, source: str | None = None) -> str:
        return compatible_asset_file(asset_id, native_find(asset_id, source=source))

    asset_loader.find_asset_file = find_asset_file


def _usd_transforms():
    # This pinned module only uses the public Pixar USD API. Reuse its precise
    # XYZW and unit-scale behavior at the RoboWild/USD boundary.
    source = Path(__file__).with_name("usd_transforms45.py")
    name = "isaaclab.sim.utils.transforms"
    spec = spec_from_file_location(name, source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cache
def install_scene45():
    """Install after AppLauncher initializes Kit and before importing RoboWild."""
    import isaaclab.sim as sim
    import isaaclab.sim.utils as utils
    from isaacsim.core.utils import stage as isaac_stage

    def get_current_stage(backend="usd"):
        if backend not in ("usd", "fabric"):
            raise ValueError(f"Unknown stage backend: {backend}")
        return isaac_stage.get_current_stage(fabric=backend == "fabric")

    _install_asset_paths()
    stage = ModuleType("isaaclab.sim.utils.stage")
    stage.get_current_stage = get_current_stage
    stage.create_new_stage = isaac_stage.create_new_stage
    transforms = _usd_transforms()
    sys.modules[stage.__name__] = stage
    sys.modules[transforms.__name__] = transforms
    utils.stage = stage
    utils.transforms = transforms
    for owner in (sim, utils):
        owner.get_current_stage = get_current_stage
        owner.resolve_prim_pose = transforms.resolve_prim_pose
        owner.standardize_xform_ops = transforms.standardize_xform_ops
