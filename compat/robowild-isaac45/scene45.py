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


# These four Scene01 layers use the Unicode prim identifiers added after USD 22.
_UNICODE_ASSETS = {
    "blenderkit/e0fbf8a5-9baa-4dde-87d6-0b44e07a70fa/model.usda",
    "blenderkit/8e8c432b-3c23-40d1-8a07-ee4b248e9ebd/model.usda",
    "blenderkit/e0b35dc0-da3f-4f30-9c6f-a3c9cde170d1/key_ring/model.usda",
    "blenderkit/e0b35dc0-da3f-4f30-9c6f-a3c9cde170d1/key01/model.usda",
}

# Capture only prim declarations, path literals and asset literals. Texture
# filenames and Blender metadata strings may legitimately contain Unicode.
_USDA_REFERENCES = re.compile(
    r'(?m)^(?P<declaration>[ \t]*(?:def|over|class)(?:[ \t]+[A-Za-z_]\w*)?[ \t]+)"(?P<name>[^"\n]+)"'
    r'|<(?P<target>[^<>\n]+)>|@(?P<asset>[^@\n]+)@'
)


def legacy_prim_path(path: str) -> str:
    """Return an ASCII Sdf path, preserving names already accepted by USD 22."""
    return "".join(ch if ch.isascii() else f"_u{ord(ch):04X}_" for ch in path)


@cache
def _convert_asset(asset_id: str, source: str) -> str:
    """Write an isolated USDA layer, keeping geometry and texture resources intact."""
    path = Path(source)
    raw = path.read_bytes()
    # Absolute asset references in the generated layer depend on its source directory.
    texture_base = path.parent.resolve()
    digest = sha256(b"robowild-usd22-v2\0" + os.fsencode(texture_base / path.name) + b"\0" + raw).hexdigest()
    output = Path(__file__).resolve().parent / "usd22-assets" / digest / asset_id
    if output.is_file():
        return str(output)

    def replace(match):
        if match["name"] is not None:
            return f'{match["declaration"]}"{legacy_prim_path(match["name"])}"'
        if match["target"] is not None:
            return f'<{legacy_prim_path(match["target"])}>'
        # With the USD layer in a separate cache, resolve its native relative assets.
        target = match["asset"]
        if target.startswith("./") or target.startswith("../"):
            return f"@{(path.parent / target).resolve()}@"
        return match.group()

    converted = _USDA_REFERENCES.sub(replace, raw.decode("utf-8"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=output.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            handle.write(converted)
            handle.flush()
            os.replace(tmp, output)
        finally:
            tmp.unlink(missing_ok=True)
    return str(output)


def _install_asset_paths():
    from robowild.utils import asset_loader

    native_find = asset_loader.find_asset_file

    def find_asset_file(asset_id: str, source: str | None = None) -> str:
        path = native_find(asset_id, source=source)
        return _convert_asset(asset_id, path) if asset_id in _UNICODE_ASSETS else path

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
