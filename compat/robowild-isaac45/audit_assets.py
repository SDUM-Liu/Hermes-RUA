"""Open the external rigid assets of a pinned RoboWild task with CPU USD."""
import argparse
import json
import os
from pathlib import Path

import yaml
from pxr import Usd
from scene45 import compatible_asset_file


def inspect(port, root, task):
    config_file = port / "robowild" / "tasks" / "robowild" / task / "config.yaml"
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    scene = yaml.safe_load((root / config["scene"]).read_text(encoding="utf-8"))
    enabled_soft = set(config.get("soft_bodies", []))
    paths = set()
    for entity in scene["Entities"]:
        if entity.get("object_type") in ("ParticleSet", "Deformable") and entity.get("name") not in enabled_soft:
            continue
        for item in (entity, *entity.get("sub_objects", [])):
            if item.get("id"):
                paths.add(item["id"])
    converted = []
    errors = []
    for asset in sorted(paths):
        source = str(root / "objects" / asset)
        try:
            mapped = compatible_asset_file(asset, source)
            stage = Usd.Stage.Open(mapped)
            if not stage or not stage.GetDefaultPrim():
                raise ValueError("No default prim")
            if mapped != source:
                converted.append(asset)
        except Exception as exc:
            try:
                message = str(exc)
            except UnicodeError:
                message = type(exc).__name__
            errors.append({"asset": asset, "error": message})
    return dict(task=task, unique_assets=len(paths), opened=len(paths)-len(errors),
                converted=converted, errors=errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=Path, required=True, help="installed RoboWild 4.5 port")
    parser.add_argument("--assets", type=Path, default=os.environ.get("ASSETS_DIR"), required="ASSETS_DIR" not in os.environ)
    parser.add_argument("--task", required=True)
    args = parser.parse_args()
    result = inspect(args.port, args.assets.resolve(), args.task)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(1 if result["errors"] else 0)
