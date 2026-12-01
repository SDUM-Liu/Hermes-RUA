"""Fingerprint native mesh and UV data in either modern USD or RoboWild's USD 22.

Pass the original or normalized file as the only argument and compare stdout.
This does not need a simulator, a task configuration, or a model.
"""
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np
from pxr import Usd, UsdGeom


def native_name(name):
    def decode(match):
        value = int(match[1], 16)
        if 0x80 <= value <= 0x10FFFF and f"_u{value:04X}_" == match[0]:
            return chr(value)
        return match[0]
    return re.sub(r"_u([0-9A-F]{4,6})_", decode, str(name))


def fingerprint(path):
    stage = Usd.Stage.Open(str(path))
    digest = hashlib.sha256()
    meshes = points = faces = arrays = 0
    prims = sorted(stage.Traverse(), key=lambda prim: native_name(prim.GetPath()))
    geometry = {"points", "faceVertexIndices", "faceVertexCounts", "normals", "extent"}
    for prim in prims:
        digest.update(native_name(prim.GetPath()).encode())
        digest.update(prim.GetTypeName().encode())
        if prim.IsA(UsdGeom.Xformable):
            matrix = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            digest.update(np.asarray(matrix, dtype="<f8").tobytes())
        if not prim.IsA(UsdGeom.Mesh):
            continue
        meshes += 1
        mesh = UsdGeom.Mesh(prim)
        points += len(mesh.GetPointsAttr().Get() or [])
        faces += len(mesh.GetFaceVertexCountsAttr().Get() or [])
        for attr in sorted(prim.GetAttributes(), key=lambda attr: native_name(attr.GetName())):
            key = native_name(attr.GetName())
            if key not in geometry and not key.startswith("primvars:"):
                continue
            value = attr.Get()
            if value is None:
                continue
            digest.update(key.encode())
            array = np.asarray(value)
            digest.update(array.tobytes() if array.dtype.kind in "fiu" else str(value).encode())
            arrays += 1
    return dict(prims=len(prims), meshes=meshes, points=points, faces=faces,
                geometry_and_uv_attributes=arrays, digest=digest.hexdigest())


if __name__ == "__main__":
    print(json.dumps(fingerprint(Path(sys.argv[1]))))
