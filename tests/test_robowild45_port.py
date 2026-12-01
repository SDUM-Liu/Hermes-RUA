"""CPU checks for the Lab 2 typed contact maps and USD 22 asset conversion."""
from dataclasses import MISSING
from pathlib import Path
import os
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from importlib.util import module_from_spec, spec_from_file_location


PORT = Path(__file__).resolve().parents[1] / "compat" / "robowild-isaac45"


def source_module(name):
    spec = spec_from_file_location(name, PORT / (name + ".py"))
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


SCENE = source_module("scene45")


class PortTest(unittest.TestCase):
    def test_only_authored_identifiers_and_uv_bindings_change(self):
        original = '''#usda 1.0
(
    defaultPrim = "Root"
)
def Xform "Root" {
    def Mesh "模型" {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0,0,0), (1,0,0), (0,1,0)]
        texCoord2f[] primvars:UV贴图 = [(0,0), (1,0), (0,1)] (
            interpolation = "faceVarying"
        )
        int[] primvars:UV贴图:indices = [0, 1, 2]
        custom rel source = </Root/模型>
        custom string description = "UV贴图"
        custom asset texture = @./贴图.png@
    }
    def Shader "Reader" {
        token inputs:varname = "UV贴图"
    }
}
'''
        with TemporaryDirectory() as name:
            directory = Path(name)
            asset = directory / "source" / "mesh.usda"
            cache = directory / "derived"
            asset.parent.mkdir()
            asset.write_bytes(original.encode("utf-8"))
            with patch.dict(os.environ, ROBOWILD45_ASSET_CACHE=str(cache)):
                converted = Path(SCENE._convert_asset(str(asset), str(asset)))
                self.assertTrue(converted.is_relative_to(cache))
                self.assertEqual(asset.read_bytes(), original.encode("utf-8"))
                data = converted.read_text(encoding="utf-8")
                prim = SCENE.legacy_prim_path("模型")
                uv = SCENE.legacy_prim_path("UV贴图")
                self.assertIn(f'inputs:varname = "{uv}"', data)
                self.assertIn(f"primvars:{uv}:indices", data)
                self.assertIn(f"</Root/{prim}>", data)
                self.assertIn('description = "UV贴图"', data)
                back = data.replace(uv, "UV贴图").replace(prim, "模型")
                back = back.replace(str(asset.parent / "贴图.png"), "./贴图.png")
                self.assertEqual(back, original)
                try:
                    from pxr import Sdf, Usd, UsdGeom
                except ImportError:
                    return
                if Sdf.Path.IsValidIdentifier("模型"):
                    fingerprint = source_module("audit_uv_geometry").fingerprint
                    self.assertEqual(fingerprint(asset), fingerprint(converted))
                stage = Usd.Stage.Open(str(converted))
                mesh = stage.GetPrimAtPath("/Root/" + prim)
                name = stage.GetPrimAtPath("/Root/Reader").GetAttribute("inputs:varname").Get()
                self.assertEqual(list(UsdGeom.PrimvarsAPI(mesh).GetPrimvar(name).GetIndices()), [0, 1, 2])

    def test_native_ascii_and_unrelated_parser_errors(self):
        with TemporaryDirectory() as name:
            path = Path(name) / "x.usda"
            path.write_text('#usda 1.0\ndef Xform "Root" {}\n', encoding="utf-8")
            class UsdError(Exception):
                pass
            native = SimpleNamespace(Sdf=SimpleNamespace(Layer=SimpleNamespace(FindOrOpen=lambda p: True)),
                                     Tf=SimpleNamespace(ErrorException=UsdError))
            with patch.dict("sys.modules", pxr=native):
                self.assertEqual(SCENE.compatible_asset_file("ok", str(path)), str(path))
                def fail(filename):
                    raise UsdError("unsupported independent syntax")
                native.Sdf.Layer.FindOrOpen = fail
                with self.assertRaisesRegex(UsdError, "unsupported independent syntax"):
                    SCENE.compatible_asset_file("broken", str(path))

    def test_contact_map_retains_typed_keys_and_reports_nested_missing(self):
        runtime = source_module("runtime45")
        module = SimpleNamespace()
        def native(obj, prefix=""):
            if obj is MISSING:
                return [prefix]
            if isinstance(obj, dict):
                missing = []
                for key,value in obj.items():
                    if not key.startswith("__"):
                        missing += module._validate(value, f"{prefix}.{key}" if prefix else key)
                if not prefix and missing:
                    raise TypeError(str(missing))
                return missing
            return []
        module._validate = native
        with patch.object(runtime, "import_module", return_value=module):
            runtime._install_typed_config_keys()
        key = ("left", "right")
        mapping = {key: {"friction": 1.0}, "__skip": MISSING}
        self.assertEqual(module._validate({"contact": mapping}), [])
        self.assertIn(key, mapping)
        mapping[key]["friction"] = MISSING
        with self.assertRaisesRegex(TypeError, "friction"):
            module._validate({"contact": mapping})


if __name__ == "__main__":
    unittest.main()
