"""RoboWild initialization hooks for Isaac Lab 2 and Isaac Sim 4.5."""
from functools import cache
from importlib import import_module


def _install_typed_config_keys():
    """Let Lab 2 validate values in contact maps keyed by native entity pairs."""
    configclass = import_module("isaaclab.utils.configclass")
    original = configclass._validate

    def validate(obj, prefix=""):
        if not isinstance(obj, dict) or all(isinstance(key, str) for key in obj):
            return original(obj, prefix)
        missing = []
        for index, (key, value) in enumerate(obj.items()):
            if isinstance(key, str) and key.startswith("__"):
                continue
            name = key if isinstance(key, str) else f"[{index}:{key!r}]"
            missing.extend(validate(value, f"{prefix}.{name}" if prefix else name))
        if not prefix and missing:
            raise TypeError("Missing config values: " + ", ".join(missing))
        return missing

    configclass._validate = validate

@cache
def install_runtime45():
    from isaaclab.utils import math as lab_math
    from scene45 import install_scene45
    lab_math.quat_apply_inverse = lab_math.quat_rotate_inverse
    install_scene45()
    _install_typed_config_keys()
