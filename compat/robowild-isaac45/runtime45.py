"""Call once after AppLauncher startup and before importing RoboWild."""
from functools import cache

@cache
def install_runtime45():
    from isaaclab.utils import math as lab_math
    from scene45 import install_scene45

    lab_math.quat_apply_inverse = lab_math.quat_rotate_inverse
    install_scene45()
