from hashlib import sha256
import json
import os
from pathlib import Path
from .runtime import Runtime
from .store import Store
from .tools import Tools


def build(home, device_config=None):
    device_config = device_config or os.environ.get("EMBODIED_DEVICE")
    selection = os.environ.get("EMBODIED_BACKEND", "piper" if device_config else "fake")
    if selection == "piper":
        if not device_config:
            raise ValueError("EMBODIED_DEVICE must name a Piper configuration")
        from .device import Device

        backend = Device(device_config)
    elif selection == "piper_sim":
        from .piper_scene import PiperScene

        variant = os.environ.get("EMBODIED_PIPER_SCENE", "table")
        cooker_scene = variant in {"egg-cooker", "egg-cooker-full"}
        if not cooker_scene and variant not in {"table", "shuttle", "shuttle-left", "shuttle-oracle"}:
            raise ValueError("unknown PiPER simulation scene")
        scene = None
        if cooker_scene:
            from .egg_cooker import EggCookerScene
            full_cycle = variant == "egg-cooker-full"
            backend = EggCookerScene(removable_tray=True, centered=True,
                                     tray_rest=full_cycle, panel_towards_right=full_cycle)
            backend.config["variant"] = variant
        elif variant != "table":
            directory = "shuttle_left" if variant == "shuttle-left" else "shuttle"
            scene = Path(__file__).parent / "scenes" / directory / "scene.xml"
        if not cooker_scene:
            backend = PiperScene(scene)
        if scene is not None:
            backend.config["variant"] = variant
            backend.sensor_only = variant != "shuttle-oracle"
            import mujoco
            mujoco.mj_step(backend.model, backend.data, nstep=round(9 / backend.model.opt.timestep))
            mujoco.mj_forward(backend.model, backend.data)
    elif selection == "robowild":
        from .robowild import RoboWild

        backend = RoboWild(home)
    elif selection == "fake":
        from .fake import FakeBackend

        backend = FakeBackend()
    else:
        raise ValueError(f"unknown EMBODIED_BACKEND {selection!r}")
    store = Store(home)
    config = getattr(backend, "config", None)
    if isinstance(config, Path):
        config = dict(path=str(config), sha256=sha256(config.read_bytes()).hexdigest())
    store.context = dict(
        environment=selection, robot_config=config or {"robot": backend.name}
    )
    runtime = Runtime(backend, store)
    catalog = Tools(runtime)
    from .learning import add_tools

    add_tools(catalog)
    from .perception import add_tools as geometry

    geometry(catalog)
    if selection == "piper" or (selection == "piper_sim" and backend.sensor_only):
        from .physical_waypoints import add_tools as physical_tools
        physical_tools(catalog, backend.station_config if selection == "piper_sim" else None)
    if selection == "piper_sim" and variant == "shuttle-oracle":
        from .shuttle_motion import add
        add(catalog, backend)
    if selection == "piper_sim" and cooker_scene:
        from .tools import fields

        def wait_for_cooker(seconds):
            backend.advance(seconds / 40, thermal_rate=40)
            return {"elapsed_thermal_s": seconds, "pilot_lit": backend.on}

        catalog.add("cooker_wait", "Advance the simulated cooking clock; return the visible pilot state.",
                    fields(seconds={"type": "number", "minimum": 1, "maximum": 900}), wait_for_cooker)
    if selection == "robowild":
        from .robowild import add_tools as sim_tools

        sim_tools(catalog)
    return catalog


def register(ctx):
    """Register the Hermes plugin, including native RoboWild RGB tool results."""
    _register(ctx, native_rgb=True)


def register_raw(ctx):
    """Register JSON-only handlers for protocol clients and custom media adapters."""
    _register(ctx, native_rgb=False)


def _register(ctx, *, native_rgb):
    home = Path(os.environ.get("EMBODIED_HOME", ".state"))
    catalog = build(home)
    socket = os.environ.get("EMBODIED_SOCKET")
    if catalog.runtime.backend.name == "piper" and not socket:
        socket = home / "runtime.sock"
    from .broker import call
    from .robowild_vision import VISUAL_TOOLS, visual_result

    native_rgb = native_rgb and catalog.runtime.backend.name in {"robowild", "piper_sim", "piper"}

    def dispatch(name, args):
        if socket:
            return call(socket, name, args, catalog.runtime.store.context)
        return catalog.call(name, args)

    for name, (schema, _) in catalog.entries.items():

        def handler(args, _name=name, **kwargs):
            reply = dispatch(_name, args)
            if native_rgb and _name in VISUAL_TOOLS and reply["ok"]:
                return visual_result(_name, args, reply, dispatch)
            return json.dumps(reply, allow_nan=False)

        ctx.register_tool(name=name, toolset="embodied", schema=schema, handler=handler)
