import atexit
import json
import os
from pathlib import Path
from .runtime import Runtime
from .store import Store
from .tools import Tools


def build(home,device_config=None):
    if device_config:
        from .device import Device
        backend = Device(device_config)
    else:
        from .fake import FakeBackend
        backend = FakeBackend()
    runtime = Runtime(backend,Store(home))
    atexit.register(runtime.stop)
    catalog = Tools(runtime)
    from .learning import add_tools
    add_tools(catalog)
    from .perception import add_tools as geometry
    geometry(catalog)
    return catalog


def register(ctx):
    catalog = build(Path(os.environ.get("EMBODIED_HOME",".state")),os.environ.get("EMBODIED_DEVICE"))
    for name,(schema,_) in catalog.entries.items():
        def handler(args, _name=name, **kwargs):
            return json.dumps(catalog.call(_name,args),allow_nan=False)
        ctx.register_tool(name=name,toolset="embodied",schema=schema,handler=handler)
