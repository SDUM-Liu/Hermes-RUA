"""Independently check the archived terminal and settled poses."""
import json
import math
from pathlib import Path
import mujoco as mj
import numpy as np
from embodied.piper_scene import PiperScene, SCENE

INNER=.04
BOTTOM=.003
HEIGHT=.24
N=32

def score(sim):
    d=sim.data; tube=d.body("tube"); trans=tube.xmat.reshape(3,3)
    normals=np.array([[math.cos(2*np.pi*i/N),math.sin(2*np.pi*i/N),0] for i in range(N)]
                     + [[0,0,-1],[0,0,1]])
    max_support=np.full(len(normals),-np.inf)
    for name in ["cork","binding",*[f"stem_{i}" for i in range(16)],*[f"vane_{i}" for i in range(16)]]:
        g=d.geom(name); sizes=sim.model.geom(name).size
        center=trans.T@(g.xpos-tube.xpos); dirs=normals@trans.T@g.xmat.reshape(3,3)
        if name.startswith("stem"):
            ext=sizes[0]+sizes[1]*abs(dirs[:,2])
        elif name=="binding":
            ext=sizes[0]*np.linalg.norm(dirs[:,:2],axis=1)+sizes[1]*abs(dirs[:,2])
        else:
            ext=np.linalg.norm(dirs*sizes,axis=1)
        max_support=np.maximum(max_support,normals@center+ext)
    shuttle=d.body("shuttle")
    touch=False
    for c in d.contact[:d.ncon]:
        names=[sim.model.body(int(sim.model.geom_bodyid[j])).name for j in c.geom]
        touch |= "shuttle" in names and any(n.startswith(("left_","right_")) for n in names)
    side=float(INNER-max(max_support[:N])); bottom=float(-max_support[-2]-BOTTOM); rim=float(HEIGHT-max_support[-1])
    return dict(sim_time=d.time, success=bool(side>=-.0005 and bottom>=-.0005 and rim>=-.0005 and not touch),
                tolerance_m=.0005, side_clearance_m=side,bottom_clearance_m=bottom,rim_clearance_m=rim,
                touches_robot=bool(touch),shuttle_origin_world_m=shuttle.xpos.tolist(),tube_bottom_world_m=tube.xpos.tolist(),
                cork_in_tube_m=(trans.T@(d.geom("cork").xpos-tube.xpos)).tolist())


if __name__ == "__main__":
    root = Path(__file__).parent
    sim = PiperScene(SCENE.parent.parent / "shuttle/scene.xml")
    rows = [json.loads(line) for line in (root/"trajectory.jsonl").read_text().splitlines()]
    for label, (stamp, joints) in (("initial", rows[0]), ("ended", rows[-21]), ("settled", rows[-1])):
        sim.data.qpos[:] = joints
        sim.data.time = stamp
        mj.mj_forward(sim.model, sim.data)
        result = score(sim)
        print(label, json.dumps(result))
        if result["success"] != (label != "initial"):
            raise SystemExit(1)
