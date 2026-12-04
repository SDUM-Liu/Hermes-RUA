"""Render the recorded native joint and object poses without re-running the policy."""
import json
import os
from pathlib import Path
import subprocess
import sys
import cv2
import mujoco as mj
import numpy as np
from embodied import piper_scene

p=Path(sys.argv[1]).resolve()
piper_scene.SCENE=Path(piper_scene.__file__).parent/"scenes/shuttle/scene.xml"
sim=piper_scene.PiperScene()
roles=("overview","top","left_wrist","right_wrist")
rows=[json.loads(line) for line in (p/"trajectory.jsonl").read_text().splitlines()]
preview_only="--start" in sys.argv
if preview_only:rows=rows[:1]
video=None
if not preview_only:
    video=subprocess.Popen(["ffmpeg","-loglevel","error","-y","-f","rawvideo","-pix_fmt","rgb24",
        "-s","960x776","-framerate","20","-i","-","-c:v","libx264","-threads","2","-crf","19",
        "-pix_fmt","yuv420p","-movflags","+faststart",str(p/"replay.mp4")],stdin=subprocess.PIPE)
with mj.Renderer(sim.model,height=480,width=640) as renderer:
    for i,(time,qpos) in enumerate(rows):
        sim.data.qpos[:]=qpos;sim.data.time=time;mj.mj_forward(sim.model,sim.data)
        canvas=np.full((776,960,3),25,dtype=np.uint8)
        for j,role in enumerate(roles):
            renderer.update_scene(sim.data,camera=role)
            if role!="overview":
                focal,uv=sim.maps[role]
                for eye in renderer.scene.camera:
                    h=eye.frustum_near*480/(2*focal)
                    eye.frustum_top,eye.frustum_bottom=h,-h
                    eye.frustum_center=eye.frustum_width=0
            a=renderer.render()
            if role!="overview":a=cv2.remap(a,uv,None,cv2.INTER_LINEAR)
            x=(j%2)*480;y=(j//2)*388
            canvas[y+28:y+388,x:x+480]=cv2.resize(a,(480,360),interpolation=cv2.INTER_AREA)
            cv2.putText(canvas,f"{role}   |   {time:.2f} s",(x+8,y+20),cv2.FONT_HERSHEY_SIMPLEX,.50,(230,235,238),1,cv2.LINE_AA)
        if i==0 or i==len(rows)-1:
            target=p/("start.jpg" if i==0 else "end.jpg")
            cv2.imwrite(str(target),cv2.cvtColor(canvas,cv2.COLOR_RGB2BGR))
        if video:video.stdin.write(canvas.tobytes())
if video:
    video.stdin.close()
    if video.wait():raise RuntimeError("ffmpeg failed")
    (p/"video.json").write_text(json.dumps(dict(physics_sample_hz=20,frames=len(rows),first_sim_s=rows[0][0],last_sim_s=rows[-1][0])))
