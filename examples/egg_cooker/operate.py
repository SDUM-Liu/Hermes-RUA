"""Interactive RGB-D PiPER episode. Accept JSON batches in inbox.json; record public notes and motions."""
import argparse
import gzip
import json
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from embodied.egg_cooker import EggCookerScene


def main(directory, recorded_layout=False, panel_towards_right=False):
    out=Path(directory)
    out.mkdir(parents=True,exist_ok=True)
    layout = dict(removable_tray=True, centered=not recorded_layout, panel_towards_right=panel_towards_right)
    scene=EggCookerScene(**layout)
    (out/"scene-layout.json").write_text(json.dumps(layout), encoding="utf8")
    m,d=scene.model,scene.data
    renderer=mujoco.Renderer(m,height=480,width=640)
    audit=None
    if panel_towards_right:
        from motion_audit import MotionAudit
        audit=MotionAudit(scene)
        scene.on_physics_step=audit.sample
    fluid_frames=[]
    states=[]
    notes=[]
    last=-1
    title=""
    def save_sample():
        nonlocal last
        if d.time-last<(.034 if scene.fluid.air else .115):
            return
        last=d.time
        fluid_frames.append(dict(scene.fluid.snapshot(),evaporated=scene.evaporated_ml))
        states.append((d.time,d.qpos.copy(),m.geom('cup_water').pos[2],m.geom('water_surface').pos[2],
                       m.geom('cup_water').rgba[3],m.geom('water_surface').rgba[3],
                       scene.on,scene.cutoff,scene.thermal_s,len(notes)-1))
    scene.on_sample=save_sample
    def frame(cam):
        scene.update_camera_scene(renderer,cam)
        return scene.render_sensor_frame(renderer,cam)
    def observe():
        # Publish only the three robot sensor views. Spectator cameras render offline.
        imgs=[frame(c) for c in ('top','left_wrist','right_wrist')]
        for name, image in zip(('top','left_wrist','right_wrist'), imgs):
            cv2.imwrite(str(out/f'{name}.jpg'),cv2.cvtColor(image,cv2.COLOR_RGB2BGR))
        im=imgs[0].copy()
        for x in range(0,640,40):
            cv2.line(im,(x,0),(x,479),(84,84,84),1);cv2.putText(im,str(x),(x+2,17),0,.37,(255,255,255),1)
        for y in range(40,480,40):
            cv2.line(im,(0,y),(639,y),(84,84,84),1);cv2.putText(im,str(y),(2,y-2),0,.4,(255,255,255),1)
        cv2.imwrite(str(out/'top-grid.jpg'),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(out/'wrists.jpg'),cv2.cvtColor(np.hstack([cv2.resize(i,(400,300)) for i in imgs[1:]]),cv2.COLOR_RGB2BGR))
    def measure(u,v,cam='top'):
        scene.update_camera_scene(renderer,cam)
        profile=scene.cameras[cam]
        width,height=profile['image_size']
        if not (0 <= u < width and 0 <= v < height):
            raise ValueError("Pixel outside camera image")
        if cam == 'top' and not recorded_layout:
            raise ValueError("The overhead sensor supplies RGB only")
        camera=renderer.scene.camera[0]
        origin=np.mean([c.pos for c in renderer.scene.camera],axis=0)
        forward=camera.forward.copy();up=camera.up.copy();right=np.cross(forward,up)
        ray=cv2.undistortPoints(np.array([[[u,v]]],dtype=float),np.array(profile['camera_matrix']),
                                np.array(profile['distortion_coefficients'])).ravel()
        depth=scene.render_sensor_frame(renderer,cam,depth=True)[v,u]
        return (origin+depth*(forward+right*ray[0]-up*ray[1])).round(5).tolist()

    def play_motion(name, cooking=False):
        if cooking and not panel_towards_right:
            raise ValueError('These cooking motions use the central layout with the key facing the right arm')
        motions=json.loads(Path(__file__).with_name('center-tray-motions.json').read_text())
        if cooking:
            motions.update(json.loads(Path(__file__).with_name('center-cook-motions.json').read_text()))
        if recorded_layout or name not in motions:
            raise ValueError("Unknown skill for this layout")
        if audit:
            audit.begin(name)
        for step in motions[name]:
            if 'joint_targets_rad' in step:
                targets=step['joint_targets_rad']
                indices=[m.actuator(f'{arm}_joint{i}').id for arm in targets for i in range(1,7)]
                start=d.ctrl[indices].copy()
                delta=np.concatenate(list(targets.values()))-start
                count=max(8,round(step['duration_s']/.024))
                for k in range(1,count+1):
                    u=k/count
                    d.ctrl[indices]=start+u*u*(3-2*u)*delta
                    scene.advance(.024)
                scene.advance(.18)
            elif 'both_width_m' in step:
                width=step['both_width_m']
                for arm in ('left','right'):
                    d.ctrl[m.actuator(arm+'_joint7').id]=width/2
                    d.ctrl[m.actuator(arm+'_joint8').id]=-width/2
                scene.advance(.55)
            else:
                command(step)

    def command(cmd):
        arm=cmd.get('arm','left')
        if 'tray_skill' in cmd:
            play_motion(cmd['tray_skill'])
        if 'cooking_skill' in cmd:
            play_motion(cmd['cooking_skill'], cooking=True)
        if 'pixels' in cmd:
            return [measure(*p,cam=cmd.get('camera','top')) for p in cmd['pixels']]
        if 'xyz' in cmd:
            b=d.body(arm+'_base_link')
            basis=Rotation.from_matrix(b.xmat.reshape(3,3))
            pos=basis.inv().apply(np.array(cmd['xyz'])-b.xpos)
            ori=basis.inv()*Rotation.from_euler('xyz',cmd.get('rpy',[180,0,0]),degrees=True)
            scene.submit(arm,'move',dict(pose=[*pos,*ori.as_euler('xyz',degrees=True)],speed=cmd.get('speed',80)))
        if 'width' in cmd:
            scene.submit(arm,'grip',{'width_m':cmd['width']})
        if 'wait' in cmd:scene.advance(cmd['wait'],cmd.get('thermal_rate',1))
        b=d.body(arm+'_base_link'); s=scene.state(arm)
        return dict(tcp_world=(b.xpos+b.xmat.reshape(3,3)@s['tcp_pose']['position_m']).round(4).tolist(),
                    width_mm=round(1000*s['width_m'],2),pilot='lit' if scene.on else 'dark',clock=round(d.time,3))
    def output(name,data):
        (out/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    save_sample();observe();output('ready.json',{'time':d.time})
    while True:
        inbox=out/'inbox.json'
        if not inbox.exists():
            time.sleep(.12);continue
        req=json.loads(inbox.read_text(encoding='utf-8-sig'));inbox.unlink()
        n=req['id']
        if req.get('note'):notes.append({'time':d.time,'text':req['note'],'id':n})
        replies=[]
        try:
            for c in req.get('commands',[]):
                if audit and not ('cooking_skill' in c or 'tray_skill' in c):
                    audit.begin('wait' if 'wait' in c else 'manual')
                replies.append(command(c))
            observe()
            output('response.json',{'id':n,'returns':replies})
        except Exception as exc:
            output('response.json',{'id':n,'error':repr(exc)})
        with (out/'actions.jsonl').open('a',encoding='utf8') as fp:
            fp.write(json.dumps({'request':req,'returns':replies,'sim_time':d.time},ensure_ascii=False)+'\n')
        if req.get('finish'):
            if audit:
                output('motion-audit.json',audit.report())
            output('score.json',scene.score());output('events.json',scene.events);output('public-notes.json',notes)
            break
    np.savez_compressed(out/'states.npz',mujoco_version=mujoco.__version__,time=[x[0] for x in states],qpos=[x[1] for x in states],
                        overlay=[x[2:] for x in states])
    with gzip.open(out/'fluid.json.gz','wt',encoding='utf8') as fp:
        json.dump(fluid_frames,fp,separators=(',',':'))
    if scene.fluid.removable_tray:
        output('pan-impacts.json',{'columns':['simulation_s','pan_x_m','pan_y_m','volume_ml'],
                               'impacts':scene.fluid.open_impacts})
    if scene.switch_sample is not None:
        np.savez_compressed(out/'key-contact.npz',**scene.switch_sample)
    renderer.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('directory')
    layout=p.add_mutually_exclusive_group()
    layout.add_argument('--recorded-layout',action='store_true',help='Use the archived tray-off demonstration layout.')
    layout.add_argument('--full-cycle',action='store_true',help='Use the central cooking layout with the power key facing the right arm.')
    args=p.parse_args()
    main(args.directory,recorded_layout=args.recorded_layout,panel_towards_right=args.full_cycle)
