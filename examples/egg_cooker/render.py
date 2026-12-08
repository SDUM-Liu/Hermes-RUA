"""Render archived MuJoCo poses and time-aligned public notes to H.264."""
import argparse
import gzip
import json
import shutil
import subprocess
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from embodied.egg_cooker import EggCookerScene


def render(path, panorama=False):
    scene=EggCookerScene.from_recording(path)
    m,d=scene.model,scene.data
    renderer=mujoco.Renderer(m,height=480,width=640)
    # Presentation camera includes the entire cup. The three sensor views retain original poses.
    spectator=mujoco.MjvCamera()
    spectator.type=mujoco.mjtCamera.mjCAMERA_FREE
    spectator.lookat[:]=[.245,.315,.09];spectator.azimuth=17;spectator.elevation=-36;spectator.distance=1.24
    fluid_path=path/'fluid.json.gz'
    liquid=None
    if fluid_path.is_file():
        with gzip.open(fluid_path,'rt',encoding='utf8') as fp:
            liquid=json.load(fp)
    notes=json.loads((path/'public-notes.json').read_text(encoding='utf8'))
    metadata=json.loads((path/'model.json').read_text(encoding='utf8')) if (path/'model.json').is_file() else {}
    source=metadata.get('display_name','Hermes')
    events=json.loads((path/'events.json').read_text())
    score=json.loads((path/'score.json').read_text())
    start=next((e['time'] for e in events if e.get('event')=='switch_closed_by_finger'),None)
    a=np.load(path/'states.npz')
    font_path=next((str(p) for p in map(Path,['C:/Windows/Fonts/msyh.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']) if p.exists()),'DejaVuSans.ttf')
    small=ImageFont.truetype(font_path,16);normal=ImageFont.truetype(font_path,23)
    ff=shutil.which('ffmpeg')
    if not ff:
        import imageio_ffmpeg
        ff=imageio_ffmpeg.get_ffmpeg_exe()
    main_name='tray-cycle.mp4' if metadata.get('task')=='tray_cycle' else 'boil-egg.mp4'
    video=path/('panorama.mp4' if panorama else main_name)
    fps=24
    cmd=[ff,'-hide_banner','-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1152x768' if not panorama else '640x480','-framerate',str(fps),'-i','-','-vf','format=yuv420p','-c:v','libx264','-preset','fast','-crf','19','-movflags','+faststart',str(video)]
    def rgb(camera):
        renderer.update_scene(d,camera=camera)
        if liquid is not None:scene.fluid.draw(renderer,m,d,liquid[sample])
        return scene.render_sensor_frame(renderer,camera) if isinstance(camera,str) else renderer.render().copy()
    def wrapped(text,draw,width):
        line=''
        for ch in text.replace('\n',' '):
            if line and draw.textlength(line+ch,font=normal)>width:
                yield line
                line=''
            line+=ch
        if line:yield line
    start_thermal=None
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as encoder:
        emitted=0
        for sample,(sim_t,q,row) in enumerate(zip(a['time'],a['qpos'],a['overlay'])):
            cup_z,pan_z,cup_a,pan_a,power,off,thermal,idx=row
            if len(q)==m.nq-7:
                q=np.r_[q[:16],m.qpos0[16:23],q[16:]]
            d.qpos[:]=q
            d.time=sim_t
            m.geom('liquid_volume').rgba[3]=.54 if liquid and liquid[sample]['cup']>.025 else 0
            for name,z,alpha in [('cup_water',cup_z,cup_a),('water_surface',pan_z,pan_a)]:
                m.geom(name).pos[2]=z;m.geom(name).rgba[3]=alpha
            m.geom('pilot').rgba[:]=[1,.29,.035,1] if power else [.23,.08,.03,1]
            mujoco.mj_forward(m,d)
            if panorama:
                raw=rgb(spectator).tobytes()
                target=int(round((sim_t-a['time'][0])*fps))+1
                for _ in range(target-emitted):encoder.stdin.write(raw)
                emitted=target
                continue
            canvas=Image.new('RGB',(1152,768),'#122321')
            draw=ImageDraw.Draw(canvas)
            draw.text((20,9),metadata.get('title','九阳 ZD7-GE130  /  机械臂蒸煮一枚鸡蛋'),font=normal,fill='#ecf3ec')
            draw.text((835,15),f'MuJoCo   ·   运动时钟 {sim_t:05.1f} s',font=small,fill='#bed0c3')
            for camera,label,xy,size in (
                ('top','顶视',(12,46),(752,564)),
                ('left_wrist','左腕',(775,46),(364,273)),
                ('right_wrist','右腕',(775,332),(364,273)),
            ):
                frame=Image.fromarray(rgb(camera)).resize(size,Image.Resampling.BILINEAR)
                canvas.paste(frame,xy)
                draw.text((xy[0]+8,xy[1]+6),label,font=small,fill='white',stroke_width=2,stroke_fill='#183331')
            draw.rectangle((12,613,1140,764),fill='#1b302d')
            if power and start_thermal is None:start_thermal=thermal
            state='自动断电' if off else ('加热中' if power else '待机')
            charge=max(0,min(55,(pan_z-.0315)*np.pi*.067**2*1e6))
            text=f'指示灯  {state}     |     盘内水量  {charge:04.1f} mL     |     热时钟  {thermal:.0f} s'
            draw.text((26,622),text,font=small,fill='#accfb9')
            idx=int(idx);note=notes[idx]['text'] if 0<=idx<len(notes) else '等待首个视觉观察'
            draw.text((26,651),f'{source} 现场返回',font=small,fill='#efb77c')
            for j,line in enumerate(wrapped(note,draw,1095)):
                if j==3:break
                draw.text((26,677+j*26),line,font=normal,fill='#f5f6ef')
            # The note index comes from its original receipt.
            target=int(round((sim_t-a['time'][0])*fps))+1
            raw=canvas.tobytes()
            for _ in range(target-emitted):encoder.stdin.write(raw)
            emitted=target
            if power and charge>20 and start is not None and not (path/'heating.jpg').exists():
                canvas.save(path/'heating.jpg',quality=90)
        if notes and not panorama:
            draw.rectangle((26,677,1135,763),fill='#1b302d')
            for j,line in enumerate(wrapped(notes[-1]['text'],draw,1095)):
                if j==3:break
                draw.text((26,677+j*26),line,font=normal,fill='#f5f6ef')
        if not panorama:
            canvas.save(path/'end.jpg',quality=92)
            raw=canvas.tobytes()
        for _ in range(2*fps):encoder.stdin.write(raw)
        encoder.stdin.close()
        if encoder.wait():raise RuntimeError('H.264 encoding failed')
    renderer.close()
    print(video,score['success'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('path',type=Path)
    parser.add_argument('--panorama',action='store_true',help='Render the independent spectator-only video.')
    args=parser.parse_args();render(args.path,args.panorama)
