"""Render a slow-motion detail of the archived physical pour."""
import sys,gzip,json,subprocess,shutil
from pathlib import Path
import mujoco
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from embodied.egg_cooker import EggCookerScene

def render(path):
    removable=(path/'pan-impacts.json').is_file()
    s=EggCookerScene(removable_tray=removable);m,d=s.model,s.data
    with gzip.open(path/'fluid.json.gz','rt',encoding='utf8') as f:water=json.load(f)
    a=np.load(path/'states.npz')
    flying=np.array([sum(p[2] for p in x['air'] if not p[-1]) for x in water])
    ix=np.flatnonzero(flying>.035)
    if not len(ix):raise ValueError('no recorded discharge')
    t=a['time'];start=t[ix[0]]-.60;end=t[ix[-1]]+.65
    eyes=mujoco.MjvCamera();eyes.type=mujoco.mjtCamera.mjCAMERA_FREE
    eyes.lookat[:]=[.310,.478,.101];eyes.azimuth=128;eyes.elevation=-15;eyes.distance=.34
    if removable:
        eyes.lookat[:]=[.312,.479,.075];eyes.azimuth=210;eyes.elevation=-26;eyes.distance=.34
    font_path=next((str(p) for p in map(Path,['C:/Windows/Fonts/msyh.ttc','/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']) if p.exists()),'DejaVuSans.ttf')
    font=ImageFont.truetype(font_path,18)
    if removable:
        impacts=np.asarray(json.loads((path/'pan-impacts.json').read_text())['impacts'])
    width=898 if removable else 640
    ff=shutil.which('ffmpeg')
    if not ff:
        import imageio_ffmpeg
        ff=imageio_ffmpeg.get_ffmpeg_exe()
    with mujoco.Renderer(m,height=480,width=640) as r, subprocess.Popen([ff,'-loglevel','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size',f'{width}x532','-framerate','24','-i','-','-pix_fmt','yuv420p','-c:v','libx264','-crf','17','-movflags','+faststart',str(path/'pour-detail.mp4')],stdin=subprocess.PIPE) as enc:
        prev=-1
        for frame in np.arange(start,end,1/72):
            i=int(abs(t-frame).argmin())
            if i!=prev:
                prev=i;w=water[i];d.qpos[:]=a['qpos'][i]
                d.time=t[i]
                m.geom('water_surface').pos[2]=.0315+w['pan']*1e-6/(np.pi*.067**2)
                m.geom('water_surface').rgba[3]=.44 if w['pan']>.1 else 0
                m.geom('liquid_volume').rgba[3]=.54 if w['cup']>.025 else 0
                mujoco.mj_forward(m,d);r.update_scene(d,camera=eyes);s.fluid.draw(r,m,d,w)
                im=Image.new('RGB',(width,532),'#19322e');im.paste(Image.fromarray(r.render()),(0,0))
                dr=ImageDraw.Draw(im)
                if removable:
                    dr.text((663,36),'已落入盘底的水束',font=font,fill='white')
                    for radius,color in ((104,'#a8c4ba'),(53,'#577d73')):
                        dr.ellipse((769-radius,219-radius,769+radius,219+radius),outline=color,width=2)
                    dr.line((762,219,776,219),fill='white');dr.line((769,212,769,226),fill='white')
                    hits=impacts[impacts[:,0]<=t[i]]
                    for _,x,y,ml in hits:
                        px,py=769+104*x/.069,219-104*y/.069
                        dr.ellipse((px-2,py-2,px+2,py+2),fill='#70d8fb')
                    dr.text((663,345),'外圈 · 盘半径 69 mm',font=font,fill='#dcefe9')
                    dr.text((663,378),'内圈 · 半径 35 mm',font=font,fill='#dcefe9')
                    dr.text((663,411),'十字 · 盘心',font=font,fill='#dcefe9')
                dr.text((12,482),'倒水近景  ·  1/3 速     单位 mL',font=font,fill='#dcefe9')
                dr.text((12,506),f"杯中 {w['cup']:.1f}       飞行中 {sum(p[2] for p in w['air']):.1f}       已进盘 {w['pan']:.1f}       溅出 {w['spill']:.1f}",font=font,fill='white')
                if i==np.argmax(flying):im.save(path/'pour.jpg',quality=93)
                data=im.tobytes()
            enc.stdin.write(data)
        enc.stdin.close()
        if enc.wait():raise RuntimeError('video encoding failed')

if __name__=='__main__':render(Path(sys.argv[1]))
