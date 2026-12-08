"""MuJoCo cooker electronics and lumped-energy steam model, isolated from agent observations."""
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from .piper_scene import PiperScene
from .cooker_water import Pour


class EggCookerScene(PiperScene):
    def __init__(self,removable_tray=True,*,centered=False, panel_towards_right=False, _archived_trivet=False):
        scene = "scene-ears.xml" if centered else "scene.xml"
        folder = Path(__file__).with_name("scenes") / "egg_cooker"
        scene_path = folder / (scene if removable_tray else "scene-fixed-tray.xml")
        super().__init__(folder / "recorded-trivet.xml" if _archived_trivet else scene_path,
                         camera_profile_scene=scene_path)
        self.sensor_only = True
        self.fluid = Pour(removable_tray)
        self.opened = self.reclosed = self.bimanual_press = False
        self.started_closed = False
        self.brace_force_n = 0.
        self.switch_sample = None
        self.cup_ml = 55.
        self.pan_ml = self.spilled_ml = self.evaporated_ml = 0.
        self.pan_c = self.egg_c = 23.
        self.on = self.cutoff = self.pressed = False
        self.seated = self.covered = False
        self.boil_s = self.thermal_s = 0.
        self.max_switch_mm = 0.
        self.on_sample = None
        self.on_physics_step = None
        self.events = []
        self._last_conditions = (False, False, False, False)
        self.names = [self.model.geom(i).name or "" for i in range(self.model.ngeom)]
        if centered:
            self._place_on_table_center(removable_tray, panel_towards_right)
        self.advance(0.65)
        self.started_closed = self.covered

    def _place_on_table_center(self, removable_tray, panel_towards_right=False):
        center = self.data.geom("worktop").xpos[:2].copy()
        turn = [math.sqrt(.5), 0, 0, math.sqrt(.5)]
        key = self.model.key("ready")
        shift = center - self.data.body("cooker").xpos[:2]
        self.model.camera("cooker_detail").pos[:2] += shift
        self.model.body("egg_rest").pos[:2] = center + [-.15, 0]
        offsets = {"cooker_joint": 0, "lid_joint": 0, "egg_joint": -.15, "cup_joint": .15}
        if removable_tray:
            offsets["tray_joint"] = 0
        for name, offset in offsets.items():
            start = int(self.model.joint(name).qposadr[0])
            key.qpos[start:start + 2] = center + [offset, 0]
            if name in ("cooker_joint", "lid_joint", "tray_joint"):
                key.qpos[start + 3:start + 7] = turn
            if panel_towards_right and name == "cooker_joint":
                key.qpos[start + 3:start + 7] = [1, 0, 0, 0]
        mujoco.mj_resetDataKeyframe(self.model, self.data, key.id)
        mujoco.mj_forward(self.model, self.data)

    @classmethod
    def from_recording(cls, path):
        metadata = Path(path) / "scene-layout.json"
        if metadata.is_file():
            layout = json.loads(metadata.read_text(encoding="utf8"))
            return cls(removable_tray=layout["removable_tray"], centered=layout["centered"],
                       _archived_trivet=layout.get("tray_rest", False),
                       panel_towards_right=layout.get("panel_towards_right", False))
        return cls(removable_tray=(Path(path) / "pan-impacts.json").is_file())

    def advance(self, seconds, thermal_rate=1.):
        steps = round(seconds / self.model.opt.timestep)
        while steps > 0:
            n = min(steps, round(.012 / self.model.opt.timestep))
            if self.on_physics_step is None:
                mujoco.mj_step(self.model, self.data, nstep=n)
            else:
                for _ in range(n):
                    mujoco.mj_step(self.model, self.data)
                    self.on_physics_step()
            steps -= n
            self.update(n * self.model.opt.timestep, thermal_rate)
            if self.on_sample:
                self.on_sample()

    def update(self, dt, rate):
        d, m = self.data, self.model
        pairs = [(self.names[c.geom1], self.names[c.geom2]) for c in d.contact if c.dist < .0015]
        def touching(a,b):
            return any((x.startswith(a) and y.startswith(b)) or
                       (y.startswith(a) and x.startswith(b)) for x,y in pairs)
        pot = d.body("cooker").xpos
        self.fluid.step(d,dt)
        self.pan_ml=self.fluid.pan
        self.cup_ml=self.fluid.cup
        self.spilled_ml=self.fluid.spill
        for body,ml in (('cup',self.cup_ml),('cooker',self.pan_ml)):
            d.xfrc_applied[m.body(body).id,2]=-.00981*ml
        self.seated = touching('egg_shell_geom','seat') and not any(touching('egg_shell_geom',p) for p in ('left_', 'right_'))
        lid = d.body('lid')
        self.covered = bool(np.linalg.norm(lid.xpos[:2]-pot[:2]) < .007 and
                            abs(lid.xpos[2]-pot[2]-.055) < .004 and
                            lid.xmat[8]>.994 and any(touching('cover_section_0',p)
                                                     for p in ('rim_support','lid_ledge','tray_tile')))
        if self.started_closed:
            if not self.covered and lid.xpos[2]>pot[2]+.10:
                self.opened=True
            if self.opened and self.covered and self.seated:
                self.reclosed=True
        travel = d.joint('switch_travel').qpos[0]
        self.max_switch_mm=max(self.max_switch_mm,1000*float(travel))
        down = travel > .0015 and any(touching('orange_key',side) for side in ('left_', 'right_'))
        if down and not self.pressed and not self.on and self.pan_ml>.1:
            self.on = True
            right_key=any(touching('orange_key',p) for p in ('right_link7','right_link8','right_pad'))
            braces=[]
            for i,c in enumerate(d.contact):
                a,b=self.names[c.geom1],self.names[c.geom2]
                if any((u.startswith(('left_pad','left_link7','left_link8')) and
                        m.geom_bodyid[v]==m.body('cooker').id) for u,v in ((a,c.geom2),(b,c.geom1))):
                    force=np.zeros(6)
                    mujoco.mj_contactForce(m,d,i,force)
                    if force[0]>.01:braces.append((a,b,float(force[0])))
            self.brace_force_n=sum(e[2] for e in braces)
            self.bimanual_press=bool(braces and right_key)
            self.switch_sample={name:getattr(d,name).copy() for name in
                                ('qpos','qvel','act','ctrl','qfrc_applied','xfrc_applied','qacc_warmstart')}
            self.switch_sample['time']=d.time
            self.events.append(dict(time=d.time,event="switch_closed_by_finger",right_finger=right_key,
                                    left_housing_contacts=braces,key_travel_mm=1000*float(travel),
                                    cooker_xyz_m=pot.tolist()))
        self.pressed=down
        self.thermal_s += dt*rate
        if self.on:
            t = dt*rate
            # A 360 W heater, constant loss factor, 120 J/K lumped pan; latent heat 2257 J/g.
            available = 360*.8*t
            heat_capacity = 120 + 4.18*self.pan_ml
            used = min(available, max(0.,100-self.pan_c)*heat_capacity)
            self.pan_c += used/heat_capacity
            if self.pan_c >= 99.99:
                boiled = min(self.pan_ml,(available-used)/2257)
                self.pan_ml -= boiled
                self.evaporated_ml += boiled
                if self.covered and self.seated:
                    self.boil_s += t
                    self.egg_c = 100-(100-self.egg_c)*math.exp(-t/175)
            if self.pan_ml <= .0001:
                self.cutoff,self.on=True,False
                self.events.append(dict(time=d.time,event="automatic_dry_cutoff"))
        self.fluid.pan=self.pan_ml
        m.geom('pilot').rgba[:]=[1,.29,.035,1] if self.on else [.23,.08,.03,1]
        m.geom('water_surface').rgba[3]=.44 if self.pan_ml>.1 else 0
        m.geom('water_surface').pos[2]=.0315+self.pan_ml*1e-6/(math.pi*.067**2)
        m.geom('cup_water').rgba[3]=0
        m.geom('liquid_volume').rgba[3]=.54 if self.cup_ml>.025 else 0
        m.geom('cup_water').pos[2]=.003+self.cup_ml*1e-6/(math.pi*.023**2)
        conditions=(bool(self.on),bool(self.seated),bool(self.covered),bool(self.cutoff))
        if conditions!=self._last_conditions:
            self.events.append(dict(time=d.time,heater=conditions[0],seated=conditions[1],covered=conditions[2],cutoff=conditions[3]))
            self._last_conditions=conditions

    def update_camera_scene(self,renderer,camera):
        if camera not in self.cameras:
            raise ValueError(f"Unavailable robot camera: {camera}")
        super().update_camera_scene(renderer,camera)
        self.fluid.draw(renderer,self.model,self.data)

    def submit(self, arm, kind, target):
        if kind=="move":
            from .piper_cartesian import move
            move(self.model,self.data,arm,target,advance=self.advance)
        elif kind=="grip":
            for i, sign in ((7,1),(8,-1)):
                a=self.model.actuator(f"{arm}_joint{i}")
                self.data.ctrl[a.id]=np.clip(sign*target["width_m"]/2,*a.ctrlrange)
            self.advance(.6)
        else:
            super().submit(arm,kind,target)

    def score(self):
        if self.fluid.removable_tray:
            tray=self.data.body('tray')
            on_cooker=np.linalg.norm(tray.xpos[:2]-self.data.body('cooker').xpos[:2])<.007 and tray.xmat[8]>.995
            received=self.fluid.open_pan_ml
            central=sum(ml for _,x,y,ml in self.fluid.open_impacts if math.hypot(x,y)<.035)
            pour_ok=received>25 and central>=.98*received and self.spilled_ml<.001 and self.fluid.tray_hits==0
        else:
            on_cooker=pour_ok=True
        return dict(started_closed=self.started_closed, opened=self.opened,reclosed=self.reclosed,
                    direct_to_open_pan_ml=self.fluid.open_pan_ml,mean_impact_radius_mm=1000*self.fluid.open_radial_ml_m/max(self.fluid.open_pan_ml,1e-20),
                    max_impact_radius_mm=1000*self.fluid.open_max_radius,
                    simultaneous_brace_and_press=self.bimanual_press,brace_normal_force_n=self.brace_force_n,
                    through_holes_ml=self.fluid.captured_via_hole,directly_through_holes_ml=self.fluid.direct,
                    tray_impact_ml=self.fluid.tray_hits,tray_retained_ml=sum(v for _,v in self.fluid.film),
                    airborne_ml=sum(row[2] for row in self.fluid.air),longest_flight_s=self.fluid.max_flight,
                    success=bool(on_cooker and pour_ok and self.started_closed and self.opened and self.reclosed and self.bimanual_press and self.seated and self.covered and self.cutoff and
                                 not self.on and self.egg_c>=80 and self.boil_s>=180 and
                                 any(e.get("event")=="switch_closed_by_finger" for e in self.events)),
                    seated=self.seated,covered=self.covered,cutoff=self.cutoff,power=self.on,
                    egg_core_model_c=self.egg_c,covered_steam_s=self.boil_s,
                    cup_ml=self.cup_ml,pan_ml=self.pan_ml,spilled_ml=self.spilled_ml,
                    evaporated_ml=self.evaporated_ml,peak_key_travel_mm=self.max_switch_mm,
                    simulated_clock_s=self.data.time,thermal_clock_s=self.thermal_s)
