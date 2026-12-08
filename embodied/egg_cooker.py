"""MuJoCo cooker electronics and lumped-energy steam model, isolated from agent observations."""
import math
from pathlib import Path

import mujoco
import numpy as np

from .piper_scene import PiperScene


class EggCookerScene(PiperScene):
    def __init__(self):
        super().__init__(Path(__file__).with_name("scenes") / "egg_cooker" / "scene.xml")
        self.sensor_only = True
        self.cup_ml = 55.
        self.pan_ml = self.spilled_ml = self.evaporated_ml = 0.
        self.pan_c = self.egg_c = 23.
        self.on = self.cutoff = self.pressed = False
        self.seated = self.covered = False
        self.boil_s = self.thermal_s = 0.
        self.max_switch_mm = 0.
        self.on_sample = None
        self.events = []
        self._last_conditions = (False, False, False, False)
        self.names = [self.model.geom(i).name or "" for i in range(self.model.ngeom)]
        self.advance(0.65)

    def advance(self, seconds, thermal_rate=1.):
        steps = round(seconds / self.model.opt.timestep)
        while steps > 0:
            n = min(steps, round(.012 / self.model.opt.timestep))
            mujoco.mj_step(self.model, self.data, nstep=n)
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
        cup = d.body("cup")
        axis = cup.xmat.reshape(3,3)[:,2]
        tilt = math.acos(np.clip(axis[2],-1,1))
        horizontal = np.linalg.norm(axis[:2])
        if tilt > math.radians(55) and self.cup_ml > 0 and horizontal > .01:
            # Lowest lip of a tipped cylinder. Transfer only its vertical discharge into the pan.
            down = np.array([0.,0.,-1.]) + axis[2]*axis
            lip = cup.xpos + .058*axis + .025*down/np.linalg.norm(down)
            poured = min(self.cup_ml, 40 * max(0., math.sin(tilt-math.radians(55))) * dt)
            self.cup_ml -= poured
            if lip[2] > pot[2]+.053 and np.linalg.norm(lip[:2]-pot[:2]) < .067 and not self.covered:
                self.pan_ml += poured
            else:
                self.spilled_ml += poured
        self.seated = touching('egg_shell_geom','seat') and not any(touching('egg_shell_geom',p) for p in ('left_', 'right_'))
        lid = d.body('lid')
        self.covered = bool(np.linalg.norm(lid.xpos[:2]-pot[:2]) < .007 and
                            abs(lid.xpos[2]-pot[2]-.055) < .004 and
                            lid.xmat[8]>.994 and any(touching('cover_section_0',p)
                                                     for p in ('rim_support','lid_ledge','tray_tile')))
        travel = d.joint('switch_travel').qpos[0]
        self.max_switch_mm=max(self.max_switch_mm,1000*float(travel))
        down = travel > .0015 and any(touching('orange_key',side) for side in ('left_', 'right_'))
        if down and not self.pressed and not self.on and self.pan_ml>.1:
            self.on = True
            self.events.append(dict(time=d.time,event="switch_closed_by_finger"))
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
        m.geom('pilot').rgba[:]=[1,.29,.035,1] if self.on else [.23,.08,.03,1]
        m.geom('water_surface').rgba[3]=.58 if self.pan_ml>.1 else 0
        m.geom('water_surface').pos[2]=.0315+self.pan_ml*1e-6/(math.pi*.067**2)
        m.geom('cup_water').rgba[3]=.61 if self.cup_ml>.1 else 0
        m.geom('cup_water').pos[2]=.003+self.cup_ml*1e-6/(math.pi*.023**2)
        conditions=(bool(self.on),bool(self.seated),bool(self.covered),bool(self.cutoff))
        if conditions!=self._last_conditions:
            self.events.append(dict(time=d.time,heater=conditions[0],seated=conditions[1],covered=conditions[2],cutoff=conditions[3]))
            self._last_conditions=conditions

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
        return dict(success=bool(self.seated and self.covered and self.cutoff and
                                 not self.on and self.egg_c>=80 and self.boil_s>=180 and
                                 any(e.get("event")=="switch_closed_by_finger" for e in self.events)),
                    seated=self.seated,covered=self.covered,cutoff=self.cutoff,power=self.on,
                    egg_core_model_c=self.egg_c,covered_steam_s=self.boil_s,
                    cup_ml=self.cup_ml,pan_ml=self.pan_ml,spilled_ml=self.spilled_ml,
                    evaporated_ml=self.evaporated_ml,peak_key_travel_mm=self.max_switch_mm,
                    simulated_clock_s=self.data.time,thermal_clock_s=self.thermal_s)
