"""Post-run measurements for the unsupported tray and the moving PiPER geometry."""
from itertools import product

import mujoco
import numpy as np
from scipy.spatial import ConvexHull


class MotionAudit:
    """Read the collision geometry at every native step. Outputs are private until finish."""

    def __init__(self, scene):
        self.model, self.data = m, d = scene.model, scene.data
        self.ids, self.points = [], []
        for i in range(m.ngeom):
            name = m.geom(i).name or ""
            if not name.startswith(("left_", "right_")) or name.endswith("_base_link_mesh"):
                continue
            if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH:
                k = m.geom_dataid[i]
                start = m.mesh_vertadr[k]
                v = m.mesh_vert[start:start+m.mesh_vertnum[k]]
                vertices = v[ConvexHull(v).vertices]
            elif m.geom_type[i] == mujoco.mjtGeom.mjGEOM_BOX:
                vertices = np.array(list(product((-1, 1), repeat=3))) * m.geom_size[i]
            else:
                raise ValueError(f"Unsupported moving robot geometry: {name}")
            self.ids.append(i)
            self.points.append(vertices.astype(float))
        self.ids = np.asarray(self.ids)
        lo = np.array([v.min(axis=0) for v in self.points])
        hi = np.array([v.max(axis=0) for v in self.points])
        self.centers, self.radii = (lo+hi)/2, (hi-lo)/2
        self.plane = float(d.geom("worktop").xpos[2]+m.geom("worktop").size[2])
        self.tray = m.geom_bodyid == m.body("tray").id
        self.right = np.array([(m.geom(i).name or "").startswith("right_") for i in range(m.ngeom)])
        self.ear = m.geom("tab-1").id
        self.finger = {m.geom(name).id: k for k in (7, 8) for name in (f"right_pad{k}", f"right_link{k}_mesh")}
        self.buffer = np.empty((128, len(self.ids), 4))
        self.times = np.empty(128)
        self.joints = np.asarray([m.joint(f"{a}_joint{i}").qposadr[0]
                                  for a in ("left","right") for i in range(1,7)])
        self.prev_q = d.qpos[self.joints].copy()
        self.count = 0
        self.records = []
        self.begin("initial")

    def begin(self, name):
        self.flush()
        self.row = dict(skill=name, start_s=float(self.data.time), steps=0, min_gap_mm=None,
                        max_joint_step_deg=0., unsupported_steps=0, other_support_steps=0,
                        min_right_finger_force_n=None, lost_ear_contact_steps=0)
        self.records.append(self.row)
        self.check_hold = name in ("pick_cup", "pour", "put_cup")

    def sample(self):
        d = self.data
        i = self.count
        self.buffer[i, :, :3] = d.geom_xmat[self.ids, 6:9]
        self.buffer[i, :, 3] = d.geom_xpos[self.ids, 2]
        self.times[i] = d.time-self.model.opt.timestep
        self.count += 1
        self.row["steps"] += 1
        q = d.qpos[self.joints]
        change = float(np.rad2deg(np.abs(q-self.prev_q).max()))
        self.row["max_joint_step_deg"] = max(self.row["max_joint_step_deg"], change)
        self.prev_q = q
        if self.check_hold:
            self.measure_grasp()
        if self.count == len(self.times):
            self.flush()

    def measure_grasp(self):
        d = self.data
        pairs = d.contact.geom
        active = np.flatnonzero(self.tray[pairs].any(axis=1))
        loads = [0., 0.]
        other = False
        ear_force = 0.
        force = np.empty(6)
        for i in active:
            a, b = pairs[i]
            if self.tray[b]:
                a, b = b, a
            mujoco.mj_contactForce(self.model, d, i, force)
            if force[0] <= 1e-5:
                continue
            if not self.right[b]:
                other = True
            if b in self.finger:
                loads[self.finger[b]-7] += float(force[0])
                if a == self.ear:
                    ear_force += float(force[0])
        weakest = min(loads)
        old = self.row["min_right_finger_force_n"]
        self.row["min_right_finger_force_n"] = weakest if old is None else min(old, weakest)
        self.row["lost_ear_contact_steps"] += int(ear_force <= 1e-5)
        self.row["unsupported_steps"] += int(weakest <= 1e-5)
        self.row["other_support_steps"] += int(other)

    def flush(self):
        if self.count == 0:
            return
        buf = self.buffer[:self.count]
        axes, z = buf[:, :, :3], buf[:, :, 3]
        # A bounding box prunes only frames that cannot improve the exact vertex minimum.
        bounds = z-self.plane + (axes*self.centers).sum(axis=2) - (np.abs(axes)*self.radii).sum(axis=2)
        best = float("inf") if self.row["min_gap_mm"] is None else self.row["min_gap_mm"]/1000
        for j in np.argsort(bounds.min(axis=0)):
            frames = np.flatnonzero(bounds[:, j] < best)
            if not len(frames):
                continue
            heights = np.einsum("ij,kj->ik", axes[frames,j], self.points[j]).min(axis=1)+z[frames,j]-self.plane
            k = int(heights.argmin())
            if heights[k] < best:
                best = float(heights[k])
                self.row.update(min_gap_mm=best*1000, nearest_geom=self.model.geom(self.ids[j]).name,
                                nearest_time_s=float(self.times[frames[k]]))
        self.count = 0

    def report(self):
        self.flush()
        rows = [r for r in self.records if r["steps"]]
        hold = [r for r in rows if r["min_right_finger_force_n"] is not None]
        return dict(physics_step_s=self.model.opt.timestep, table_z_m=self.plane,
                    moving_geometries=[self.model.geom(i).name for i in self.ids],
                    min_gap_mm=min(r["min_gap_mm"] for r in rows),
                    single_hand_hold_passed=({r["skill"] for r in hold} == {"pick_cup","pour","put_cup"}
                        and all(not r["unsupported_steps"] and not r["other_support_steps"] and not r["lost_ear_contact_steps"] for r in hold)),
                    trivet_absent=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_BODY,"tray_rest") < 0,
                    skills=rows)
