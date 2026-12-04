"""Physics-only, object-relative Cartesian waypoints in the PiPER simulation."""
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as R
from scipy.optimize import least_squares

def pose(frame):
    return frame.xpos.copy(), R.from_matrix(frame.xmat.reshape(3,3))

def pad(sim,arm):
    xyz,rot=pose(sim.data.site(arm+"_tcp"))
    return xyz+rot.apply([0,0,-.019]),rot

def describe(sim,arm):
    d=sim.data
    report={}
    for name in ["cork","binding","tube_floor","stem_0","stem_8"]:
        pos,rot=pose(d.geom(name))
        report[name]=dict(center_m=pos.round(5).tolist(),z_axis=rot.as_matrix()[:,2].round(5).tolist())
    for b in ("shuttle","tube"):
        pos,rot=pose(d.body(b))
        report[b]=dict(origin_m=pos.round(5).tolist(),z_axis=rot.as_matrix()[:,2].round(5).tolist())
    pos,rot=pad(sim,arm)
    report["pads"]=dict(center_m=pos.round(5).tolist(),rpy_deg=rot.as_euler('xyz',degrees=True).round(3).tolist(),width_m=sim.state(arm)["width_m"])
    report['contacts']=[]
    for c in d.contact[:d.ncon]:
        n=[sim.model.geom(int(j)).name for j in c.geom]
        if any(x and x.startswith((arm+'_link',arm+'_pad')) for x in n) and any(x and not x.startswith(arm+'_') for x in n):
            if n not in report['contacts']:report['contacts'].append(n)
    return report

def waypoint(sim, arm, point, pos, orient):
    """One joint-actuated move. No writes to live state except actuator commands."""
    m,d=sim.model,sim.data
    names=[arm+"_joint"+str(i) for i in range(1,7)]
    adr=[int(m.joint(n).qposadr[0]) for n in names]
    act=[m.actuator(n).id for n in names]
    lim=m.jnt_range[[m.joint(n).id for n in names]].T
    scratch=mj.MjData(m);scratch.qpos[:]=d.qpos
    pos=np.asarray(pos)
    start,rot=pad(sim,arm)
    if point=="pads":
        goal=R.from_euler('xyz',orient,degrees=True)
        finish=pos
    else:
        obj=d.body(point)
        orig,objrot=pose(obj)
        # Target Z axis; twist about this axis is deliberately left unconstrained.
        axis=np.asarray(orient,dtype=float)
        axis/=np.linalg.norm(axis)
        v=objrot.as_matrix()[:,2]
        cross=np.cross(v,axis)
        if np.linalg.norm(cross)<1e-9:
            turn=R.identity() if np.dot(v,axis)>0 else R.from_rotvec(np.pi*objrot.as_matrix()[:,0])
        else:
            turn=R.from_rotvec(cross/np.linalg.norm(cross)*np.arctan2(np.linalg.norm(cross),np.dot(v,axis)))
        # Search free twist for attainable destination and minimal arm rotation.
        options=[R.from_rotvec(axis*a)*turn for a in [0,.6,-.6,1.2,-1.2,2,-2,np.pi]]
    site=scratch.site(arm+'_tcp')
    def solve(p,r,seed):
        def residual(j):
            scratch.qpos[adr]=j
            mj.mj_kinematics(m,scratch)
            x,u=pose(site)
            return np.r_[x+u.apply([0,0,-.019])-p, .18*(u*r.inv()).as_rotvec()]
        out=least_squares(residual,np.clip(seed,*lim),bounds=lim,max_nfev=65,ftol=1e-10,gtol=1e-10)
        return out.x,np.linalg.norm(out.fun)
    seed=d.qpos[adr].copy()
    if point!="pads":
        proposals=[]
        for change in options:
            r=change*rot;p=pos+change.apply(start-orig)
            j,e=solve(p,r,seed)
            proposals.append((e+.00006*np.linalg.norm(j-seed)+.0004*(change.magnitude()),p,r))
        _,finish,goal=min(proposals,key=lambda t:t[0])
    delta=(goal*rot.inv()).as_rotvec()
    count=int(np.ceil(max(np.linalg.norm(finish-start)/.012,np.linalg.norm(delta)/.065,1)))
    for t in np.linspace(1/count,1,count):
        j,_=solve(start+(finish-start)*t,R.from_rotvec(delta*t)*rot,seed)
        for fraction in (.25,.5,.75,1):
            d.ctrl[act]=seed+(j-seed)*fraction
            mj.mj_step(m,d,nstep=13)
        seed=j
    mj.mj_step(m,d,nstep=180)
    mj.mj_forward(m,d)
    return describe(sim,arm)

def add(catalog,sim):
    from embodied.tools import fields,array,ARM
    triple=array(3,{"type":"number"})
    catalog.add("scene_metrology","Simulation ground-truth metrology (right-base/world metres). Shuttle +Z points from cork toward feathers. Tube +Z points from bottom toward mouth, height .240 m, inner radius .040 m. Pads are physical finger centers; local +Z approaches from flange and local Y closes.",fields(arm=ARM),lambda arm: describe(sim,arm))
    catalog.add("cartesian_waypoint","One continuous physical arm move. For point=pads command physical pad center in world metres and fixed XYZ Euler degrees. For point=shuttle or tube already held by the fingers, command its body origin and desired unit +Z vector in world, free twist. Relative transform is measured at command start. Only joint motors move; fingers are operated separately with embodied_grip. Returns metrology.",fields(arm=ARM,point={"enum":["pads","shuttle","tube"]},position_m=triple,orientation=triple),lambda arm,point,position_m,orientation:waypoint(sim,arm,point,position_m,orientation))


    from embodied.observations import observation
    from embodied.geometry import project_top_pixel
    schema,_=catalog.entries['embodied_project']
    def project(frame,pixel,assumed_z_mm):
        if 'ref' in frame and 'episode' in frame:
            frame=observation(catalog.runtime.store,frame['episode'],frame['ref'])
        return project_top_pixel(frame,pixel,assumed_z_mm)
    catalog.entries['embodied_project']=(schema,project)
