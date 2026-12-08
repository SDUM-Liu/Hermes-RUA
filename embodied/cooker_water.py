"""Gravity-level cup, over-lip flow, ballistic parcels and conservative tray drainage."""
import math

import mujoco
import numpy as np
from scipy.spatial import ConvexHull


def polar_ring(n):
    a=np.arange(n)*2*np.pi/n
    return np.c_[np.cos(a),np.sin(a)]


class Pour:
    lo,hi=.003,.058
    bottom_r,top_r=.018,.024
    seats=np.vstack(([0.,0.],.046*polar_ring(6)))
    def __init__(self, removable_tray=False):
        self.removable_tray=removable_tray
        self.open_pan_ml=self.open_radial_ml_m=self.open_max_radius=0.
        self.open_impacts=[]
        self.cup=55.
        self.pan=self.spill=self.received=self.tray_hits=self.direct=0.
        self.max_flight=0.
        self.air=[]
        self.film=[]  # Each patch retains its own volume until its footprint reaches a hole.
        self.wet_table=[]
        self.last_lip=None
        self.g=np.array([0.,0.,-9.81])
        z=(np.arange(48)+.5)/48
        self.z=self.lo+z*(self.hi-self.lo)
        self.r=self.bottom_r+z*(self.top_r-self.bottom_r)
        self.vol=np.pi*self.r**2*(self.hi-self.lo)/len(z)*1e6
        self.level=self.lo
        self.captured_via_hole=0.
        self.stopped_by_lid=0.

    def below(self,h,nz,s):
        if s<1e-7:
            return float(self.vol[self.z*nz<=h].sum())
        u=np.clip((h-self.z*nz)/(self.r*s),-1,1)
        return float(self.vol@((np.arcsin(u)+np.pi/2+u*np.sqrt(np.maximum(0,1-u*u)))/np.pi))

    def surface(self,cup,rot):
        if cup<=1e-7:return -.1
        nz=rot[2,2];s=np.linalg.norm(rot[2,:2])
        if s<.008 and nz>0:
            # Analytic integral of radius squared along the truncated cone.
            k=(self.top_r-self.bottom_r)/(self.hi-self.lo)
            return self.lo+((self.bottom_r**3+3*k*cup*1e-6/np.pi)**(1/3)-self.bottom_r)/k
        lower=min(self.lo*nz-self.bottom_r*s,self.hi*nz-self.top_r*s)
        upper=max(self.lo*nz+self.bottom_r*s,self.hi*nz+self.top_r*s)
        for _ in range(16):
            mid=(upper+lower)/2
            if self.below(mid,nz,s)<cup:lower=mid
            else:upper=mid
        return (upper+lower)/2

    def emit(self,cup,dt,stamp):
        rot=cup.xmat.reshape(3,3)
        nz=rot[2,2];s=np.linalg.norm(rot[2,:2])
        if s<.02:
            self.last_lip=None
            return
        radial=-rot[2,:2]/s
        lip=cup.xpos+rot@np.r_[self.top_r*radial,self.hi]
        motion=np.zeros(3) if self.last_lip is None else (lip-self.last_lip)/dt
        self.last_lip=lip
        if self.cup<=.001:return
        h=self.hi*nz-self.top_r*s
        excess=self.cup-self.below(h,nz,s)
        if excess<=.002:return
        head=max(0,self.surface(self.cup,rot)-h)
        # Broad-crested weir discharge; the wetted lip widens with overflow depth.
        width=min(.038,2*np.sqrt(2*self.top_r*head))
        flux=.62*(2/3)*width*np.sqrt(2*9.81)*head**1.5
        amount=min(self.cup,excess,flux*dt*1e6)
        if amount<.00005:return
        axis=rot[:,2]
        outward=rot@np.r_[radial,0.]
        direction=outward+axis;direction/=np.linalg.norm(direction)
        velocity=motion+direction*math.sqrt(2*9.81*head)
        radius=np.clip(math.sqrt(flux/(np.pi*max(.15,np.linalg.norm(velocity)))),.00045,.0045)
        self.air.append([lip.copy()+outward*.001,velocity,amount,stamp,radius,False])
        self.cup-=amount

    def step(self,d,dt):
        stamp=d.time
        self.emit(d.body('cup'),dt,stamp)
        if not self.air and not self.film:return
        pot=d.body('cooker');basis=pot.xmat.reshape(3,3)
        tray=d.body('tray') if self.removable_tray else pot
        tray_basis=tray.xmat.reshape(3,3)
        lid=d.body('lid');lid_basis=lid.xmat.reshape(3,3)
        retained=[]
        for pos,vel,ml,born,r,passed in self.air:
            end=pos+vel*dt+.5*self.g*dt*dt
            vel=vel+self.g*dt
            start_local=basis.T@(pos-pot.xpos);local=basis.T@(end-pot.xpos)
            lid_local=lid_basis.T@(end-lid.xpos)
            if 0<lid_local[2]<.095 and (np.linalg.norm(lid_local[:2])/.077)**2+(lid_local[2]/.096)**2<=1:
                self.stopped_by_lid+=ml;self.spill+=ml;self.wet_table.append((end[:2].copy(),ml))
                continue
            ts=tray_basis.T@(pos-tray.xpos);te=tray_basis.T@(end-tray.xpos)
            if not passed and ts[2]>=.054>=te[2]:
                at=ts+(te-ts)*((.054-ts[2])/(te[2]-ts[2]))
                if np.linalg.norm(at[:2])<.078:
                    dist=np.linalg.norm(self.seats-at[:2],axis=1)
                    if np.min(dist)<.0155:
                        passed=True;self.direct+=ml
                    else:
                        self.tray_hits+=ml
                        # Coalescing patches spread as a thin sheet on the tray.
                        for patch in self.film:
                            if np.linalg.norm(patch[0]-at[:2])<.012:
                                patch[0]=(patch[0]*patch[1]+at[:2]*ml)/(patch[1]+ml);patch[1]+=ml;break
                        else:self.film.append([at[:2].copy(),ml])
                        continue
            hit=None
            if start_local[2]>.0315>=local[2]:
                hit=start_local+(local-start_local)*((.0315-start_local[2])/(local[2]-start_local[2]))
            if hit is not None and np.linalg.norm(hit[:2])<.069:
                self.pan+=ml;self.received+=ml
                if passed:self.captured_via_hole+=ml
                else:
                    radius=float(np.linalg.norm(hit[:2]))
                    self.open_pan_ml+=ml;self.open_radial_ml_m+=ml*radius
                    self.open_max_radius=max(self.open_max_radius,radius)
                    self.open_impacts.append([float(stamp),float(hit[0]),float(hit[1]),float(ml)])
                self.max_flight=max(self.max_flight,stamp-born)
            elif end[2]<=-.007:
                self.spill+=ml;self.wet_table.append((end[:2].copy(),ml))
            else:retained.append([end,vel,ml,born,r,passed])
        self.air=retained
        for patch in self.film:
            xy,ml=patch
            radius=math.sqrt(ml*1e-6/(np.pi*.00045))
            dist=np.linalg.norm(self.seats-xy,axis=1);idx=int(np.argmin(dist))
            if dist[idx]-.015<radius:
                flow=min(ml,dt*max(1.,ml*12))
                target=self.seats[idx]+(xy-self.seats[idx])*min(1,.013/max(.001,dist[idx]))
                self.air.append([tray.xpos+tray_basis@np.r_[target,.052],tray_basis@np.array([0.,0.,-.05]),flow,stamp,.0015,True])
                patch[1]-=flow
            elif np.linalg.norm(xy)+radius>.078:
                self.spill+=ml;self.wet_table.append(((tray.xpos+tray_basis@np.r_[xy,0.])[:2],ml));patch[1]=0.
        self.film=[p for p in self.film if p[1]>1e-9]

    def snapshot(self):
        return dict(cup=self.cup,pan=self.pan,air=[[p.tolist(),v.tolist(),ml,t,r,passed] for p,v,ml,t,r,passed in self.air],
                    film=[[p.tolist(),v] for p,v in self.film],spill=self.spill,
                    puddle=(np.average([q for q,v in self.wet_table],axis=0,weights=[v for q,v in self.wet_table]).tolist() if self.wet_table else None))

    def draw(self,renderer,model,data,record=None):
        state=self.snapshot() if record is None else record
        cup=data.body('cup');rot=cup.xmat.reshape(3,3)
        water=model.geom('liquid_volume')
        if state['cup']>.025:
            # Clip the conical vessel by a horizontal free surface and upload this visual-only mesh.
            ring=polar_ring(32)
            bottom=np.c_[ring*self.bottom_r,np.full(32,self.lo)]
            top=np.c_[ring*self.top_r,np.full(32,self.hi)]
            verts=np.vstack([bottom,top]); height=verts@rot[2,:]-self.surface(state['cup'],rot)
            points=list(verts[height<=0])
            for i in range(32):
                for a,b in ((i,(i+1)%32),(32+i,32+(i+1)%32),(i,32+i)):
                    if height[a]*height[b]<0:points.append(verts[a]+(verts[b]-verts[a])*height[a]/(height[a]-height[b]))
            if len(points)>=4:
                points=np.array(points);hull=ConvexHull(points)
                mesh=model.mesh('cup_liquid_mesh')
                verts0=int(mesh.vertadr[0]);faces0=int(mesh.faceadr[0]);norm0=int(model.mesh_normaladr[mesh.id]);nf=int(mesh.facenum[0])
                geom=data.geom('liquid_volume');basis=geom.xmat.reshape(3,3)
                model.mesh_vert[verts0:verts0+len(points)]=(points@rot.T+cup.xpos-geom.xpos)@basis
                faces=hull.simplices.copy();norm=hull.equations[:,:3]
                inward=(np.cross(points[faces[:,1]]-points[faces[:,0]],points[faces[:,2]]-points[faces[:,0]])*norm).sum(axis=1)<0
                faces[inward]=faces[inward][:,[0,2,1]]
                model.mesh_face[faces0:faces0+nf]=0
                model.mesh_face[faces0:faces0+len(faces)]=faces
                model.mesh_normal[norm0:norm0+len(norm)]=norm@rot.T@basis
                model.mesh_facenormal[faces0:faces0+len(norm)]=np.arange(len(norm))[:,None]
                mujoco.mjr_uploadMesh(model,renderer._mjr_context,mesh.id)
        scene=renderer.scene
        def add(kind,size,pos,alpha):
            if scene.ngeom>=scene.maxgeom:return None
            g=scene.geoms[scene.ngeom];scene.ngeom+=1
            mujoco.mjv_initGeom(g,kind,np.array(size),np.array(pos),np.eye(3).ravel(),np.array([.45,.74,.82,alpha],np.float32))
            g.specular=.85;g.shininess=.8;return g
        # Connect only uninterrupted discharge, in emission order. An accelerating
        # jet narrows downstream as its cross-section carries the same flux.
        runs=[]
        for parcel in sorted(state['air'],key=lambda item:-item[3]):
            pos,vel,volume,born,radius,draining=parcel
            if draining:
                add(mujoco.mjtGeom.mjGEOM_SPHERE,[radius]*3,pos,.50)
                continue
            if not runs or runs[-1][-1][3]-born>.024 or np.linalg.norm(np.subtract(runs[-1][-1][0],pos))>.028:
                runs.append([])
            runs[-1].append(parcel)
        longest=max(runs,key=len,default=[])
        for run in runs:
            if run is not longest or len(run)<2:
                for pos,vel,volume,born,radius,draining in run:
                    add(mujoco.mjtGeom.mjGEOM_SPHERE,[radius]*3,pos,.55)
                continue
            centers=[np.asarray(row[0]) for row in run[:47]]
            intervals=np.maximum(.001,-np.diff([row[3] for row in run]))
            radii=[np.clip(math.sqrt(row[2]*1e-6/(intervals[min(i,len(intervals)-1)]*np.pi*
                                 max(.18,np.linalg.norm(row[1])))),.00045,.0045) for i,row in enumerate(run[:47])]
            tilt=np.linalg.norm(rot[2,:2])
            if tilt>.02 and abs(data.time-run[0][3])<.023:
                lip=cup.xpos+rot@np.r_[-self.top_r*rot[2,:2]/tilt,self.hi]
                if .0001<np.linalg.norm(lip-centers[0])<.025:
                    centers.insert(0,lip);radii.insert(0,radii[0])
            if (self.removable_tray and len(centers)<48 and
                np.linalg.norm(data.body('tray').xpos[:2]-data.body('cooker').xpos[:2])>.145 and
                np.linalg.norm(data.body('lid').xpos[:2]-data.body('cooker').xpos[:2])>.145):
                pot=data.body('cooker');basis=pot.xmat.reshape(3,3)
                local=basis.T@(centers[-1]-pot.xpos)
                vel=basis.T@run[-1][1]
                gap=local[2]-(.0315+state['pan']*1e-6/(np.pi*.067**2))
                if gap>0 and vel[2]<0:
                    arrival=(vel[2]+math.sqrt(vel[2]**2+19.62*gap))/9.81
                    dest=local+vel*arrival+(basis.T@self.g)*(.5*arrival**2)
                    if arrival<=intervals[-1] and np.linalg.norm(dest[:2])<.067:
                        centers.append(pot.xpos+basis@dest);radii.append(radii[-1])
            tangent=np.gradient(np.asarray(centers),axis=0)
            tangent/=np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-10)
            ref=np.eye(3)[np.argmin(np.max(abs(tangent),axis=0))]
            across=np.cross(tangent,ref)
            across/=np.maximum(np.linalg.norm(across,axis=1,keepdims=True),1e-10)
            ring=polar_ring(12)
            normals=across[:,None]*ring[None,:,0,None]+np.cross(tangent,across)[:,None]*ring[None,:,1,None]
            vertices=np.asarray(centers)[:,None]+normals*np.asarray(radii)[:,None,None]
            mesh=model.mesh('jet_mesh')
            v0=int(mesh.vertadr[0]);f0=int(mesh.faceadr[0]);n0=int(model.mesh_normaladr[mesh.id])
            geom=data.geom('water_jet');basis=geom.xmat.reshape(3,3)
            count=len(centers)*12
            model.mesh_vert[v0:v0+count]=(vertices.reshape(-1,3)-geom.xpos)@basis
            model.mesh_normal[n0:n0+count]=normals.reshape(-1,3)@basis
            i=np.arange(count-12);j=i//12*12+(i+1)%12
            faces=np.stack((i,j,i+12,j,j+12,i+12),axis=1).reshape(-1,3)
            model.mesh_face[f0:f0+int(mesh.facenum[0])]=0
            model.mesh_face[f0:f0+len(faces)]=faces
            model.mesh_facenormal[f0:f0+len(faces)]=faces
            mujoco.mjr_uploadMesh(model,renderer._mjr_context,mesh.id)
            jet=add(mujoco.mjtGeom.mjGEOM_MESH,model.geom('water_jet').size,geom.xpos,.58)
            if jet is not None:
                # mjv uses adjacent display lists for the mesh and its convex hull.
                jet.dataid=2*mesh.id;jet.mat[:]=basis
        pot=data.body('tray' if self.removable_tray else 'cooker')
        for xy,ml in state['film']:
            radius=math.sqrt(ml*1e-6/(np.pi*.00045))
            add(mujoco.mjtGeom.mjGEOM_ELLIPSOID,[radius,radius,.0006],pot.xpos+pot.xmat.reshape(3,3)@np.r_[xy,.0545],.56)
        if state['puddle']:
            radius=math.sqrt(state['spill']*1e-6/(np.pi*.0006))
            add(mujoco.mjtGeom.mjGEOM_ELLIPSOID,[radius,radius,.0005],[*state['puddle'],-.0074],.47)
