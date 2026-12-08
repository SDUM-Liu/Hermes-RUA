"""Independent final geometry, retained contacts, switch, and water-balance checks."""
import json
import gzip
from pathlib import Path

import mujoco
import numpy as np
from embodied.egg_cooker import EggCookerScene


def verify(path):
    path=Path(path)
    simulation=EggCookerScene.from_recording(path)
    removable=simulation.fluid.removable_tray
    model,data=simulation.model,simulation.data
    with np.load(path/'states.npz') as archive:
        trajectory=archive['qpos']
        sample_times=archive['time']
        recorded_version=str(archive['mujoco_version']) if 'mujoco_version' in archive else None
        dynamic=trajectory.shape[1]==model.nq
        if not dynamic:
            base=int(model.joint('cooker_joint').qposadr[0])
            trajectory=np.column_stack((trajectory[:,:base],
                                        np.tile(model.qpos0[base:base+7],(len(trajectory),1)),
                                        trajectory[:,base:]))
        data.qpos[:]=trajectory[-1]
        key_trace=trajectory[:,int(model.joint('switch_travel').qposadr[0])]
        elapsed=float(archive['time'][-1])
    mujoco.mj_forward(model,data)
    replay={'recorded_engine':recorded_version,'verification_engine':mujoco.__version__,'settle_s':0.}
    if recorded_version is not None and recorded_version!=mujoco.__version__:
        # Different collision margins/solvers can place the recorded surfaces outside
        # native contact range. Measure the rest pose again under the replay engine.
        bodies=[model.body(name).id for name in ('egg','lid','cooker')]
        initial_pos=data.xpos[bodies].copy()
        initial_quat=data.xquat[bodies].copy()
        replay['initial_contact_count']=data.ncon
        data.qvel[:]=0.
        data.ctrl[:]=data.qpos[model.jnt_qposadr[model.actuator_trnid[:,0]]]
        settle_steps=round(.08/model.opt.timestep)
        mujoco.mj_step(model,data,nstep=settle_steps)
        mujoco.mj_forward(model,data)
        replay['settle_s']=settle_steps*model.opt.timestep
        replay['max_settle_shift_mm']=float(np.max(np.linalg.norm(data.xpos[bodies]-initial_pos,axis=1))*1000)
        cos_half=np.abs(np.sum(initial_quat*data.xquat[bodies],axis=1))
        replay['max_settle_angle_deg']=float(np.rad2deg(2*np.arccos(np.clip(cos_half,0,1))).max())
    result=json.loads((path/'score.json').read_text())
    events=json.loads((path/'events.json').read_text())
    pairs={(model.geom(c.geom1).name or '',model.geom(c.geom2).name or '')
           for c in data.contact if c.dist<.0015}
    def contacts(prefix_a,prefix_b):
        return sorted(f'{a} / {b}' for a,b in pairs
                      if (a.startswith(prefix_a) and b.startswith(prefix_b)) or
                         (b.startswith(prefix_a) and a.startswith(prefix_b)))
    pot=data.body('cooker').xpos
    lid_delta=data.body('lid').xpos-pot
    support=data.body('tray' if removable else 'cooker')
    egg_xy=(support.xmat.reshape(3,3).T@(data.body('egg').xpos-support.xpos))[:2]
    angle=np.arange(6)*np.pi/3
    seats=np.vstack([[0,0],.046*np.c_[np.cos(angle),np.sin(angle)]])
    seat=int(np.argmin(np.linalg.norm(seats-egg_xy,axis=1)))
    lid_radial=float(np.linalg.norm(lid_delta[:2])*1000)
    lid_angle=float(np.rad2deg(np.arccos(np.clip(data.body('lid').xmat[8],-1,1))))
    egg_radial=float(np.linalg.norm(egg_xy-seats[seat])*1000)
    egg_contacts=contacts('egg_shell_geom',f'seat{seat}_')
    lid_contacts=contacts('cover_section_0',('lid_ledge','rim_support','tray_tile'))
    ledger_error=abs(55-sum(result.get(k,0) for k in
                           ('pan_ml','cup_ml','evaporated_ml','spilled_ml','tray_retained_ml','airborne_ml')))
    switch=[e for e in events if e.get('event')=='switch_closed_by_finger']
    cutoff=[e for e in events if e.get('event')=='automatic_dry_cutoff']
    checks=dict(egg_in_seat=bool(egg_contacts and egg_radial<12),
                cover_on_seat=bool(lid_contacts and lid_radial<7 and lid_angle<6 and abs(lid_delta[2]-.055)<.004),
                free_of_grippers=not (contacts('egg_shell_geom',('left_','right_')) or contacts('lid_knob',('left_','right_'))),
                switch_then_auto_off=bool(switch and cutoff and cutoff[-1]['time']>switch[0]['time'] and not result['power']),
                heat_cycle=bool(result['covered_steam_s']>=180 and result['egg_core_model_c']>=80),
                water_accounted=bool(ledger_error<.001 and result['evaporated_ml']>0))
    evidence={}
    if replay['settle_s']:
        checks['rest_pose_stable_across_engines']=replay['max_settle_shift_mm']<2 and replay['max_settle_angle_deg']<2
    if dynamic:
        addr=int(model.joint('cooker_joint').qposadr[0]);cover=int(model.joint('lid_joint').qposadr[0])
        delta=trajectory[:,cover:cover+3]-trajectory[:,addr:addr+3]
        centered=np.linalg.norm(delta[:,:2],axis=1)<.007
        landed=centered & (abs(delta[:,2]-.055)<.004)
        with gzip.open(path/'fluid.json.gz','rt',encoding='utf8') as fp:
            flow=json.load(fp)
        assert len(flow)==len(trajectory)
        flying=np.array([sum(p[2] for p in f['air']) for f in flow])
        balances=[abs(55-f['cup']-f['pan']-f['spill']-f['evaporated']-air-sum(v for _,v in f['film']))
                  for f,air in zip(flow,flying)]
        checks['lid_closed_open_and_reseated']=bool(landed[0] and landed[-1] and
            np.any((np.linalg.norm(delta[:,:2],axis=1)>.10)&(flying>.1)))
        checks['water_in_flight_and_conserved']=bool(flying.max()>.1 and max(balances)<.001)
        if removable:
            tray=int(model.joint('tray_joint').qposadr[0])
            separation=np.linalg.norm(trajectory[:,tray:tray+2]-trajectory[:,addr:addr+2],axis=1)
            checks['tray_removed_during_discharge']=bool(np.all(separation[flying>0]>.145) and np.any(flying>0))
            checks['tray_reseated']=bool(separation[0]<.007 and separation[-1]<.007 and
                data.body('tray').xmat[8]>.995 and contacts(('seat','tray_tile','tray_guide'),('tray_shelf','bowl_section','lid_ledge')))
            impacts=np.asarray(json.loads((path/'pan-impacts.json').read_text())['impacts'],dtype=float).reshape(-1,4)
            radius=np.linalg.norm(impacts[:,1:3],axis=1)
            received=float(impacts[:,3].sum())
            central=float(impacts[radius<.035,3].sum())
            checks['centered_direct_pour']=bool(received>25 and central>=.98*received and
                result['tray_impact_ml']==0 and max(f['spill'] for f in flow)<.001 and
                abs(received-result['evaporated_ml']-result['pan_ml'])<.001)
            evidence.update(direct_received_ml=received,within_35mm_ml=central,
                            min_tray_clearance_center_mm=float(separation[flying>0].min()*1000) if np.any(flying>0) else None)
        force=0.;right_key=False
        if (path/'key-contact.npz').is_file():
            with np.load(path/'key-contact.npz') as key:
                if 'qpos' in key:
                    for name in ('qpos','qvel','act','ctrl','qfrc_applied','xfrc_applied','qacc_warmstart'):
                        getattr(data,name)[:]=key[name]
                    data.time=float(key['time'])
                else:
                    mujoco.mj_setState(model,data,key['state'],mujoco.mjtState.mjSTATE_INTEGRATION)
            mujoco.mj_forward(model,data)
            for i,c in enumerate(data.contact):
                for u,v in ((c.geom1,c.geom2),(c.geom2,c.geom1)):
                    finger=model.geom(u).name or ''
                    reaction=np.zeros(6)
                    mujoco.mj_contactForce(model,data,i,reaction)
                    if model.geom(v).name=='orange_key' and finger.startswith(('right_link7','right_link8','right_pad')):
                        right_key|=reaction[0]>.01
                    if model.geom_bodyid[v]==model.body('cooker').id and finger.startswith(('left_link7','left_link8','left_pad')):
                        force+=reaction[0]
        checks['simultaneous_opposed_hands']=bool(right_key and force>.01)
        evidence.update(reconstructed_left_normal_force_n=float(force),peak_airborne_ml=float(max(flying)),
                        max_sample_water_balance_error_ml=float(max(balances)))
    layout_path=path/'scene-layout.json'
    layout=json.loads(layout_path.read_text()) if layout_path.exists() else {}
    if layout.get('panel_towards_right') and not layout.get('tray_rest'):
        audit=json.loads((path/'motion-audit.json').read_text())
        rows=audit['skills']
        samples=sum(row['steps'] for row in rows)
        elapsed_native=result['simulated_clock_s']-rows[0]['start_s']
        checks['all_native_steps_measured']=abs(samples*audit['physics_step_s']-elapsed_native)<1e-6
        checks['moving_arms_above_table']=all(row['min_gap_mm']>0 for row in rows)
        checks['no_tray_stand']=bool(audit['trivet_absent'] and
            mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,'tray_rest')<0)
        hold=[row for row in rows if row['skill'] in ('pick_cup','pour','put_cup')]
        checks['right_hand_alone_holds_tray']=bool([r['skill'] for r in hold]==['pick_cup','pour','put_cup']
            and all(r['min_right_finger_force_n']>0 and not r['lost_ear_contact_steps'] and
                    not r['other_support_steps'] and not r['unsupported_steps'] for r in hold))
        # Recompute clearance from archived poses on the verification engine.
        from examples.egg_cooker.motion_audit import MotionAudit
        geometry=MotionAudit(simulation)
        for timestamp, q in zip(sample_times,trajectory):
            data.time=timestamp
            data.qpos[:]=q
            mujoco.mj_kinematics(model,data)
            geometry.sample()
        frame_min=geometry.report()['min_gap_mm']
        checks['saved_poses_above_table']=bool(frame_min>0)
        evidence['replayed_frame_clearance_mm']=frame_min
        evidence.update(measured_native_steps=samples,minimum_clearance_mm=audit['min_gap_mm'],
                        lineup_clearance_mm=min(r['min_gap_mm'] for r in rows if r['skill']=='lineup'),
                        exclusive_hold_seconds=sum(r['steps'] for r in hold)*audit['physics_step_s'])
    return dict(success=all(checks.values()),checks=checks,physics_replay=replay,seat_index=seat,egg_offset_mm=egg_radial,
                lid_offset_mm=lid_radial,lid_tilt_deg=lid_angle,egg_contacts=egg_contacts,
                lid_contacts=lid_contacts,water_balance_error_ml=ledger_error,simulation_sample_end_s=elapsed,
                sampled_max_key_travel_mm=float(max(key_trace)*1000),cycle=result,**evidence)


if __name__=='__main__':
    import sys
    p=Path(sys.argv[1]);verdict=verify(p)
    (p/'verification.json').write_text(json.dumps(verdict,indent=2))
    print(json.dumps(verdict['checks']),verdict['success'])
    raise SystemExit(0 if verdict['success'] else 1)
