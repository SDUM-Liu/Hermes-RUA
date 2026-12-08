"""Independent final geometry, retained contacts, switch, and water-balance checks."""
import json
from pathlib import Path

import mujoco
import numpy as np
from embodied.egg_cooker import EggCookerScene


def verify(path):
    path=Path(path)
    simulation=EggCookerScene()
    model,data=simulation.model,simulation.data
    with np.load(path/'states.npz') as archive:
        data.qpos[:]=archive['qpos'][-1]
        key_trace=archive['qpos'][:,int(model.joint('switch_travel').qposadr[0])]
        elapsed=float(archive['time'][-1])
    mujoco.mj_forward(model,data)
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
    egg_xy=data.body('egg').xpos[:2]-pot[:2]
    angle=np.arange(6)*np.pi/3
    seats=np.vstack([[0,0],.046*np.c_[np.cos(angle),np.sin(angle)]])
    seat=int(np.argmin(np.linalg.norm(seats-egg_xy,axis=1)))
    lid_radial=float(np.linalg.norm(lid_delta[:2])*1000)
    lid_angle=float(np.rad2deg(np.arccos(np.clip(data.body('lid').xmat[8],-1,1))))
    egg_radial=float(np.linalg.norm(egg_xy-seats[seat])*1000)
    egg_contacts=contacts('egg_shell_geom',f'seat{seat}_')
    lid_contacts=contacts('cover_section_0',('lid_ledge','rim_support','tray_tile'))
    ledger_error=abs(55-sum(result[k] for k in ('pan_ml','cup_ml','evaporated_ml','spilled_ml')))
    switch=[e for e in events if e.get('event')=='switch_closed_by_finger']
    cutoff=[e for e in events if e.get('event')=='automatic_dry_cutoff']
    checks=dict(egg_in_seat=bool(egg_contacts and egg_radial<12),
                cover_on_seat=bool(lid_contacts and lid_radial<7 and lid_angle<6 and abs(lid_delta[2]-.055)<.004),
                free_of_grippers=not (contacts('egg_shell_geom',('left_','right_')) or contacts('lid_knob',('left_','right_'))),
                switch_then_auto_off=bool(switch and cutoff and cutoff[-1]['time']>switch[0]['time'] and not result['power']),
                heat_cycle=bool(result['covered_steam_s']>=180 and result['egg_core_model_c']>=80),
                water_accounted=bool(ledger_error<.001 and result['evaporated_ml']>0))
    return dict(success=all(checks.values()),checks=checks,seat_index=seat,egg_offset_mm=egg_radial,
                lid_offset_mm=lid_radial,lid_tilt_deg=lid_angle,egg_contacts=egg_contacts,
                lid_contacts=lid_contacts,water_balance_error_ml=ledger_error,simulation_sample_end_s=elapsed,
                sampled_max_key_travel_mm=float(max(key_trace)*1000),cycle=result)


if __name__=='__main__':
    import sys
    p=Path(sys.argv[1]);verdict=verify(p)
    (p/'verification.json').write_text(json.dumps(verdict,indent=2))
    print(json.dumps(verdict['checks']),verdict['success'])
    raise SystemExit(0 if verdict['success'] else 1)
