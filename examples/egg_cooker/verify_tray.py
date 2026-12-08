import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from embodied.egg_cooker import EggCookerScene


def verify(directory):
    scene = EggCookerScene.from_recording(directory)
    model, data = scene.model, scene.data
    tray, cooker = model.body('tray').id, model.body('cooker').id
    camera_checks = {}
    for role in ('overview', 'cooker_detail', 'panorama'):
        for method in ('rgb', 'capture', 'capture_rgbd'):
            try:
                getattr(scene, method)(role, 'rgb') if method == 'capture' else getattr(scene, method)(role)
            except (KeyError, ValueError):
                camera_checks[f'{method}/{role}'] = True
            else:
                camera_checks[f'{method}/{role}'] = False
    poses = np.load(directory / 'states.npz')
    traj = poses['qpos']
    ia = int(model.joint('tray_joint').qposadr[0])
    ib = int(model.joint('cooker_joint').qposadr[0])
    relative = traj[:, ia:ia+3] - traj[:, ib:ib+3]
    xy = np.linalg.norm(relative[:, :2], axis=1)
    def contacts_at(index):
        data.qpos[:] = traj[index]
        mujoco.mj_forward(model, data)
        pairs = []
        for c in data.contact:
            g, h = map(int, (c.geom1, c.geom2))
            if model.geom_bodyid[h] == tray:
                g, h = h, g
            if model.geom_bodyid[g] == tray and c.dist < .0015:
                pairs.append((model.geom(g).name, model.geom(h).name, int(model.geom_bodyid[h])))
        return pairs
    apart = contacts_at(int(xy.argmax()))
    seated = contacts_at(-1)
    support = sorted({n for _, n, b in seated if b == cooker})
    both = all(any(ear == tab and other.startswith(arm) for ear, other, _ in apart)
               for tab, arm in [('tab1', 'left_pad'), ('tab-1', 'right_pad')])
    results = dict(
        independent_freejoint=bool(tray != cooker and model.body('tray').parentid[0] == 0 and
            int(model.joint('tray_joint').type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)),
        both_ears_in_gripper_contact_at_transfer=both,
        peak_relative_lift_mm=float(1000*(relative[:, 2]-relative[0, 2]).max()),
        peak_horizontal_separation_mm=float(1000*xy.max()),
        peak_base_horizontal_drift_mm=float(1000*np.linalg.norm(traj[:, ib:ib+2]-traj[0, ib:ib+2], axis=1).max()),
        final_horizontal_error_mm=float(1000*xy[-1]),
        final_vertical_change_mm=float(1000*(relative[-1, 2]-relative[0, 2])),
        final_tilt_deg=float(np.rad2deg(np.arccos(np.clip(data.body('tray').xmat[8], -1, 1)))),
        final_support=support,
        final_grippers_clear=not any(n.startswith(('left_', 'right_')) for _, n, _ in seated),
        robot_cameras=list(scene.cameras), rejected_spectator_requests=camera_checks,
    )
    results['tray_cycle_passed'] = bool(results['independent_freejoint'] and both and
        results['peak_relative_lift_mm'] > 50 and xy.max() > .16 and xy[-1] < .007 and
        results['final_tilt_deg'] < 3 and support and results['final_grippers_clear'] and all(camera_checks.values()))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    directory = parser.parse_args().directory
    result = verify(directory)
    (directory / 'tray-verification.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['tray_cycle_passed'] else 1)
