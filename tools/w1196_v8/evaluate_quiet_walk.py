"""Score every saved quiet-walk checkpoint against the original walk and a verified stand."""
import argparse
import contextlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from evaluate_stand_pose import Replay, export, lateral_foot_distances_cm, write_result

COMMANDS = {'forward_03': (.3, 0, 0), 'forward_05': (.5, 0, 0), 'reverse': (-.3, 0, 0),
            'left': (0, .3, 0), 'right': (0, -.3, 0), 'yaw_left': (0, 0, 1), 'yaw_right': (0, 0, -1)}


def complete_swings(force, clearance):
    swing = force < 5.
    edges = np.flatnonzero(swing[1:] != swing[:-1]) + 1
    return [float(clearance[a:b].max()) for a, b in zip(edges[:-1], edges[1:]) if swing[a] and b - a >= 2]


def evaluate(package, *, replay=None):
    robot = Replay(package) if replay is None else replay
    geom = np.array([[robot.model.geom(f'{side}_sole_{i}').id for i in range(1, 7)]
                     for side in ('left', 'right')])
    sizes = robot.model.geom_size[geom]
    joints = [f'joint_{side}{i}' for side in 'LR' for i in range(1, 7)]
    order = [robot.dep['joint_names'].index(j) for j in joints]
    tests = {}
    for name, cmd in COMMANDS.items():
        robot.command[:] = 0.
        robot.reset()
        # Forward 0.5 gets up to 16 s of travel to cross the 5 m line.
        stop = 950 if name == 'forward_05' else 450
        geometry = []
        crossing = None
        for i in range(stop + 300):
            if i == 150:
                start = robot.data.xpos[robot.base, :2].copy()
                rot = robot.data.xmat[robot.base].reshape(3, 3)
                heading = np.arctan2(rot[1, 0], rot[0, 0])
                forward = np.array([np.cos(heading), np.sin(heading)])
                left = np.array([-forward[1], forward[0]])
            robot.command[:] = cmd if 150 <= i < stop else (0, 0, 0)
            robot.step()
            if robot.fallen:
                break
            if 290 <= i < 440:
                lowest = (robot.data.geom_xpos[geom, 2] - abs(robot.data.geom_xmat[geom, 8])*sizes[..., 1]
                          - sizes[..., 0]).min(axis=1)
                geometry.append([*lateral_foot_distances_cm(robot, geom), *lowest*100])
            if name == 'forward_05' and 150 <= i < stop and crossing is None:
                displacement = robot.data.xpos[robot.base, :2] - start
                if displacement @ forward >= 5.:
                    rot = robot.data.xmat[robot.base].reshape(3, 3)
                    yaw = np.arctan2(rot[1, 0], rot[0, 0]) - heading
                    crossing = dict(lateral_m=float(displacement @ left),
                                    yaw_deg=float(np.rad2deg(np.arctan2(np.sin(yaw), np.cos(yaw)))),
                                    time_s=(i-149)*robot.policy.step_dt)
        result = {'fell': bool(robot.fallen)}
        tests[name] = result
        if robot.fallen:
            continue
        rows = np.array(robot.rows)
        walk = rows[290:440]
        feet = np.array(geometry)
        peaks = [complete_swings(walk[:, k], feet[:, 2+j]) for j, k in enumerate((-3, -4))]
        rest = rows[stop+120:stop+270]
        angles = np.rad2deg(walk[:, 23:35][:, order])
        # Angles are already in L1..L6, R1..R6 order; Replay logs foot forces R, L.
        stance_knees = [angles[walk[:, force] > 5., knee] for force, knee in ((-3, 3), (-4, 9))]
        result.update(velocity=walk[:, 4:7].mean(axis=0).tolist(),
                      rom_deg=np.ptp(np.percentile(angles, [10, 90], axis=0), axis=0).tolist(),
                      mean_deg=angles.mean(axis=0).tolist(),
                      stance_knee_mean_deg_LR=[float(x.mean()) if x.size else None for x in stance_knees],
                      stance_samples_LR=[int(x.size) for x in stance_knees],
                      swing_height_cm=[float(np.median(v)) if v else None for v in peaks],
                      complete_swings=[len(v) for v in peaks],
                      width_cm=float(np.median(feet[:, 0])), edge_p10_cm=float(np.percentile(feet[:, 1], 10)),
                      stand_pose_deg=float(np.sqrt(np.mean(np.rad2deg(rest[:, 23:35]-robot.policy.default_real)**2))),
                      stand_both=float(np.mean(np.all(rest[:, -4:-2] > 5., axis=1))),
                      stand_path_m=float(np.linalg.norm(np.diff(rest[:, 7:9],axis=0),axis=1).sum()),
                      stand_joint_rms_rad_s=float(np.sqrt(np.mean(rest[:, 35:47]**2))))
        if name == 'forward_05':
            result['five_meters'] = crossing
    return dict(joints=joints, tests=tests)


def grade(candidate, walk, stand):
    failures = []
    for cmd, t in candidate['tests'].items():
        w, s = walk['tests'][cmd], stand['tests'][cmd]
        if t['fell'] or min(t['complete_swings']) < 2:
            failures.append([cmd, 'fall_or_missing_swings'])
            continue
        axis = int(np.argmax(np.abs(COMMANDS[cmd])))
        def diff(key):
            return np.abs(np.asarray(t[key])-np.asarray(w[key]))
        checks = {'commanded_axis_speed': diff('velocity')[axis] <= (.15 if axis==2 else .06),
                  '12_joint_rom_mean': diff('rom_deg').mean() <= 3., '12_joint_pose_mean': diff('mean_deg').mean() <= 3.,
                  'knee_rom_each': diff('rom_deg')[[3, 9]].max() <= 6., 'lift_each': diff('swing_height_cm').max() <= 1.,
                  'width_and_edge': max(diff('width_cm'), diff('edge_p10_cm')) <= 2.,
                  'stand_pose': t['stand_pose_deg'] <= max(2.,s['stand_pose_deg']+.5),
                  'two_feet': t['stand_both'] >= .95, 'stand_path': t['stand_path_m'] <= max(.02,s['stand_path_m']+.01),
                  'joint_quiet': t['stand_joint_rms_rad_s'] <= max(.15,s['stand_joint_rms_rad_s']+.05)}
        if cmd == 'forward_05':
            a,b=t['five_meters'],w['five_meters']
            checks['straight_5m'] = (a is not None and b is not None and abs(a['lateral_m'])<=abs(b['lateral_m'])+.10
                                     and abs(a['yaw_deg'])<=abs(b['yaw_deg'])+3.)
        failures.extend([cmd,k] for k,v in checks.items() if not v)
    return dict(passed=not failures, failed_items=failures)


def forward_braking_metrics(result):
    forward = result['tests']['forward_05']
    knee = forward.get('stance_knee_mean_deg_LR')
    metrics = dict(cruise_fell=forward['fell'], stance_knee_mean_deg_LR=knee,
                   stance_samples_LR=forward.get('stance_samples_LR'),
                   cruise_speed_mps=None if forward['fell'] else forward['velocity'][0])
    # Use fixed command durations even when the 5 m line is crossed early.
    for case in ('fwd_short', 'fwd_5m'):
        trials = [result['transitions'][f'{case}_{phase}'] for phase in (0,10,20)]
        complete = all(not trial['fell'] for trial in trials)
        metrics[case] = dict(fell_by_phase=[t['fell'] for t in trials],
            brake_max_distance_cm_by_phase=[t.get('brake_max_distance_cm') for t in trials],
            mean_brake_max_distance_cm=float(np.mean([t['brake_max_distance_cm'] for t in trials])) if complete else None,
            mean_pre_release_speed_mps=float(np.mean([t['pre_release_mean_vx'] for t in trials])) if complete else None)
    return metrics


def compare_short_pulse(result, old, reference):
    new = forward_braking_metrics(result)
    changes = {}
    for label, other in [('old_six_direction_same_iteration',old['metrics']),
                         ('original_75000',forward_braking_metrics(reference))]:
        old_knee, new_knee = other['stance_knee_mean_deg_LR'], new['stance_knee_mean_deg_LR']
        delta = dict(stance_knee_mean_deg_LR=None)
        if old_knee and new_knee:
            delta['stance_knee_mean_deg_LR'] = [a-b if a is not None and b is not None else None
                                               for a,b in zip(new_knee,old_knee)]
        for case in ('fwd_short','fwd_5m'):
            for metric in ('mean_brake_max_distance_cm','mean_pre_release_speed_mps'):
                a,b = new[case][metric],other[case][metric]
                delta[f'{case}_{metric}'] = a-b if a is not None and b is not None else None
        changes[label] = delta
    return dict(current=new,old_same_iteration=old,
                original_75000_checkpoint_sha256=reference['checkpoint_sha256'],delta_current_minus_reference=changes)


def watch(report, walking_package, standing_package, transitions=False, six_directions=False, matched_baseline=None, cruise_first=False):
    launch=json.loads((report/'launch.json').read_text())
    out=report/'comparisons'
    out.mkdir(exist_ok=True)
    historical = json.loads(matched_baseline.read_text())['points'] if matched_baseline else {}
    if matched_baseline and (not transitions or set(historical) != {'75500','76000'}):
        raise ValueError('Matched knee and braking comparison requires transition trials and both prior checkpoints.')
    if cruise_first:
        if not six_directions:
            raise ValueError('Cruise-first evaluation requires --six-directions.')
        from cruise_screen import long_cruise, screen
    def score(pkg):
        with open(os.devnull,'w') as quiet, contextlib.redirect_stdout(quiet):
            result=evaluate(pkg)
            if cruise_first:
                result['cruise_30s']=long_cruise(pkg)
            if transitions:
                from transition_eval import evaluate_transitions
                result["transitions"]=evaluate_transitions(pkg, six_directions=six_directions)
        result['checkpoint_sha256']=json.loads((pkg/'manifest.json').read_text())['checkpoint_sha256']
        return result
    refs=[]
    for package,n in ((walking_package,75000),(standing_package,76600)):
        dest=out/f'reference_{n}.json'
        stored=json.loads(dest.read_text()) if dest.is_file() else None
        if (stored is None or (cruise_first and 'cruise_30s' not in stored) or
            (matched_baseline and 'stance_knee_mean_deg_LR' not in stored['tests']['forward_05'])):
            result=score(package)
            assert all(not t['fell'] and min(t['complete_swings'])>=2 for t in result['tests'].values())
            assert result['tests']['forward_05']['five_meters'] is not None
            write_result(dest,result)
        refs.append(json.loads(dest.read_text()))
    record=[]
    for n in range(75100,launch['target_checkpoint']+1,100):
        dest=out/f'model_{n}.json'
        saved=json.loads(dest.read_text()) if dest.is_file() else None
        point=historical.get(str(n))
        needs_stance = (point and saved and not saved['tests']['forward_05']['fell'] and
                        'stance_knee_mean_deg_LR' not in saved['tests']['forward_05'])
        if saved is None or needs_stance or (cruise_first and 'cruise_screen' not in saved):
            ckpt=Path(launch['run'])/f'model_{n}.pt'
            while not ckpt.exists():
                proc=Path('/proc',str(launch['pid']))
                if (not (proc/'cmdline').is_file() or not (proc/'cmdline').read_bytes() or
                    (proc/'stat').read_text().rsplit(') ',1)[1].split()[19]!=launch['start_ticks']):
                    raise RuntimeError(f'Trainer exited before {ckpt.name}')
                time.sleep(8)
            with tempfile.TemporaryDirectory() as tmp:
                package=Path(tmp)/'exported_package'
                for attempt in range(5):
                    try:
                        with open(os.devnull,'w') as sink, contextlib.redirect_stdout(sink):
                            export(ckpt,package)
                        break
                    except (RuntimeError,EOFError,OSError):
                        if attempt==4:raise
                        import shutil
                        shutil.rmtree(package,ignore_errors=True)
                        time.sleep(3)
                result=score(package)
                if cruise_first:
                    result['cruise_screen']=screen(package,standing_package,result,*refs)
            result['selection']=grade(result,*refs)
            if transitions:
                from transition_eval import failures
                failed=failures(result['transitions'],refs[0]['transitions'],refs[1]['transitions'])
                if cruise_first:
                    failed.extend(result['cruise_screen']['failures'])
                result['selection']['failed_items'].extend(failed)
                result['selection']['passed']=not result['selection']['failed_items']
            saved=result
            if point:
                saved['matched_knee_and_braking']=compare_short_pulse(saved,point,refs[0])
            write_result(dest,saved)
        elif point and 'matched_knee_and_braking' not in saved:
            saved['matched_knee_and_braking']=compare_short_pulse(saved,point,refs[0])
            write_result(dest,saved)
        selection=saved['selection']
        record.append(dict(iteration=n,**selection))
        write_result(report/'selection.json',dict(last=n,passed=[x['iteration'] for x in record if x['passed']],checks=record))
        print(n,'pass' if selection['passed'] else selection['failed_items'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for name in ('report','walking-package','standing-package'):parser.add_argument('--'+name,required=True,type=Path)
    parser.add_argument('--transitions',action='store_true')
    parser.add_argument('--six-directions', action='store_true')
    parser.add_argument('--cruise-first', action='store_true', help='Screen 30 s cruise against 75000 before comparing speed-matched braking to 76600')
    parser.add_argument('--matched-baseline', type=Path, help='Old six-direction knee and braking metrics at 75500 and 76000')
    args=parser.parse_args()
    torch.set_num_threads(1)
    watch(args.report,args.walking_package,args.standing_package,args.transitions or args.six_directions,
          args.six_directions,args.matched_baseline,args.cruise_first)
