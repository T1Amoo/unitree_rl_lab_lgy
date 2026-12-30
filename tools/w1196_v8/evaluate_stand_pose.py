"""Compare V8 walking and settled standing in nominal MuJoCo, away from the training GPU."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/w1196'))
from export_policy import export
from sim2sim import Replay


def lateral_foot_distances_cm(robot, sole_geoms):
    """Signed link spacing along body y and capsule edge gap along horizontal lateral y."""
    rotation = robot.data.xmat[robot.base].reshape(3, 3)
    lateral = np.array([-rotation[1, 0], rotation[0, 0], 0.])
    lateral /= np.linalg.norm(lateral)
    centers = robot.data.geom_xpos[sole_geoms] @ lateral
    axes = robot.data.geom_xmat[sole_geoms].reshape(2, 6, 3, 3)[..., 2]
    sizes = robot.model.geom_size[sole_geoms]
    extents = sizes[..., 0] + sizes[..., 1] * np.abs(axes @ lateral)
    gap = (centers[0] - extents[0]).min() - (centers[1] + extents[1]).max()
    right, left = robot.feet
    width = (robot.data.xpos[left] - robot.data.xpos[right]) @ rotation[:, 1]
    return 100 * width, 100 * gap


def evaluate(package):
    trials = {}
    for label, command in (('forward_03', [.3, 0, 0]), ('forward_05', [.5, 0, 0]),
                           ('reverse', [-.3, 0, 0]), ('left', [0, .3, 0]), ('right', [0, -.3, 0]),
                           ('yaw_left', [0, 0, 1.]), ('yaw_right', [0, 0, -1.])):
        robot = Replay(package)
        knees = [robot.dep['joint_names'].index('joint_'+s+'4') for s in 'LR']
        sole_geoms = np.array([[robot.model.geom(f'{side}_sole_{i}').id for i in range(1, 7)]
                               for side in ('left', 'right')])
        foot_samples = []
        for step in range(750):
            robot.command[:] = command if 150 <= step < 450 else [0., 0., 0.]
            robot.step()
            if 290 <= step < 440:
                foot_samples.append(lateral_foot_distances_cm(robot, sole_geoms))
            if robot.fallen:
                break
        a = np.array(robot.rows)
        result = {'fell': bool(robot.fallen), 'elapsed_s': float(a[-1, 0])}
        # Each measured interval spans five full nominal gait cycles at 50 Hz.
        walk, stop = a[290:440], a[570:720]
        if len(walk) == 150:
            knee = np.degrees(walk[:, 23:35][:, knees])
            amp = np.percentile(knee, 90, axis=0) - np.percentile(knee, 10, axis=0)
            width, gap = np.asarray(foot_samples).T
            result['movement'] = dict(foot_link_width_median_cm=float(np.median(width)),
                 sole_projected_gap_median_cm=float(np.median(gap)),
                 sole_projected_gap_p10_cm=float(np.percentile(gap, 10)),
                 velocity_xy_yaw=walk[:, 4:7].mean(0).tolist(),
                 xy_yaw_rmse=np.sqrt(((walk[:, 4:7]-np.asarray(command))**2).mean(0)).tolist(),
                 inclination_rms_deg=float(np.sqrt(np.mean(np.rad2deg(walk[:, 10])**2))),
                 knee_mean_deg_LR=knee.mean(0).tolist(), knee_p90_p10_deg_LR=amp.tolist(),
                 knee_amplitude_difference_deg=float(abs(amp[0]-amp[1])))
        if len(stop) == 150:
            pose = np.degrees(stop[:, 23:35] - robot.policy.default_real)
            result['settled_zero'] = dict(pose_rmse_deg=float(np.sqrt(np.mean(pose**2))),
                joint_pose_rmse_deg=np.sqrt(np.mean(pose**2, axis=0)).tolist(),
                double_support_fraction=float((stop[:, -4:-2]>5).all(1).mean()),
                net_displacement_m=float(np.linalg.norm(stop[-1,7:9]-stop[0,7:9])))
        trials[label] = result
    return dict(joint_names=robot.dep['joint_names'], sim_dt=robot.model.opt.timestep,
                sequence_s='0-3 zero, 3-9 command, 9-15 zero',
                commanded_velocity_frame='body heading frame; angular velocity world z', trials=trials)


def evaluate_pushes(package):
    """Matched, zero-command tests with a 0.20 s horizontal force at the base COM."""
    results = {}
    for fraction in (0., .10, .20):
        for direction, unit in [('forward',(1,0)), ('backward',(-1,0)), ('left',(0,1)), ('right',(0,-1))]:
            if not fraction and direction != 'forward':
                continue
            robot = Replay(package)
            force = fraction * robot.model.body_mass.sum() * abs(robot.model.opt.gravity[2])
            samples = []
            for step in range(350):
                robot.data.xfrc_applied[robot.base, :2] = np.multiply(unit, force if 150 <= step < 160 else 0.)
                robot.step()
                samples.append(robot.rows[-1])
                if robot.fallen:
                    break
            rows = np.asarray(samples)
            recovery = None
            # Time from release until a continuous 0.5 s of quiet upright standing is confirmed.
            quiet_count = 0
            for idx, row in enumerate(rows[160:], start=160):
                quiet = np.linalg.norm(row[4:6]) < .10 and np.rad2deg(row[10]) < 5.
                quiet_count = quiet_count + 1 if quiet else 0
                if quiet_count == 25:
                    recovery = float(row[0] - rows[159,0])
                    break
            trial = dict(fell=bool(robot.fallen), force_N=float(force), recovery_s=recovery,
                         pre_push_fall=len(rows)<=150)
            if len(rows)>150:
                trial.update(peak_tilt_deg=float(np.rad2deg(rows[150:,10].max())),
                             final_displacement_m=float(np.linalg.norm(rows[-1,7:9]-rows[149,7:9])))
            results[f'{fraction:.2f}_{direction}'] = trial
    return results


def write_result(path, result):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    os.replace(tmp, path)


def compare_to_baseline(result, baseline):
    """Signed changes from the original 75000 on identical commands and windows."""
    changes = {}
    for name, current in result['trials'].items():
        parent = baseline['trials'][name]
        trial = {'fell_now': current['fell'], 'fell_at_75000': parent['fell']}
        for stage, metrics in (
            ('movement', ('velocity_xy_yaw', 'xy_yaw_rmse', 'inclination_rms_deg',
                          'knee_p90_p10_deg_LR', 'knee_amplitude_difference_deg')),
            ('settled_zero', ('pose_rmse_deg', 'double_support_fraction', 'net_displacement_m')),
        ):
            if stage in current and stage in parent:
                trial[stage] = {
                    key: (np.asarray(current[stage][key]) - parent[stage][key]).tolist()
                    for key in metrics
                }
        changes[name] = trial
    return changes


def run_monitor(report, baseline):
    launch = json.loads((report/'launch.json').read_text())
    run = Path(launch['run'])
    results = report/'gait_comparisons'
    results.mkdir(exist_ok=True)
    first = launch['first_iteration'] - 1
    check_push = launch.get('evaluate_standing_push', False)
    delta_key = f'delta_from_{first}'
    baseline_path = results/f'baseline_{first}.json'

    if launch.get('evaluate_standing_velocity_kick'):
        from pull_trials import evaluate_standing_kicks

    def score(package):
        result = evaluate(package)
        if check_push:
            result['standing_push_tests'] = evaluate_pushes(package)
        if launch.get('evaluate_pull_recovery'):
            from pull_trials import evaluate as evaluate_pull
            result['pull_trials'] = evaluate_pull(package)
        if launch.get('evaluate_standing_velocity_kick'):
            result['standing_velocity_kicks'] = evaluate_standing_kicks(package)
        if launch.get('evaluate_recovery_step'):
            from recovery_trials import evaluate_recovery
            result['recovery_trials'] = evaluate_recovery(package)
        return result

    if not baseline_path.is_file():
        write_result(baseline_path, score(baseline))
    baseline_result = json.loads(baseline_path.read_text())
    if launch.get('evaluate_standing_velocity_kick') and 'standing_velocity_kicks' not in baseline_result:
        baseline_result['standing_velocity_kicks'] = evaluate_standing_kicks(baseline)
        write_result(baseline_path, baseline_result)
    last = launch['target_checkpoint']
    checks = sorted({first + 100, *launch.get('early_checks', []), *range(first + 2000, last + 1, 2000), last})
    for step in checks:
        target = results/f'model_{step}.json'
        if target.is_file():
            saved = json.loads(target.read_text())
            if delta_key not in saved:
                saved[delta_key] = compare_to_baseline(saved, baseline_result)
                write_result(target, saved)
            continue
        checkpoint = run/f'model_{step}.pt'
        while not checkpoint.exists():
            proc = Path('/proc',str(launch['pid']))
            if (not proc.exists() or not (proc/'cmdline').read_bytes() or
                proc.joinpath('stat').read_text().rsplit(') ',1)[1].split()[19]!=launch['start_ticks']):
                raise RuntimeError(f'Training exited before checkpoint {step}')
            time.sleep(25)
        # RSL writes to the final name directly. Only evaluate a completely loadable checkpoint.
        for attempt in range(5):
            try:
                with tempfile.TemporaryDirectory(prefix='v8_standpose_eval_') as tmp:
                    package = Path(tmp)/'policy'
                    with open(os.devnull, 'w') as quiet, contextlib.redirect_stdout(quiet):
                        export(checkpoint, package)
                    result = score(package)
                    result['checkpoint_sha256'] = json.loads((package/'manifest.json').read_text())['checkpoint_sha256']
                    result[delta_key] = compare_to_baseline(result, baseline_result)
                    write_result(target, result)
                break
            except (OSError, EOFError, RuntimeError):
                if attempt == 4:
                    raise
                time.sleep(5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path)
    parser.add_argument('--result', type=Path)
    parser.add_argument('--watch-report', type=Path)
    parser.add_argument('--baseline', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.watch_report and args.baseline:
        run_monitor(args.watch_report, args.baseline)
    elif args.package and args.result:
        write_result(args.result, evaluate(args.package))
    else:
        parser.error('provide --package and --result, or --watch-report and --baseline')
