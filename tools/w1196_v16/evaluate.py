"""CPU MuJoCo evaluation of the V16 clockless actor on the symmetric measured plant."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/w1196_v15'))
from evaluate_recovery import DIRECTIONS as PULL_DIRECTIONS, Replay, counts, evaluate, export, set_plant, sha256, trial

SEEDS = (701, 941)
PLANT = ROOT / 'reports/w1196_v14_paired_fit_20261126/pace_parameters.json'
REPORTS = ROOT / 'reports'
BASELINES = {
    'v15_6500': REPORTS / 'w1196_v15_default_select_20261129/force_6500.json',
    'fixed_pd': REPORTS / 'w1196_v15_6500_step_diagnosis_20261129/fixed_default_pd_seeds701_941.json',
}
DIRECTIONS = [('forward', 0, 1), ('backward', 0, -1), ('left', 1, 1),
              ('right', 1, -1), ('turn_left', 2, 1), ('turn_right', 2, -1)]


def support(load, weight):
    r, l = load > .15 * weight
    if r and l:
        return 'both'
    if r:
        return 'right'
    return 'left' if l else 'air'


def move_then_stop(sim, command, direction, axis, seed):
    """Let the same actor establish its own gait, sample a stop time and observe 3s of recovery."""
    sim.command[:] = 0.
    sim.reset()
    dt = sim.policy.step_dt
    weight = sim.model.body_mass.sum() * abs(sim.model.opt.gravity[2])
    rng = np.random.default_rng(seed)
    move_start = round(.8 / dt)
    stop_tick = move_start + round(rng.uniform(2.6, 3.5) / dt)
    duration = stop_tick + round(3. / dt)
    foot_positions = []
    for tick in range(duration):
        sim.command[:] = command if move_start <= tick < stop_tick else 0.
        sim.step()
        centers = (sim.data.xpos[sim.feet] + sim.data.xmat[sim.feet].reshape(2, 3, 3)
                   @ np.array([.0565, 0., -.015]))
        foot_positions.append(centers[:, :2])
        if sim.fallen:
            break
    a = np.asarray(sim.rows)
    before = a[max(move_start, stop_tick-round(1. / dt)):stop_tick]
    # rows[k] is the state after command tick k. A fall on the final pre-release
    # tick is still a moving-command failure; the first zero tick is stop_tick.
    motion_delivered = len(a) > move_start
    release_delivered = len(a) > stop_tick
    fall_phase = None
    if sim.fallen:
        if not motion_delivered:
            fall_phase = 'before_first_motion_command'
        elif not release_delivered:
            fall_phase = 'during_motion_command'
        else:
            fall_phase = 'after_release'
    summary = dict(seed=seed, direction=direction, command=command.tolist(), stop_time_s=stop_tick*dt,
                   fell=bool(sim.fallen), stop_support=None, stop_load_fraction_RL=None,
                   mean_actual_velocity=None, tracking_rmse=None, effective_movement=False, settled=False,
                   motion_command_delivered=motion_delivered, release_delivered=release_delivered,
                   fall_phase=fall_phase, end_time_s=round(float(a[-1, 0]), 4),
                   effective_motion_before_release=False, final_mean_joint_error_deg=None,
                   final_mean_knee_angle_deg=None, final_max_joint_error_deg=None)
    if len(before) != round(1. / dt):
        return summary
    velocity = before[:, 4:7]
    avg = velocity.mean(axis=0)
    load = before[-1, -4:-2]
    summary.update(stop_support=support(load, weight), stop_load_fraction_RL=(load/weight).tolist(),
                   mean_actual_velocity=avg.tolist(), tracking_rmse=np.sqrt(np.mean((velocity-command)**2, axis=0)).tolist(),
                   effective_movement=bool(avg[axis]/command[axis] >= .5))
    summary['effective_motion_before_release'] = release_delivered and summary['effective_movement']
    if sim.fallen:
        return summary
    n = round(.5 / dt)
    tail = a[-n:]
    feet = np.asarray(foot_positions[-n:])
    feedback = tail[:, 23:35] - sim.policy.default_real
    pose = np.rad2deg(np.sqrt(np.mean(feedback**2, axis=1)))
    settled = bool(np.all(np.linalg.norm(tail[:, 4:6], axis=1) < .10)
                   and np.all(np.abs(tail[:, 6]) < .15)
                   and np.all(np.rad2deg(tail[:, 10]) < 5.)
                   and np.all(tail[:, -4:-2] > .15*weight)
                   and np.all(pose < 6.)
                   and np.max(np.linalg.norm(feet-feet[0], axis=2)) < .015)
    joint_names = sim.policy.real_joint_names
    final_angles = np.rad2deg(tail[:, 23:35].mean(axis=0))
    summary.update(settled=settled, final_pose_rmse_deg=float(np.sqrt(np.mean(pose**2))),
                   final_mean_joint_error_deg=dict(zip(joint_names, np.rad2deg(feedback.mean(axis=0)).tolist())),
                   final_mean_knee_angle_deg={name: float(final_angles[joint_names.index(name)])
                                              for name in ('L4', 'R4')},
                   final_max_joint_error_deg=float(np.rad2deg(np.abs(feedback)).max()),
                   final_tilt_max_deg=float(np.rad2deg(tail[:, 10]).max()),
                   final_xy_speed_max_mps=float(np.linalg.norm(tail[:, 4:6], axis=1).max()),
                   final_yaw_rate_max_radps=float(np.max(np.abs(tail[:, 6]))))
    return summary


def matched_controls(candidate):
    """Use the original V15 and fixed-PD reports only when scorer, plant and trials match."""
    old = {k: json.loads(v.read_text()) for k, v in BASELINES.items()}
    stand_manifest = ROOT / 'deploy/policies/w1196_v15_recovery_6500/manifest.json'
    if old['v15_6500']['checkpoint_sha256'] != json.loads(stand_manifest.read_text())['checkpoint_sha256']:
        raise ValueError('V15 control does not match the 6500 exported actor')
    if old['fixed_pd']['controller'] != 'fixed_pd':
        raise ValueError('Invalid fixed-PD control')
    for report in old.values():
        if any(report[k] != candidate[k] for k in ('plant_sha256', 'seeds', 'protocol')):
            raise ValueError('Cannot compare mismatched recovery protocols')
    models = {'v16': candidate, **old}
    comparison = {}
    for case in candidate['summary']:
        comparison[case] = {d: {model: result['summary'][case]['by_direction'][d]
                                for model, result in models.items()}
                            for d in candidate['summary'][case]['by_direction']}
    # Flag the exact paired trials where passive PD fell but this actor took a directional step and settled.
    discriminating = []
    for case in ('force18_0p8s', 'force18_1s', 'kick_0p5'):
        keys = ('seed', 'direction_deg', 'duration_s', 'fraction', 'command')
        for row, passive in zip(candidate['trials'][case], old['fixed_pd']['trials'][case], strict=True):
            if any(row[k] != passive[k] for k in keys):
                raise ValueError('Recovery trial identity mismatch')
            if passive['fell']:
                discriminating.append(dict(case=case, seed=row['seed'], direction_deg=row['direction_deg'],
                                           survived=not row['fell'], landing=bool(row['landings']),
                                           landing_and_settled=bool(row['landings'] and row['released_and_settled'])))
    return dict(summary=comparison, trials_where_pd_fell=discriminating,
                baselines={n: dict(path=str(p.relative_to(ROOT)), sha256=sha256(p)) for n, p in BASELINES.items()})


def strong_pulls(sim, package):
    """Check a load above the fixed-posture tipping boundary in every direction."""
    stand = ROOT / 'deploy/policies/w1196_v15_recovery_6500'
    baseline = Replay(stand)
    set_plant(baseline, PLANT)
    results = {}
    for key, replay, actor in (('v16', sim, package), ('v15_6500', baseline, stand),
                               ('fixed_pd', baseline, stand)):
        if key == 'fixed_pd':
            np.testing.assert_array_equal(replay.policy.action_offset[replay.policy.sim2real],
                                          replay.policy.default_real)
            replay.policy._infer = lambda _: np.zeros(12, np.float32)
        by_direction = {}
        for degrees, name in PULL_DIRECTIONS.items():
            rows = [trial(actor, [0., 0., 0.], degrees, .24, .9, seed, replay=replay,
                          recovery_window_s=2.) for seed in (1373, 1847)]
            by_direction[name] = dict(counts=counts(rows), trials=rows)
        results[key] = by_direction
    return results


def run(package):
    torch.set_num_threads(1)
    sim = Replay(package)
    p = sim.policy
    if not (p.gait_constant_zero and p.input_dim == 705 and p.num_actions == 12
            and len(p.hist.buffers[p.obs_names.index('gait_phase')]) == 15
            and np.all(p.cmd_min < 0.) and np.all(p.cmd_max > 0.)):
        raise ValueError('Expected V16 clockless actor 705->12 with bidirectional training commands')
    if sim.dep['pace_parameters_sha256'] != sha256(PLANT):
        raise ValueError('V16 evaluation must match the paired fitted plant')
    set_plant(sim, PLANT)
    transitions = []
    for direction, axis, sign in DIRECTIONS:
        absolute_limit = float(p.cmd_max[axis] if sign > 0 else -p.cmd_min[axis])
        for fraction in (.5, 1.):
            cmd = np.zeros(3)
            cmd[axis] = sign * absolute_limit * fraction
            for seed in SEEDS:
                row = move_then_stop(sim, cmd, direction, axis, seed)
                np.testing.assert_array_equal(p.hist.buffers[p.obs_names.index('gait_phase')], 0.)
                transitions.append(row)
    report = evaluate(package, False, SEEDS)
    report['control_comparison'] = matched_controls(report)
    report['strong_24pct_0p9s'] = strong_pulls(sim, package)
    report['standing_without_tapping'] = {}
    for case in ('quiet', 'light'):
        rows = report['trials'][case]
        report['standing_without_tapping'][case] = {
            'n': len(rows), 'settled_without_unload': sum(r['released_and_settled']
                                                         and not r['unloaded_either_foot'] for r in rows)}
    report['moving_to_zero'] = dict(
        protocol='Flat ground. The same actor moves at half or full command on each axis; '
                 'a seeded elapsed time picks the natural support state immediately before zero. '
                 'Effective movement requires last-second signed axis speed >=50% of command. '
                 'Settling requires the last 0.5s of 3s after release within 0.10m/s, '
                 '0.15rad/s yaw, 5deg tilt and 6deg joint RMS; dual support and feet drift <1.5cm. '
                 'These stops do not test the deployment blend with another actor.',
        n=len(transitions), survived=sum(not r['fell'] for r in transitions),
        motion_command_delivered=sum(r['motion_command_delivered'] for r in transitions),
        release_delivered=sum(r['release_delivered'] for r in transitions),
        effective_motion_before_release=sum(r['effective_motion_before_release'] for r in transitions),
        fall_phases={phase: sum(r['fall_phase'] == phase for r in transitions)
                     for phase in ('before_first_motion_command', 'during_motion_command', 'after_release')},
        effective_and_settled=sum(r['effective_movement'] and r['settled'] for r in transitions),
        support_at_stop={k: sum((r['stop_support'] or 'not_reached') == k for r in transitions)
                         for k in ('left', 'right', 'both', 'air', 'not_reached')},
        trials=transitions)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='w1196-v16-eval-') as tmp:
        package = Path(tmp) / 'policy'
        torch.set_num_threads(1)
        export(args.checkpoint, package)
        report = run(package)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=args.out.parent, delete=False) as file:
        json.dump(report, file, indent=2, allow_nan=False)
        file.write('\n')
    Path(file.name).replace(args.out)
    print('effective motion and settled:', report['moving_to_zero']['effective_and_settled'],
          '/', report['moving_to_zero']['n'], flush=True)


if __name__ == '__main__':
    main()
