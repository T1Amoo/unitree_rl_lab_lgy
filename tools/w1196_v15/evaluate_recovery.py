"""Measure V15 directional steps and final stance on matched flat MuJoCo trials."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

from build_handoff_bank import ROOT, Replay, set_plant, sha256
from export_policy import export

sys.path.insert(0, str(ROOT / 'tools/w1196_v8'))
from pull_trials import trial


DIRECTIONS = {0: 'forward', 180: 'backward', 90: 'left', 270: 'right'}
SEEDS = (103, 287, 137, 301, 415, 503)
CASES = (
    ('quiet', 0., 1., 0.),
    ('light', .07, .25, 0.),
    ('force18_0p8s', .18, .8, 0.),
    ('force18_1s', .18, 1., 0.),
    ('kick_0p5', 0., 1., .5),
)


def counts(rows):
    return dict(n=len(rows), survived=sum(not r['fell'] for r in rows),
                directional_landing=sum(bool(r['landings']) for r in rows),
                late_landing=sum(r['late_steps'] > 0 for r in rows),
                settled=sum(r['released_and_settled'] for r in rows),
                landing_and_settled=sum(bool(r['landings']) and r['released_and_settled'] for r in rows))


def final_posture(replay):
    """Use the same final half second as the existing stance criterion."""
    count = round(.5 / replay.policy.step_dt)
    tail = np.asarray(replay.rows[-count:])
    names = replay.policy.real_joint_names
    default = replay.policy.default_real
    if len(tail) != count or len(names) != 12:
        raise ValueError('Incomplete final stance window or unexpected W1196 joint order')
    # Replay.step logs 11 base fields, then named joint targets and encoder angles.
    target = np.rad2deg(tail[:, 11:23] - default)
    feedback = np.rad2deg(tail[:, 23:35] - default)
    metrics = {}
    for label, values in (('target_minus_default', target), ('feedback_minus_default', feedback),
                          ('target_minus_feedback', target-feedback)):
        joint_rmse = np.sqrt(np.mean(values**2, axis=0))
        per_joint = {name: {'signed_mean': float(mean), 'rmse': float(rms), 'max_abs': float(peak)}
                     for name, mean, rms, peak in zip(names, values.mean(axis=0), joint_rmse,
                                                       np.abs(values).max(axis=0))}
        metrics[label] = dict(by_joint=per_joint, rmse_all_joints=float(np.sqrt(np.mean(values**2))),
                              max_abs=float(np.abs(values).max()), worst_rmse_joint=names[joint_rmse.argmax()])
    return dict(window_s=count * replay.policy.step_dt, samples=count, units='degrees',
                default_by_joint=dict(zip(names, np.rad2deg(default).astype(float).tolist())), **metrics)


def evaluate(package, fixed_pd, seeds):
    torch.set_num_threads(1)
    replay = Replay(package)
    plant = ROOT / 'reports/w1196_v14_paired_fit_20261126/pace_parameters.json'
    set_plant(replay, plant)
    if fixed_pd:
        np.testing.assert_allclose(replay.policy.action_offset[replay.policy.sim2real], replay.policy.default_real)
        replay.policy._infer = lambda _: np.zeros(12, dtype=np.float32)
    summary, trials = {}, {}
    for name, fraction, duration, kick_mps in CASES:
        rows = []
        breakdown = {}
        for degrees, direction in DIRECTIONS.items():
            if name == 'quiet' and degrees:
                continue
            direction_rows = []
            for seed in seeds:
                row = trial(package, [0., 0., 0.], degrees, fraction, duration, seed,
                            kick_mps=kick_mps, replay=replay, recovery_window_s=2.)
                # Fallen trials did not complete the same follow-up period.
                row['final_posture'] = None if row['fell'] else final_posture(replay)
                direction_rows.append(row)
            breakdown[direction if name != 'quiet' else 'undisturbed'] = counts(direction_rows)
            rows.extend(direction_rows)
        trials[name] = rows
        summary[name] = dict(total=counts(rows), by_direction=breakdown)
    checkpoint = json.loads((package / 'manifest.json').read_text())['checkpoint_sha256']
    benchmarks = {}
    for category, cases, metric in (
            ('quiet_and_light', ('quiet', 'light'), 'settled'),
            ('sustained_force', ('force18_0p8s', 'force18_1s'), 'landing_and_settled'),
            ('instantaneous_kick', ('kick_0p5',), 'landing_and_settled')):
        benchmarks[category] = {case: {direction: {metric: values[metric], 'n': values['n']}
                                      for direction, values in summary[case]['by_direction'].items()}
                                for case in cases}
    return dict(checkpoint_sha256=None if fixed_pd else checkpoint, controller='fixed_pd' if fixed_pd else 'policy',
                plant_sha256=sha256(plant), seeds=list(seeds), summary=summary, trials=trials, benchmarks=benchmarks,
                protocol='Directional landing >=3cm before tilt exceeds 20deg, scored from disturbance onset '
                         'until 2s after the loading window. For instantaneous kicks the loading window denotes '
                         'the first 1s of response. Final stance must hold for the last 0.5s of the 3s follow-up. '
                         'Quiet and light trials can pass without a step. Strong disturbances are reported by direction '
                         'and require a directional landing and final stance in the same trial. Joint posture errors are '
                         'descriptive measurements over the last 0.5s of each surviving trial.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--checkpoint', type=Path)
    source.add_argument('--package', type=Path)
    parser.add_argument('--fixed-pd', action='store_true')
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='w1196-v15-eval-') as tmp:
        package = args.package
        if args.checkpoint:
            package = Path(tmp) / 'policy'
            export(args.checkpoint, package)
        report = evaluate(package, args.fixed_pd, args.seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', dir=args.out.parent, delete=False) as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    Path(f.name).replace(args.out)
    print(json.dumps({case: v['total'] for case, v in report['summary'].items()}))


if __name__ == '__main__':
    main()
