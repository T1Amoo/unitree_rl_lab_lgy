"""Evaluate one W1196 actor on its nominal actuators and two asymmetric simulated plants."""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/w1196_v8'))
from evaluate_quiet_walk import evaluate
from evaluate_stand_pose import Replay, export, write_result
from pull_trials import trial
from command_delay import JointCommandDelay
from rl_real_py.pace_config import load_pace_parameters

REFERENCE = ROOT / 'deploy/policies/w1196_v8_flat_stand_pose_76600'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def asymmetric_plant(replay, reference, swap):
    # Only vary the four system-identified parameters. The fixed PD and torque law
    # must already agree, since changing them would test a different controller.
    if not replay.dc_motor or not all(replay.dc_mask):
        raise ValueError('Expected 12 explicit DC actuators')
    names = replay.dep['joint_names']
    reference_names = reference.dep['joint_names']
    if swap:
        plant_names = [n.replace('_L', '_R') if '_L' in n else n.replace('_R', '_L') for n in names]
    else:
        plant_names = names
    order = np.array([reference_names.index(n) for n in plant_names])
    for key in ('kp', 'kd', 'effort', 'speed', 'saturation'):
        np.testing.assert_allclose(getattr(replay, key), getattr(reference, key)[order])
    plant, delays = load_pace_parameters(reference.dep, reference.run_dir / 'pace_parameters.json')
    for key, field in [('armature','dof_armature'), ('viscous_friction','dof_damping'), ('friction','dof_frictionloss')]:
        getattr(replay.model, field)[replay.dofs] = np.asarray(plant[key])[order]
    replay.command_delay = JointCommandDelay([delays[n] for n in plant_names])
    replay.reset()


def measure(package):
    reference = Replay(REFERENCE)
    result = {
        'actor': json.loads((package / 'manifest.json').read_text())['checkpoint_sha256'],
        'actor_nominal_parameters_sha256': sha(package / 'pace_parameters.json'),
        'original_v8_parameters_sha256': sha(REFERENCE / 'pace_parameters.json'),
        'scope': 'Deterministic flat MuJoCo sensitivity test. The swapped plant is synthetic; neither asymmetric plant identifies a second robot.',
        'profiles': {},
    }
    for profile in ('own_nominal','original_v8_asymmetric','original_v8_left_right_swapped'):
        replay = Replay(package)
        if profile != 'own_nominal':
            asymmetric_plant(replay, reference, profile.endswith('_swapped'))
        else:
            policy = replay.policy
            raw = policy._infer(replay.observe())[policy.sim2real]
            result['default_stance_zero_command'] = {
                'raw_mean_by_joint': dict(zip(replay.dep['joint_names'], raw.tolist())),
                'normalized_action_clip': policy.action_clip,
                'at_or_beyond_clip': [name for name, mean in zip(replay.dep['joint_names'], raw)
                                      if abs(mean) >= policy.action_clip],
            }
            replay.reset()
        walks = evaluate(package, replay=replay)
        pulls = []
        # Same seed and initial condition, four pull directions, actual foot replacement,
        # and quiet return to the default stance measured separately from survival.
        for direction in (0,90,180,270):
            for weight_fraction in (.08,.18,.28):
                pulls.append(trial(package, [0,0,0], direction, weight_fraction,
                                   1., 103, replay=replay))
        anchors = [trial(package, [0,0,0], direction, .16, .8, 103, replay=replay, anchor_displacement_m=.07)
                   for direction in (0,90,180,270)]
        control = trial(package, [0,0,0], 0, 0., 1., 103, replay=replay)
        result['profiles'][profile] = {
            'walking': walks, 'unforced': control, 'pulls': pulls, 'anchor_trials': anchors,
            'directions_finished': sum(not t['fell'] for t in walks['tests'].values()),
            'strong_pull_survived_of_4': sum(not t['fell'] for t in pulls if t['fraction']==.18),
            'strong_pull_stepped_and_stood_of_4': sum(t['step_and_final_stance'] for t in pulls if t['fraction']==.18),
            'upper_tail_28pct_stepped_and_stood_of_4': sum(t['step_and_final_stance'] for t in pulls if t['fraction']==.28),
        }
    return result


def trainer_alive(launch):
    if Path('/proc/sys/kernel/random/boot_id').read_text().strip() != launch['boot_id']:
        return False
    try:
        state = Path('/proc', str(launch['pid']), 'stat').read_text().rsplit(') ', 1)[1].split()
        return state[0] != 'Z' and state[19] == str(launch['start_ticks'])
    except FileNotFoundError:
        return False


def watch(report):
    launch = json.loads((report / 'launch.json').read_text())
    run = Path(launch['output'])
    start = int(launch.get('source_iteration', 0))
    first = (start // 100 + 1) * 100
    periodic = (start // 2000 + 1) * 2000
    points = sorted({first, *range(periodic, launch['target_checkpoint']+1, 2000)})
    for iteration in points:
        if iteration > launch['target_checkpoint']:
            break
        dest = report / f'transfer_{iteration}.json'
        if dest.exists():
            continue
        ckpt = run / f'model_{iteration}.pt'
        while not ckpt.exists():
            if not trainer_alive(launch):
                return
            time.sleep(15)
        for attempt in range(4):
            try:
                with tempfile.TemporaryDirectory() as td:
                    package = Path(td) / 'package'
                    with open(os.devnull, 'w') as sink, contextlib.redirect_stdout(sink):
                        export(ckpt, package)
                        score = measure(package)
                break
            except (OSError, EOFError, RuntimeError):
                if attempt==3:
                    raise
                time.sleep(5)
        write_result(dest, score)
        print(iteration, {k:v['directions_finished'] for k,v in score['profiles'].items()}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--reference-out', type=Path)
    mode.add_argument('--watch', type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.reference_out:
        score = measure(REFERENCE)
        write_result(args.reference_out, score)
    else:
        watch(args.watch)
