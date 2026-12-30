"""Sample V8 75000 walking states on the symmetric W1196 plant for V15 stop resets."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools/w1196'))
from sim2sim import Replay
from command_delay import JointCommandDelay
from rl_real_py.pace_config import load_pace_parameters


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def set_plant(replay, path):
    data = json.loads(path.read_text())
    delays = {'joint_' + n: v['command_delay_steps'] for n, v in data['joints'].items()}
    config = dict(replay.dep, pace_parameters_sha256=sha256(path), command_delay_steps=delays)
    values, delays = load_pace_parameters(config, path)
    for field, source in [('dof_armature', 'armature'), ('dof_damping', 'viscous_friction'),
                          ('dof_frictionloss', 'friction')]:
        getattr(replay.model, field)[replay.dofs] = values[source]
    replay.command_delay = JointCommandDelay([delays[n] for n in replay.dep['joint_names']])


def snapshot(replay):
    p = replay.policy
    # mjOBJ_BODY reports linear velocity at the rigid link COM (not the link origin).
    twist = np.zeros(6)
    mujoco.mj_objectVelocity(replay.model, replay.data, mujoco.mjtObj.mjOBJ_BODY,
                             replay.base, twist, 0)
    root = np.r_[0., 0., replay.data.xpos[replay.base, 2], replay.data.xquat[replay.base],
                 twist[3:], twist[:3]]
    # These buffers end one policy tick before the first new standing action.
    terms = [np.zeros_like(b) if n in ('gait_phase', 'velocity_commands') else b
             for n, b in zip(p.obs_names, p.hist.buffers)]
    return dict(root_state=root, joint_pos=replay.data.qpos[replay.qpos].copy(),
                joint_vel=replay.data.qvel[replay.dofs].copy(), last_action=p.last_action[p.sim2real],
                obs_history=np.concatenate(terms, axis=1), phase=(p.policy_step * p.step_dt / p.gait_period) % 1.,
                contact_fz_rl=np.array(replay.rows[-1][-4:-2]), command=p.effective_cmd.copy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    package = ROOT / 'deploy/policies/w1196_walk_v8_flat_75000'
    plant = ROOT / 'reports/w1196_v14_paired_fit_20261126/pace_parameters.json'
    replay = Replay(package)
    set_plant(replay, plant)
    policy = replay.policy
    assert policy.obs_names == ['base_ang_vel', 'projected_gravity', 'velocity_commands',
                                'joint_pos_rel', 'joint_vel_rel', 'last_action', 'gait_phase']
    assert policy.history_lengths == [15] * 7 and policy.num_obs == 47
    commands = [('march', (0., 0., 0.))]
    for name, axis, sign in [('forward', 0, 1), ('backward', 0, -1), ('left', 1, 1),
                             ('right', 1, -1), ('turn_left', 2, 1), ('turn_right', 2, -1)]:
        limit = policy.cmd_max[axis] if sign == 1 else policy.cmd_min[axis]
        for fraction in (.4, 1.):
            cmd = np.zeros(3)
            cmd[axis] = limit * fraction
            commands.append((name, cmd))
    records = defaultdict(list)
    trials = []
    for direction, command in commands:
        replay.reset()
        replay.command[:] = command
        samples = []
        for tick in range(1, 401):
            replay.step()
            if replay.fallen:
                break
            if tick >= 200 and tick % 2 == 0:
                samples.append(snapshot(replay))
        if replay.fallen or not samples:
            raise RuntimeError(f'Unstable handoff source {direction} {command} at {replay.data.time:.2f}s')
        for sample in samples:
            records['direction'].append(direction)
            for key, value in sample.items():
                records[key].append(value)
        trials.append({'direction': direction, 'command': np.asarray(command).tolist(), 'samples': len(samples)})
    data = {k: np.array(v, dtype=None if k == 'direction' else np.float32) for k,v in records.items()}
    data['joint_names'] = np.asarray(replay.dep['joint_names'])
    for name, vals in data.items():
        if vals.dtype.kind == 'f' and not np.isfinite(vals).all():
            raise ValueError(f'Nonfinite bank field {name}')
    loads = data['contact_fz_rl'] > 5.
    support = Counter(map(tuple, loads.tolist()))
    if not all(support[k] for k in [(True,False), (False,True), (True,True)]):
        raise RuntimeError('Missing unilateral or bilateral support')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **data)
    meta = dict(policy_package=package.name,
                checkpoint_sha256=json.loads((package/'manifest.json').read_text())['checkpoint_sha256'],
                policy_sha256=sha256(package/'exported/policy.pt'), paired_pace_sha256=sha256(plant),
                bank_sha256=sha256(args.out), samples=len(loads), trials=trials,
                supports={'right_only':support[True,False], 'left_only':support[False,True],
                          'both':support[True,True], 'neither':support[False,False]},
                root_state='x=y=0, original world z, root link quaternion wxyz, world COM v, world omega',
                joint_columns='q, dq and last issued normalized action indexed by joint_names',
                obs_history='previous 15 policy ticks oldest first, 47 scaled terms in deployed order. '
                            'Actions/joints in Isaac policy order. Shadow standing command and clock are zero.')
    args.out.with_suffix('.json').write_text(json.dumps(meta, indent=2) + '\n')
    print(json.dumps({k:meta[k] for k in ('samples','supports','bank_sha256')}))


if __name__ == '__main__':
    main()
